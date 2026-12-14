"""Embedding models, how text is prepared for them, and a content-addressed embedding cache.

Models (fastembed, ONNX, local CPU; each downloads once to RDA_MODEL_CACHE):

    key          model                              dim  query / document formatting
    bge-small    BAAI/bge-small-en-v1.5             384  none (the baseline; v1.5 works without the
                                                         instruction, and fastembed adds none)
    bge-small-i  BAAI/bge-small-en-v1.5             384  BGE's retrieval instruction on queries
    bge-base(-i) BAAI/bge-base-en-v1.5              768  as above
    bge-large(-i) BAAI/bge-large-en-v1.5           1024  as above
    e5-large     intfloat/multilingual-e5-large    1024  "query: " / "passage: ", as E5 requires

Every vector is L2-normalized here, so the dot product is cosine similarity for every model.
(fastembed normalizes BGE output itself but returns multilingual-e5-large mean-pooled and
unnormalized.) fastembed truncates inputs at 512 tokens.

Windows: a section is split into overlapping word windows, each starting with context so it keeps
its meaning out of place. The baseline context is the section's heading line. Experiments can add
the document title and its metadata (type, jurisdiction, edition).

The cache stores one vector per distinct text actually embedded, keyed by the SHA-256 of that text,
in a directory per model identity (model name, ONNX source and file, fastembed version, document
prefix). A changed section re-embeds only its own windows; a changed model or library version gets a
new directory. Window size, stride and context change the texts, so they change the keys too.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

import numpy as np

from rdagent.ingest import PassageRecord

ROOT = Path(__file__).resolve().parents[3]
BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True)
class EmbedderSpec:
    key: str
    model: str
    dim: int
    query_prefix: str = ""
    doc_prefix: str = ""


EMBEDDERS = {
    s.key: s
    for s in [
        EmbedderSpec("bge-small", "BAAI/bge-small-en-v1.5", 384),
        EmbedderSpec("bge-small-i", "BAAI/bge-small-en-v1.5", 384, BGE_INSTRUCTION),
        EmbedderSpec("bge-base", "BAAI/bge-base-en-v1.5", 768),
        EmbedderSpec("bge-base-i", "BAAI/bge-base-en-v1.5", 768, BGE_INSTRUCTION),
        EmbedderSpec("bge-large", "BAAI/bge-large-en-v1.5", 1024),
        EmbedderSpec("bge-large-i", "BAAI/bge-large-en-v1.5", 1024, BGE_INSTRUCTION),
        EmbedderSpec("e5-large", "intfloat/multilingual-e5-large", 1024, "query: ", "passage: "),
    ]
}
DEFAULT_EMBEDDER = "bge-small"


@dataclass(frozen=True)
class WindowConfig:
    window: int = 160  # words per window
    stride: int = 120  # words between window starts (window - stride words of overlap)
    context: str = "heading"  # heading | title | title+meta, each optionally +defs

    def label(self) -> str:
        return f"w{self.window}-s{self.stride}-{self.context}"


DEFAULT_WINDOWS = WindowConfig()


def windows(p: PassageRecord, cfg: WindowConfig = DEFAULT_WINDOWS, context: str = "",
            glossary=None) -> list[str]:
    """Overlapping word windows, each starting with the passage's heading line (and `context`, a line
    naming the document, when the config asks for it). A section no longer than one window is
    embedded whole. With a `+defs` context and a glossary, each window ends with the definitions of
    the defined terms it uses."""
    heading, _, body = p.text.partition("\n")
    words = body.split()
    prefix = f"{context}\n" if context and cfg.context.split("+defs")[0] != "heading" else ""
    if len(words) <= cfg.window:
        out = [prefix + p.text]
    else:
        starts = range(0, len(words) - cfg.window + cfg.stride, cfg.stride)
        out = [f"{prefix}{heading}\n{' '.join(words[i:i + cfg.window])}" for i in starts]
    if glossary is not None and cfg.context.endswith("+defs"):
        out = [w + (f"\n{d}" if (d := glossary.line(p, w)) else "") for w in out]
    return out


def context_line(cfg: WindowConfig, title: str, meta: dict | None = None) -> str:
    base = cfg.context.split("+defs")[0]
    if base == "title":
        return title
    if base == "title+meta":
        m = meta or {}
        parts = [title] + [str(m[k]) for k in ("doc_type", "jurisdiction", "applies_to", "version") if m.get(k)]
        return " | ".join(parts)
    return ""


def model_cache() -> str:
    return os.environ.get("RDA_MODEL_CACHE", str(Path.home() / ".cache" / "rdagent" / "models"))


def embedding_cache() -> Path:
    return Path(os.environ.get("RDA_EMBEDDING_CACHE", str(ROOT / ".cache" / "embeddings")))


def version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def normalize(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def model_identity(spec: EmbedderSpec) -> dict:
    """Everything that determines a document vector besides the text itself."""
    ident = {"model": spec.model, "doc_prefix": spec.doc_prefix, "fastembed": version("fastembed"),
             "normalized": True}
    try:
        from fastembed import TextEmbedding

        desc = next(m for m in TextEmbedding.list_supported_models() if m["model"] == spec.model)
        ident.update(source=desc.get("sources", {}).get("hf"), model_file=desc.get("model_file"))
    except (ImportError, StopIteration):  # pragma: no cover - fastembed is a dependency
        pass
    return ident


class Embedder:
    """Loads the model on first use: a cache hit for every document never loads it until a query."""

    def __init__(self, spec: EmbedderSpec, threads: int | None = None) -> None:
        self.spec = spec
        self.threads = threads
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(self.spec.model, cache_dir=model_cache(), threads=self.threads)
        return self._model

    def documents(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        prepared = [self.spec.doc_prefix + t for t in texts]
        return normalize(np.array(list(self.model.embed(prepared, batch_size=batch_size)), dtype=np.float32))

    def query(self, text: str) -> np.ndarray:
        q = list(self.model.query_embed([self.spec.query_prefix + text]))
        return normalize(np.array(q, dtype=np.float32))[0]


class EmbeddingStore:
    """Document vectors keyed by the SHA-256 of the exact text embedded, one directory per model
    identity. Appending is atomic (write to a temporary file, then rename)."""

    def __init__(self, spec: EmbedderSpec, root: Path | None = None) -> None:
        self.spec = spec
        self.identity = model_identity(spec)
        digest = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode("utf-8")).hexdigest()[:12]
        self.dir = (root or embedding_cache()) / f"{spec.model.replace('/', '_')}-{digest}"
        self.keys: list[str] = []
        self.vectors = np.zeros((0, spec.dim), dtype=np.float32)
        if (self.dir / "keys.json").exists() and (self.dir / "vectors.npy").exists():
            self.keys = json.loads((self.dir / "keys.json").read_text(encoding="utf-8"))
            self.vectors = np.load(self.dir / "vectors.npy")
            if len(self.keys) != self.vectors.shape[0]:
                raise ValueError(f"{self.dir} holds {self.vectors.shape[0]} vectors for {len(self.keys)} keys")
        self.row = {k: i for i, k in enumerate(self.keys)}
        self.embedded_last = 0  # texts embedded by the last get() call (0 = all from cache)

    def add(self, texts: list[str], vectors: np.ndarray) -> None:
        new = [(text_key(t), v) for t, v in zip(texts, vectors, strict=True) if text_key(t) not in self.row]
        if not new:
            return
        for k, _ in new:
            self.row[k] = len(self.keys)
            self.keys.append(k)
        self.vectors = np.vstack([self.vectors, np.array([v for _, v in new], dtype=np.float32)])
        self._save()

    def _save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp_v = self.dir / "vectors.tmp.npy"
        np.save(tmp_v, self.vectors)
        tmp_k = self.dir / "keys.tmp.json"
        tmp_k.write_text(json.dumps(self.keys), encoding="utf-8")
        (self.dir / "identity.json").write_text(json.dumps(self.identity, indent=2), encoding="utf-8")
        os.replace(tmp_v, self.dir / "vectors.npy")
        os.replace(tmp_k, self.dir / "keys.json")

    def get(self, texts: list[str], embedder: Embedder, batch_size: int = 64) -> np.ndarray:
        """Vectors for `texts`, embedding only those not already stored."""
        keys = [text_key(t) for t in texts]
        missing, seen = [], set()
        for t, k in zip(texts, keys, strict=True):
            if k not in self.row and k not in seen:
                missing.append(t)
                seen.add(k)
        self.embedded_last = len(missing)
        if missing:
            self.add(missing, embedder.documents(missing, batch_size))
        return self.vectors[[self.row[k] for k in keys]]

    def info(self) -> dict:
        return {"dir": str(self.dir), "vectors": len(self.keys), "bytes": int(self.vectors.nbytes),
                "identity": self.identity}


def describe(spec: EmbedderSpec, cfg: WindowConfig) -> dict:
    return {**asdict(spec), "windows": asdict(cfg)}
