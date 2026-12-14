"""The fielded keyword index, persisted so it is built once per corpus instead of once per process.

The index is an inverted index: for each stemmed term, the passages containing it and the weighted
count (body occurrences, plus title_weight per occurrence in the title and section, plus
heading_weight per occurrence in the heading line). It is cached under .cache/index, keyed by
everything that determines its contents: the index format, the field weights, the tokenizer's
signature, and every passage's id, title, section and text hash. Change any of them and the cache
key changes, so a stale index is never read.

Stored as .npz arrays (no pickle): the vocabulary, CSR-style offsets, passage indices and counts.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from rdagent.ingest import PassageRecord

ROOT = Path(__file__).resolve().parents[3]
INDEX_FORMAT = 1
Postings = dict[str, tuple[np.ndarray, np.ndarray]]


def cache_dir() -> Path:
    return Path(os.environ.get("RDA_INDEX_CACHE", str(ROOT / ".cache" / "index")))


def index_key(passages: Sequence[PassageRecord], title_weight: int, heading_weight: int, tokenizer: str) -> str:
    h = hashlib.sha256()
    h.update(json.dumps([INDEX_FORMAT, title_weight, heading_weight, tokenizer]).encode("utf-8"))
    for p in passages:
        h.update(f"{p.passage_id}\x00{p.sha256}\x00{p.title}\x00{p.section}".encode())
        h.update(b"\x01")
    return h.hexdigest()[:20]


def build_index(passages: Sequence[PassageRecord], title_weight: int, heading_weight: int,
                terms: Callable[[str], list[str]]) -> tuple[Postings, np.ndarray]:
    rows: dict[str, list[int]] = {}
    counts: dict[str, list[int]] = {}
    lengths = np.zeros(len(passages), dtype=np.int64)
    for i, p in enumerate(passages):
        heading, _, body = p.text.partition("\n")
        tf = Counter(terms(body))
        for t in terms(f"{p.title} {p.section}"):
            tf[t] += title_weight
        for t in terms(heading):
            tf[t] += heading_weight
        lengths[i] = sum(tf.values())
        for t, f in tf.items():
            rows.setdefault(t, []).append(i)
            counts.setdefault(t, []).append(f)
    postings = {t: (np.array(rows[t], dtype=np.int64), np.array(counts[t], dtype=np.float64)) for t in rows}
    return postings, lengths


def save_index(path: Path, postings: Postings, lengths: np.ndarray) -> None:
    vocab = sorted(postings)
    sizes = np.array([len(postings[t][0]) for t in vocab], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    ix = np.concatenate([postings[t][0] for t in vocab]) if vocab else np.zeros(0, dtype=np.int64)
    tf = np.concatenate([postings[t][1] for t in vocab]) if vocab else np.zeros(0)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, vocab=np.array(vocab, dtype=str), offsets=offsets, ix=ix, tf=tf, lengths=lengths)
    os.replace(tmp, path)  # never leaves a half-written index behind


def load_index(path: Path) -> tuple[Postings, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        vocab, offsets, ix, tf, lengths = z["vocab"], z["offsets"], z["ix"], z["tf"], z["lengths"]
    postings = {str(t): (ix[offsets[k]:offsets[k + 1]], tf[offsets[k]:offsets[k + 1]]) for k, t in enumerate(vocab)}
    return postings, lengths


def load_or_build_index(passages: Sequence[PassageRecord], title_weight: int, heading_weight: int,
                        terms: Callable[[str], list[str]], tokenizer: str,
                        persist: bool = True) -> tuple[Postings, np.ndarray]:
    path = cache_dir() / f"keyword-{index_key(passages, title_weight, heading_weight, tokenizer)}.npz"
    if persist and path.exists():
        postings, lengths = load_index(path)
        if len(lengths) == len(passages):
            return postings, lengths
    postings, lengths = build_index(passages, title_weight, heading_weight, terms)
    if persist:
        save_index(path, postings, lengths)
    return postings, lengths
