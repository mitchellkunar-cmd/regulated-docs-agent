"""Runtime cost of each embedding model on this machine: load time, disk, throughput, latency, memory.

    python scripts/embedding_benchmark.py bge-small bge-base [--json results/bench/embedders.json]

Each model runs in its own subprocess so peak memory is the model's own. Run it in a foreground
terminal: Windows 11 throttles background processes (EcoQoS), which slowed embedding about 4x here. Measured on real windows of
the corpus (the default 160-word windows) and real eval questions. Downloads a model on first use
(into RDA_MODEL_CACHE); quality is measured separately by scripts/retrieval_experiments.py embedders.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def peak_memory_mb() -> float:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        c = Counters()
        c.cb = ctypes.sizeof(c)
        current = ctypes.windll.kernel32.GetCurrentProcess
        current.restype = wintypes.HANDLE  # a 64-bit pseudo-handle; the default int return truncates it
        info = ctypes.windll.psapi.GetProcessMemoryInfo
        info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        info.restype = wintypes.BOOL
        if not info(current(), ctypes.byref(c), c.cb):
            raise OSError(ctypes.get_last_error())
        return c.PeakWorkingSetSize / 1e6
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3


def measure(key: str) -> dict:
    sys.path.insert(0, str(ROOT / "scripts"))
    from ranking_snapshot import questions

    from rdagent.ingest import load_passages
    from rdagent.retrieval.embeddings import EMBEDDERS, Embedder, model_cache, windows

    spec = EMBEDDERS[key]
    base = peak_memory_mb()
    t = time.perf_counter()
    emb = Embedder(spec)
    _ = emb.model
    load_s = time.perf_counter() - t
    texts = [w for p in list(load_passages("fda_manufacturing").values())[:80] for w in windows(p)][:96]
    qs = [q for _, q in questions("insurance")][:30]

    def query_times() -> list[float]:
        out = []
        for q in qs:
            t = time.perf_counter()
            emb.query(q)
            out.append(time.perf_counter() - t)
        return sorted(out)

    emb.query("warm up")
    fresh = query_times()  # a serving process that loads vectors from the cache and embeds only queries
    emb.documents(texts[:8], batch_size=8)  # warm up
    t = time.perf_counter()
    emb.documents(texts, batch_size=32)
    doc_s = time.perf_counter() - t
    # After a large batch the same queries run several times slower in onnxruntime (measured, not
    # explained here): a process that ingests and serves at once should use separate model instances.
    after = query_times()
    hf = spec.model.replace("/", "--")
    size = sum(f.stat().st_size for d in Path(model_cache()).glob(f"*{hf.split('--')[-1]}*") for f in d.rglob("*") if f.is_file())
    n_windows = sum(len(windows(p)) for d in ("fda_manufacturing", "insurance") for p in load_passages(d).values())
    return {"embedder": key, "model": spec.model, "dim": spec.dim, "load_s": round(load_s, 2),
            "docs_per_s": round(len(texts) / doc_s, 2), "query_ms_p50": round(1000 * fresh[len(fresh) // 2], 1),
            "query_ms_p95": round(1000 * fresh[int(0.95 * (len(fresh) - 1))], 1),
            "query_ms_p50_after_batch": round(1000 * after[len(after) // 2], 1),
            "peak_memory_mb": round(peak_memory_mb(), 0), "baseline_memory_mb": round(base, 0),
            "model_disk_mb": round(size / 1e6, 0), "corpus_windows": n_windows,
            "corpus_vectors_mb": round(n_windows * spec.dim * 4 / 1e6, 2),
            "corpus_embed_minutes_est": round(n_windows / (len(texts) / doc_s) / 60, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("embedders", nargs="+")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        print(json.dumps(measure(args.embedders[0])))
        return
    rows = []
    for key in args.embedders:
        res = subprocess.run([sys.executable, __file__, key, "--child"], capture_output=True, text=True, cwd=ROOT,
                             timeout=3600, check=False)
        line = [x for x in res.stdout.splitlines() if x.startswith("{")]
        if res.returncode or not line:
            print(f"{key}: failed\n{res.stderr[-2000:]}")
            continue
        rows.append(json.loads(line[-1]))
        print(line[-1], flush=True)
    if args.json:
        existing = json.loads(args.json.read_text(encoding="utf-8")) if args.json.exists() else []
        merged = {r["embedder"]: r for r in existing} | {r["embedder"]: r for r in rows}
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(list(merged.values()), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
