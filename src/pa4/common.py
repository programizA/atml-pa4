"""Shared helpers used by every task: seeding, environment records, timing,
GPU-memory measurement, JSON/JSONL IO and paired bootstrap intervals.

Nothing here is task-specific. Each helper is small on purpose so that it is
easy to explain in a viva.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import platform
import random
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch

SEED = 6304

# ----------------------------------------------------------------------------
# Paths. On Kaggle both repositories are cloned into /kaggle/working.
# ----------------------------------------------------------------------------
CODE_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("PA4_DATA", CODE_ROOT.parent / "atml-pa4-datasets"))
RESULTS = Path(os.environ.get("PA4_RESULTS", CODE_ROOT / "results"))


def results_dir(task: str) -> Path:
    p = RESULTS / task
    p.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------
# Seeding and environment record
# ----------------------------------------------------------------------------
def seed_all(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _git_rev(path: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def env_record(extra: dict | None = None) -> dict:
    """Everything the 'Shared Experimental Conventions' ask us to record."""
    import transformers

    rec = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "code_commit": _git_rev(CODE_ROOT),
        "data_commit": _git_rev(DATA_ROOT),
        "seed": SEED,
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        import huggingface_hub
        rec["huggingface_hub"] = huggingface_hub.__version__
    except Exception:
        pass
    try:
        import peft
        rec["peft"] = peft.__version__
    except Exception:
        pass
    if torch.cuda.is_available():
        rec["gpu"] = torch.cuda.get_device_name(0)
        rec["gpu_capability"] = list(torch.cuda.get_device_capability(0))
        rec["gpu_total_mem_bytes"] = torch.cuda.get_device_properties(0).total_memory
    lock = DATA_ROOT / "data" / "local_source_revisions.json"
    if lock.exists():
        rec["hf_source_revisions"] = json.loads(lock.read_text())
    if extra:
        rec.update(extra)
    return rec


# ----------------------------------------------------------------------------
# IO
# ----------------------------------------------------------------------------
def save_json(path: Path | str, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default))


def load_json(path: Path | str):
    return json.loads(Path(path).read_text())


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def read_jsonl(path: Path | str) -> list[dict]:
    path = Path(path)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: Path | str, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=_json_default) + "\n")


# ----------------------------------------------------------------------------
# Timing and memory. CUDA work is asynchronous: the CPU queues kernels and
# returns immediately, so we must synchronize before reading the clock.
# ----------------------------------------------------------------------------
def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@contextmanager
def timer(store: dict, key: str):
    """with timer(d, 'prefill'): ...  -> adds elapsed milliseconds to d['prefill']."""
    sync()
    t0 = time.perf_counter()
    yield
    sync()
    store[key] = store.get(key, 0.0) + (time.perf_counter() - t0) * 1000.0


def time_fn(fn: Callable[[], object], reps: int = 10, warmup: int = 3) -> dict:
    """Warm up, then time `reps` synchronized repetitions. Unit: milliseconds."""
    for _ in range(warmup):
        fn()
    sync()
    times = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - t0) * 1000.0)
    a = np.array(times)
    return {"unit": "ms", "reps": reps, "warmup": warmup, "mean": float(a.mean()),
            "std": float(a.std(ddof=1)) if reps > 1 else 0.0, "median": float(np.median(a)),
            "min": float(a.min()), "all": times}


def reset_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_mem() -> dict:
    if not torch.cuda.is_available():
        return {"peak_allocated_bytes": None, "peak_reserved_bytes": None}
    return {"peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved())}


# ----------------------------------------------------------------------------
# Paired bootstrap. "Paired" means we resample the same example indices for
# both methods, so the interval reflects the difference on matched examples.
# ----------------------------------------------------------------------------
def paired_bootstrap_mean_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 10000,
                               seed: int = SEED, alpha: float = 0.05) -> dict:
    """CI for mean(a) - mean(b) with a, b aligned per example."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi), "n": int(len(d)),
            "n_boot": n_boot, "p_two_sided_approx": float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean())))}


def paired_bootstrap_ppl_diff(nll_a: Sequence[float], nll_b: Sequence[float], ntok: Sequence[int],
                              n_boot: int = 10000, seed: int = SEED, alpha: float = 0.05) -> dict:
    """Perplexity difference PPL(a) - PPL(b) resampling whole evaluation windows.

    nll_a[i] is the *summed* NLL of window i under model a, ntok[i] its scored tokens.
    For each resample we pool token NLL over the chosen windows, then exponentiate.
    """
    A = np.asarray(nll_a, np.float64); B = np.asarray(nll_b, np.float64); N = np.asarray(ntok, np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(N), size=(n_boot, len(N)))
    n = N[idx].sum(1)
    ppl_a = np.exp(A[idx].sum(1) / n)
    ppl_b = np.exp(B[idx].sum(1) / n)
    d = ppl_a - ppl_b
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    point = math.exp(A.sum() / N.sum()) - math.exp(B.sum() / N.sum())
    return {"diff": point, "ci_low": float(lo), "ci_high": float(hi), "n_windows": int(len(N)), "n_boot": n_boot}


def fmt_bytes(n: float) -> str:
    for unit in ["B", "KiB", "MiB", "GiB"]:
        if abs(n) < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} TiB"
