from nb_common import setup_cell

CELLS = [
("md", """# Task 2A: exact attention, three implementations

* **A1 dense**: build the full L x L score matrix, mask, stable softmax, multiply by V.
* **A2 tiled**: walk over key/value tiles with an online softmax (running max `m`, normalizer `l`, unnormalized output `o`). The backward is hand-written in FlashAttention style: it recomputes each score tile from Q, K and the saved log-sum-exp instead of storing it. `tiled_autograd` is the same forward with autograd storing every tile, kept to show the memory cost of *not* writing a backward. Both are Python loops, so they are correctness references, **not fused kernels**.
* **A3 SDPA**: `torch.nn.functional.scaled_dot_product_attention`. We record which backends are supported on this GPU and which kernel actually ran (profiler kernel names).

Shapes: B=2, H=4, d=64, L in {256, ..., 8192}, FP16 and FP32. Ten warmed, CUDA-synchronized repetitions. Runtime is about 30 to 60 minutes on a T4."""),
("code", setup_cell()),
("code", """import torch, json, pandas as pd, numpy as np
from pa4 import t2_attention as A
from pa4.common import env_record, save_json, results_dir, write_jsonl
OUT = results_dir("task2a"); dev = "cuda"
save_json(OUT / "environment.json", env_record())
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"""),
("md", "## Backend support table and the kernel that is actually dispatched"),
("code", """backend = {}
for dt in (torch.float16, torch.float32):
    backend[str(dt)] = {"support_fwd_bwd": A.sdpa_backend_support(dt), "default_dispatch": A.detect_dispatched_kernel(dt)}
save_json(OUT / "sdpa_backends.json", backend)
for dt, r in backend.items():
    print(dt, r["default_dispatch"]["dispatched"]); [print("   ", k, "->", v) for k, v in r["support_fwd_bwd"].items()]"""),
("md", """## Correctness: output and gradient error vs dense FP32, causality, edge cases
Compared at every length where the FP32 dense reference fits in memory. Tile sizes 64 and 128 (plus 32x256 and a non-power-of-two length as robustness checks)."""),
("code", """acc = []
for L in (256, 512, 1024, 2048, 4096):
    for dt in (torch.float32, torch.float16):
        for impl, kw in (("dense", {}), ("sdpa", {}), ("tiled", {"block_q": 64, "block_k": 64}), ("tiled", {"block_q": 128, "block_k": 128})):
            try: acc.append(A.compare_to_reference(impl, 2, 4, L, 64, dt, dev, **kw))
            except torch.cuda.OutOfMemoryError: acc.append({"impl": impl, "L": L, "dtype": str(dt), "status": "OOM"})
            torch.cuda.empty_cache()
for L in (1000, 2048):
    acc.append(A.compare_to_reference("tiled", 2, 4, L, 64, torch.float16, dev, block_q=32, block_k=256))
write_jsonl(OUT / "accuracy.jsonl", acc)
flat = pd.json_normalize(acc); cols = [c for c in flat.columns if c.endswith("max_abs") or c in ("impl", "dtype", "L", "cfg_block_q", "cfg_block_k")]
flat[cols].round(6)"""),
("code", """caus = {f"{impl}{kw}": A.causality_check(impl, device=dev, **kw) for impl, kw in (("dense", {}), ("sdpa", {}), ("tiled", {"block_q": 64, "block_k": 64}))}
edges = A.edge_cases(dev, torch.float16)
save_json(OUT / "causality_and_edge_cases.json", {"causality_max_change_at_past_positions": caus, "edge_cases": edges})
print(caus); print(json.dumps(edges, indent=1))"""),
("md", """## Latency and memory sweep
`tiled_autograd` is only run up to L=2048 (it stores every tile). Dense FP32 at 8192 may run out of memory; that is recorded, not hidden."""),
("code", """bench = []
for dt in (torch.float16, torch.float32):
    for L in (256, 512, 1024, 2048, 4096, 8192):
        for impl, kw in (("dense", {}), ("sdpa", {}), ("tiled", {"block_q": 128, "block_k": 128}), ("tiled_autograd", {"block_q": 128, "block_k": 128})):
            if impl == "tiled_autograd" and L > 2048: continue
            r = A.benchmark(impl, 2, 4, L, 64, dt, dev, reps=10, warmup=3, **kw)
            r.update(A.theoretical_storage(L, dtype_bytes=2 if dt == torch.float16 else 4)); bench.append(r)
            print(dt, L, impl, r["status"], round(r.get("fwd_ms", {}).get("mean", float("nan")), 3), round(r.get("fwdbwd_ms", {}).get("mean", float("nan")), 3))
write_jsonl(OUT / "benchmark.jsonl", bench)"""),
("code", """import matplotlib.pyplot as plt
FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)
bf = pd.json_normalize([b for b in bench if b["status"] == "ok"])
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for i, dt in enumerate(("float16", "float32")):
    sub = bf[bf.dtype == dt]
    for impl, g in sub.groupby("impl"):
        ax[i, 0].plot(g.L, g["fwd_ms.mean"], "o-", label=impl); ax[i, 1].plot(g.L, g["fwdbwd_ms.mean"], "o-", label=impl)
        ax[i, 2].plot(g.L, g["fwdbwd_peak_alloc_bytes"] / 2**20, "o-", label=impl)
    for j, t in enumerate(("forward (ms)", "forward+backward (ms)", "peak allocated above inputs, fwd+bwd (MiB)")):
        ax[i, j].set_xscale("log", base=2); ax[i, j].set_yscale("log"); ax[i, j].set_title(f"{dt}: {t}"); ax[i, j].set_xlabel("sequence length L"); ax[i, j].legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "attention_latency_memory.png", dpi=160); plt.show()
status = pd.DataFrame([{k: b[k] for k in ("impl", "dtype", "L", "status")} for b in bench])
status.pivot_table(index=["dtype", "L"], columns="impl", values="status", aggfunc="first")"""),
("code", """sh(f"cd {WORK} && zip -qr results_task2a.zip results/task2a")"""),
]
