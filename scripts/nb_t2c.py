from nb_common import setup_cell

CELLS = [
("md", """# Task 2C: compressing the KV cache of Qwen2.5-1.5B-Instruct at one matched byte budget

**Budget (per prompt):** the actual serialized size of a uniform INT4 cache with channel-wise keys and token-wise values, measured where the pre-question context is compressed:
`M_4(L) = 2 * n_layers * H_kv * d_h * (floor(L/64) * (64*4/8 + 4) + 2 * (L mod 64))` bytes. Every compressed method must fit under it, counting packed payload, FP16 scale + FP16 offset per 64-element group, FP16 residual tokens and int16 position indices.

| method | what is stored | selection |
|---|---|---|
| `sink_recent` | FP16 K/V of 8 sink + most recent positions | same positions for every layer/head (2 ranges, 16 bytes) |
| `qa_evict` | FP16 K/V of 8 sink + 64 recent + top question-scored positions | **per layer and per KV head**, int16 index per kept position |
| `int4_token` | all positions, INT4, groups = 64 features of one token for K and V | n/a |
| `int4_kivi` | all positions, INT4, K groups = 64 tokens of one channel, V token-wise | n/a (this is the budget) |
| `hybrid_int2` | 8 sink + 64 recent + top-scored positions in FP16, the rest INT2 KIVI layout | per layer and per KV head |

Question-aware scores: the question tokens' queries (extracted with hooks from the normal SDPA model) attend in FP32 to the cached, already-rotated context keys; the attention mass is summed over question tokens and the 6 query heads sharing a KV head, then max-pooled with kernel 7. This is a **simplified, fixed SnapKV-inspired policy**, not the full head-specific SnapKV algorithm. The pooling kernel is fixed a priori, so no development prompts are used.

Quantized values are dequantized back to FP16 before ordinary SDPA, so **allocated GPU memory does not shrink**; packed bytes and allocated memory are reported separately. Runtime is about 30 to 45 minutes on a T4."""),
("code", setup_cell()),
("code", """import torch, json, numpy as np, pandas as pd
from pa4 import t2_kv as KV, t2_kv_run as KR
from pa4.common import env_record, save_json, results_dir, seed_all, write_jsonl
OUT = results_dir("task2c"); seed_all(6304)
model, tok = KR.load_model()
from huggingface_hub import HfApi
rev = HfApi().model_info(KR.MODEL_ID).sha
save_json(OUT / "environment.json", env_record({"model": KR.MODEL_ID, "model_revision": rev, "precision": "fp16",
          "attn_implementation": model.config._attn_implementation, "group": KV.GROUP, "sink": KV.SINK, "recent": KV.RECENT,
          "pool_kernel": KV.POOL_KERNEL, "index_bytes": KV.IDX_BYTES, "max_new_tokens": KV.MAX_NEW,
          "zero_point": "FP16 offset = group minimum (no integer zero-point); codes unsigned; round-half-to-even",
          "selection_granularity": {"sink_recent": "shared across layers and heads", "qa_evict": "per layer, per KV head",
                                    "hybrid_int2": "per layer, per KV head"}}))
cases = KV.load_cases()
preps = [KV.prepare_case(tok, c) for c in cases]
lens = pd.DataFrame([{"id": p["id"], "target": p["target_tokens"], "context_tokens": p["S"], "total_tokens": p["total_len"],
                      "suffix_tokens": len(p["suf"]), "evidence_tokens": len(p["evidence"])} for p in preps])
lens.to_csv(OUT / "encoded_lengths.csv", index=False)
lens.groupby("target")[["context_tokens", "total_tokens", "suffix_tokens"]].describe().round(1)"""),
("md", "## C1: validate the full-precision cache reference (one prompt per length x position)"),
("code", """val = {}
eos = KR.eos_set(tok)
for p in preps:
    key = (p["target_tokens"], p["position"])
    if key in val: continue
    val[key] = KV.validate_reference(model, tok, p, eos); print(key, val[key])
save_json(OUT / "c1_validation.json", {f"{a}_{b}": v for (a, b), v in val.items()})"""),
("md", "## C2 to C4: all methods on all 180 prompts"),
("code", """df = KR.run_all(model, tok, preps, OUT)
df.to_csv(OUT / "per_prompt_results.csv", index=False)
print("full-cache accuracy by cell (must be checked before reading compressed results):")
df[df.method == "full"].groupby(["target_tokens", "position", "distractors"]).correct.mean().unstack()"""),
("code", """pd.set_option("display.width", 250)
tab = KR.summary_table(df); tab.to_csv(OUT / "matched_budget_table.csv"); tab.round(4)"""),
("code", """boot = KR.paired_tests(df, n_boot=2000); save_json(OUT / "paired_bootstrap.json", boot)
for k, v in boot.items():
    a, n = v["accuracy"], v["answer_nll"]
    print(f"{k:28s} acc {a['diff']:+.3f} [{a['ci_low']:+.3f},{a['ci_high']:+.3f}]   NLL {n['diff']:+.3f} [{n['ci_low']:+.3f},{n['ci_high']:+.3f}]")"""),
("code", """# Breakdowns: context length, evidence position, distractors (descriptive; 10 prompts per cell)
for f in ("target_tokens", "position", "distractors"):
    print(df.pivot_table(index=f, columns="method", values="correct").round(3)[KV.METHODS], "\\n")
df.pivot_table(index=["target_tokens", "position"], columns="method", values="evidence_retained").round(3)"""),
("code", """rec = KR.reconstruction_errors(model, preps[::15], n=12); rec.to_csv(OUT / "reconstruction_errors.csv", index=False)
rec.groupby("quant")[["rel_err_K", "rel_err_V"]].mean().round(4)"""),
("md", "## Aligned examples: evidence spans, FP16 selections and generations"),
("code", """idx = [i for i, p in enumerate(preps) if p["distractors"] == 8 and p["id"].endswith("-00")]
ex = KR.selection_examples(model, tok, preps, idx, OUT)
for e in ex:
    gens = df[df.id == e["id"]][["method", "gen_text", "correct", "evidence_retained"]]
    print(e["id"], "evidence tokens", e["evidence_token_range"], "k_qa", e["k_qa"], "k_hybrid", e["k_hybrid_fp16"], "sink_recent keeps it:", e["sink_recent_keeps_evidence"])
    print(gens.to_string(index=False), "\\n")"""),
("md", "## C5: packed-cache encode/decode and decode-step cost (batch 1 and 8, both lengths; 10 warmed reps)"),
("code", """by_len = {}
for p in preps:
    by_len.setdefault(p["target_tokens"], p)
bench = KR.bench_packing(model, by_len, batches=(1, 8), reps=10, warmup=3)
save_json(OUT / "c5_packing_benchmark.json", bench)
rows = []
for b in bench:
    for k, v in b.items():
        if k.startswith("int"):
            rows.append({"L": b["L"], "B": b["B"], "format": k, "serialized_MB": v["serialized_bytes"] / 1e6, "fp16_MB": b["fp16_bytes"] / 1e6,
                         "pack_ms": v["pack_ms"]["mean"], "unpack_ms": v["unpack_ms"]["mean"], "fp16_step_ms": b["fp16_decode_step_ms"]["mean"],
                         "unpack+step_ms": v["decode_step_with_unpack_ms"]["mean"], "peak_alloc_GB_unpack_path": (v["peak"]["peak_allocated_bytes"] or 0) / 1e9,
                         "peak_alloc_GB_fp16": (b["fp16_peak"]["peak_allocated_bytes"] or 0) / 1e9})
pd.DataFrame(rows).round(3)"""),
("code", """import matplotlib.pyplot as plt
FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for m in KV.METHODS[1:]:
    s = df[df.method == m]
    ax[0].scatter(s.ctx_bytes_fraction_of_fp16, s.answer_nll_mean, s=8, label=m)
ax[0].set_xlabel("context cache bytes / FP16 bytes"); ax[0].set_ylabel("gold-answer NLL per token"); ax[0].legend(fontsize=7)
acc = df.pivot_table(index="position", columns="method", values="correct")[KV.METHODS]
acc.loc[["start", "middle", "end"]].plot.bar(ax=ax[1]); ax[1].set_ylabel("exact match"); ax[1].legend(fontsize=6)
kl = df[df.method != "full"].groupby(["method", "target_tokens"]).kl_post_prefill.mean().unstack()
kl.plot.bar(ax=ax[2], logy=True); ax[2].set_ylabel("post-prefill KL from FP16")
plt.tight_layout(); plt.savefig(FIG / "kv_overview.png", dpi=150); plt.show()"""),
("code", """sh(f"cd {WORK} && zip -qr results_task2c.zip results/task2c")"""),
]
