from nb_common import setup_cell

CELLS = [
("md", """# Task 1: Model compression (pruning and quantization) on Qwen2.5-1.5B

**What this notebook does, in order**

1. Loads the FP16 base model once, checks that the 196 eligible matrices and the tied embedding are counted correctly, and measures the unchanged model (step 1).
2. **Phase A, selection.** Everything that involves a *choice* (P3 sparsity maps, Q3 bit maps) is decided here using only the 128 calibration sequences (for probes) and the 32 development sequences (to pick among candidates). The choices are saved to `selection_manifest.json` **before** any test set is touched.
3. **Phase B, evaluation.** Every condition starts from the unchanged FP16 snapshot, is compressed, and is scored on WikiText-2 (50k tokens), C4 validation (50k tokens) and HellaSwag (2,000 or the first 512), with storage and latency measurements.
4. Paired bootstrap intervals, plots, and a qualitative table.

Runtime on one T4: roughly 2 to 3 hours. Use *Save Version -> Save & Run All* so it runs in the background. Results land in `/kaggle/working/results/task1`."""),
("code", setup_cell(needs_public=True)),
("code", """import torch, json, numpy as np, time
from pa4 import t1_compress as C, t1_eval as E, t1_run as R
from pa4.common import env_record, save_json, load_json, seed_all, SEED
seed_all(SEED)
lock = json.load(open(f"{DATA}/data/local_source_revisions.json"))["revisions"]
model, tok = R.load_model(revision=lock["model_base"])
snap = C.snapshot(model)                       # CPU copy of the unchanged FP16 weights
acc = C.param_accounting(model); print(acc)
assert acc["n_eligible_matrices"] == model.config.num_hidden_layers * 7 and acc["tied_embedding_lm_head"]
save_json(R.OUT / "environment.json", env_record({"model": R.MODEL_ID, "model_revision": lock["model_base"],
          "precision": "fp16", "attn_implementation": model.config._attn_implementation, "param_accounting": acc}))"""),
("md", """## Step 1: data and the unchanged baseline
`build_context` loads the fixed windows and HellaSwag examples and saves the exact IDs used. The quick checks below confirm the scored-token counts (50,000 each) and that our evaluation code runs."""),
("code", """ctx = R.build_context(tok)
print(len(ctx["wiki"]), sum(w["scored_tokens"] for w in ctx["wiki"]), len(ctx["c4val"]), sum(w["scored_tokens"] for w in ctx["c4val"]))
print("calibration", ctx["calib"].shape, "development", ctx["dev"].shape)
assert sum(w["scored_tokens"] for w in ctx["wiki"]) == 50000 and sum(w["scored_tokens"] for w in ctx["c4val"]) == 50000
print("dev NLL (FP16):", E.dev_nll(model, ctx["dev"]))"""),
("md", """## Phase A1: P3 sensitivity and allocation (no test data)

Three sensitivity measures per block, all from calibration data:
* **OWL outlier ratio**: share of Wanda scores larger than 5x their projection's mean (Yin et al. 2024). Blocks with many outliers are assumed fragile.
* **Block influence** (ShortGPT): 1 minus the cosine similarity between a block's input and output. A block that barely changes its input is assumed redundant.
* **Isolated removal**: prune only that block with Wanda at the target sparsity and measure the NLL increase on 32 calibration sequences.

Allocation rule (OWL-style linear map): the most sensitive block gets `S - lambda`, the least sensitive `S + lambda`, one shift restores the exact average, everything clipped to [0.10, 0.85]. Then largest-remainder rounding makes the number of zeroed eligible weights *exactly* equal to P1/P2. Candidates: 3 measures x lambda in {0.04, 0.08, 0.12, 0.16}, plus lambda = 0 (= uniform P2) as a reference. The winner is the lowest **development** NLL."""),
("code", """selP3 = R.phase_a_pruning(model, snap, ctx)
save_json(R.OUT / "phaseA_P3.json", {k: v for k, v in selP3.items()})
for S in ("0.5", "0.75"):
    print(S, "chosen:", selP3[S]["chosen"]["measure"], selP3[S]["chosen"]["lambda"], selP3[S]["chosen"]["dev_nll"])"""),
("md", """## Phase A2: uniform AWQ runs (kept for Q2 and for Q3 probing)
AWQ at 2, 3, 4 and 8 bits. For each block we keep the compressed *units* (attention unit = input norm + q,k,v,o; MLP unit = post-attention norm + gate,up,down). Each unit is self-contained because every scale AWQ folds stays inside it, so units can be mixed and matched (checked in `tests/test_t1.py`). This needs about 11 GB of CPU RAM."""),
("code", """units = R.phase_a_awq_units(model, snap, ctx, bits=(2, 3, 4, 8))"""),
("md", """## Phase A3: Q3 mixed-precision allocation (no test data)
Sensitivity per unit and bit width, two candidates:
* **Isolated removal**: swap in one quantized unit, keep everything else FP16, and measure the NLL increase on 32 calibration sequences (56 units x 4 bit widths).
* **Calibration output error** of the unit's projections from the uniform AWQ runs (cheap proxy, in the spirit of HAWQ / BRECQ).

Allocation rule: a multiple-choice knapsack. Each unit picks one bit width in {2,3,4,8}, and we minimise the summed sensitivity subject to packed bytes (payload + scales + zero-points) <= the uniform INT4 or INT3 budget. It is solved by putting a price on each byte (Lagrangian bisection), then greedily spending what is left. The winner per budget is the lowest development NLL."""),
("code", """selQ3 = R.phase_a_mixed(model, snap, ctx, units)
save_json(R.OUT / "phaseA_Q3.json", selQ3)
sel = {"P3": {S: selP3[S] for S in ("0.5", "0.75")}, "Q3": {n: selQ3[n] for n in ("Q3_mixed_int4budget", "Q3_mixed_int3budget")},
       "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "note": "frozen before any test evaluation"}
save_json(R.OUT / "selection_manifest.json", sel)"""),
("md", """## Phase B: build and evaluate every condition
Each condition: restore FP16 -> compress -> WikiText-2, C4 validation, HellaSwag, development NLL, storage, and latency (prefill 512/2048, 64-token decode, peak memory; 5 warmed reps). Full 2,000-example HellaSwag for FP16, the three 50% pruning methods, and Q1/Q2/Q3 at INT4 and INT3; the first 512 for the rest. `Q2_awq_2` is extra (it is needed for Q3) and is reported as such."""),
("code", """sel = load_json(R.OUT / "selection_manifest.json")
results = {}
for name in R.all_condition_names():
    b = R.build(model, snap, ctx, name, sel=sel, units=units)
    results[name] = R.evaluate(model, tok, ctx, b, "full" if name in R.FULL_HELLASWAG else "diag")
C.restore(model, snap)"""),
("md", """## Paired bootstrap intervals
HellaSwag: resample examples. Perplexity: resample whole evaluation windows, pool token NLL, then exponentiate. 10,000 resamples, seed 6304."""),
("code", """boot = R.bootstrap_summary()
for k, v in boot.items():
    print(k)
    for m, r in v.items(): print(f"   {m:32s} {r['diff']:+.4f}  [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")"""),
("md", """## Summary table (machine-readable copy in `summary.csv`)"""),
("code", """import pandas as pd
rows = []
base = load_json(R.COND / "fp16.json")
for name in R.all_condition_names():
    r = load_json(R.COND / f"{name}.json"); s = r["storage"]; res = r.get("resources", {})
    rows.append({"condition": name, "sparsity": s["achieved_sparsity"], "nominal_bits": s.get("nominal_bits_per_eligible_weight", 16),
        "packed_or_dense_GB": s.get("packed_total_bytes", s["dense_fp16_total_bytes"]) / 1e9, "sparse_fmt_GB": s["sparse_format_total_bytes"] / 1e9,
        "wiki_ppl": r["wikitext2"]["ppl"], "d_wiki": r["wikitext2"]["ppl"] - base["wikitext2"]["ppl"],
        "c4_ppl": r["c4_validation"]["ppl"], "d_c4": r["c4_validation"]["ppl"] - base["c4_validation"]["ppl"],
        "hs_acc": r["hellaswag"]["acc"], "hs_acc_norm": r["hellaswag"]["acc_norm"], "hs_subset": r["hellaswag"]["subset"],
        "hs512_acc_norm": r["hellaswag_diag512"]["acc_norm"], "d_hs512_acc_norm_pp": 100 * (r["hellaswag_diag512"]["acc_norm"] - base["hellaswag_diag512"]["acc_norm"]),
        "dev_nll": r["dev_nll"], "calib_err": r.get("calib_mean_block_err"), "compress_s": r["compression_seconds"],
        "prefill2048_ms": res.get("prefill_2048", {}).get("mean"), "decode64_ms": res.get("decode_64_after_512", {}).get("mean"),
        "peak_alloc_GB": (res.get("prefill_2048", {}).get("peak_allocated_bytes") or 0) / 1e9})
df = pd.DataFrame(rows); df.to_csv(R.OUT / "summary.csv", index=False); df.round(4)"""),
("md", """## Figures
1. Quality vs sparsity (pruning) and vs packed bytes (quantization).
2. Sensitivity maps with the chosen sparsity / bit allocations.
3. Calibration error vs held-out perplexity (does the calibration criterion carry over?)."""),
("code", """import matplotlib.pyplot as plt
FIG = R.OUT / "figures"; FIG.mkdir(exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for fam, lab in (("P1_mag_", "P1 magnitude"), ("P2_wanda_", "P2 Wanda")):
    sub = df[df.condition.str.startswith(fam) & ~df.condition.str.contains("24")]
    ax[0].plot([0] + list(sub.sparsity), [base["wikitext2"]["ppl"]] + list(sub.wiki_ppl), "o-", label=lab)
p3 = df[df.condition.str.startswith("P3")]; ax[0].plot(p3.sparsity, p3.wiki_ppl, "s", ms=9, label="P3 non-uniform")
p24 = df[df.condition == "P2_wanda24_50"]; ax[0].plot(p24.sparsity, p24.wiki_ppl, "^", ms=9, label="Wanda 2:4")
ax[0].set_yscale("log"); ax[0].set_xlabel("eligible-weight sparsity"); ax[0].set_ylabel("WikiText-2 PPL (log, N=50,000 tokens)"); ax[0].legend(); ax[0].set_title("Pruning")
for fam, lab, mk in (("Q1_rtn_", "Q1 RTN", "o-"), ("Q2_awq_", "Q2 AWQ-style", "o-"), ("Q3_mixed_", "Q3 mixed", "s")):
    sub = df[df.condition.str.startswith(fam)].sort_values("packed_or_dense_GB")
    ax[1].plot(sub.packed_or_dense_GB, sub.wiki_ppl, mk, label=lab)
ax[1].axhline(base["wikitext2"]["ppl"], ls="--", c="k", lw=0.8, label=f"FP16 ({base['storage']['dense_fp16_total_bytes'] / 1e9:.2f} GB)")
ax[1].set_yscale("log"); ax[1].set_xlabel("total packed model bytes (GB, incl. metadata + FP16 params)"); ax[1].legend(); ax[1].set_title("Weight-only quantization")
plt.tight_layout(); plt.savefig(FIG / "quality_vs_budget.png", dpi=160); plt.show()"""),
("code", """P3 = load_json(R.OUT / "phaseA_P3.json"); Q3 = load_json(R.OUT / "phaseA_Q3.json")
NL = model.config.num_hidden_layers
fig, ax = plt.subplots(2, 2, figsize=(12, 7))
L = np.arange(NL)
for i, S in enumerate(("0.5", "0.75")):
    ch = P3[S]["chosen"]; meas = ch["measure"]
    v = np.array(P3["sensitivity"][meas]); ax[0, i].bar(L, (v - v.min()) / (v.max() - v.min()), alpha=0.4, label=f"sensitivity: {meas} (min-max scaled)")
    ax[0, i].plot(L, ch["block_sparsity"], "ko-", ms=3, label=f"chosen sparsity (lambda={ch['lambda']})")
    ax[0, i].axhline(float(S), ls="--", c="r", lw=0.8); ax[0, i].set_xlabel("block"); ax[0, i].set_title(f"P3 at {float(S):.0%}"); ax[0, i].legend(fontsize=7)
for i, name in enumerate(("Q3_mixed_int4budget", "Q3_mixed_int3budget")):
    units_ = Q3["units"]; alloc = Q3[name]["alloc"]
    M = np.array([[alloc[f"{l}|{u}"] for l in range(NL)] for u in ("attn", "mlp")])
    im = ax[1, i].imshow(M, aspect="auto", cmap="viridis"); ax[1, i].set_yticks([0, 1], ["attn", "mlp"]); ax[1, i].set_xlabel("block")
    ax[1, i].set_title(f"{name}: bits ({Q3[name]['chosen_measure']})"); plt.colorbar(im, ax=ax[1, i])
plt.tight_layout(); plt.savefig(FIG / "allocations.png", dpi=160); plt.show()
dn = np.array([[Q3["probe_dnll"][f"{l}|{u}"][str(b)] if str(b) in Q3["probe_dnll"][f"{l}|{u}"] else Q3["probe_dnll"][f"{l}|{u}"][b]
                for l in range(NL) for u in ("attn", "mlp")] for b in (2, 3, 4)])
plt.figure(figsize=(12, 2.8)); plt.imshow(np.log10(np.clip(dn, 1e-5, None)), aspect="auto"); plt.colorbar(label="log10 dNLL")
plt.yticks([0, 1, 2], ["2-bit", "3-bit", "4-bit"]); plt.xlabel("unit (block*2 + {attn, mlp})"); plt.title("Q3 isolated-unit sensitivity on calibration probes")
plt.tight_layout(); plt.savefig(FIG / "q3_sensitivity.png", dpi=160); plt.show()"""),
("code", """# Does the calibration criterion carry over to held-out data?
from scipy.stats import spearmanr
sub = df[df.calib_err.notna()]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(sub.calib_err, sub.wiki_ppl); [ax[0].annotate(c, (x, y), fontsize=6) for c, x, y in zip(sub.condition, sub.calib_err, sub.wiki_ppl)]
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("mean block relative output error (calibration)"); ax[0].set_ylabel("WikiText-2 PPL")
ax[1].scatter(sub.dev_nll, np.log(sub.wiki_ppl)); ax[1].set_xlabel("development NLL"); ax[1].set_ylabel("WikiText-2 mean NLL")
plt.tight_layout(); plt.savefig(FIG / "calib_vs_heldout.png", dpi=160); plt.show()
print("Spearman calib err vs wiki PPL:", spearmanr(sub.calib_err, sub.wiki_ppl))
print("Spearman dev NLL vs wiki PPL:", spearmanr(sub.dev_nll, sub.wiki_ppl))
# P3 candidates: does lower development NLL also mean lower held-out PPL? (only chosen ones are evaluated on test)
for S in ("0.5", "0.75"):
    print(S, sorted([(round(c["dev_nll"], 4), c["measure"], c["lambda"]) for c in P3["candidates"][S]])[:6])"""),
("md", """## RQ1: magnitude vs activation-aware ranking, per component and sparsity"""),
("code", """rq1 = []
for s in (25, 50, 75):
    r = load_json(R.COND / f"P2_wanda_{s}.json")
    for blk in r["proj_diag"]:
        for p in C.PROJS:
            d = blk[p]; rq1.append({"sparsity": s, "layer": blk["layer"], "proj": p, "spearman": d.get("spearman_mag_wanda"),
                                    "mask_overlap": d.get("wanda_mask_overlap_with_magnitude"), "input_norm_cv": d.get("input_norm_cv"),
                                    "wanda_err": d["rel_out_err"]})
    rm = load_json(R.COND / f"P1_mag_{s}.json")
    for blk in rm["proj_diag"]:
        for p in C.PROJS:
            for x in rq1:
                if x["sparsity"] == s and x["layer"] == blk["layer"] and x["proj"] == p: x["mag_err"] = blk[p]["rel_out_err"]
rq1 = pd.DataFrame(rq1); rq1.to_csv(R.OUT / "rq1_mag_vs_wanda.csv", index=False)
rq1.groupby(["sparsity", "proj"])[["mask_overlap", "spearman", "input_norm_cv", "mag_err", "wanda_err"]].mean().round(3)"""),
("md", """## Theoretical vs measured savings"""),
("code", """cols = ["condition", "sparsity", "nominal_bits", "packed_or_dense_GB", "sparse_fmt_GB", "prefill2048_ms", "decode64_ms", "peak_alloc_GB"]
print("Dense FP16 model:", round(base["storage"]["dense_fp16_total_bytes"] / 1e9, 3), "GB")
df[cols].round(3)"""),
("md", """## Qualitative cases
Fixed rule: among the first 512 HellaSwag diagnostic IDs (manifest order), take the first 6 where FP16 is correct under acc_norm and at least one of {P2_wanda_50, P3_nonuni_50, Q2_awq_3, Q3_mixed_int3budget} is wrong. Show normalized scores of all four endings."""),
("code", """def hsl(n): return [json.loads(l) for l in open(R.COND / f"{n}_hellaswag.jsonl")]
show = ["fp16", "P2_wanda_50", "P3_nonuni_50", "P1_mag_50", "Q2_awq_3", "Q3_mixed_int3budget", "Q1_rtn_3"]
H = {n: hsl(n) for n in show}
picked = [i for i in range(min(512, len(H["fp16"]))) if H["fp16"][i]["correct_norm"] and any(not H[n][i]["correct_norm"] for n in show[1:6])][:6]
qual = []
for i in picked:
    ex = ctx["hs"][i]; print(f"\\n[order {ex['order']}] {ex['query'][:160]}...  gold={ex['label']}")
    for j, c in enumerate(ex["choices"]): print(f"   ({j}) {c[:90]}")
    for n in show:
        sc = np.array(H[n][i]["loglik"]) / np.array(H[n][i]["char_len"])
        print(f"   {n:22s} pred={H[n][i]['pred_norm']}  norm-scores={np.round(sc, 3).tolist()}")
        qual.append({"order": ex["order"], "condition": n, "pred_norm": H[n][i]["pred_norm"], "norm_scores": sc.tolist()})
save_json(R.OUT / "qualitative_hellaswag.json", qual)"""),
("code", """# Package results for download (Output tab) and commit them to your repo under results/task1
sh(f"cd {WORK} && zip -qr results_task1.zip results/task1 results/local_source_revisions.json")"""),
]
