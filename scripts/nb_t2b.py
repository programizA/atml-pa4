from nb_common import setup_cell

CELLS = [
("md", """# Task 2B: associative recall (MQAR) with dense, local, dilated and linear attention

Every model is a 2-block pre-norm Transformer (hidden 128, 4 heads x 32, 4x MLP, learned token embeddings + sinusoidal positions, vocab 256). **Only the attention operator changes.** Training: AdamW 8e-4, wd 0.01, batch 32, 4,500 updates, 200 warmup then linear decay to 15%, clip 1.0, seeds 6304/6305/6306. Dev accuracy is logged at updates 500, 1000, 1500, 2000, 3000, 4500.

Run list (14 configurations x 3 seeds = 42 runs, about 1 to 1.5 hours on a T4):

| step | attention | train regime | K |
|---|---|---|---|
| B1 | dense | mixed | 4, 8, 16 |
| B1 | dense | near (control) | 16 |
| B1 | window W=64 | near | 4, 8, 16 |
| B1 | window W=64 | mixed | 16 |
| B2 | linear ELU+1 | mixed | 4, 8, 16 |
| B2 | dilated (2 local + 2 dilated heads) | mixed | 4, 16 |
| B3 | intervention: window + global prefix | mixed | 16 |

**Access limit (architecture, not training):** with two W=64 layers, information can travel at most 2 x 63 = 126 positions, so every far query (distance 128 to 250) is unreachable for the window models by construction."""),
("code", setup_cell()),
("code", """import torch, json, numpy as np, pandas as pd, time
from pathlib import Path
from pa4 import t2_mqar as M
from pa4.common import env_record, save_json, load_json, results_dir
OUT = results_dir("task2b"); CK = OUT / "runs"; CACHE = Path("/kaggle/temp/mqar_cache") if Path("/kaggle").exists() else OUT / "cache"
dev = "cuda"
save_json(OUT / "environment.json", env_record({"arch": dict(D=M.D, H=M.H, DH=M.DH, LAYERS=M.LAYERS, T=M.T, VOCAB=M.VOCAB)}))
# The supplied generator's own invariant checks on all 9,216 held-out sequences:
sh(f"cd {DATA} && python scripts/mqar_generator.py")
DEV, TEST = M.load_frozen("dev"), M.load_frozen("test")
print({k: v["tokens"].shape[0] for k, v in TEST.items()})"""),
("md", """## B3 intervention, stated before any training or evaluation
**Observation that motivates it.** In MQAR the key-value pairs sit at the very beginning (positions 0 to 2K-1), and the window model can never reach them from far queries (access limit above).

**Intervention.** `global_window`: every head keeps the causal W=64 window *and* may also read the first G=32 positions (Longformer-style global tokens, motivated by Beltagy et al. 2020). G = 32 = 2 x max K is fixed a priori, so there is no development selection. Parameters are identical to the baseline (only the mask changes).

**Prediction (written before evaluation).** Compared with the window model trained on mixed K=16, far-regime accuracy rises from about chance (1/64) to close to the dense model, and near-regime accuracy stays similar. Caveat: this works because the task puts the keys in a known place. It tests whether the window model's far failure is *only* an access-path problem; it is not a general memory mechanism.

**Extra persistent state:** G = 32 extra cached positions per layer (K and V for 4 heads x 32 dims) on top of the 64-position window: 96 positions instead of 64. Attended positions per query: at most 96."""),
("code", """RUNS = [("dense", "mixed", k) for k in (4, 8, 16)] + [("dense", "near", 16)] + \\
       [("window", "near", k) for k in (4, 8, 16)] + [("window", "mixed", 16)] + \\
       [("linear", "mixed", k) for k in (4, 8, 16)] + [("dilated", "mixed", k) for k in (4, 16)] + [("global_window", "mixed", 16)]
SEEDS = (6304, 6305, 6306)
metas = []
for kind, regime, k in RUNS:
    for seed in SEEDS:
        name = f"{kind}_{regime}_K{k}_seed{seed}"
        if (CK / f"{name}.json").exists():
            metas.append(load_json(CK / f"{name}.json")); continue
        t0 = time.time()
        m = M.train_run(kind, k, regime, seed, CK, DEV, device=dev, cache_dir=CACHE, workers=4)
        metas.append(m)
        print(f"{name:32s} final loss {m['final_train_loss']:.3f}  dev(K{k},{regime})={m['dev_curve'][-1][f'K{k}_{regime}']:.3f}  {time.time()-t0:.0f}s", flush=True)"""),
("md", """## Test evaluation
Every model is evaluated on all 9 frozen test sets (K in {4,8,16} x near/far/mixed; 1,024 sequences each). Also:
* **mask controls:** each dense model evaluated with a W=64 window imposed **only at test time**;
* chance baselines: 1/64 (label space) and 1/K (values present in the sequence)."""),
("code", """rows, per_query = [], {}
for kind, regime, k in RUNS:
    for seed in SEEDS:
        name = f"{kind}_{regime}_K{k}_seed{seed}"
        model = M.MQARNet(kind).to(dev); model.load_state_dict(torch.load(CK / f"{name}.pt")); model.eval()
        evals = [("as_trained", None)] + ([("test_time_window", "window")] if kind == "dense" else [])
        for tag, override in evals:
            res = M.test_run(model, TEST, kind=override, device=dev)
            for cell, r in res.items():
                rows.append({"model": f"{kind}_{regime}_K{k}", "kind": kind, "train_regime": regime, "train_K": k, "seed": seed, "eval": tag,
                             "test_cell": cell, "test_K": int(cell.split("_")[0][1:]), "test_regime": cell.split("_")[1],
                             "acc": r["acc"], "loss": r["loss"], **{f"bin{b}": v["acc"] for b, v in r["bins"].items()}})
                per_query[f"{name}|{tag}|{cell}"] = (r["_correct"], r["_dist"])
df = pd.DataFrame(rows); df.to_csv(OUT / "test_results_per_seed.csv", index=False)
np.savez_compressed(OUT / "per_query_correct.npz", **{k: v[0] for k, v in per_query.items()})
summary = df.groupby(["model", "eval", "test_cell"]).acc.agg(["mean", "std"]).reset_index(); summary.to_csv(OUT / "test_results_summary.csv", index=False)
pd.pivot_table(df[df["eval"] == "as_trained"], index="model", columns="test_cell", values="acc", aggfunc="mean").round(3)"""),
("code", """# Distance bins, own-K test sets, mean +- std over 3 seeds
bins = [c for c in df.columns if c.startswith("bin")]
own = df[(df.test_K == df.train_K)]
own.groupby(["model", "eval", "test_regime"])[bins + ["acc"]].agg(lambda x: f"{np.nanmean(x):.3f}+-{np.nanstd(x):.3f}")"""),
("code", """# Train-vs-test mask control: dense trained, window imposed at test vs window trained
ctl = df[(df.kind.isin(["dense", "window"])) & (df.test_K == 16) & (df.train_K == 16)]
ctl.groupby(["model", "eval", "test_regime"]).acc.agg(["mean", "std"]).round(3)"""),
("md", "## Learning curves (train loss and dev accuracy on the trained cell), all seeds"),
("code", """import matplotlib.pyplot as plt
FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)
cfgs = RUNS
fig, axes = plt.subplots(2, len(cfgs), figsize=(2.3 * len(cfgs), 5.5), sharey="row")
for j, (kind, regime, k) in enumerate(cfgs):
    for seed in SEEDS:
        m = load_json(CK / f"{kind}_{regime}_K{k}_seed{seed}.json")
        c = pd.DataFrame(m["curve"]); axes[0, j].plot(c.step, c.loss, lw=0.6)
        d = pd.DataFrame(m["dev_curve"]); axes[1, j].plot(d.step, d[f"K{k}_{regime}"], "o-", ms=3)
    axes[0, j].set_title(f"{kind}\\n{regime} K={k}", fontsize=8); axes[1, j].axhline(1 / 64, ls=":", c="k")
axes[0, 0].set_ylabel("train CE (query positions)"); axes[1, 0].set_ylabel("dev accuracy (trained cell)")
plt.tight_layout(); plt.savefig(FIG / "learning_curves.png", dpi=150); plt.show()"""),
("md", "## Distance x load heatmaps (rows: model, trained K in the label; columns: test K x distance bin)"),
("code", """hm = df[df["eval"] == "as_trained"].copy()
hm = hm[hm.test_regime == "mixed"]
long = hm.melt(id_vars=["model", "test_K", "seed"], value_vars=bins, var_name="bin", value_name="bin_acc")
pv = long.groupby(["model", "test_K", "bin"]).bin_acc.mean().unstack(["test_K", "bin"])
pv = pv[[c for k in (4, 8, 16) for c in [(k, b) for b in bins]]]
fig, ax = plt.subplots(figsize=(14, 6))
im = ax.imshow(pv.values, vmin=0, vmax=1, cmap="magma", aspect="auto")
ax.set_yticks(range(len(pv)), pv.index); ax.set_xticks(range(pv.shape[1]), [f"K={k}\\n{b[3:]}" for k, b in pv.columns], fontsize=7)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        v = pv.values[i, j]; ax.text(j, i, "" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=6, color="w" if v < 0.6 else "k")
plt.colorbar(im, label="accuracy (mixed test set, 3-seed mean)"); ax.set_title("Accuracy by source-query distance and number of pairs K")
plt.tight_layout(); plt.savefig(FIG / "distance_by_load_heatmap.png", dpi=160); plt.show()"""),
("md", "## Theoretical vs measured cost"),
("code", """kinds = ["dense", "window", "dilated", "linear", "global_window"]
theo = pd.DataFrame([{"kind": k, **{a: b for a, b in M.candidate_positions(k).items() if a != "pairs_per_head"}, **M.state_bytes(k, 256)} for k in kinds])
train_cost = pd.DataFrame([{"kind": m["kind"], "ms_per_step": m["ms_per_step"]} for m in metas]).groupby("kind").ms_per_step.agg(["mean", "std"])
print(theo.to_string()); print(train_cost)
sweep = []
for T_ in (256, 1024, 4096, 8192):
    for k in kinds:
        r = M.forward_sweep(k, T_, B_=8, device=dev); r.update({"state_bytes_per_layer": M.state_bytes(k, T_)["per_layer_bytes"]}); sweep.append(r)
        print(T_, k, r["status"], round(r.get("ms", {}).get("mean", float("nan")), 3), r.get("peak_alloc_above_inputs_bytes"))
save_json(OUT / "resources.json", {"theoretical_T256": theo.to_dict("records"), "train_ms_per_step": train_cost.reset_index().to_dict("records"), "forward_sweep": sweep})"""),
("code", """sw = pd.json_normalize([s for s in sweep if s["status"] == "ok"])
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, g in sw.groupby("kind"):
    ax[0].plot(g["T"], g["ms.mean"], "o-", label=k); ax[1].plot(g["T"], g["peak_alloc_above_inputs_bytes"] / 2**20, "o-", label=k)
for a, t in zip(ax, ("forward latency (ms, B=8, H=4, d=32, FP16)", "peak allocated above inputs (MiB)")):
    a.set_xscale("log", base=2); a.set_yscale("log"); a.set_xlabel("T"); a.set_title(t); a.legend()
plt.tight_layout(); plt.savefig(FIG / "forward_sweep.png", dpi=150); plt.show()"""),
("code", """sh(f"cd {WORK} && zip -qr results_task2b.zip results/task2b -x 'results/task2b/cache/*'")"""),
]
