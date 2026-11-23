"""Task 1 experiment orchestration (called from notebooks/T1_compression.ipynb).

Phase A (selection, never touches test sets): dense statistics, P3 probes and
candidate allocations, uniform AWQ runs (kept as per-unit tensors), Q3 probes and
candidate allocations. All choices are written to selection_manifest.json.
Phase B (evaluation): every condition is built from the unchanged FP16 snapshot
and scored with the same evaluation code.
"""
from __future__ import annotations

import gc
import time

import numpy as np
import torch

from . import t1_compress as C
from . import t1_eval as E
from .common import SEED, load_json, results_dir, save_json, write_jsonl, env_record, paired_bootstrap_mean_diff, \
    paired_bootstrap_ppl_diff
from .t1_resources import latency_suite

MODEL_ID = "Qwen/Qwen2.5-1.5B"
OUT = results_dir("task1")
COND = OUT / "conditions"
SPARSITIES = [0.25, 0.50, 0.75]
BITS = [8, 4, 3]
LAMBDAS = [0.04, 0.08, 0.12, 0.16]
FULL_HELLASWAG = {"fp16", "P1_mag_50", "P2_wanda_50", "P3_nonuni_50", "Q1_rtn_4", "Q1_rtn_3",
                  "Q2_awq_4", "Q2_awq_3", "Q3_mixed_int4budget", "Q3_mixed_int3budget"}


def load_model(revision=None, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=revision, torch_dtype=torch.float16,
                                                 attn_implementation="sdpa").to(device).eval()
    return model, tok


def build_context(tok, n_probe=32):
    calib, calib_ids = E.load_calibration("c4_calibration")
    dev, dev_ids = E.load_calibration("c4_development")
    assert not set(calib_ids) & set(dev_ids), "calibration and development overlap"
    hs = E.load_hellaswag()
    ctx = {"calib": calib, "dev": dev, "probe": calib[:n_probe],
           "wiki": E.load_windows("wikitext2_test_windows"), "c4val": E.load_windows("c4_validation_windows"),
           "hs": hs, "hs_enc": E.encode_hellaswag(tok, hs)}
    save_json(OUT / "data_selection.json", {
        "calibration_source_rows": calib_ids, "development_source_rows": dev_ids,
        "probe_subset": f"first {n_probe} calibration sequences", "calib_shape": list(calib.shape),
        "wikitext_windows": len(ctx["wiki"]), "wikitext_scored": sum(w["scored_tokens"] for w in ctx["wiki"]),
        "c4val_windows": len(ctx["c4val"]), "c4val_scored": sum(w["scored_tokens"] for w in ctx["c4val"]),
        "hellaswag_orders": [h["order"] for h in hs], "hellaswag_format": E.HELLASWAG_FORMAT, "seed": SEED})
    return ctx


# ----------------------------------------------------------------------------
# Building conditions from the snapshot
# ----------------------------------------------------------------------------
def build(model, snap, ctx, name: str, sel: dict | None = None, units: dict | None = None) -> dict:
    """Restore FP16, then apply condition `name`. Returns compression diagnostics."""
    C.restore(model, snap)
    t0 = time.perf_counter()
    diag, qd = {}, None
    if name == "fp16":
        pass
    elif name.startswith("P1_mag_"):
        diag = C.run_layerwise(model, ctx["calib"], C.make_prune_fn("magnitude", int(name[-2:]) / 100))
    elif name.startswith("P2_wanda24_"):
        diag = C.run_layerwise(model, ctx["calib"], C.make_prune_fn("wanda24", 0.5))
    elif name.startswith("P2_wanda_"):
        diag = C.run_layerwise(model, ctx["calib"], C.make_prune_fn("wanda", int(name[-2:]) / 100, diag_hist=True))
    elif name.startswith("P3_nonuni_"):
        S = int(name[-2:]) / 100
        counts = {tuple(map_key(k)): v for k, v in sel["P3"][str(S)]["counts"].items()}
        diag = C.run_layerwise(model, ctx["calib"], C.make_prune_fn("wanda", counts))
    elif name.startswith("Q1_rtn_"):
        b = int(name.split("_")[-1])
        diag = qd = C.run_layerwise(model, ctx["calib"], C.make_rtn_fn(lambda l, p: b))
    elif name.startswith("Q2_awq_"):
        b = int(name.split("_")[-1])
        if units is not None and b in units:     # identical to re-running (tested), saves time
            for (l, u), t in units[b]["tensors"].items():
                C.load_unit_(model, l, t)
            diag = qd = units[b]["diag"]
        else:
            diag = qd = C.run_layerwise(model, ctx["calib"], C.make_awq_fn(lambda l, p: b))
    elif name.startswith("Q3_mixed_"):
        alloc = {tuple(map_key(k)): v for k, v in sel["Q3"][name]["alloc"].items()}
        diag = qd = C.run_layerwise(model, ctx["calib"],
                                    C.make_awq_fn(lambda l, p: alloc[(l, "attn" if p in C.ATTN else "mlp")]))
    else:
        raise ValueError(name)
    secs = time.perf_counter() - t0
    storage = C.storage_report(model, qd)
    return {"name": name, "compression_seconds": diag.get("seconds", secs) if isinstance(diag, dict) else secs,
            "diag": diag, "storage": storage}


def map_key(k: str):
    l, p = k.split("|")
    return int(l), p


def key_str(k):
    return f"{k[0]}|{k[1]}"


# ----------------------------------------------------------------------------
# Phase A: selection on calibration (probes) and development (choice) data
# ----------------------------------------------------------------------------
def phase_a_pruning(model, snap, ctx) -> dict:
    C.restore(model, snap)
    t0 = time.perf_counter()
    st = C.dense_statistics(model, ctx["calib"])
    t_stats = time.perf_counter() - t0
    base_probe = E.dev_nll(model, ctx["probe"])
    sens = {"owl": st["owl_outlier_ratio"].tolist(), "block_influence": st["block_influence"].tolist(),
            "per_proj_owl": st["per_proj_owl"], "probe_base_nll": base_probe}
    # Measured isolated-removal sensitivity: prune ONE block with Wanda, rest FP16.
    t0 = time.perf_counter()
    for S in (0.5, 0.75):
        d = []
        for l, layer in enumerate(model.model.layers):
            norms_l = {p: st["norms"][(l, p)] for p in C.PROJS}
            C.isolated_block_wanda_(layer, norms_l, S)
            d.append(E.dev_nll(model, ctx["probe"]) - base_probe)
            C.restore(model, snap)
        sens[f"dnll_isolated_{S}"] = d
    t_probe = time.perf_counter() - t0
    sizes = {(l, p): m.weight.numel() for l, p, m in C.eligible(model)}
    N = sum(sizes.values())
    base_dev = E.dev_nll(model, ctx["dev"])
    out = {"sensitivity": sens, "dev_base_nll": base_dev, "timing_s": {"dense_stats": t_stats, "probes": t_probe},
           "lambdas": LAMBDAS, "candidates": {}}
    for S in (0.5, 0.75):
        target = round(S * N)
        cands = []
        # lam = 0 is the uniform P2 allocation, included as the reference point.
        for meas in ["owl", "block_influence", f"dnll_isolated_{S}"]:
            for lam in [0.0] + LAMBDAS if meas == "owl" else LAMBDAS:
                s_l = C.allocate_block_sparsity(np.array(sens[meas]), S, lam)
                counts = C.integer_counts(s_l, sizes, target)
                t0 = time.perf_counter()
                C.restore(model, snap)
                C.run_layerwise(model, ctx["calib"], C.make_prune_fn("wanda", counts), log_every=0)
                dn = E.dev_nll(model, ctx["dev"])
                cands.append({"measure": meas if lam > 0 else "uniform", "lambda": lam, "block_sparsity": s_l.tolist(),
                              "dev_nll": dn, "build_eval_s": time.perf_counter() - t0,
                              "zeros": sum(counts.values()), "target_zeros": target,
                              "counts": {key_str(k): v for k, v in counts.items()}})
                print(f"P3 S={S} {meas:22s} lam={lam:.2f} dev_nll={dn:.4f}", flush=True)
        best = min([c for c in cands if c["lambda"] > 0], key=lambda c: c["dev_nll"])
        out["candidates"][str(S)] = [{k: v for k, v in c.items() if k != "counts"} for c in cands]
        out[str(S)] = {"chosen": {k: v for k, v in best.items() if k != "counts"}, "counts": best["counts"]}
    C.restore(model, snap)
    return out


def phase_a_awq_units(model, snap, ctx, bits=(2, 3, 4, 8)) -> dict:
    """Uniform AWQ at each bit width; keep per-unit tensors for Q2 evaluation and Q3 probes."""
    units = {}
    for b in bits:
        C.restore(model, snap)
        keep = {}
        diag = C.run_layerwise(model, ctx["calib"], C.make_awq_fn(lambda l, p: b, keep_units=keep))
        units[b] = {"tensors": keep, "diag": diag, "dev_nll": E.dev_nll(model, ctx["dev"])}
        print(f"AWQ uniform {b}-bit: {diag['seconds']:.0f}s dev_nll={units[b]['dev_nll']:.4f}", flush=True)
        gc.collect()
    C.restore(model, snap)
    return units


def phase_a_mixed(model, snap, ctx, units) -> dict:
    n_layers = len(model.model.layers)
    U = [(l, u) for l in range(n_layers) for u in ("attn", "mlp")]
    bits = sorted(units)
    nbytes = {u: {b: C.unit_bytes(model, u[1], b) for b in bits} for u in U}
    C.restore(model, snap)
    base = E.dev_nll(model, ctx["probe"])
    t0 = time.perf_counter()
    dnll = {u: {} for u in U}
    for (l, u) in U:
        for b in bits:
            C.load_unit_(model, l, units[b]["tensors"][(l, u)])
            dnll[(l, u)][b] = E.dev_nll(model, ctx["probe"]) - base
            C.restore(model, snap)
    t_probe = time.perf_counter() - t0
    # Proxy: calibration output error of the unit's projections from the uniform runs,
    # weighted by matrix size (a cheap, HAWQ-like "how much does this unit distort").
    proxy = {u: {} for u in U}
    for b in bits:
        for blk in units[b]["diag"]["blocks"]:
            l = blk["layer"]
            for unit, projs in (("attn", C.ATTN), ("mlp", C.MLP)):
                w = [C.eligible_numel_of(model, l, p) for p in projs]
                proxy[(l, unit)][b] = float(sum(blk["proj"][p]["rel_out_err"] * n for p, n in zip(projs, w)) / sum(w))
    budgets = {"Q3_mixed_int4budget": sum(nbytes[u][4] for u in U), "Q3_mixed_int3budget": sum(nbytes[u][3] for u in U)}
    out = {"units": [key_str(u) for u in U], "unit_bytes": {key_str(u): nbytes[u] for u in U},
           "probe_dnll": {key_str(u): dnll[u] for u in U}, "proxy_calib_err": {key_str(u): proxy[u] for u in U},
           "probe_seconds": t_probe, "budgets_eligible_bytes": budgets, "candidates": {}}
    for name, budget in budgets.items():
        cands = []
        for meas, cost in (("dnll_isolated", dnll), ("calib_out_err", proxy)):
            alloc = C.mckp_lagrange(cost, nbytes, budget, bits=tuple(bits))
            C.restore(model, snap)
            for (l, u), b in alloc.items():   # assembled from uniform-run units (selection only)
                C.load_unit_(model, l, units[b]["tensors"][(l, u)])
            dn = E.dev_nll(model, ctx["dev"])
            used = sum(nbytes[u][alloc[u]] for u in U)
            cands.append({"measure": meas, "dev_nll_assembled": dn, "eligible_bytes": used, "budget": budget,
                          "bit_counts": {b: sum(1 for v in alloc.values() if v == b) for b in bits},
                          "alloc": {key_str(u): b for u, b in alloc.items()}})
            print(f"{name} {meas:15s} dev_nll={dn:.4f} bytes={used}/{budget} bits={cands[-1]['bit_counts']}", flush=True)
        C.restore(model, snap)
        best = min(cands, key=lambda c: c["dev_nll_assembled"])
        out["candidates"][name] = cands
        out[name] = {"chosen_measure": best["measure"], "alloc": best["alloc"], "eligible_bytes": best["eligible_bytes"],
                     "budget": budget}
    return out


# ----------------------------------------------------------------------------
# Phase B: evaluation
# ----------------------------------------------------------------------------
def evaluate(model, tok, ctx, built: dict, hellaswag: str, resources: bool = True) -> dict:
    name = built["name"]
    t0 = time.perf_counter()
    r = {"name": name, "compression_seconds": built["compression_seconds"], "storage": built["storage"]}
    r["wikitext2"] = E.window_nll(model, ctx["wiki"])
    r["c4_validation"] = E.window_nll(model, ctx["c4val"])
    n = len(ctx["hs"]) if hellaswag == "full" else 512
    hsr = E.hellaswag_scores(model, ctx["hs"][:n], ctx["hs_enc"][:n])
    r["hellaswag"] = {"subset": "full_2000" if n == len(ctx["hs"]) else "first_512", **{k: v for k, v in hsr.items() if k != "per_example"}}
    sub = hsr["per_example"][:512]
    r["hellaswag_diag512"] = {"acc": float(np.mean([p["correct"] for p in sub])),
                              "acc_norm": float(np.mean([p["correct_norm"] for p in sub]))}
    write_jsonl(COND / f"{name}_hellaswag.jsonl", hsr["per_example"])
    r["dev_nll"] = E.dev_nll(model, ctx["dev"])
    if resources:
        r["resources"] = latency_suite(model, model.config.vocab_size)
    r["eval_seconds"] = time.perf_counter() - t0
    diag = built["diag"]
    if isinstance(diag, dict) and "blocks" in diag:
        r["calib_block_rel_out_err"] = [b["block_rel_out_err"] for b in diag["blocks"]]
        r["calib_mean_block_err"] = float(np.mean(r["calib_block_rel_out_err"]))
        r["proj_diag"] = [{"layer": b["layer"], **{p: {k: v for k, v in d.items()} for p, d in b["proj"].items()},
                           **({"alpha": b["alpha"]} if "alpha" in b else {}),
                           **({"fp_fold_rel_err": b["fp_fold_rel_err"]} if "fp_fold_rel_err" in b else {})}
                          for b in diag["blocks"]]
    save_json(COND / f"{name}.json", r)
    print(f"{name:24s} wiki={r['wikitext2']['ppl']:.3f} c4={r['c4_validation']['ppl']:.3f} "
          f"hs={r['hellaswag']['acc']:.4f}/{r['hellaswag']['acc_norm']:.4f} ({r['hellaswag']['subset']}) "
          f"sparsity={built['storage']['achieved_sparsity']:.4f}", flush=True)
    return r


def all_condition_names():
    names = ["fp16"]
    names += [f"P1_mag_{int(s * 100)}" for s in SPARSITIES]
    names += [f"P2_wanda_{int(s * 100)}" for s in SPARSITIES]
    names += ["P3_nonuni_50", "P3_nonuni_75", "P2_wanda24_50"]
    names += [f"Q1_rtn_{b}" for b in BITS] + [f"Q2_awq_{b}" for b in BITS] + ["Q2_awq_2"]
    names += ["Q3_mixed_int4budget", "Q3_mixed_int3budget"]
    return names


def bootstrap_summary() -> dict:
    """Paired 95% intervals for P3-P2 and Q3-Q2 (and a few extra comparisons)."""
    import json
    def load(n):
        return load_json(COND / f"{n}.json")

    def hs(n):
        return [json.loads(l) for l in open(COND / f"{n}_hellaswag.jsonl")]
    pairs = [("P3_nonuni_50", "P2_wanda_50"), ("P3_nonuni_75", "P2_wanda_75"),
             ("Q3_mixed_int4budget", "Q2_awq_4"), ("Q3_mixed_int3budget", "Q2_awq_3"),
             ("P2_wanda_50", "P1_mag_50"), ("Q2_awq_3", "Q1_rtn_3"), ("Q2_awq_4", "Q1_rtn_4"),
             ("P2_wanda24_50", "P2_wanda_50")]
    out = {}
    for a, b in pairs:
        A, B = load(a), load(b)
        res = {}
        for suite in ("wikitext2", "c4_validation"):
            res[f"{suite}_ppl"] = paired_bootstrap_ppl_diff(A[suite]["window_nll_sums"], B[suite]["window_nll_sums"],
                                                            A[suite]["window_tokens"])
        ha, hb = hs(a), hs(b)
        n = min(len(ha), len(hb))
        for key in ("correct", "correct_norm"):
            res[f"hellaswag_{key}_n{n}"] = paired_bootstrap_mean_diff([x[key] for x in ha[:n]], [x[key] for x in hb[:n]])
        out[f"{a} - {b}"] = res
    save_json(OUT / "bootstrap_intervals.json", out)
    return out
