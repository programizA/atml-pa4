from nb_common import setup_cell

CELLS = [
("md", """# Task 3: draft-model distillation for exact speculative decoding

Target / teacher: **Qwen2.5-1.5B-Instruct** (FP16, frozen). Draft / student: **Qwen2.5-0.5B-Instruct** + LoRA (r=8, alpha=16, q/k/v/o), backbone frozen.

Order of this notebook (about 5 to 6 hours on one T4; use *Save & Run All*):
1. setup: public data + the fixed teacher / original-draft prefix banks (`setup_data.py --prefix-banks`)
2. **sampler correctness**: 100,000-sequence Markov chi-square test (+ deliberately wrong sampler), real-model cache, EOS and bonus tests
3. **pretrained-draft baseline**: speculative vs target-only, gamma in {2, 4}, isolated draft/target step costs
4. **exact-speculative prefix bank** (our sampler, original draft, gamma=4) and its consistency check against the teacher bank
5. **distillation**: off-policy (frozen teacher responses) and on-policy (fresh student rollouts), seeds 6304/6305, 40k teacher-scored tokens each
6. merge adapters, merged-vs-unmerged check; students' own rollout banks
7. **distribution alignment** on common prefixes (forward/reverse KL, TV, greedy agreement, 1-TV)
8. **speculative execution** with all five drafts (EOS-aware 64 tokens, 2 paired reps, counterbalanced, adjacent target-only), fixed-64 diagnostic, unmerged-adapter timing
9. standalone student quality, cost model (c, v, projected vs measured speedup, break-even alpha), deployment break-even
"""),
("code", setup_cell(needs_public=True, needs_banks=True)),
("code", """import torch, json, time, numpy as np, pandas as pd, shutil
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from pa4 import t3_spec as SP, t3_distill as KD, t3_eval as EV
from pa4.common import env_record, save_json, load_json, results_dir, write_jsonl, read_jsonl, seed_all, paired_bootstrap_mean_diff
OUT = results_dir("task3"); BANKS = OUT / "banks"; BANKS.mkdir(exist_ok=True)
shutil.copy(EV.BANK_FILE, BANKS / "prefix_banks_locked.jsonl.gz")          # keep the exact banks used
lock = json.load(open(f"{DATA}/data/local_source_revisions.json"))["revisions"]
dev = "cuda"; seed_all(6304)
t0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained(KD.TEACHER_ID, revision=lock["model_target"])
dtok = AutoTokenizer.from_pretrained(KD.STUDENT_ID, revision=lock["model_draft"])
target = AutoModelForCausalLM.from_pretrained(KD.TEACHER_ID, revision=lock["model_target"], torch_dtype=torch.float16, attn_implementation="sdpa").to(dev).eval()
draft0 = AutoModelForCausalLM.from_pretrained(KD.STUDENT_ID, revision=lock["model_draft"], torch_dtype=torch.float16, attn_implementation="sdpa").to(dev).eval()
setup_s = time.perf_counter() - t0
prompts = KD.eval_prompts(); KD.check_no_overlap()
same = all(KD.chat_ids(tok, p["text"]) == KD.chat_ids(dtok, p["text"]) for p in prompts)
print("tokenizer + chat template identical on all 120 eval prompts:", same, "| vocab", target.config.vocab_size, draft0.config.vocab_size); assert same
EOS = KD.eos_ids(tok); print("EOS ids", EOS)
save_json(OUT / "environment.json", env_record({"target": KD.TEACHER_ID, "draft": KD.STUDENT_ID, "revisions": lock,
          "precision": "fp16", "eos_ids": sorted(EOS), "warm_setup_load_seconds": setup_s,
          "chat_format": "tokenizer.apply_chat_template([user], add_generation_prompt=True) with Qwen default system prompt"}))"""),
("md", """## 2. Sampler correctness
**Toy test.** First-order Markov target `P` and a deliberately different draft `Q` over 3 symbols. Sequences of length 3 have 27 possible outcomes with exactly computable probabilities. We draw 100,000 sequences with our sampler (the same code path as for the real models) and run Pearson's chi-square goodness-of-fit test (26 degrees of freedom, every expected count >= 10). The correct sampler must **not** be rejected at p < 0.01; the wrong sampler (residual replaced by p) **must** be rejected."""),
("code", """toy = {}
for g in (1, 2):
    toy[f"correct_gamma{g}"] = SP.toy_chi2(100_000, gamma=g)
toy["wrong_residual_gamma2"] = SP.toy_chi2(100_000, gamma=2, wrong_residual=True)
toy["target_only"] = SP.toy_chi2(100_000, sampler="target")
save_json(OUT / "sampler_toy_chi2.json", toy)
for k, v in toy.items(): print(f"{k:24s} chi2={v['chi2']:9.2f} dof={v['dof']} p={v['p_value']:.4g} reject@0.01={v['reject_at_0.01']} min_expected={v['min_expected']:.0f}")
assert not toy["correct_gamma1"]["reject_at_0.01"] and not toy["correct_gamma2"]["reject_at_0.01"] and toy["wrong_residual_gamma2"]["reject_at_0.01"]
pd.DataFrame({k: {j["seq"]: j["empirical"] for j in v["joint"]} for k, v in toy.items()}).assign(target_prob={j["seq"]: j["target_prob"] for j in toy["target_only"]["joint"]}).round(4)"""),
("code", """# Real-model checks: split prefill == full forward, cache rollback consistency, self-draft, EOS and truncation, one-token rounds
checks = {}
ids = KD.chat_ids(tok, prompts[0]["text"])
with torch.no_grad():
    full = target(input_ids=torch.tensor([ids], device=dev)).logits[0, -5:].float()
    st = SP.HFState(target); st.feed(ids[:-5]); inc = torch.cat([st.feed([t]) for t in ids[-5:]])
checks["split_prefill_max_abs"] = (full - inc).abs().max().item()
g = torch.Generator(device=dev).manual_seed(1)
s = SP.speculative(SP.HFState(target), SP.HFState(target), ids, 4, 40, set(), g, timed=False)
checks["self_draft_accept_rate"] = s.accepted / s.examined; checks["self_draft_bonus_rounds"] = s.bonus
for gamma in (2, 4):
    t_st, d_st = SP.HFState(target), SP.HFState(draft0)
    s = SP.speculative(t_st, d_st, ids, gamma, 50, set(), torch.Generator(device=dev).manual_seed(gamma), timed=False)
    seq = ids + s.out
    with torch.no_grad():
        for name, st_, m in (("target", t_st, target), ("draft", d_st, draft0)):
            lg = st_.feed(seq[len(st_.tokens):])[-1]; ref = m(input_ids=torch.tensor([seq], device=dev)).logits[0, -1].float()
            checks[f"rollback_consistency_{name}_gamma{gamma}_max_abs"] = (lg - ref).abs().max().item()
    checks[f"len_cap_gamma{gamma}"] = len(s.out) == 50
s = SP.speculative(SP.HFState(target), SP.HFState(draft0), ids, 4, 1, EOS, g, timed=False); checks["one_token_round_ok"] = len(s.out) == 1 and s.proposed == 0
eos_hits = []
for p in prompts[60:70]:   # short prompts end quickly with EOS
    s = SP.speculative(SP.HFState(target), SP.HFState(draft0), KD.chat_ids(tok, p["text"]), 4, 64, EOS, g, timed=False)
    eos_hits.append(s.eos and s.out[-1] in EOS and not any(t in EOS for t in s.out[:-1]))
checks["eos_truncation_ok_all"] = all(eos_hits); checks["eos_cases"] = len(eos_hits)
save_json(OUT / "sampler_real_model_checks.json", checks); checks"""),
("md", "## 3. Pretrained-draft baseline (step 2) and isolated step costs"),
("code", """iso = EV.isolated_costs(target, draft0, tok, prompt_lens=(64, 256, 512), gammas=(2, 4), reps=20)
save_json(OUT / "isolated_costs.json", iso); print(pd.DataFrame(iso).round(3))
base_rows = []
for gamma in (2, 4):
    for rep in (0, 1):
        base_rows += EV.bench_condition(target, draft0, tok, prompts, gamma, rep, "original", max_new=64)
write_jsonl(OUT / "baseline_original_draft.jsonl", base_rows)
b = pd.DataFrame(base_rows)
b.groupby("gamma")[["acc_over_examined", "acc_over_proposed", "mean_accepted_prefix", "target_passes_per_token", "draft_passes", "spec_tok_per_s", "target_tok_per_s", "speed_ratio", "peak_allocated_bytes"]].mean().round(3)"""),
("md", """## 4. Exact-speculative prefix bank and distributional consistency
Under a correct sampler, the speculative bank follows the **same** prefix law as the teacher bank. Consistency check: for each prompt we compare (i) response length / EOS rate, (ii) the target's mean NLL of the sampled prefix tokens, and (iii) the original draft's TV on the saved positions; paired by prompt (Wilcoxon) and pooled (Mann-Whitney)."""),
("code", """spec_recs, spec_stats = EV.make_speculative_bank(target, draft0, tok, prompts, gamma=4, max_new=192)
write_jsonl(BANKS / "exact_spec_original_gamma4.jsonl.gz", spec_recs); write_jsonl(BANKS / "exact_spec_bank_generation_stats.jsonl", spec_stats)
from scipy.stats import wilcoxon, mannwhitneyu
locked = EV.load_banks()
def per_prompt(recs, bank):
    g = EV.group_bank([r for r in recs if r["bank"] == bank]); out = {}
    for (_, pid), gr in g.items():
        ids_ = KD.chat_ids(tok, gr["prompt"]); seq = ids_ + gr["prefix"]
        with torch.no_grad():
            lp = torch.log_softmax(target(input_ids=torch.tensor([seq], device=dev)).logits[0, len(ids_) - 1:-1].float(), -1)
        nll = -lp.gather(-1, torch.tensor(gr["prefix"], device=dev)[:, None]).mean().item() if gr["prefix"] else np.nan
        src = [r for r in recs if r["bank"] == bank and r["prompt_id"] == pid][0]["source_length"]
        out[pid] = {"target_nll_of_prefix": nll, "source_length": src}
    return pd.DataFrame(out).T
tb, sb = per_prompt(locked, "teacher"), per_prompt(spec_recs, "exact_spec_original_gamma4")
both = tb.join(sb, lsuffix="_teacher", rsuffix="_spec").dropna()
cons = {}
for m in ("target_nll_of_prefix", "source_length"):
    a, c = both[f"{m}_teacher"].astype(float), both[f"{m}_spec"].astype(float)
    cons[m] = {"teacher_mean": a.mean(), "spec_mean": c.mean(), "wilcoxon_p": wilcoxon(a, c).pvalue, "mannwhitney_p": mannwhitneyu(a, c).pvalue}
save_json(OUT / "speculative_bank_consistency.json", cons); pd.DataFrame(cons).T"""),
("md", """## 5. Distillation
Budget per run: 40,000 teacher-scored response tokens (30,000 GSM8K-train + 10,000 short-form), one AdamW update per **exactly** 256 scored tokens (a response crossing the boundary is split and its remainder is scored after the update), LR 3e-4, wd 0.01, FP16 frozen backbone, FP32 LoRA and optimizer state, FP16 autocast with dynamic loss scaling, unscale then clip at 1.0. The loss is the forward KL(teacher || student) over the full vocabulary at every response prefix; the sampled token itself is never used as a hard label.

Off-policy prefixes come from one frozen teacher collection (1 response per math prompt, 12 per short prompt, since 10,000 short tokens need many presentations); its generation time is part of off-policy cost. On-policy prefixes are sampled from the **current** student before every presentation."""),
("code", """pool = KD.train_pool(); REPS = {"math": 1, "short": 12}
coll = KD.teacher_collection(target, tok, pool, REPS, OUT / "teacher_collection.jsonl.gz", bs=32)
print("teacher collection:", coll["n"], "responses,", round(coll["seconds"], 1), "s, mean lengths", coll["mean_len"])
save_json(OUT / "teacher_collection_meta.json", {k: v for k, v in coll.items() if k != "collection"})
del draft0; torch.cuda.empty_cache()
metas = {}
for method in ("off_policy", "on_policy"):
    for seed in (6304, 6305):
        metas[(method, seed)] = KD.train(method, seed, target, tok, pool, OUT, collection=coll["collection"], reps=REPS, device=dev, log_every=25)
        m = metas[(method, seed)]
        print(method, seed, "updates", m["updates"], "skipped", m["skipped_updates"], "total s", round(m["total_seconds"]), m["cost"])"""),
("code", """import matplotlib.pyplot as plt
FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for (method, seed), m in metas.items():
    L = pd.DataFrame(m["log"]); L["scored"] = L.tokens.cumsum()
    ax[0].plot(L.scored, L.kl_per_token.rolling(5, min_periods=1).mean(), label=f"{method} s{seed}")
    ax[1].plot(L.scored, L.elapsed_s / 60, label=f"{method} s{seed}")
ax[0].set_xlabel("teacher-scored tokens"); ax[0].set_ylabel("KL(teacher||student) per token (5-update mean)"); ax[0].legend()
ax[1].set_xlabel("teacher-scored tokens"); ax[1].set_ylabel("wall-clock minutes (excl. teacher collection)"); ax[1].legend()
plt.tight_layout(); plt.savefig(FIG / "distillation_curves.png", dpi=150); plt.show()
cost = pd.DataFrame([{"method": k[0], "seed": k[1], "updates": m["updates"], "skipped": m["skipped_updates"], "presentations": m["presentations"],
                      **m["cost"], "total_s": m["total_seconds"], "peak_GB": (m["peak_alloc_bytes"] or 0) / 1e9, "adapter_params": m["adapter_params"],
                      "student_params_total": m["student_total_params"], "mean_len_math": m["mean_response_len"]["math"],
                      "mean_len_short": m["mean_response_len"]["short"], "eos_rate_math": m["eos_rate"]["math"]} for k, m in metas.items()])
cost["teacher_collection_s"] = np.where(cost.method == "off_policy", coll["seconds"], 0.0); cost.round(2)"""),
("md", "## 6. Merge adapters; merged-vs-unmerged check; students' own rollout banks"),
("code", """draft0 = AutoModelForCausalLM.from_pretrained(KD.STUDENT_ID, revision=lock["model_draft"], torch_dtype=torch.float16, attn_implementation="sdpa").to(dev).eval()
drafts, merge_info, unmerged_keep = {"original": draft0}, {}, None
for (method, seed) in metas:
    name = f"{method}_s{seed}"
    merged, unmerged, t = KD.merge_adapter(OUT / f"adapter_{method}_seed{seed}", dev)
    merge_info[name] = {**t, **EV.merged_vs_unmerged(merged, unmerged, tok, prompts, n=8)}
    if unmerged_keep is None: unmerged_keep = (name, unmerged)
    else: del unmerged
    drafts[name] = merged.to("cpu"); torch.cuda.empty_cache()
save_json(OUT / "merge_info.json", merge_info); pd.DataFrame(merge_info).T"""),
("code", """own = []
for name, m in drafts.items():
    if name == "original": continue
    m.to(dev)
    own += EV.make_policy_bank(m, tok, prompts, f"student_{name}", f"merged {name} (temperature 1)", max_new=192, bs=20)
    m.to("cpu")
write_jsonl(BANKS / "own_student_banks.jsonl.gz", own)"""),
("md", """## 7. Distribution alignment on common prefixes
Every draft is evaluated on the **same** saved prefix IDs: the locked teacher and original-draft banks, our exact-speculative bank, and every trained student's own rollout bank (so each student is also scored on the other students' rollouts). Metrics per position, token-weighted (each saved position counts once)."""),
("code", """split_of = {p["id"]: p["split"] for p in prompts}
groups = EV.group_bank(EV.load_banks() + spec_recs + own)
align = []
for name, m in drafts.items():
    m.to(dev); align.append(EV.eval_alignment(target, {name: m}, tok, groups, split_of)); m.to("cpu"); torch.cuda.empty_cache()
draft0.to(dev)
al = pd.concat(align); al.to_csv(OUT / "alignment_per_position.csv.gz", index=False)
cols = ["fkl", "rkl", "tv", "greedy_agree", "exp_accept"]
al.pivot_table(index="bank", columns="draft", values="exp_accept").round(4)"""),
("code", """print(al.groupby(["draft", "split"])[cols].mean().round(4))
print(al.groupby(["draft", "pos_bin"])[cols].mean().round(4))
# seed dispersion
al["method"] = al.draft.str.replace(r"_s\\d+", "", regex=True)
print(al[al.method != "original"].groupby(["method", "draft"])[cols].mean().round(4))
# aligned prefix-level disagreements: positions with the largest change in TV between original and on-policy seed 6304
pv = al[al.bank == "teacher"].pivot_table(index=["prompt_id", "position"], columns="draft", values="tv")
pv["delta"] = pv["on_policy_s6304"] - pv["original"]
pv.sort_values("delta").head(8).round(3)"""),
("md", """## 8. Speculative execution with every draft
Primary benchmark: 120 prompts, EOS-aware, 64-token cap, gamma in {2, 4}, 2 paired repetitions. Within each repetition, target-only and speculative runs are adjacent per prompt, and the order alternates with prompt index (counterbalanced). All 5 drafts use common seeds."""),
("code", """spec_rows = []
for name in drafts:
    m = drafts[name].to(dev)
    for gamma in (2, 4):
        for rep in (0, 1):
            spec_rows += EV.bench_condition(target, m, tok, prompts, gamma, rep, name, max_new=64)
    if name != "original": m.to("cpu")
    torch.cuda.empty_cache()
    print(name, "done", flush=True)
S = pd.DataFrame(spec_rows); S.to_csv(OUT / "speculative_primary.csv", index=False)
S.groupby(["draft", "gamma"])[["acc_over_examined", "acc_over_proposed", "mean_accepted_prefix", "target_passes_per_token", "draft_passes",
                               "spec_tok_per_s", "target_tok_per_s", "speed_ratio", "spec_eos", "spec_truncated"]].mean().round(3)"""),
("code", """# Fixed-64-token throughput diagnostic (24 math prompts, EOS ignored for timing only) and unmerged-adapter wrapper timing
math24 = [p for p in prompts if p["domain"] == "math"][:24]
fixed = []
for name in drafts:
    m = drafts[name].to(dev)
    for gamma in (2, 4):
        fixed += EV.bench_condition(target, m, tok, math24, gamma, 0, name, max_new=64, ignore_eos=True)
    if name != "original": m.to("cpu")
un_name, un = unmerged_keep
fixed += EV.bench_condition(target, un, tok, math24, 4, 0, f"{un_name}_UNMERGED", max_new=64, ignore_eos=True)
F = pd.DataFrame(fixed); F.to_csv(OUT / "speculative_fixed64_diagnostic.csv", index=False)
F.groupby(["draft", "gamma"])[["spec_tok_per_s", "target_tok_per_s", "speed_ratio", "acc_over_examined", "t_draft_ms", "t_verify_ms", "t_accept_ms", "t_rollback_ms", "host_overhead_ms"]].mean().round(2)"""),
("md", "## 9. Cost model, bootstrap intervals, workload breakdown, standalone quality and deployment break-even"),
("code", """iso_df = pd.DataFrame(iso); c = iso_df.c.median(); v = {g: iso_df[f"v_{g}"].median() for g in (2, 4)}
cm = []
for (name, gamma), g in S.groupby(["draft", "gamma"]):
    alpha = g.accepted.sum() / g.examined.sum()
    cm.append({"draft": name, "gamma": gamma, "alpha_empirical": alpha, "c": c, "v": v[gamma],
               "S_hat_projected": SP.projected_speedup(alpha, gamma, c, v[gamma]),
               "S_measured_mean_ratio": g.speed_ratio.mean(),
               "S_measured_pooled": (g.spec_tokens.sum() / g.spec_ms.sum()) / (g.target_tokens.sum() / g.target_ms.sum()),
               "break_even_alpha": SP.break_even_alpha(gamma, c, v[gamma]),
               "expected_accept_teacher_bank": al[(al.draft == name) & (al.bank == "teacher")].exp_accept.mean()})
cm = pd.DataFrame(cm); cm.to_csv(OUT / "cost_model.csv", index=False); cm.round(3)"""),
("code", """# Paired bootstrap over prompts (mean over the two reps per prompt), per training seed
def per_prompt_mean(df, name, gamma, col):
    return df[(df.draft == name) & (df.gamma == gamma)].groupby("prompt_id")[col].mean()
boot = {}
for gamma in (2, 4):
    for name in [d for d in drafts if d != "original"]:
        for col in ("speed_ratio", "acc_over_examined", "target_passes_per_token"):
            a, b0 = per_prompt_mean(S, name, gamma, col), per_prompt_mean(S, "original", gamma, col)
            idx = a.index.intersection(b0.index)
            boot[f"{name} - original | gamma={gamma} | {col}"] = paired_bootstrap_mean_diff(a[idx], b0[idx])
    for seed in (6304, 6305):
        for col in ("speed_ratio", "acc_over_examined"):
            a, b0 = per_prompt_mean(S, f"on_policy_s{seed}", gamma, col), per_prompt_mean(S, f"off_policy_s{seed}", gamma, col)
            idx = a.index.intersection(b0.index)
            boot[f"on_policy_s{seed} - off_policy_s{seed} | gamma={gamma} | {col}"] = paired_bootstrap_mean_diff(a[idx], b0[idx])
save_json(OUT / "bootstrap_speculative.json", boot)
pd.DataFrame(boot).T[["diff", "ci_low", "ci_high", "n"]].round(4)"""),
("code", """# Workload breakdown: domain/split and actual output-length bins; expected (bank) vs empirical (trajectory) acceptance
S["len_bin"] = pd.cut(S.spec_tokens, [0, 8, 16, 32, 64], labels=["1-8", "9-16", "17-32", "33-64"])
print(S.groupby(["draft", "gamma", "split"])[["acc_over_examined", "speed_ratio", "target_passes_per_token"]].mean().unstack("split").round(3))
print(S.groupby(["gamma", "len_bin"], observed=True)[["speed_ratio", "acc_over_examined"]].mean().round(3))
exp_vs_emp = []
for name in drafts:
    for split in ("math", "familiar", "shifted"):
        e = al[(al.draft == name) & (al.bank == "teacher") & (al.split == split) & (al.position <= 64)].exp_accept.mean()
        for gamma in (2, 4):
            s_ = S[(S.draft == name) & (S.gamma == gamma) & (S.split == split)]
            exp_vs_emp.append({"draft": name, "split": split, "gamma": gamma, "expected_1_minus_TV_teacher_bank_pos<=64": e,
                               "empirical_acc_over_examined": s_.accepted.sum() / max(1, s_.examined.sum())})
pd.DataFrame(exp_vs_emp).to_csv(OUT / "expected_vs_empirical_acceptance.csv", index=False); pd.DataFrame(exp_vs_emp).round(3)"""),
("code", """# Four-part per-round time decomposition (+ prefill and host overhead), mean ms per generation
dec = S.groupby(["draft", "gamma"])[["t_prefill_ms", "t_draft_ms", "t_verify_ms", "t_accept_ms", "t_rollback_ms", "host_overhead_ms", "spec_ms", "target_ms"]].mean()
ax = dec[["t_prefill_ms", "t_draft_ms", "t_verify_ms", "t_accept_ms", "t_rollback_ms", "host_overhead_ms"]].plot.barh(stacked=True, figsize=(10, 5))
for i, t_ in enumerate(dec.target_ms): ax.plot(t_, i, "k|", ms=20)
ax.set_xlabel("ms per generation (black tick: adjacent target-only)"); plt.tight_layout(); plt.savefig(FIG / "time_decomposition.png", dpi=150); plt.show()
dec.round(1)"""),
("code", """# Standalone quality (the draft as a model; speculative output follows the target, so it is NOT used here)
q = EV.standalone_quality(target, tok, prompts, "target_1.5B", reps=(0, 1))
for name, m in drafts.items():
    m.to(dev); q += EV.standalone_quality(m, tok, prompts, name, reps=(0, 1))
    if name != "original": m.to("cpu")
Q = pd.DataFrame(q); Q.to_csv(OUT / "standalone_quality.csv", index=False)
Q.groupby(["model", "split"]).agg(correct=("correct", "mean"), format_ok=("format_compliant", "mean"), extractable=("extractable", "mean"),
                                  hit_cap=("termination", lambda x: (x == "cap").mean())).round(3).unstack("split")"""),
("code", """# Deployment break-even: upfront distillation (+ teacher collection for off-policy) + merging, divided by per-request saving
rows = []
orig = S[S.draft == "original"].groupby(["gamma", "prompt_id"]).spec_ms.mean()
for name in [d for d in drafts if d != "original"]:
    method, seed = name.rsplit("_s", 1); m = metas[(method, int(seed))]
    upfront = m["total_seconds"] + (coll["seconds"] if method == "off_policy" else 0) + merge_info[name]["merge_s"]
    for gamma in (2, 4):
        g = S[(S.draft == name) & (S.gamma == gamma)]
        save_vs_target = (g.target_ms - g.spec_ms).mean() / 1000
        save_vs_orig = (orig.loc[gamma] - g.groupby("prompt_id").spec_ms.mean()).mean() / 1000
        rows.append({"draft": name, "gamma": gamma, "upfront_s": upfront, "saving_per_request_vs_target_only_s": save_vs_target,
                     "saving_per_request_vs_original_draft_s": save_vs_orig,
                     "requests_to_break_even_vs_original": upfront / save_vs_orig if save_vs_orig > 0 else None})
BE = pd.DataFrame(rows); BE.to_csv(OUT / "deployment_break_even.csv", index=False); BE.round(3)"""),
("code", """# Representative matched-prompt continuations (fixed rule: first math and first shifted prompt, gamma=4, rep 0)
reps_ = []
for pid in [prompts[0]["id"], [p for p in prompts if p["split"] == "shifted"][0]["id"]]:
    p = [x for x in prompts if x["id"] == pid][0]; ids_ = KD.chat_ids(tok, p["text"])
    for name in ("original", "off_policy_s6304", "on_policy_s6304"):
        m = drafts[name].to(dev)
        s = SP.speculative(SP.HFState(target), SP.HFState(m), ids_, 4, 64, EOS, torch.Generator(device=dev).manual_seed(42), timed=False)
        reps_.append({"prompt_id": pid, "draft": name, "accepted/examined": f"{s.accepted}/{s.examined}", "rounds": s.rounds,
                      "text": tok.decode(s.out, skip_special_tokens=True)})
        if name != "original": m.to("cpu")
save_json(OUT / "representative_continuations.json", reps_); pd.DataFrame(reps_)"""),
("code", """sh(f"cd {WORK} && zip -qr results_task3.zip results/task3 results/local_source_revisions.json")"""),
]
