import sys, os; sys.path.insert(0, "src"); sys.path.insert(0, "tests")
os.environ["PA4_DATA"] = "/tmp/fakedata"; os.environ["PA4_RESULTS"] = "/tmp/pa4res"
from tiny_tok import tiny_tokenizer
tok = tiny_tokenizer(data_root="/home/claude/ext/atml-pa4-datasets")
import make_fake_data; make_fake_data.main(tok)
import torch, pandas as pd
from pathlib import Path
from tiny import tiny_qwen
from pa4 import t3_distill as KD, t3_eval as EV, t3_spec as SP
from pa4.common import write_jsonl
V = len(tok)
teacher = tiny_qwen(seed=1, layers=2, hidden=128, heads=4, kv=2, inter=256, vocab=V)
base_factory = lambda device: tiny_qwen(seed=2, layers=1, hidden=64, heads=2, kv=1, inter=128, vocab=V)
draft = base_factory("cpu")
KD.QUOTA = {"math": 400, "short": 120}; KD.CAP = {"math": 24, "short": 8}; KD.TOKENS_PER_UPDATE = 128
KD.check_no_overlap()
pool = KD.train_pool(); prompts = KD.eval_prompts(); print(len(pool["math"]), len(pool["short"]), len(prompts))
out = Path("/tmp/pa4res/task3"); out.mkdir(parents=True, exist_ok=True)
coll = KD.teacher_collection(teacher, tok, pool, {"math": 1, "short": 2}, out / "teacher_collection.jsonl.gz", bs=16)
print("collection", coll["n"], coll["mean_len"], round(coll["seconds"], 1))
metas = {}
for method in ("off_policy", "on_policy"):
    m = KD.train(method, 6304, teacher, tok, pool, out, collection=coll["collection"], reps={"math": 1, "short": 2},
                 device="cpu", log_every=0, base_factory=base_factory)
    metas[method] = m
    print(method, "updates", m["updates"], "scored", m["scored"], "tokens per update", [l["tokens"] for l in m["log"]][:6], "KL", [round(l["kl_per_token"], 3) for l in m["log"]][:4])
    assert m["scored"] == KD.QUOTA and all(l["tokens"] == 128 for l in m["log"][:-1])
merged, unmerged, ms = KD.merge_adapter(out / "adapter_on_policy_seed6304", "cpu", base_factory)
print("merge", ms, EV.merged_vs_unmerged(merged, unmerged, tok, prompts, n=3))
# fake 'locked' banks as setup_data would produce (teacher + original draft)
recs = EV.make_policy_bank(teacher, tok, prompts, "teacher", "teacher", max_new=80, bs=8) + EV.make_policy_bank(draft, tok, prompts, "original_draft", "draft", max_new=80, bs=8)
write_jsonl(EV.BANK_FILE, recs)
spec_recs, spec_stats = EV.make_speculative_bank(teacher, draft, tok, prompts[:4], gamma=4, max_new=80)
own = EV.make_policy_bank(merged, tok, prompts, "student_on_policy_seed6304", "merged on-policy", max_new=80, bs=8)
groups = EV.group_bank(EV.load_banks() + spec_recs + own)
split_of = {p["id"]: p["split"] for p in prompts}
al = EV.eval_alignment(teacher, {"original": draft, "on_policy_s6304": merged}, tok, groups, split_of)
print(al.groupby(["bank", "draft"])[["fkl", "rkl", "tv", "exp_accept", "greedy_agree"]].mean().round(3))
rows = EV.bench_condition(teacher, merged, tok, prompts[:4], 4, 0, "on_policy_s6304", max_new=16)
print(pd.DataFrame(rows)[["prompt_id", "order", "spec_tokens", "target_tokens", "acc_over_examined", "target_passes_per_token", "t_draft_ms", "t_verify_ms", "host_overhead_ms", "speed_ratio"]].round(3))
print(EV.isolated_costs(teacher, draft, tok, prompt_lens=(16, 64), reps=3))
q = EV.standalone_quality(merged, tok, prompts, "on_policy", reps=(0,), bs=6)
print(pd.DataFrame(q).groupby(["domain", "split"])[["correct"]].mean())
print("T3 E2E PASSED")
