import sys, os; sys.path.insert(0, "src"); sys.path.insert(0, "tests")
os.environ.setdefault("PA4_DATA", "/home/claude/ext/atml-pa4-datasets")
import torch, numpy as np, pandas as pd
from pathlib import Path
from tiny import tiny_qwen
from tiny_tok import tiny_tokenizer
from pa4 import t2_kv as KV, t2_kv_run as KR
tok = tiny_tokenizer()
model = tiny_qwen(layers=3, hidden=512, heads=4, kv=2, inter=512, vocab=len(tok), tie=True)
cases = KV.load_cases()
# shrink cases to keep CPU fast: keep evidence, trim filler lines
small = []
for c in cases[::30]:
    t = c["user_text"]; ev = t[c["evidence_char_start"]:c["evidence_char_end"]]
    lines = t.split("\n"); qi = [i for i, l in enumerate(lines) if l.startswith("QUESTION_BEGIN")][0]
    ctx_lines = [l for l in lines[:qi] if l != ev]
    keep = ctx_lines[:110]; pos = {"start": 2, "middle": 55, "end": 108}[c["position"]]
    keep.insert(pos, ev); nt = "\n".join(keep + lines[qi:])
    s = nt.index(ev); small.append(dict(c, user_text=nt, evidence_char_start=s, evidence_char_end=s + len(ev)))
preps = [KV.prepare_case(tok, c) for c in small]
print("S lengths", [p["S"] for p in preps], "evidence", preps[0]["evidence"][:5], "answer ids", preps[0]["answer_ids"])
# packing
x = torch.randint(0, 16, (3, 5, 64), dtype=torch.uint8); assert torch.equal(KV.unpack_codes(KV.pack_codes(x, 4), 4), x)
x = torch.randint(0, 4, (3, 5, 64), dtype=torch.uint8); assert torch.equal(KV.unpack_codes(KV.pack_codes(x, 2), 2), x)
from pa4.t1_compress import pack_bits
assert KV.pack_codes(x, 2).numel() == pack_bits(x.reshape(-1, 64), 2).numel()
# validation C1
v = KV.validate_reference(model, tok, preps[0], KR.eos_set(tok)); print(v)
assert v["a_full_vs_split_max_abs"] < 1e-3 and v["b_incremental_vs_full_max_abs"] < 1e-3 and v["b_generation_equals_generate"]
assert v["c_full_retention_generation_equal"] and v["d_evict_vs_mask_max_abs"] < 1e-3 and v["e_wrong_positions_max_abs_vs_mask_ref"] > 1e-3
# main run
out = Path("/tmp/kvtest"); out.mkdir(exist_ok=True)
df = KR.run_all(model, tok, preps, out, log_every=100)
t = KR.summary_table(df); pd.set_option("display.width", 250); print(t[["answer_nll", "kl_post_prefill", "kl_teacher_forced", "evidence_retained", "frac_of_fp16", "frac_max", "over_budget_prompts", "live_bytes_end_MB"]].round(4))
assert (t.drop("full").over_budget_prompts == 0).all()
assert df[df.method == "full"].kl_post_prefill.abs().max() < 1e-6
print(KR.paired_tests(df, n_boot=200)["qa_evict - full"])
print(KR.reconstruction_errors(model, preps, n=2)[["quant", "rel_err_K", "rel_err_V"]])
ex = KR.selection_examples(model, tok, preps, [0], out); print({k: v for k, v in ex[0].items() if "first_200" not in k and "importance" not in k})
print("ALL T2C TESTS PASSED")
b = KR.bench_packing(model, {512: preps[0]}, batches=(1, 2), reps=2, warmup=1)
print({k: (v["serialized_bytes"], round(v["ratio_to_fp16"], 4), round(v["rel_err_K"], 4)) for k, v in b[0].items() if k.startswith("int")})
print("BENCH OK")
