import sys, os; sys.path.insert(0, "src"); sys.path.insert(0, "tests")
os.environ["PA4_DATA"] = "/tmp/fakedata"; os.environ["PA4_RESULTS"] = "/tmp/pa4res"
from tiny_tok import tiny_tokenizer
tok = tiny_tokenizer(data_root="/home/claude/ext/atml-pa4-datasets")
import make_fake_data; make_fake_data.main(tok)
import torch
from tiny import tiny_qwen
from pa4 import t1_run as R, t1_compress as C
from pa4.common import save_json, load_json
model = tiny_qwen(layers=3, hidden=256, heads=4, kv=2, inter=512, vocab=len(tok))
snap = C.snapshot(model)
ctx = R.build_context(tok, n_probe=8)
R.LAMBDAS = [0.08, 0.16]
selP3 = R.phase_a_pruning(model, snap, ctx)
units = R.phase_a_awq_units(model, snap, ctx, bits=(2, 3, 4, 8))
selQ3 = R.phase_a_mixed(model, snap, ctx, units)
save_json(R.OUT / "phaseA_Q3.json", selQ3); save_json(R.OUT / "phaseA_P3.json", selP3)
sel = {"P3": {S: selP3[S] for S in ("0.5", "0.75")}, "Q3": {n: selQ3[n] for n in ("Q3_mixed_int4budget", "Q3_mixed_int3budget")}}
save_json(R.OUT / "selection_manifest.json", sel); sel = load_json(R.OUT / "selection_manifest.json")
import pa4.t1_resources as TR
for name in R.all_condition_names():
    b = R.build(model, snap, ctx, name, sel=sel, units=units)
    r = R.evaluate(model, tok, ctx, b, "full" if name in R.FULL_HELLASWAG else "diag", resources=(name in ("fp16", "Q2_awq_4")))
    if name.startswith("P3"): assert abs(b["storage"]["achieved_sparsity"] - int(name[-2:]) / 100) < 1e-9
    if name.startswith("Q3"):
        budget = load_json(R.COND / ("Q2_awq_4.json" if "int4" in name else "Q2_awq_3.json"))["storage"]["packed_total_bytes"] if False else None
boot = R.bootstrap_summary(); print(list(boot)[:3])
q24, q34 = load_json(R.COND / "Q2_awq_4.json")["storage"], load_json(R.COND / "Q3_mixed_int4budget.json")["storage"]
q23, q33 = load_json(R.COND / "Q2_awq_3.json")["storage"], load_json(R.COND / "Q3_mixed_int3budget.json")["storage"]
print("INT4 budget", q24["packed_total_bytes"], "Q3", q34["packed_total_bytes"], "| INT3", q23["packed_total_bytes"], q33["packed_total_bytes"])
assert q34["packed_total_bytes"] <= q24["packed_total_bytes"] and q33["packed_total_bytes"] <= q23["packed_total_bytes"]
# Q2 from stored units == fresh AWQ run
C.restore(model, snap); d = C.run_layerwise(model, ctx["calib"], C.make_awq_fn(lambda l, p: 3), log_every=0)
x = ctx["dev"][:2]; fresh = model(x).logits
R.build(model, snap, ctx, "Q2_awq_3", units=units); assert torch.allclose(model(x).logits, fresh, atol=1e-5)
print("T1 E2E PASSED")
