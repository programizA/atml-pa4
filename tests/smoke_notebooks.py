"""Execute every notebook's code on CPU with tiny random models and scaled-down
loops (python tests/smoke_notebooks.py [t1 t2b t2c t3]). Catches plumbing and
analysis-cell bugs before spending GPU hours. Numbers are meaningless."""
import importlib, os, sys, time, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests"), str(ROOT / "scripts")]
os.environ["PA4_DATA"] = "/tmp/fakedata"
os.environ["PA4_RESULTS"] = "/tmp/smoke_results"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.show = lambda *a, **k: plt.close("all")
import torch, transformers
from tiny import tiny_qwen
from tiny_tok import tiny_tokenizer

TOK = tiny_tokenizer(data_root="/home/claude/ext/atml-pa4-datasets")
import make_fake_data
make_fake_data.main(TOK)
V = len(TOK)


def fake_from_pretrained(model_id, *a, **k):
    if "0.5B" in model_id:
        return tiny_qwen(seed=2, layers=1, hidden=128, heads=2, kv=1, inter=128, vocab=V)
    if "1.5B-Instruct" in model_id:
        return tiny_qwen(seed=1, layers=2, hidden=512, heads=4, kv=2, inter=256, vocab=V)
    return tiny_qwen(seed=0, layers=3, hidden=256, heads=4, kv=2, inter=512, vocab=V)


transformers.AutoModelForCausalLM.from_pretrained = staticmethod(fake_from_pretrained)
transformers.AutoTokenizer.from_pretrained = staticmethod(lambda *a, **k: TOK)

PRELUDE = """
import os, sys, json, shutil
WORK = "/tmp/smoke_work"; DATA = os.environ["PA4_DATA"]; CODE = r"%s"
os.makedirs(WORK, exist_ok=True)
def sh(cmd): print("[smoke] skip shell:", cmd[:80])
""" % ROOT


def shrink_cases():
    return '''
_cases = KV.load_cases()
def _shrink(c):
    t = c["user_text"]; ev = t[c["evidence_char_start"]:c["evidence_char_end"]]
    lines = t.split("\\n"); qi = [i for i, l in enumerate(lines) if l.startswith("QUESTION_BEGIN")][0]
    keep = [l for l in lines[:qi] if l != ev][:110]; keep.insert({"start": 2, "middle": 55, "end": 108}[c["position"]], ev)
    nt = "\\n".join(keep + lines[qi:]); s = nt.index(ev)
    return dict(c, user_text=nt, evidence_char_start=s, evidence_char_end=s + len(ev))
cases = [_shrink(c) for c in _cases[::15]]
'''


CONFIG = {
    "t1": {"module": "nb_t1", "skip": [0], "subs": [
        ("model, tok = R.load_model(revision=lock[\"model_base\"])", "model, tok = fake_from_pretrained('base').eval(), TOK"),
        ("assert sum(w[\"scored_tokens\"] for w in ctx[\"wiki\"]) == 50000 and", "assert True or"),
        ("selP3 = R.phase_a_pruning(", "R.LAMBDAS = [0.08]; selP3 = R.phase_a_pruning("),
    ]},
    "t2b": {"module": "nb_t2b", "skip": [0], "subs": [
        ('dev = "cuda"', 'dev = "cpu"; import functools; M.EVAL_STEPS = (20, 40); M.train_run = functools.partial(M.train_run, steps=40, bs=8, workers=1)'),
        ('DEV, TEST = M.load_frozen("dev"), M.load_frozen("test")',
         'DEV, TEST = M.load_frozen("dev"), M.load_frozen("test")\nTEST = {k: {a: b[:24] for a, b in v.items()} for k, v in TEST.items()}; DEV = {k: {a: b[:16] for a, b in v.items()} for k, v in DEV.items()}'),
        ("r = M.forward_sweep(k, T_, B_=8, device=dev)", "r = {'kind': k, 'T': T_, 'status': 'ok', 'ms': {'mean': 1.0}, 'peak_alloc_above_inputs_bytes': 1}"),
    ]},
    "t2c": {"module": "nb_t2c", "skip": [0], "subs": [
        ("model, tok = KR.load_model()", "model, tok = fake_from_pretrained('1.5B-Instruct').eval(), TOK"),
        ("rev = HfApi().model_info(KR.MODEL_ID).sha", "rev = 'fake'"),
        ("cases = KV.load_cases()", shrink_cases()),
        ("bench = KR.bench_packing(model, by_len, batches=(1, 8), reps=10, warmup=3)", "bench = KR.bench_packing(model, by_len, batches=(1, 2), reps=2, warmup=1)"),
        ("rec = KR.reconstruction_errors(model, preps[::15], n=12)", "rec = KR.reconstruction_errors(model, preps, n=2)"),
    ]},
    "t3": {"module": "nb_t3", "skip": [0], "subs": [
        ('dev = "cuda"', 'dev = "cpu"; KD.QUOTA = {"math": 300, "short": 80}; KD.CAP = {"math": 20, "short": 8}'),
        ("prompts = KD.eval_prompts(); KD.check_no_overlap()", "prompts = KD.eval_prompts(); KD.check_no_overlap(); prompts = prompts[:4] + [p for p in prompts if p['split'] == 'familiar'][:3] + [p for p in prompts if p['split'] == 'shifted'][:3]"),
        ("SP.toy_chi2(100_000", "SP.toy_chi2(20_000"),
        ("for p in prompts[60:70]:", "for p in prompts[4:8]:"),
        ("prompt_lens=(64, 256, 512), gammas=(2, 4), reps=20", "prompt_lens=(16, 32), gammas=(2, 4), reps=3"),
        ("max_new=192", "max_new=40"),
        ('math24 = [p for p in prompts if p["domain"] == "math"][:24]', 'math24 = [p for p in prompts if p["domain"] == "math"][:3]'),
    ]},
}


def run(name):
    cfg = CONFIG[name]
    cells = importlib.import_module(cfg["module"]).CELLS
    code = [c for k, c in cells if k == "code"]
    ns = {"fake_from_pretrained": fake_from_pretrained, "TOK": TOK, "__name__": "__smoke__"}
    exec(PRELUDE, ns)
    if name == "t3":   # locked prefix banks as setup_data would create them
        from pa4 import t3_eval as EV, t3_distill as KD
        from pa4.common import write_jsonl
        T, D = fake_from_pretrained("1.5B-Instruct"), fake_from_pretrained("0.5B")
        pr = KD.eval_prompts()
        write_jsonl(EV.BANK_FILE, EV.make_policy_bank(T, TOK, pr, "teacher", "teacher", max_new=40, bs=16)
                    + EV.make_policy_bank(D, TOK, pr, "original_draft", "draft", max_new=40, bs=16))
    t0 = time.time()
    for i, src in enumerate(code):
        if i in cfg["skip"]:
            continue
        for a, b in cfg["subs"]:
            src = src.replace(a, b)
        try:
            exec(compile(src, f"{name}-cell{i}", "exec"), ns)
        except Exception:
            print(f"\n!!! {name} code cell {i} failed:\n{src[:400]}\n")
            traceback.print_exc()
            return False
        print(f"[{name}] cell {i} ok ({time.time() - t0:.0f}s)", flush=True)
    return True


if __name__ == "__main__":
    which = sys.argv[1:] or list(CONFIG)
    res = {w: run(w) for w in which}
    print(res)
    sys.exit(0 if all(res.values()) else 1)
