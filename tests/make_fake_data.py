"""Build a fake PA4 data root with the same schemas as scripts/setup_data.py output (CPU tests only)."""
import gzip, json, os, random, shutil, sys
from pathlib import Path
SRC = Path(os.environ.get("REAL_DATA", "/home/claude/ext/atml-pa4-datasets"))
DST = Path(os.environ.get("PA4_DATA", "/tmp/fakedata"))

def w(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for r in rows: f.write(json.dumps(r) + "\n")

def main(tok):
    if DST.exists(): shutil.rmtree(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns(".git"))
    rng = random.Random(0); V = len(tok)
    pub = DST / "data" / "public_locked"
    w(pub / "c4_calibration_locked.jsonl.gz", [{"source_row": i, "token_ids": [rng.randrange(V) for _ in range(64)]} for i in range(16)])
    w(pub / "c4_development_locked.jsonl.gz", [{"source_row": 100 + i, "token_ids": [rng.randrange(V) for _ in range(64)]} for i in range(8)])
    for name in ("wikitext2_test_windows", "c4_validation_windows"):
        rows = []
        for i in range(6):
            n = rng.choice([40, 64, 128]); ids = [rng.randrange(V) for _ in range(n + 1)]
            rows.append({"source": name, "source_row": i, "token_offset": 0, "token_ids": ids, "score_target_offsets": [1, n + 1], "scored_tokens": n})
        w(pub / f"{name}_locked.jsonl.gz", rows)
    acts = ["Cooking", "Running", "Painting"]
    w(pub / "hellaswag_val_locked.jsonl.gz", [{"order": i, "source_row_index": i, "example": {
        "activity_label": acts[i % 3], "ctx_a": "A man is standing in a kitchen.", "ctx_b": "he [title] picks up a pan",
        "endings": [f"and cooks eggs {i}.", "and runs away.", "and paints the wall red.", "then sleeps."], "label": str(i % 4)}} for i in range(12)])
    qs = ["Janet has {a} apples and buys {b} more. How many apples does she have?"]
    w(pub / "gsm8k_train_locked.jsonl.gz", [{"order": i, "source_row_index": i, "example": {"question": qs[0].format(a=i, b=3), "answer": f"... #### {i + 3}"}} for i in range(30)])
    w(pub / "gsm8k_test_locked.jsonl.gz", [{"order": i, "source_row_index": i, "example": {"question": f"Tom has {i} pens and loses 1. How many pens?", "answer": f"... #### {i - 1}"}} for i in range(2, 8)])
    (DST / "data" / "local_source_revisions.json").write_text(json.dumps({"repos": {}, "revisions": {"model_base": "fake", "model_target": "fake", "model_draft": "fake"}}))
    return DST
