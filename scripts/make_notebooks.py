"""Regenerate notebooks/*.ipynb from scripts/nb_*.py  (python scripts/make_notebooks.py)."""
import importlib, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from nb_common import build
NB = {"nb_t1": "T1_compression.ipynb", "nb_t2a": "T2A_attention_operators.ipynb", "nb_t2b": "T2B_mqar.ipynb",
      "nb_t2c": "T2C_kv_cache.ipynb", "nb_t3": "T3_speculative_distillation.ipynb"}
out = Path(__file__).parents[1] / "notebooks"
for mod, fn in NB.items():
    cells = importlib.import_module(mod).CELLS
    for kind, src in cells:
        if kind == "code":
            compile(src, f"{fn}", "exec")
    build(cells, out / fn)
    print("wrote", fn, len(cells), "cells")
