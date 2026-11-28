"""Helpers for building the notebooks (python scripts/make_notebooks.py)."""
import nbformat as nbf


PATCH_BANKS = """# Course script fixes for setup_data.py --prefix-banks: (1) transformers 4.57.1 generate() rejects generator=,
# so we seed torch's global RNG with the SAME per-prompt seed right before generate; (2) Qwen2.5-Instruct's
# generation_config sets repetition_penalty=1.1, which generate() applies silently, so we set it to 1.0 to get
# the plain temperature-1, top-p-1 law the handout specifies.
_p = f"{DATA}/scripts/setup_data.py"; _s = open(_p).read()
if "generator=gen," in _s:
    _s = _s.replace("generator=gen,", "repetition_penalty=1.0,").replace(
        "            with torch.inference_mode():\\n                seq=model.generate",
        "            torch.manual_seed(6304+10007*j+(0 if which=='teacher' else 123))\\n            with torch.inference_mode():\\n                seq=model.generate")
    open(_p, "w").write(_s); print("patched setup_data.py prefix-bank seeding")
assert "generator=gen" not in open(_p).read() and "repetition_penalty=1.0" in open(_p).read()
"""


def setup_cell(needs_public: bool = False, needs_banks: bool = False) -> str:
    return f'''# ===================== Setup (run once per session) =====================
# Kaggle: Settings -> Accelerator "GPU T4 x1" (or x2), Internet ON.
import os, sys, subprocess, shutil, json
CODE_REPO = "https://github.com/programizA/atml-pa4"   # <-- edit after you push the repo
DATA_REPO = "https://github.com/AbDu11aHHH/atml-pa4-datasets"
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("../..")
CODE, DATA = f"{{WORK}}/atml-pa4", f"{{WORK}}/atml-pa4-datasets"

def sh(cmd):
    print("$", cmd); subprocess.run(cmd, shell=True, check=True)

sh('pip -q install "transformers==4.57.1" "huggingface_hub==0.36.2" "peft==0.17.1" "datasets>=3,<5" "accelerate>=1.0"')
if not os.path.isdir(CODE): sh(f"git clone -q {{CODE_REPO}} {{CODE}}")
if not os.path.isdir(DATA): sh(f"git clone -q {{DATA_REPO}} {{DATA}}")
os.environ["PA4_DATA"] = DATA
os.environ["PA4_RESULTS"] = f"{{WORK}}/results"
sys.path.insert(0, f"{{CODE}}/src")

# Keep one Hugging Face revision lock for the whole project: if the code repo has one, reuse it.
lock_src = f"{{CODE}}/results/local_source_revisions.json"
lock_dst = f"{{DATA}}/data/local_source_revisions.json"
if os.path.exists(lock_src) and not os.path.exists(lock_dst):
    shutil.copy(lock_src, lock_dst)
{"sh(f'cd {DATA} && python scripts/setup_data.py --public')" if needs_public else "# (this notebook needs no downloaded public data)"}
{PATCH_BANKS + "sh(f'cd {DATA} && python scripts/setup_data.py --prefix-banks')" if needs_banks else ""}
if os.path.exists(lock_dst):
    os.makedirs(f"{{WORK}}/results", exist_ok=True)
    shutil.copy(lock_dst, f"{{WORK}}/results/local_source_revisions.json")
'''


def build(cells, path):
    nb = nbf.v4.new_notebook()
    nb["cells"] = [nbf.v4.new_markdown_cell(c) if k == "md" else nbf.v4.new_code_cell(c) for k, c in cells]
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                      "accelerator": "GPU"}
    nbf.write(nb, path)
