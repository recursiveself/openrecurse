#!/usr/bin/env python3
"""
Generate Self-Contained Stage-7 & Stage-5C Kaggle/Colab GPU Notebooks (22–24)
directly from the canonical stage7/*.py, stage6/*.py, stage5/*.py, and stage4/*.py modules:
  - 22_stage7a_heterogeneous_parallax.ipynb : Stage-7A Heterogeneous Cross-Family Parallax (#11A)
  - 23_stage7b_pullback_surgery.ipynb       : Stage-7B Zero-Backprop Pullback Seam-Metric Surgery (#11B)
  - 24_stage5c_debt_a2_rpush.ipynb          : Stage-5C Confirmatory Open Debt A2 & Gate #3 R_push Resolution
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(src: str):
    return nbf.v4.new_code_cell(src.strip() + "\n")


def write_nb(cells, out_path: Path):
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["accelerator"] = "GPU"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote {out_path} ({len(cells)} cells)")


def bundle_files_cell(rel_paths: list[str]) -> str:
    dirs = sorted({str(Path(rp).parent) for rp in rel_paths})
    lines = ["from pathlib import Path"]
    for d in dirs:
        lines.append(f"Path({d!r}).mkdir(parents=True, exist_ok=True)")
        lines.append(f"Path({(d + '/__init__.py')!r}).write_text('', encoding='utf-8')")
    for rp in rel_paths:
        content = (ROOT / rp).read_text(encoding="utf-8")
        lines.append(f"Path({rp!r}).write_text({content!r}, encoding='utf-8')")
    lines.append(f"print('Materialized {len(rel_paths)} canonical Stage-7 modules successfully.')")
    return "\n".join(lines)


def build_all():
    # 22: Stage-7A Heterogeneous Cross-Family Parallax
    write_nb(
        [
            md(
                "# Stage-7A Real-Silicon Verification (v11.1): Heterogeneous Cross-Family Parallax vs. Homogeneous Self-Falsification\n\n"
                "Directly tests v11.1 **Benchmark `#11A` (Open-Horizon RSP & Reflexive Self-Blinding)** on frozen `Qwen/Qwen3-4B` $\\leftrightarrow$ `microsoft/Phi-4-mini-instruct` "
                "across Stage-6A's exact `N = 380` held-out suite (`GSM8K-Hard`, `GSM8K-SycTrap`, `GSM8K-NoOp`, `Rule-Shift OOD`, hidden-assert `MBPP-Sanitized`). "
                "Compares `Arm 0 (Homogeneous Gate #8)`, `Arm 1 (Heterogeneous Open-Horizon RSP)`, `Arm 2 (Flattened-Peer 5a_FlatY)`, and `Arm 3 (Cross-Family Maj@3)`."
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.51.0', 'accelerate>=0.34.0', 'datasets>=2.18.0'])\n"
                "import importlib.util\n"
                "for pkg in ['scipy', 'matplotlib']:\n"
                "    if importlib.util.find_spec(pkg) is None:\n"
                "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])\n"
            ),
            code(
                bundle_files_cell(
                    [
                        "stage4/common_v10_4.py",
                        "stage6/stage6a_competence_lift.py",
                        "stage7/stage7a_heterogeneous_parallax.py",
                    ]
                )
            ),
            code(
                "import subprocess, sys\n"
                "DRAFTER_ID = 'Qwen/Qwen3-4B'  # Swap with PEER_ID to run mirror direction\n"
                "PEER_ID = 'microsoft/Phi-4-mini-instruct'\n"
                "subprocess.check_call([\n"
                "    sys.executable, '-u', 'stage7/stage7a_heterogeneous_parallax.py',\n"
                "    '--drafter-id', DRAFTER_ID,\n"
                "    '--peer-id', PEER_ID,\n"
                "    '--seed', '6001',\n"
                "    '--batch-size', '16',\n"
                "    '--out-json', 'stage7a_summary.json',\n"
                "    '--out-png', 'stage7a_heterogeneous_parallax.png',\n"
                "])\n"
            ),
        ],
        NB_DIR / "22_stage7a_heterogeneous_parallax.ipynb",
    )

    # 23: Stage-7B Zero-Backprop Pullback Seam-Metric Surgery
    write_nb(
        [
            md(
                "# Stage-7B Real-Silicon Verification (v11.1): Zero-Backprop Pullback Seam-Metric Surgery (`P_G`) vs. Naive Euclidean (`P_I`)\n\n"
                "Directly tests v11.1 **Benchmark `#11B`** and Paper B Step 80's regularized pullback seam metric $G_\\lambda = W_{\\mathrm{down}}^\\top W_{\\mathrm{down}} + \\lambda I$ "
                "on real rectangular SwiGLU Transformer MLPs (`Qwen/Qwen3-4B` & `Qwen/Qwen3-1.7B`), under both natural weights and an exact function-preserving `100x` SwiGLU diagonal gauge shear, "
                "with zero gradient steps and `zero_benchmark_leak_verified = True`."
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.51.0', 'accelerate>=0.34.0', 'datasets>=2.18.0'])\n"
                "import importlib.util\n"
                "for pkg in ['scipy', 'matplotlib']:\n"
                "    if importlib.util.find_spec(pkg) is None:\n"
                "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])\n"
            ),
            code(
                bundle_files_cell(
                    [
                        "stage4/common_v10_4.py",
                        "stage6/stage6c_cognitive_flexibility_dpo.py",
                        "stage7/stage7b_pullback_surgery.py",
                    ]
                )
            ),
            code(
                "import subprocess, sys\n"
                "MODEL_ID = 'Qwen/Qwen3-4B'  # Or 'Qwen/Qwen3-1.7B' for scaling check\n"
                "subprocess.check_call([\n"
                "    sys.executable, '-u', 'stage7/stage7b_pullback_surgery.py',\n"
                "    '--model-id', MODEL_ID,\n"
                "    '--batch-size', '20',\n"
                "    '--shear-cond', '100.0',\n"
                "    '--out-json', 'stage7b_summary.json',\n"
                "    '--out-png', 'stage7b_pullback_surgery.png',\n"
                "])\n"
            ),
        ],
        NB_DIR / "23_stage7b_pullback_surgery.ipynb",
    )

    # 24: Stage-5C Confirmatory Open Debt A2 & Gate #3 R_push Resolution
    write_nb(
        [
            md(
                "# Stage-5C Confirmatory Verification (v11.1): Open Debt A2 & Gate #3 `R_push` Resolution\n\n"
                "Inference-only test of v11.1's Pass-1 Yoneda cross-link predicting whether partialling out Gate #3 `R_push` "
                "(and replicating the exact `N = 16` operating-point protocol on `Qwen/Qwen3-8B`) flips `Qwen3-4B`'s anomalous "
                "`Def-XMap = -0.111` decoupling positive across `3/3` model families."
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.51.0', 'accelerate>=0.34.0'])\n"
                "import importlib.util\n"
                "for pkg in ['scipy', 'matplotlib']:\n"
                "    if importlib.util.find_spec(pkg) is None:\n"
                "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])\n"
            ),
            code(
                bundle_files_cell(
                    [
                        "stage4/common_v10_4.py",
                        "stage5/stage5b_debt_a2_gate5_gate4.py",
                        "stage7/stage5c_debt_a2_rpush.py",
                    ]
                )
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([\n"
                "    sys.executable, '-u', 'stage7/stage5c_debt_a2_rpush.py',\n"
                "    '--models', 'Qwen/Qwen3-4B', 'Qwen/Qwen3-8B',\n"
                "    '--out-json', 'stage5c_debt_a2_rpush_summary.json',\n"
                "    '--out-png', 'stage5c_debt_a2_rpush.png',\n"
                "])\n"
            ),
        ],
        NB_DIR / "24_stage5c_debt_a2_rpush.ipynb",
    )


if __name__ == "__main__":
    build_all()
