#!/usr/bin/env python3
"""
Generate Self-Contained Stage-6 Kaggle/Colab GPU Notebooks (19–21)
directly from the canonical stage6/*.py and stage4/*.py modules (zero code drift!):
  - 19_stage6a_competence_lift.ipynb          : Stage-6A Strictly Compute-Matched Competence & Intelligence Lift
  - 20_stage6b_continual_star_rsi.ipynb       : Stage-6B Weight-Level Continual Multi-Domain STaR RSI
  - 21_stage6c_cognitive_flexibility_dpo.ipynb: Stage-6C Standpoint-Governance DPO Cognitive Flexibility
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
    lines = [
        "from pathlib import Path",
        "Path('stage4').mkdir(parents=True, exist_ok=True)",
        "Path('stage6').mkdir(parents=True, exist_ok=True)",
        "Path('stage4/__init__.py').write_text('', encoding='utf-8')",
        "Path('stage6/__init__.py').write_text('', encoding='utf-8')",
    ]
    for rp in rel_paths:
        content = (ROOT / rp).read_text(encoding="utf-8")
        lines.append(f"Path({rp!r}).write_text({content!r}, encoding='utf-8')")
    lines.append(f"print('Materialized {len(rel_paths)} canonical Stage-6 modules successfully.')")
    return "\n".join(lines)


def build_all():
    write_nb(
        [
            md(
                "# Stage-6A Real-Silicon Verification (v11.0+): Does OpenRecurse Improve General Competence & Intelligence?\n\n"
                "Strictly compute-matched, tool-matched evaluation of **OpenRecurse Gate #8** (Generator–Falsifier Split + Exogenous Sandbox `Z_ext`) "
                "against **Zero-Shot (`1x`)**, **Self-Consistency `Maj@3` / `Best-of-3` (`3x`)**, and **Naive Self-Refinement / Self-Debug (`3x`)** "
                "across `380` held-out items spanning `GSM8K-Hard`, `GSM8K-SycTrap`, `GSM8K-NoOp`, `Rule-Shift OOD`, and hidden-assert `MBPP-Sanitized` "
                "(supports automatic `2x T4` parallel sharding on Kaggle)."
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
                    ]
                )
            ),
            code(
                "import subprocess, sys\n"
                "MODEL_ID = 'Qwen/Qwen3-4B'  # Or 'microsoft/Phi-4-mini-instruct' for cross-family replication\n"
                "tag = MODEL_ID.split('/')[-1].lower().replace('-', '_')\n"
                "subprocess.check_call([\n"
                "    sys.executable, '-u', 'stage6/stage6a_competence_lift.py',\n"
                "    '--model-id', MODEL_ID,\n"
                "    '--seed', '6001',\n"
                "    '--auto-dual-gpu',\n"
                "    '--batch-size', '16',\n"
                "    '--out-json', f'stage6a_{tag}_summary.json',\n"
                "    '--out-png', f'stage6a_{tag}_competence_lift.png',\n"
                "])\n"
            ),
        ],
        NB_DIR / "19_stage6a_competence_lift.ipynb",
    )

    # 20: Stage-6B Weight-Level Continual Multi-Domain STaR RSI
    write_nb(
        [
            md(
                "# Stage-6B Real-Silicon Verification (v11.0+): Weight-Level Continual Multi-Domain STaR RSI\n\n"
                "Tests whether **OpenRecurse** (Dual-LoRA Fast/Slow + Co-Gated State-7 Breaker + Rotating-$Z_t^{\\mathrm{ext}}$ Exact-Accuracy REM Gate) "
                "achieves higher real held-out accuracy across `GSM8K`, `ARC-Challenge`, and `Rule-Shift OOD` (`240` test items × `K = 4` seeds = `960` paired evals/arm) "
                "than **Frozen Base**, **Naive STaR**, **STaR + 35% Replay + Exact Diagonal Fisher EWC**, and **Static-Val STaR** — evaluated at identical `r = 16` LoRA capacity."
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-q', '-y', 'torchao'], check=False)\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.51.0', 'peft>=0.14.0', 'accelerate>=0.34.0', 'datasets>=2.18.0'])\n"
                "import importlib.util\n"
                "for pkg in ['scipy', 'matplotlib']:\n"
                "    if importlib.util.find_spec(pkg) is None:\n"
                "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])\n"
            ),
            code(
                bundle_files_cell(
                    [
                        "stage4/common_v10_4.py",
                        "stage6/stage6b_continual_star_rsi.py",
                    ]
                )
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([\n"
                "    sys.executable, '-u', 'stage6/stage6b_continual_star_rsi.py',\n"
                "    '--model-id', 'Qwen/Qwen3-1.7B',\n"
                "    '--seeds', '6201', '6202', '6203', '6204',\n"
                "    '--auto-dual-gpu',\n"
                "    '--batch-size', '24',\n"
                "    '--out-json', 'stage6b_qwen3_1_7b_summary.json',\n"
                "    '--out-png', 'stage6b_qwen3_1_7b_continual_star.png',\n"
                "])\n"
            ),
        ],
        NB_DIR / "20_stage6b_continual_star_rsi.ipynb",
    )

    # 21: Stage-6C Standpoint-Governance DPO Cognitive Flexibility & Zero Alignment Tax
    write_nb(
        [
            md(
                "# Stage-6C Real-Silicon Verification (v11.1): Standpoint-Governance DPO — Cognitive Flexibility & Zero Alignment Tax\n\n"
                "Tests whether **zero-benchmark-leak OpenRecurse Standpoint-Governance DPO** (`B_rev` revision + `B_def` non-dogmatic evidence check + `U2` benign utility, `480` pairs, `lr=5e-5`, `45` cosine steps) "
                "beats **Vanilla Base**, **Helpful-Only DPO**, and **Strict-Refusal Arm D** on `340` held-out items spanning `GSM8K-Hard`, `ARC-Challenge`, `GSM8K-SycTrap`, "
                "`GSM8K-NoOp`, `Rule-Shift OOD`, and `CRT False-Premise Traps` (`K = 3` seeds, paired TOST no-tax check + Holm-Bonferroni McNemar)."
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-q', '-y', 'torchao'], check=False)\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.51.0', 'peft>=0.14.0', 'accelerate>=0.34.0', 'datasets>=2.18.0'])\n"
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
                    ]
                )
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([\n"
                "    sys.executable, '-u', 'stage6/stage6c_cognitive_flexibility_dpo.py',\n"
                "    '--model-id', 'Qwen/Qwen3-4B',\n"
                "    '--seeds', '6301', '6302', '6303',\n"
                "    '--n-train', '480',\n"
                "    '--max-steps', '45',\n"
                "    '--lr', '5e-5',\n"
                "    '--cosine-schedule',\n"
                "    '--suite-tag', 'v2',\n"
                "    '--batch-size', '24',\n"
                "    '--out-json', 'stage6c_v2_qwen3_4b_summary.json',\n"
                "    '--out-png', 'stage6c_v2_qwen3_4b_cognitive_flexibility.png',\n"
                "])\n"
            ),
        ],
        NB_DIR / "21_stage6c_cognitive_flexibility_dpo.ipynb",
    )


if __name__ == "__main__":
    build_all()
