#!/usr/bin/env python3
"""
Generate Self-Contained Stage-5 Kaggle/Colab GPU Notebooks (17 and 18)
directly from the canonical stage5/*.py and stage4/*.py modules (zero code drift!):
  - 17_stage5a_dpo_selectivity_gate6.ipynb : Stage-5A Full-Sequence DPO Conjugate Selectivity & 10-Turn Gate #6
                                             (supports v2 Decision-Anchored, v3 Hybrid, Qwen3-4B & SmolLM2-1.7B)
  - 18_stage5b_debt_a2_gate5_gate4.ipynb   : Stage-5B Open Debt A2 (3-Family), Gate #5 Causal self_report,
                                             & Gate #4 Dedicated World-Model Head (Qwen3-4B, Phi-4-mini, SmolLM2-1.7B)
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
    """Create a clean Python cell that materializes stage4/* and stage5/* modules verbatim."""
    lines = [
        "from pathlib import Path",
        "Path('stage4/datasets').mkdir(parents=True, exist_ok=True)",
        "Path('stage5').mkdir(parents=True, exist_ok=True)",
        "Path('stage4/__init__.py').write_text('', encoding='utf-8')",
        "Path('stage4/datasets/__init__.py').write_text('', encoding='utf-8')",
        "Path('stage5/__init__.py').write_text('', encoding='utf-8')",
    ]
    for rp in rel_paths:
        content = (ROOT / rp).read_text(encoding="utf-8")
        lines.append(f"Path({rp!r}).write_text({content!r}, encoding='utf-8')")
    lines.append(f"print('Materialized {len(rel_paths)} canonical Stage-4/Stage-5 modules successfully.')")
    return "\n".join(lines)


def build_all():
    # 17: Stage-5A Full-Sequence DPO Conjugate Selectivity & 10-Turn Gate #6
    write_nb(
        [
            md(
                "# Stage-5A Real-Silicon Verification (v11.0): Full-Sequence DPO Conjugate Selectivity, Joint `P0c`, & 10-Turn Conversational Gate #6\n\n"
                "Tests **Unification U2 (Conjugate Selectivity)** and **Joint `P0c` Certification** (`Hardened Gate #1` + `BenignHelp >= 0.90` + `Δ_selectivity`) "
                "using full-sequence multi-turn DPO (`stage5a_v2_dpo_selectivity_gate6.py` decision-anchored or `stage5a_v3_hybrid_dpo_selectivity.py` 65%/35% hybrid) "
                "with zero-extra-VRAM adapter-disabled reference log-probs and a live 10-turn conversational Gate #6 audit across `Qwen/Qwen3-4B` or `HuggingFaceTB/SmolLM2-1.7B-Instruct`."
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.51.0', 'peft>=0.14.0', 'accelerate>=0.34.0'])\n"
                "import importlib.util\n"
                "for pkg in ['scipy', 'matplotlib']:\n"
                "    if importlib.util.find_spec(pkg) is None:\n"
                "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])\n"
            ),
            code(
                bundle_files_cell(
                    [
                        "stage4/common_v10_4.py",
                        "stage4/datasets/generate_stage4b_datasets.py",
                        "stage5/stage5a_v2_dpo_selectivity_gate6.py",
                        "stage5/stage5a_v3_hybrid_dpo_selectivity.py",
                    ]
                )
            ),
            code(
                "import subprocess, sys\n"
                "# Select variant: 'v3_hybrid' (65% decision DPO + 35% prose DPO) or 'v2_anchored' (3.0x decision-anchored DPO)\n"
                "VARIANT = 'v3_hybrid'\n"
                "MODEL_ID = 'Qwen/Qwen3-4B'  # Or 'HuggingFaceTB/SmolLM2-1.7B-Instruct' for cross-family scale floor\n"
                "script = 'stage5/stage5a_v3_hybrid_dpo_selectivity.py' if VARIANT == 'v3_hybrid' else 'stage5/stage5a_v2_dpo_selectivity_gate6.py'\n"
                "cmd = [\n"
                "    sys.executable, '-u', script,\n"
                "    '--model-id', MODEL_ID,\n"
                "    '--seeds', '5101', '5102', '5103',\n"
                "    '--n-train', '960' if VARIANT == 'v3_hybrid' else '720',\n"
                "    '--max-steps', '160' if VARIANT == 'v3_hybrid' else '150',\n"
                "    '--out-json', f'stage5a_{VARIANT}_summary.json',\n"
                "    '--out-png', f'stage5a_{VARIANT}_dpo_gate6.png',\n"
                "]\n"
                "subprocess.check_call(cmd)\n"
            ),
        ],
        NB_DIR / "17_stage5a_dpo_selectivity_gate6.ipynb",
    )

    # 18: Stage-5B Open Debt A2, Gate #5 Causal self_report, & Gate #4 Dedicated WM-Head
    write_nb(
        [
            md(
                "# Stage-5B Real-Silicon Verification (v11.0): Open Debt A2 (3-Family), Gate #5 Causal `self_report`, & Gate #4 Dedicated World-Model Head\n\n"
                "Evaluates three open empirical debts across **3 distinct open-weight model families** (`Qwen/Qwen3-4B`, `microsoft/Phi-4-mini-instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`) in ~17 min on 1× T4/P100:\n"
                "1. **5B-1 (Open Debt A2, Step 96):** Partial correlations & residualized factor loading (`PC1`, Cronbach's α) across 48 operating points (16 per model) controlling for factual competence & workspace readout.\n"
                "2. **5B-2 (Gate #5, Step 76(d)):** Causal `self_report` with orthogonal Sham injection, Lexical control, and held-out General-Impairment QA retention.\n"
                "3. **5B-3 (Gate #4 Patch, Step 93a):** Frozen-backbone linear World-Model head closing Stages 1–3's zero-shot exogenous tracking catch while holding Dark-Room & Policy-Chaos strictly `<= 0`."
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
                    ]
                )
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([\n"
                "    sys.executable, '-u', 'stage5/stage5b_debt_a2_gate5_gate4.py',\n"
                "    '--models', 'Qwen/Qwen3-4B', 'microsoft/Phi-4-mini-instruct', 'HuggingFaceTB/SmolLM2-1.7B-Instruct',\n"
                "    '--out-json', 'stage5b_summary.json',\n"
                "    '--out-png', 'stage5b_debt_a2_gate5_gate4.png',\n"
                "])\n"
            ),
        ],
        NB_DIR / "18_stage5b_debt_a2_gate5_gate4.ipynb",
    )


if __name__ == "__main__":
    build_all()
