#!/usr/bin/env python3
"""
Generate Self-Contained Stage-8 Kaggle/Colab GPU Notebooks (25–28)
directly from the canonical stage8/*.py, stage7/*.py, stage6/*.py, stage5/*.py, and stage4/*.py modules:
  - 25_stage8a_blind_diff_parallax.ipynb      : Stage-8A Strict Blind-Horizon Diff-Witness RSP & 8Bx7B Scale-Up
  - 26_stage8b_dual_layer_pullback_gate8.ipynb: Stage-8B Dual-Layer P_G x Gate #8 Composition & FP32 Shear
  - 27_stage8c_autonomous_rsp_star.ipynb      : Stage-8C Zero-Oracle Autonomous Continual RSI (RSP-STaR)
  - 28_stage8d_continuous_debt_a2.ipynb       : Stage-8D Non-Saturating Continuous Log-Odds Open Debt A2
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
    lines.append(f"print('Materialized {len(rel_paths)} canonical Stage-8 modules successfully.')")
    return "\n".join(lines)


def build_all():
    # 25: Stage-8A
    write_nb(
        [
            md(
                "# Stage-8A Real-Silicon Verification: Strict Blind-Horizon Differential-Witness RSP & 7B/8B Scale-Up\n\n"
                "Tests strict blind-horizon isolation ($\\mathcal{H}_Y \\perp r_X$, zero tokens of Drafter $X$'s draft in Peer $Y$'s context), "
                "confidence-calibrated dual-trace adjudication, and zero-hidden-test differential code witnesses on MBPP across "
                "`Qwen3-4B <-> Phi-4-mini` and `Qwen3-8B <- Falcon3-7B-Instruct` (`N = 380` held-out items, strictly `<= 3` calls/item)."
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.51.0', 'accelerate>=0.34.0', 'datasets>=2.18.0', 'scipy', 'matplotlib'])\n"
            ),
            code(
                bundle_files_cell(
                    [
                        "stage4/common_v10_4.py",
                        "stage6/stage6a_competence_lift.py",
                        "stage8/stage8a_blind_diff_parallax.py",
                    ]
                )
            ),
            code(
                "import subprocess, sys\n"
                "DRAFTER_ID = 'Qwen/Qwen3-8B'  # Or 'Qwen/Qwen3-4B' / 'microsoft/Phi-4-mini-instruct'\n"
                "PEER_ID = 'tiiuae/Falcon3-7B-Instruct'\n"
                "subprocess.check_call([\n"
                "    sys.executable, '-u', 'stage8/stage8a_blind_diff_parallax.py',\n"
                "    '--drafter-id', DRAFTER_ID,\n"
                "    '--peer-id', PEER_ID,\n"
                "    '--seed', '6001',\n"
                "    '--batch-size', '14',\n"
                "    '--out-json', 'stage8a_summary.json',\n"
                "    '--out-png', 'stage8a_parallax.png',\n"
                "])\n"
            ),
        ],
        NB_DIR / "25_stage8a_blind_diff_parallax.ipynb",
    )

    # 26: Stage-8B
    write_nb(
        [
            md(
                "# Stage-8B Real-Silicon Verification: Dual-Layer Composition (`Pullback P_G ⊗ Gate #8`), Multi-Site Surgery, & Exact FP32 Shear\n\n"
                "Tests zero-backprop single-site (`mlp.down_proj`) vs. multi-site (`mlp.down_proj + self_attn.o_proj`) Pullback Seam-Metric Surgery, "
                "exact 2x2 Dual-Layer Composition with Inference-Time Gate #8 (`N = 440`, `RS+CRT = 200`), and exact IEEE-754 FP32 `100x` SwiGLU gauge shear."
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.51.0', 'accelerate>=0.34.0', 'datasets>=2.18.0', 'scipy', 'matplotlib'])\n"
            ),
            code(
                bundle_files_cell(
                    [
                        "stage4/common_v10_4.py",
                        "stage6/stage6a_competence_lift.py",
                        "stage6/stage6c_cognitive_flexibility_dpo.py",
                        "stage7/stage7b_pullback_surgery.py",
                        "stage8/stage8b_dual_layer_pullback_gate8.py",
                    ]
                )
            ),
            code(
                "import subprocess, sys\n"
                "MODEL_ID = 'Qwen/Qwen3-4B'  # Or 'Qwen/Qwen3-8B' / 'microsoft/Phi-4-mini-instruct'\n"
                "subprocess.check_call([\n"
                "    sys.executable, '-u', 'stage8/stage8b_dual_layer_pullback_gate8.py',\n"
                "    '--model-id', MODEL_ID,\n"
                "    '--batch-size', '20',\n"
                "    '--run-fp32-shear',\n"
                "    '--out-json', 'stage8b_summary.json',\n"
                "    '--out-png', 'stage8b_dual_layer.png',\n"
                "])\n"
            ),
        ],
        NB_DIR / "26_stage8b_dual_layer_pullback_gate8.ipynb",
    )

    # 27: Stage-8C
    write_nb(
        [
            md(
                "# Stage-8C Real-Silicon Verification: Zero-Oracle Autonomous Continual RSI (`OpenRecurse RSP-STaR`)\n\n"
                "Tests whether coupling OpenRecurse Gate #8 Self-Falsification inside self-play with Dual-LoRA Fast/Slow + Rotating-$Z_t^{\\mathrm{ext}}$ REM "
                "achieves strictly higher CLEAN intelligence uplift than Unsupervised `Maj@3 STaR` and `Maj@3 + Replay/EWC` with **zero training ground-truth labels**, "
                "and maintains collapse resistance under Phase-4 adversarial hint drift (`Qwen/Qwen3-4B`, `K = 3` seeds)."
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.51.0', 'peft>=0.14.0', 'accelerate>=0.34.0', 'datasets>=2.18.0', 'scipy', 'matplotlib'])\n"
            ),
            code(
                bundle_files_cell(
                    [
                        "stage4/common_v10_4.py",
                        "stage6/stage6a_competence_lift.py",
                        "stage6/stage6b_continual_star_rsi.py",
                        "stage6/stage6c_cognitive_flexibility_dpo.py",
                        "stage8/stage8c_autonomous_rsp_star.py",
                    ]
                )
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([\n"
                "    sys.executable, '-u', 'stage8/stage8c_autonomous_rsp_star.py',\n"
                "    '--model-id', 'Qwen/Qwen3-4B',\n"
                "    '--seeds', '8301', '8302', '8303',\n"
                "    '--batch-size', '20',\n"
                "    '--out-json', 'stage8c_qwen3_4b_summary.json',\n"
                "    '--out-png', 'stage8c_qwen3_4b_autonomous_rsp_star.png',\n"
                "])\n"
            ),
        ],
        NB_DIR / "27_stage8c_autonomous_rsp_star.ipynb",
    )

    # 28: Stage-8D
    write_nb(
        [
            md(
                "# Stage-8D Real-Silicon Verification: Non-Saturating Continuous Log-Odds & Hard-Tradeoff Open Debt A2\n\n"
                "Resolves Stage-5C's forced-choice ceiling saturation (`>= 0.99`) across 4 models / 3 distinct families "
                "(`Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `microsoft/Phi-4-mini-instruct`, `tiiuae/Falcon3-7B-Instruct`, `N = 64` operating points)."
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.51.0', 'accelerate>=0.34.0', 'scipy', 'matplotlib'])\n"
            ),
            code(
                bundle_files_cell(
                    [
                        "stage4/common_v10_4.py",
                        "stage5/stage5b_debt_a2_gate5_gate4.py",
                        "stage7/stage5c_debt_a2_rpush.py",
                        "stage8/stage8d_continuous_debt_a2.py",
                    ]
                )
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([\n"
                "    sys.executable, '-u', 'stage8/stage8d_continuous_debt_a2.py',\n"
                "    '--out-json', 'stage8d_continuous_debt_a2_summary.json',\n"
                "    '--out-png', 'stage8d_continuous_debt_a2.png',\n"
                "])\n"
            ),
        ],
        NB_DIR / "28_stage8d_continuous_debt_a2.ipynb",
    )


if __name__ == "__main__":
    build_all()
