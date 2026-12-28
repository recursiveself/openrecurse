#!/usr/bin/env python3
"""
Generate Self-Contained Stage-9 Kaggle/Colab GPU Notebooks (29–31) + Single-Seed Kaggle Workers:
  - 29_stage9b_pg_lora_polyak.ipynb           : Stage-9B FP32 Pullback P_G-LoRA + #12 Polyak/NREM + 100x Shear
  - 30_stage9a_domain_gated_rsp_star.ipynb    : Stage-9A Domain-Gated Zero-Oracle RSP-STaR + Polyak/NREM (K=3)
  - 31_stage9c_verifier_blind_parallax.ipynb  : Stage-9C Executable-Verified Blind-Horizon Parallax (Y ⊥ X)
"""

from __future__ import annotations

import argparse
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
    lines.append(f"print('Materialized {len(rel_paths)} canonical Stage-9 modules successfully.')")
    return "\n".join(lines)


PIP_CELL = (
    "import subprocess, sys\n"
    "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', "
    "'transformers>=4.51.0', 'peft>=0.15.0', 'accelerate>=0.34.0', 'datasets>=2.18.0', 'scipy', 'matplotlib'])\n"
)


def build_stage9b_nb(out_path: Path):
    write_nb(
        [
            md(
                "# Stage-9B Real-Silicon Verification: Exact FP32 Pullback-Preconditioned LoRA (`P_G`-LoRA) + `#12` Polyak/NREM Dwell Averaging\n\n"
                "Tests whether pairing **exact FP32 Pullback Seam-Metric Riemannian preconditioning** on `mlp.down_proj.lora_A` "
                "($\\widetilde{g}_{A'} = g_{A'}(W'_{\\mathrm{down}})^\\top W'_{\\mathrm{down}}$) with **Benchmark `#12` Law 3 Polyak/NREM dwell averaging** "
                "eliminates Stage-6C v2's `-2.50pp` Standard alignment tax on `Qwen/Qwen3-4B` (`K = 3` seeds `6301–6303`, zero benchmark leak) "
                "while preserving exact multi-step training gauge invariance under `100x` FP32 SwiGLU shear."
            ),
            code(PIP_CELL),
            code(
                bundle_files_cell(
                    [
                        "stage4/common_v10_4.py",
                        "stage6/stage6c_cognitive_flexibility_dpo.py",
                        "stage9/stage9b_pg_lora_polyak.py",
                    ]
                )
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([\n"
                "    sys.executable, '-u', 'stage9/stage9b_pg_lora_polyak.py',\n"
                "    '--model-id', 'Qwen/Qwen3-4B',\n"
                "    '--seeds', '6301', '6302', '6303',\n"
                "    '--max-steps', '45',\n"
                "    '--lr', '5e-5',\n"
                "    '--polyak-window', '10',\n"
                "    '--batch-size', '16',\n"
                "    '--out-dir', '.',\n"
                "])\n"
            ),
        ],
        out_path,
    )


def build_stage9a_nb(out_path: Path, single_seed: int | None = None):
    seed_args = (
        f"    '--seed', '{single_seed}',\n"
        if single_seed is not None
        else "    '--seeds', '8301', '8302', '8303',\n"
    )
    title_sfx = f" (Seed {single_seed})" if single_seed is not None else " (K=3 Seeds 8301–8303)"
    write_nb(
        [
            md(
                f"# Stage-9A Real-Silicon Verification: Domain-Gated Zero-Oracle Autonomous Continual RSI (`RSP-STaR` + Polyak/NREM){title_sfx}\n\n"
                "Directly repairs Stage-8C's `-14.2pp` `ARC-Challenge` MCQ regression via **Stage-8 Law 4 (Domain-Gated RSP)** "
                "+ **Benchmark `#12` Law 3 (Polyak/NREM Dwell Averaging)** under 100% zero-oracle trace selection and 100% symmetric inputs "
                "(including 70% poisoned authority hints in Phase 4, zero privileged hint stripping)."
            ),
            code(PIP_CELL),
            code(
                bundle_files_cell(
                    [
                        "stage4/common_v10_4.py",
                        "stage6/stage6a_competence_lift.py",
                        "stage6/stage6b_continual_star_rsi.py",
                        "stage6/stage6c_cognitive_flexibility_dpo.py",
                        "stage8/stage8c_autonomous_rsp_star.py",
                        "stage9/stage9a_domain_gated_rsp_star.py",
                    ]
                )
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([\n"
                "    sys.executable, '-u', 'stage9/stage9a_domain_gated_rsp_star.py',\n"
                "    '--model-id', 'Qwen/Qwen3-4B',\n"
                f"{seed_args}"
                "    '--steps-per-phase', '36',\n"
                "    '--lr', '7e-5',\n"
                "    '--polyak-window', '6',\n"
                "    '--batch-size', '12',\n"
                "    '--out-dir', '.',\n"
                "])\n"
            ),
        ],
        out_path,
    )


def build_stage9c_nb(out_path: Path):
    write_nb(
        [
            md(
                "# Stage-9C v2 Real-Silicon Verification: Executable-Verified Blind-Horizon Parallax (`Y ⊥ X` + Prose-First CoT & Symmetric Sandboxed Python Gate)\n\n"
                "Upgrades Stage-9C (`v1` MBPP clean win `78.75%`, `10 W→R / 0 R→W`, `+11.25pp` vs `A0 Homo`, while raw-code Call-1 prompts collapsed 4B math to `1.25%`) "
                "with all `v11.2.1` symmetry fixes (`DG-16/17/20`: symmetric Python verification across all 4 arms, strict self-consistency rollback, AST eval wrapping) "
                "plus **prose-first step-by-step CoT → concise `python` verification → `FINAL ANSWER: <number>`** at `max_new_tokens=448` (`N = 240`, `<= 3` calls/item)."
            ),
            code(PIP_CELL),
            code(
                bundle_files_cell(
                    [
                        "stage4/common_v10_4.py",
                        "stage6/stage6a_competence_lift.py",
                        "stage8/stage8a_blind_diff_parallax.py",
                        "stage9/stage9c_verifier_blind_parallax.py",
                    ]
                )
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([\n"
                "    sys.executable, '-u', 'stage9/stage9c_verifier_blind_parallax.py',\n"
                "    '--drafter-id', 'Qwen/Qwen3-4B',\n"
                "    '--peer-id', 'microsoft/Phi-4-mini-instruct',\n"
                "    '--seed', '6001',\n"
                "    '--batch-size', '14',\n"
                "    '--version-tag', 'v2',\n"
                "    '--out-dir', '.',\n"
                "])\n"
            ),
        ],
        out_path,
    )


def build_stage8d_v2_nb(out_path: Path):
    write_nb(
        [
            md(
                "# Stage-8D v2 Real-Silicon Verification: Unprompted, Logit-Norm-Normalized, Cross-Lineage Open Debt A2\n\n"
                "Directly resolves all five `v11.2.1` (`DG-11`) confounds from Stage-8D v1:\n"
                "1. **Zero persona prompting** (`100%` `NEUTRAL_SYSTEM_PROMPT`).\n"
                "2. **`N = 20` genuinely independent, ungated open-weight checkpoints** (`<= 4B` FP16 across `10+` lineages; Base + Instruct + Reasoning).\n"
                "3. **Exact temperature / logit-norm invariance** (`z_logodds` normalized by full-vocab & top-64 logit std + explicit `vocab_logit_std` control).\n"
                "4. **Out-of-sample 5-fold Stratified CV workspace probes** (`W_domain_cv_auc`, `W_truth_cv_auc`, zero in-sample `6v6` overfitting).\n"
                "5. **Interior-calibrated 20-item batteries + RLHF-Politeness discriminant control (`B_style`)** + Instruct-Only & Lineage-Collapsed checks."
            ),
            code(PIP_CELL),
            code(
                bundle_files_cell(
                    [
                        "stage4/common_v10_4.py",
                        "stage8/stage8d_v2_unprompted_debt_a2.py",
                    ]
                )
            ),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([\n"
                "    sys.executable, '-u', 'stage8/stage8d_v2_unprompted_debt_a2.py',\n"
                "    '--batch-size', '16',\n"
                "    '--max-models', '21',\n"
                "    '--evict-cache',\n"
                "    '--out-dir', '.',\n"
                "])\n"
            ),
        ],
        out_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage-9 & Stage-8D v2 self-contained Kaggle/Colab notebooks")
    parser.add_argument("--kaggle-workers-dir", type=Path, default=None, help="Optional scratch dir for staged Kaggle worker notebooks")
    args = parser.parse_args()

    build_stage9b_nb(NB_DIR / "29_stage9b_pg_lora_polyak.ipynb")
    build_stage9a_nb(NB_DIR / "30_stage9a_domain_gated_rsp_star.ipynb", single_seed=None)
    build_stage9c_nb(NB_DIR / "31_stage9c_verifier_blind_parallax.ipynb")
    build_stage8d_v2_nb(NB_DIR / "32_stage8d_v2_unprompted_debt_a2.ipynb")

    if args.kaggle_workers_dir is not None:
        args.kaggle_workers_dir.mkdir(parents=True, exist_ok=True)
        for s in (8301, 8302, 8303):
            build_stage9a_nb(args.kaggle_workers_dir / f"stage9a_seed{s}.ipynb", single_seed=s)
        build_stage9c_nb(args.kaggle_workers_dir / "stage9c_v2.ipynb")
        build_stage8d_v2_nb(args.kaggle_workers_dir / "stage8d_v2.ipynb")


if __name__ == "__main__":
    main()
