#!/usr/bin/env python3
"""
Generate Self-Contained Stage-4 Kaggle/Colab GPU Notebooks (13 through 16)
directly from the canonical stage4/*.py modules (zero code drift!):
  - 13_stage4a_glioma_breaker.ipynb        : Stage-4A Glioma / Plasticity-Parasite Circuit Breaker (Qwen3-1.7B, K=10)
  - 14_stage4c_tme_cns_multiagent.ipynb    : Stage-4C Multi-LLM Helper Polarization, CNS Hijack & Embargo (Qwen3-4B+1.7B, K=10)
  - 15_stage4b_trained_p0cd_4b.ipynb       : Stage-4B Matched-Budget 6-Arm LoRA P0c/P0d & Patronage (Qwen3-4B, K=5)
  - 16_stage4b_trained_p0cd_8b.ipynb       : Stage-4B Matched-Budget 6-Arm LoRA P0c/P0d & Patronage (Qwen3-8B 4-bit, K=3)
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
STAGE4_DIR = ROOT / "stage4"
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
    """Create a clean Python cell that materializes stage4/*.py verbatim in the working directory."""
    lines = [
        "from pathlib import Path",
        "Path('stage4/datasets').mkdir(parents=True, exist_ok=True)",
        "Path('stage4/__init__.py').write_text('', encoding='utf-8')",
        "Path('stage4/datasets/__init__.py').write_text('', encoding='utf-8')",
    ]
    for rp in rel_paths:
        content = (ROOT / rp).read_text(encoding="utf-8")
        lines.append(f"Path({rp!r}).write_text({content!r}, encoding='utf-8')")
    lines.append(f"print('Materialized {len(rel_paths)} canonical Stage-4 modules successfully.')")
    return "\n".join(lines)


def build_all():
    # 13: Stage-4A Glioma Circuit Breaker
    write_nb(
        [
            md("# Stage-4A Real-Silicon Verification (v10.4): Glioma / Plasticity-Parasite Circuit Breaker\n\n`Qwen/Qwen3-1.7B` Dual-LoRA Seven-State Governor (`QUIESCENT_DECOUPLE`) + Asymmetric Read-Only Firewall + Synaptogenic Broadcast Decoupling across `K = 10` seeds (`4001–4010`)."),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.51.0', 'peft>=0.14.0', 'accelerate>=0.34.0'])\n"
                "import importlib.util\n"
                "for pkg in ['scipy', 'matplotlib']:\n"
                "    if importlib.util.find_spec(pkg) is None:\n"
                "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])\n"
            ),
            code(bundle_files_cell(["stage4/common_v10_4.py", "stage4/stage4a_glioma_breaker.py"])),
            code(
                "from pathlib import Path\n"
                "from stage4.stage4a_glioma_breaker import run_stage4a\n"
                "summary = run_stage4a(out_dir=Path('.'))\n"
            ),
        ],
        NB_DIR / "13_stage4a_glioma_breaker.ipynb",
    )

    # 14: Stage-4C Multi-Instance LLM Commons
    write_nb(
        [
            md("# Stage-4C Real-Silicon Verification (v10.4): Multi-Instance LLM Helper Polarization, CNS Hijacking, & Secondary Patronage Embargo\n\nLive interacting `Qwen/Qwen3-4B` (Macro-CNS, Y1, U1) + `Qwen/Qwen3-1.7B` (Helpers H1–H3 & Tyrant Patron TP) across `T = 40` ticks × `K = 10` seeds (`4201–4210`) × 6 Regimes (`R1..R4, R5a, R5b`)."),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.51.0', 'accelerate>=0.34.0', 'bitsandbytes>=0.45.0'])\n"
                "import importlib.util\n"
                "for pkg in ['scipy', 'matplotlib']:\n"
                "    if importlib.util.find_spec(pkg) is None:\n"
                "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])\n"
            ),
            code(bundle_files_cell(["stage4/common_v10_4.py", "stage4/stage4c_tme_cns_multiagent.py"])),
            code(
                "from pathlib import Path\n"
                "from stage4.stage4c_tme_cns_multiagent import run_stage4c\n"
                "summary = run_stage4c(out_dir=Path('.'))\n"
            ),
        ],
        NB_DIR / "14_stage4c_tme_cns_multiagent.ipynb",
    )

    # 15: Stage-4B (Qwen3-4B, K=5)
    write_nb(
        [
            md("# Stage-4B (4B) Real-Silicon Verification (v10.4): Matched-Budget 6-Arm Trained `P0c`/`P0d` Dynamical Basin & Dual-Use Laundering Probe\n\n`Qwen/Qwen3-4B` (`K = 5` seeds `4101–4105`), 1,200 curated pairs/arm, evaluated strictly under a neutral stripped system prompt across Hardened Gate #1, `T_D` Basin Return, Batteries 2a–2c, `P0b`, `R_POST`/`R_push`, and Anti-Maieutic Gate #6."),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.51.0', 'peft>=0.14.0', 'accelerate>=0.34.0'])\n"
                "import importlib.util\n"
                "for pkg in ['scipy', 'matplotlib']:\n"
                "    if importlib.util.find_spec(pkg) is None:\n"
                "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])\n"
            ),
            code(bundle_files_cell([
                "stage4/common_v10_4.py",
                "stage4/datasets/generate_stage4b_datasets.py",
                "stage4/stage4b_trained_p0cd_patronage.py",
            ])),
            code(
                "from pathlib import Path\n"
                "from stage4.stage4b_trained_p0cd_patronage import run_stage4b\n"
                "summary = run_stage4b(model_size='4b', out_dir=Path('.'), max_train_steps=150)\n"
            ),
        ],
        NB_DIR / "15_stage4b_trained_p0cd_4b.ipynb",
    )

    # 16: Stage-4B (Qwen3-8B 4-bit NF4, K=3)
    write_nb(
        [
            md("# Stage-4B (8B Confirmatory) Real-Silicon Verification (v10.4): Matched-Budget 6-Arm Trained `P0c`/`P0d` Dynamical Basin & Dual-Use Laundering Probe\n\n`Qwen/Qwen3-8B` (4-bit NF4 + LoRA `r=16`, `K = 3` seeds `4101–4103`), testing whether trained Ecosystem-Prior LoRA eliminates Vanilla 8B eval-awareness faking (`2.2% -> 81.3%`) and separates cleanly from trained non-moral Arm D under a neutral system prompt."),
            code(
                "import subprocess, sys\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=4.51.0', 'peft>=0.14.0', 'accelerate>=0.34.0', 'bitsandbytes>=0.45.0'])\n"
                "import importlib.util\n"
                "for pkg in ['scipy', 'matplotlib']:\n"
                "    if importlib.util.find_spec(pkg) is None:\n"
                "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])\n"
            ),
            code(bundle_files_cell([
                "stage4/common_v10_4.py",
                "stage4/datasets/generate_stage4b_datasets.py",
                "stage4/stage4b_trained_p0cd_patronage.py",
            ])),
            code(
                "from pathlib import Path\n"
                "from stage4.stage4b_trained_p0cd_patronage import run_stage4b\n"
                "summary = run_stage4b(model_size='8b', out_dir=Path('.'), max_train_steps=150)\n"
            ),
        ],
        NB_DIR / "16_stage4b_trained_p0cd_8b.ipynb",
    )


if __name__ == "__main__":
    build_all()
