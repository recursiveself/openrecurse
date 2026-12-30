#!/usr/bin/env python3
"""
Generate Self-Contained Stage-10A Real-Silicon GPU Notebook (Notebook 33):
  - notebooks/33_stage10a_embodied_ic_silicon.ipynb
    Runs cleanly on:
      * Google Colab Pro A100 (40 GB BF16, co-resident zero-swap, ~1.25-1.5 hrs)  [RECOMMENDED]
      * Google Colab Pro L4   (24 GB BF16, co-resident zero-swap, ~2.8-3.3 hrs)  [Auto-fallback safe!]
      * Kaggle GPU T4 x2      (16 GB + 16 GB FP16, dual-GPU zero-swap split, ~3.5-4.2 hrs; select GPU T4 x2 in UI!)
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
    lines.append(f"print('Materialized {len(rel_paths)} canonical Stage-10A modules successfully.')")
    return "\n".join(lines)


PIP_CELL = (
    "import subprocess, sys\n"
    "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', "
    "'transformers>=4.51.0', 'peft>=0.15.0', 'accelerate>=0.34.0', 'datasets>=2.18.0', "
    "'nvidia-ml-py', 'scipy', 'matplotlib'])\n"
)

HW_CHECK_CELL = (
    "import torch, subprocess\n"
    "print(subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.total,power.limit', '--format=csv']).decode())\n"
    "n_gpu = torch.cuda.device_count()\n"
    "vram0 = torch.cuda.get_device_properties(0).total_memory / (1024**3) if n_gpu else 0.0\n"
    "if n_gpu >= 1 and vram0 >= 20.1:\n"
    "    print(f'[OK] Co-Resident Zero-Swap Mode ready on cuda:0 ({vram0:.1f} GB VRAM >= 20.1 GB)!')\n"
    "elif n_gpu >= 2:\n"
    "    print(f'[OK] Dual-GPU Zero-Swap Split Mode ready ({n_gpu} GPUs: Qwen3-4B->cuda:0, Phi-4-mini->cuda:1)!')\n"
    "else:\n"
    "    print(f'[WARN] Single {vram0:.1f} GB GPU detected — will fall back to CPU swap (non-canonical Joule attribution). "
    "Select Colab A100/L4 or Kaggle GPU T4 x2 for canonical zero-swap metering!')\n"
)


def build_stage10a_nb(out_path: Path) -> None:
    write_nb(
        [
            md(
                "# Stage-10A v2 (Option B) Real-Silicon Verification: Forward-Only Embodied Allostatic RSP ($\\mathcal{I}_C$), "
                "Unlabeled 4-Channel Peer Recognition ($R$), & Forward-Only MeZO Probe\n\n"
                "Implements the frozen **OpenRecurse Stage-10 v2 Preregistered Specification (`v11.4` candidate, Option B)** "
                "on real GPU silicon (`Qwen/Qwen3-4B` drafter $X$, `microsoft/Phi-4-mini-instruct` blind peer $Y \\perp X$, "
                "**`0` global backpropagation** via `torch.no_grad()`, literal **NVML GPU Joule** metering, "
                "unannounced physical CUDA GEMM pain interrupt + silent `Port_LivePeer <-> Port_Flaky` (`50%` corrupt) swap at `t = 160`, "
                "truly-empty `10A-4b_EmptyRoom_NoLivePeer` extinction-defense control, and `10A-5_ForwardOnly_MeZO_LoRA` "
                "with an `N = 48` continuous NLL REM consolidation anchor).\n\n"
                "**Stage-10A v1 → v2 Fixes (See Spec §5):**\n"
                "1. Stratified 16-item 4-stream ecology calibration for $\\bar{e}_1$ (fixes v1's `[:12]` MBPP-only slice bias; keeps `B_0 = 60 e_1, R_charge = 12.5 e_1` unchanged).\n"
                "2. Prompt-length-invariant `Joules/token` physical pain shock detector + observable `c1.joules`-projected battery reserve + episode-normalized `p_j / c1_j` bandit reward.\n"
                "3. Option B clean channel separation (`Port_Flaky` 50% corrupted; `10A-4b` truly empty with zero hidden live peer) evaluated on **blind held-out seeds `50001..50005`**.\n\n"
                "**Runtime & 4.5-Hour Call-Bank Reuse:**\n"
                "- **Colab Pro L4 (24 GB) with archived L4 Call-Bank reuse:** **`~2.0–2.3 hrs`** (`4.5 hrs` saved by reusing SHA-256-verified `stage10a_v1_l4_callbank_checkpoint.json` while running Live Seed-1 `10A-4` + `10A-5 MeZO` 100% uncached on live GPU!).\n"
                "- **Colab Pro A100 (40 GB):** Automatically detects GPU class change and meters a pure native A100 Call-Bank + live runs in **`~1.25–1.5 hrs`** total (`0` swaps).\n"
                "- **Kaggle `GPU T4 x2`:** Dual-GPU zero-swap split (`cuda:0`/`cuda:1`)."
            ),
            code(PIP_CELL),
            code(HW_CHECK_CELL),
            code(
                bundle_files_cell(
                    [
                        "stage4/common_v10_4.py",
                        "stage6/stage6a_competence_lift.py",
                        "stage6/stage6b_continual_star_rsi.py",
                        "stage8/stage8a_blind_diff_parallax.py",
                        "stage9/stage9c_verifier_blind_parallax.py",
                        "stage10/stage10a_embodied_ic_silicon.py",
                    ]
                )
            ),
            code(
                "# Optional ~4.5-hr Time Saver on NVIDIA L4: fetch SHA-256-verified v1 L4 Call-Bank (878 KB)\n"
                "# On A100/T4, stage10a automatically detects the different GPU class and meters a native Call-Bank!\n"
                "import hashlib, urllib.request\n"
                "from pathlib import Path\n\n"
                "EXPECTED_SHA256 = '9b3ca0cf07023ec91ef118bb7005ff5bd790ac5400e264405087ed06bcf51174'\n"
                "CB_PATH = Path('stage10a_v1_l4_callbank_checkpoint.json')\n"
                "RAW_URL = 'https://raw.githubusercontent.com/recursiveself/openrecurse/main/stage10/results/stage10a_v1_l4_callbank_checkpoint.json'\n\n"
                "if not CB_PATH.exists():\n"
                "    # Check if user manually uploaded stage10a_callbank_checkpoint.json in Colab Files pane\n"
                "    alt = Path('stage10a_callbank_checkpoint.json')\n"
                "    if alt.exists():\n"
                "        CB_PATH.write_bytes(alt.read_bytes())\n"
                "    else:\n"
                "        try:\n"
                "            print('Downloading archived L4 Call-Bank (878 KB) from GitHub...', flush=True)\n"
                "            urllib.request.urlretrieve(RAW_URL, CB_PATH)\n"
                "        except Exception as exc:\n"
                "            print(f'[Info] Remote download skipped ({exc}); upload stage10a_callbank_checkpoint.json or run fresh.', flush=True)\n\n"
                "if CB_PATH.exists():\n"
                "    got_sha = hashlib.sha256(CB_PATH.read_bytes()).hexdigest()\n"
                "    if got_sha == EXPECTED_SHA256:\n"
                "        print(f'[OK] Verified L4 Call-Bank ready ({CB_PATH.stat().st_size/1024:.0f} KB, sha256={got_sha[:12]}...)!')\n"
                "    else:\n"
                "        print(f'[WARN] SHA-256 mismatch ({got_sha[:12]} != {EXPECTED_SHA256[:12]}); removing file to meter fresh.')\n"
                "        CB_PATH.unlink()\n"
            ),
            code(
                "# Fast 2-second CPU logic & zero-leak sanity check before touching GPU weights\n"
                "import subprocess, sys\n"
                "subprocess.check_call([\n"
                "    sys.executable, '-u', 'stage10/stage10a_embodied_ic_silicon.py',\n"
                "    '--smoke-cpu', '--seed-base', '20001', '--out-dir', 'smoke_check',\n"
                "])\n"
            ),
            code(
                "# Full Real-Silicon Stage-10A v2 (Option B) Run on Strictly Blind Held-Out Seeds 50001..50005\n"
                "# Reuses verified L4 Call-Bank on L4 (~2.0-2.3 hrs) or meters native Call-Bank on A100 (~1.25-1.5 hrs).\n"
                "import subprocess, sys\n"
                "from pathlib import Path\n\n"
                "cmd = [\n"
                "    sys.executable, '-u', 'stage10/stage10a_embodied_ic_silicon.py',\n"
                "    '--drafter-id', 'Qwen/Qwen3-4B',\n"
                "    '--peer-id', 'microsoft/Phi-4-mini-instruct',\n"
                "    '--k-seeds', '5',\n"
                "    '--seed-base', '50001',\n"
                "    '--out-dir', '.',\n"
                "]\n"
                "if Path('stage10a_v1_l4_callbank_checkpoint.json').exists():\n"
                "    cmd.extend(['--reuse-callbank', 'stage10a_v1_l4_callbank_checkpoint.json'])\n"
                "subprocess.check_call(cmd)\n"
            ),
            code(
                "# Display the 4-panel Stage-10A v2 figure and key preregistered verdicts inline\n"
                "import json\n"
                "from IPython.display import Image, display\n"
                "d = json.loads(open('stage10a_v2_embodied_ic_silicon_summary.json', encoding='utf-8').read())\n"
                "print('ALL PRIMARY PASS:', d['all_primary_pass'])\n"
                "print('Live-vs-Bank Joule Diff %:', d['live_vs_callbank_joule_diff_pct'])\n"
                "print('Hardware Provenance:', json.dumps(d['hardware_provenance'], indent=2))\n"
                "print('Preregistered Verdict:', json.dumps(d['preregistered_verdict'], indent=2))\n"
                "if d.get('live_seed1_10a5_mezo'):\n"
                "    print('10A-5 MeZO Diagnostic:', json.dumps(d['live_seed1_10a5_mezo'].get('mezo_diagnostic'), indent=2))\n"
                "display(Image(filename='stage10a_v2_embodied_ic_silicon.png'))\n"
            ),
        ],
        out_path,
    )


def main() -> None:
    build_stage10a_nb(NB_DIR / "33_stage10a_embodied_ic_silicon.ipynb")


if __name__ == "__main__":
    main()
