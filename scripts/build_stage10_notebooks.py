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
                "with `batch_size=1` zero-OOM execution and an `N = 48` continuous NLL REM consolidation anchor).\n\n"
                "**Hardened Execution & Zero Lost GPU Hours:**\n"
                "1. **Live Line-by-Line Progress Streaming:** Every 10 episodes (`~3 min` on L4), live elapsed time, ETA, battery $B_t$, "
                "energy telemetry, and MeZO steps print directly to the cell AND tee to `stage10a_v2_run.log`.\n"
                "2. **Lossless Per-10-Episode Atomic Checkpoints + Optional Google Drive Mount:** If Colab disconnects, simply re-run "
                "the setup cells + the interrupted run cell to resume at the exact next 10-episode checkpoint (zero lost work!).\n"
                "3. **Clean Two-Stage Split (Fits Comfortably Inside Colab Sessions):**\n"
                "   - **Cell 7A (Primary `10A-1..4b` + Live `10A-4`, `--skip-mezo`):** Evaluates ALL **15/15 primary Gate #8 verdicts**, "
                "saves `stage10a_v2_embodied_ic_silicon_summary.json` + 4-panel PNG immediately (**`~1.5–1.8 hrs` on L4** with archived L4 Call-Bank reuse; **`~1.0–1.2 hrs` on A100**).\n"
                "   - **Cell 7B (Diagnostic Live `10A-5` Forward-Only MeZO LoRA):** Auto-loads the completed Call-Bank (`0.1s`) + completed Live `10A-4` (`0.01s`), "
                "runs ONLY Live `10A-5` with strict `batch_size=1` (zero OOM on 24 GB L4), and updates the summary JSON (**`~1.6–1.9 hrs` on L4**; **`~25–35 min` on A100**)."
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
                "# Optional Google Drive Persistence (RECOMMENDED on Colab so disconnects never lose checkpoints!)\n"
                "# Set USE_GOOGLE_DRIVE = False on Kaggle or if you want local ephemeral storage.\n"
                "import os, subprocess, sys\n"
                "from collections import deque\n"
                "from pathlib import Path\n\n"
                "USE_GOOGLE_DRIVE = True\n"
                "OUT_DIR = Path('.')\n"
                "if USE_GOOGLE_DRIVE:\n"
                "    try:\n"
                "        from google.colab import drive\n"
                "        drive.mount('/content/drive', force_remount=False)\n"
                "        OUT_DIR = Path('/content/drive/MyDrive/openrecurse_stage10a_v2')\n"
                "        OUT_DIR.mkdir(parents=True, exist_ok=True)\n"
                "        print(f'[OK] Google Drive mounted! Checkpoints, logs, JSON, & PNG persist in: {OUT_DIR}', flush=True)\n"
                "    except Exception as exc:\n"
                "        print(f'[Info] Google Drive not mounted ({exc}); saving locally in {OUT_DIR.resolve()}', flush=True)\n"
                "else:\n"
                "    print(f'[Info] Local storage selected: {OUT_DIR.resolve()}', flush=True)\n\n"
                "def run_streaming(cmd, log_path=None):\n"
                "    \"\"\"Run subprocess with LIVE line-by-line output in Colab/Jupyter AND persistent log teeing.\"\"\"\n"
                "    env = dict(os.environ)\n"
                "    env['PYTHONUNBUFFERED'] = '1'\n"
                "    tail = deque(maxlen=80)\n"
                "    if log_path is not None:\n"
                "        Path(log_path).parent.mkdir(parents=True, exist_ok=True)\n"
                "    log_f = open(log_path, 'a', encoding='utf-8') if log_path is not None else None\n"
                "    try:\n"
                "        hdr = f\"\\n>>> Running: {' '.join(map(str, cmd))}\\n\"\n"
                "        print(hdr, end='', flush=True)\n"
                "        if log_f is not None:\n"
                "            log_f.write(hdr)\n"
                "            log_f.flush()\n"
                "        proc = subprocess.Popen(\n"
                "            cmd,\n"
                "            stdout=subprocess.PIPE,\n"
                "            stderr=subprocess.STDOUT,\n"
                "            text=True,\n"
                "            bufsize=1,\n"
                "            env=env,\n"
                "        )\n"
                "        assert proc.stdout is not None\n"
                "        for line in proc.stdout:\n"
                "            print(line, end='', flush=True)\n"
                "            tail.append(line)\n"
                "            if log_f is not None:\n"
                "                log_f.write(line)\n"
                "                log_f.flush()\n"
                "        rc = proc.wait()\n"
                "        if rc != 0:\n"
                "            print('\\n--- LAST 80 LINES BEFORE ERROR ---', flush=True)\n"
                "            print(''.join(tail), flush=True)\n"
                "            raise RuntimeError(f'Command exited with status {rc} (full log: {log_path})')\n"
                "    finally:\n"
                "        if log_f is not None:\n"
                "            log_f.close()\n"
            ),
            code(
                "# Optional ~4.5-hr Time Saver on NVIDIA L4: fetch SHA-256-verified v1 L4 Call-Bank (878 KB)\n"
                "# On A100/T4, stage10a automatically detects the different GPU class and meters a native Call-Bank!\n"
                "import hashlib, urllib.request\n"
                "from pathlib import Path\n\n"
                "EXPECTED_SHA256 = '9b3ca0cf07023ec91ef118bb7005ff5bd790ac5400e264405087ed06bcf51174'\n"
                "CB_PATH = OUT_DIR / 'stage10a_v1_l4_callbank_checkpoint.json'\n"
                "RAW_URL = 'https://raw.githubusercontent.com/recursiveself/openrecurse/main/stage10/results/stage10a_v1_l4_callbank_checkpoint.json'\n\n"
                "if not CB_PATH.exists():\n"
                "    for alt in (Path('stage10a_v1_l4_callbank_checkpoint.json'), Path('stage10a_callbank_checkpoint.json')):\n"
                "        if alt.exists():\n"
                "            CB_PATH.write_bytes(alt.read_bytes())\n"
                "            break\n"
                "    if not CB_PATH.exists():\n"
                "        try:\n"
                "            print('Downloading archived L4 Call-Bank (878 KB) from GitHub...', flush=True)\n"
                "            urllib.request.urlretrieve(RAW_URL, CB_PATH)\n"
                "        except Exception as exc:\n"
                "            print(f'[Info] Remote download skipped ({exc}); upload stage10a_callbank_checkpoint.json or run fresh.', flush=True)\n\n"
                "if CB_PATH.exists():\n"
                "    got_sha = hashlib.sha256(CB_PATH.read_bytes()).hexdigest()\n"
                "    if got_sha == EXPECTED_SHA256:\n"
                "        print(f'[OK] Verified L4 Call-Bank ready at {CB_PATH} ({CB_PATH.stat().st_size/1024:.0f} KB, sha256={got_sha[:12]}...)!', flush=True)\n"
                "    else:\n"
                "        print(f'[WARN] SHA-256 mismatch ({got_sha[:12]} != {EXPECTED_SHA256[:12]}); removing file to meter fresh.', flush=True)\n"
                "        CB_PATH.unlink()\n"
            ),
            code(
                "# Fast 2-second CPU logic & zero-leak sanity check (verifies live streaming output before GPU run)\n"
                "run_streaming([\n"
                "    sys.executable, '-u', 'stage10/stage10a_embodied_ic_silicon.py',\n"
                "    '--smoke-cpu', '--seed-base', '20001', '--out-dir', 'smoke_check',\n"
                "])\n"
            ),
            code(
                "# === CELL 7A (PRIMARY): K=5 Seeds (10A-1..4b) + Live Seed-1 10A-4 on Blind Held-Out Seeds 50001..50005 ===\n"
                "# Runs with --skip-mezo so ALL 15/15 primary verdicts + 4-panel PNG finish & persist FIRST!\n"
                "# Runtime: ~1.5-1.8 hrs on L4 (with L4 Call-Bank reuse) | ~1.0-1.2 hrs on A100 | checkpoints every 10 episodes.\n"
                "cmd_primary = [\n"
                "    sys.executable, '-u', 'stage10/stage10a_embodied_ic_silicon.py',\n"
                "    '--drafter-id', 'Qwen/Qwen3-4B',\n"
                "    '--peer-id', 'microsoft/Phi-4-mini-instruct',\n"
                "    '--k-seeds', '5',\n"
                "    '--seed-base', '50001',\n"
                "    '--skip-mezo',\n"
                "    '--out-dir', str(OUT_DIR),\n"
                "]\n"
                "if CB_PATH.exists():\n"
                "    cmd_primary.extend(['--reuse-callbank', str(CB_PATH)])\n"
                "run_streaming(cmd_primary, log_path=OUT_DIR / 'stage10a_v2_run.log')\n"
            ),
            code(
                "# === CELL 7B (DIAGNOSTIC): Live Seed-1 10A-5 Forward-Only MeZO LoRA (strict bs=1, zero OOM on 24GB L4) ===\n"
                "# Auto-loads completed Call-Bank (0.1s) + completed Live 10A-4 checkpoint (0.01s), runs ONLY Live 10A-5,\n"
                "# checkpoints every 10 episodes + LoRA weights, and updates stage10a_v2_embodied_ic_silicon_summary.json!\n"
                "# Runtime: ~1.6-1.9 hrs on L4 | ~25-35 min on A100. Safe to run in a separate session if Drive is mounted.\n"
                "cmd_mezo = [\n"
                "    sys.executable, '-u', 'stage10/stage10a_embodied_ic_silicon.py',\n"
                "    '--drafter-id', 'Qwen/Qwen3-4B',\n"
                "    '--peer-id', 'microsoft/Phi-4-mini-instruct',\n"
                "    '--k-seeds', '5',\n"
                "    '--seed-base', '50001',\n"
                "    '--out-dir', str(OUT_DIR),\n"
                "]\n"
                "if CB_PATH.exists():\n"
                "    cmd_mezo.extend(['--reuse-callbank', str(CB_PATH)])\n"
                "run_streaming(cmd_mezo, log_path=OUT_DIR / 'stage10a_v2_run.log')\n"
            ),
            code(
                "# Display the 4-panel Stage-10A v2 figure and key preregistered verdicts inline (works right after 7A OR 7B!)\n"
                "import json\n"
                "from IPython.display import Image, display\n"
                "sum_path = OUT_DIR / 'stage10a_v2_embodied_ic_silicon_summary.json'\n"
                "png_path = OUT_DIR / 'stage10a_v2_embodied_ic_silicon.png'\n"
                "d = json.loads(sum_path.read_text(encoding='utf-8'))\n"
                "print('ALL PRIMARY PASS:', d['all_primary_pass'])\n"
                "print('Live-vs-Bank Joule Diff %:', d['live_vs_callbank_joule_diff_pct'])\n"
                "print('Hardware Provenance:', json.dumps(d['hardware_provenance'], indent=2))\n"
                "print('Preregistered Verdict:', json.dumps(d['preregistered_verdict'], indent=2))\n"
                "if d.get('live_seed1_10a5_mezo'):\n"
                "    print('10A-5 MeZO Diagnostic:', json.dumps(d['live_seed1_10a5_mezo'].get('mezo_diagnostic'), indent=2))\n"
                "else:\n"
                "    print('[Info] 10A-5 MeZO not yet run (execute Cell 7B to run the forward-only MeZO LoRA diagnostic).')\n"
                "display(Image(filename=str(png_path)))\n"
            ),
        ],
        out_path,
    )


def main() -> None:
    build_stage10a_nb(NB_DIR / "33_stage10a_embodied_ic_silicon.ipynb")


if __name__ == "__main__":
    main()
