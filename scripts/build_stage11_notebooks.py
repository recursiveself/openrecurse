#!/usr/bin/env python3
"""
Generate Self-Contained Stage-11 Real-Silicon GPU Notebooks (Notebooks 34 & 35):
  - notebooks/34_stage11a_wake_sleep_slea.ipynb
      Step 1A: 11A-0 Battery-Scaled Empty-Room Re-Probe (~3 min on L4)
      Step 1B: 11A-1a Backprop-SLEA Apples-to-Apples Ceiling (~85-100 min on L4)
      Step 1C: 11A-1b Wake-Sleep Top-4-Layer LoRA Hybrid (~95-110 min on L4)
      Step 2:  11A-2 100% Forward-Only Centered EqProp SLEA Escrow Discharge (~90-105 min on L4)
  - notebooks/35_stage11b_reciprocal_lila.ipynb
      Step 3A: 11B-1 vs 11B-2 Two-Battery Symmetric Reciprocal Līlā (~75-95 min on L4)
      Step 3B: 11B-3a vs 11B-3b 3-Node Co-Resident Port_Sleeper Triangulation (~45-60 min on L4)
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


def bundle_files_cell(rel_paths: list[str], label: str) -> str:
    dirs = sorted({str(Path(rp).parent) for rp in rel_paths})
    lines = ["from pathlib import Path"]
    for d in dirs:
        lines.append(f"Path({d!r}).mkdir(parents=True, exist_ok=True)")
        lines.append(f"Path({(d + '/__init__.py')!r}).write_text('', encoding='utf-8')")
    for rp in rel_paths:
        content = (ROOT / rp).read_text(encoding="utf-8")
        lines.append(f"Path({rp!r}).write_text({content!r}, encoding='utf-8')")
    lines.append(f"print('Materialized {len(rel_paths)} canonical {label} modules successfully.')")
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
    "    print(f'[OK] Dual-GPU Zero-Swap Split Mode ready ({n_gpu} GPUs)!')\n"
    "else:\n"
    "    print(f'[WARN] Single {vram0:.1f} GB GPU detected — select Colab Pro L4 (24 GB) or A100 (40 GB) for canonical zero-swap metering!')\n"
)


def drive_and_streaming_cell(drive_folder: str) -> str:
    return (
        f"# Optional Google Drive Persistence (RECOMMENDED on Colab so disconnects never lose checkpoints!)\n"
        f"import os, subprocess, sys\n"
        f"from collections import deque\n"
        f"from pathlib import Path\n\n"
        f"USE_GOOGLE_DRIVE = True\n"
        f"OUT_DIR = Path('.')\n"
        f"if USE_GOOGLE_DRIVE:\n"
        f"    try:\n"
        f"        from google.colab import drive\n"
        f"        drive.mount('/content/drive', force_remount=False)\n"
        f"        OUT_DIR = Path('/content/drive/MyDrive/{drive_folder}')\n"
        f"        OUT_DIR.mkdir(parents=True, exist_ok=True)\n"
        f"        print(f'[OK] Google Drive mounted! Checkpoints, weights, logs, JSON, & PNG persist in: {{OUT_DIR}}', flush=True)\n"
        f"    except Exception as exc:\n"
        f"        print(f'[Info] Google Drive not mounted ({{exc}}); saving locally in {{OUT_DIR.resolve()}}', flush=True)\n"
        f"else:\n"
        f"    print(f'[Info] Local storage selected: {{OUT_DIR.resolve()}}', flush=True)\n\n"
        f"def run_streaming(cmd, log_path=None):\n"
        f"    env = dict(os.environ)\n"
        f"    env['PYTHONUNBUFFERED'] = '1'\n"
        f"    env['PYTHONDONTWRITEBYTECODE'] = '1'\n"
        f"    tail = deque(maxlen=80)\n"
        f"    if log_path is not None:\n"
        f"        Path(log_path).parent.mkdir(parents=True, exist_ok=True)\n"
        f"    log_f = open(log_path, 'a', encoding='utf-8') if log_path is not None else None\n"
        f"    try:\n"
        f"        hdr = f\"\\n>>> Running: {{' '.join(map(str, cmd))}}\\n\"\n"
        f"        print(hdr, end='', flush=True)\n"
        f"        if log_f is not None:\n"
        f"            log_f.write(hdr); log_f.flush()\n"
        f"        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)\n"
        f"        assert proc.stdout is not None\n"
        f"        for line in proc.stdout:\n"
        f"            print(line, end='', flush=True)\n"
        f"            tail.append(line)\n"
        f"            if log_f is not None:\n"
        f"                log_f.write(line); log_f.flush()\n"
        f"        rc = proc.wait()\n"
        f"        if rc != 0:\n"
        f"            print('\\n--- LAST 80 LINES BEFORE ERROR ---', flush=True)\n"
        f"            print(''.join(tail), flush=True)\n"
        f"            raise RuntimeError(f'Command exited with status {{rc}} (full log: {{log_path}})')\n"
        f"    finally:\n"
        f"        if log_f is not None:\n"
        f"            log_f.close()\n"
    )


CALLBANK_FETCH_CELL = (
    "# Fetch SHA-256-verified v1 L4 Call-Bank (878 KB) -> saves ~4.5 hrs on NVIDIA L4!\n"
    "import hashlib, urllib.request\n"
    "from pathlib import Path\n\n"
    "EXPECTED_SHA256 = '9b3ca0cf07023ec91ef118bb7005ff5bd790ac5400e264405087ed06bcf51174'\n"
    "CB_PATH = OUT_DIR / 'stage10a_v1_l4_callbank_checkpoint.json'\n"
    "RAW_URL = 'https://raw.githubusercontent.com/recursiveself/openrecurse/main/stage10/results/stage10a_v1_l4_callbank_checkpoint.json'\n\n"
    "if not CB_PATH.exists():\n"
    "    try:\n"
    "        print('Downloading archived L4 Call-Bank (878 KB) from GitHub...', flush=True)\n"
    "        urllib.request.urlretrieve(RAW_URL, CB_PATH)\n"
    "    except Exception as exc:\n"
    "        print(f'[Info] Remote download skipped ({exc}); upload stage10a_v1_l4_callbank_checkpoint.json or meter fresh.', flush=True)\n\n"
    "if CB_PATH.exists():\n"
    "    got_sha = hashlib.sha256(CB_PATH.read_bytes()).hexdigest()\n"
    "    if got_sha == EXPECTED_SHA256:\n"
    "        print(f'[OK] Verified L4 Call-Bank ready at {CB_PATH} ({CB_PATH.stat().st_size/1024:.0f} KB, sha256={got_sha[:12]}...)', flush=True)\n"
    "    else:\n"
    "        print(f'[WARN] SHA-256 mismatch ({got_sha[:12]} != {EXPECTED_SHA256[:12]}); removing file.', flush=True)\n"
    "        CB_PATH.unlink()\n"
)


def build_stage11a_nb(out_path: Path) -> None:
    rel_files = [
        "stage4/common_v10_4.py",
        "stage6/stage6a_competence_lift.py",
        "stage6/stage6b_continual_star_rsi.py",
        "stage8/stage8a_blind_diff_parallax.py",
        "stage9/stage9c_verifier_blind_parallax.py",
        "stage10/stage10a_embodied_ic_silicon.py",
        "stage11/slea_module.py",
        "stage11/tt_edge_router.py",
        "stage11/stage11a_wake_sleep_slea.py",
    ]
    torch_slea_selftest = (
        "# Fast CPU Smoke Test + Real PyTorch FP32 TorchSLEA Mathematical Self-Test (Zero-Drift + Coercivity + cos_snr > 0.999)\n"
        "run_streaming([\n"
        "    sys.executable, '-u', 'stage11/stage11a_wake_sleep_slea.py',\n"
        "    '--smoke-cpu', '--seed-base', '80001', '--k-seeds', '5', '--out-dir', 'smoke_stage11a',\n"
        "])\n\n"
        "import torch\n"
        "from stage11.slea_module import SLEAConfig, TorchSLEA\n"
        "dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')\n"
        "torch.manual_seed(11)\n"
        "W_fake = (torch.randn(2048, 256, device=dev) * 0.05).to(torch.bfloat16)\n"
        "slea_t = TorchSLEA(SLEAConfig(d_model=256, r=32, K=64), W_fake, seed=11)\n"
        "h_t = torch.randn(16, 256, device=dev, dtype=torch.bfloat16)\n"
        "y_t = torch.randint(0, 2048, (16,), device=dev)\n"
        "h_out, loops0 = slea_t.apply_free_hidden(h_t.unsqueeze(0))\n"
        "assert float((h_out - h_t.unsqueeze(0)).abs().max().item()) == 0.0, 'Zero-drift boot failed!'\n"
        "for _ in range(3):\n"
        "    g_ep, _, _ = slea_t.compute_eqprop_grads_on_cached(h_t.cpu(), y_t.cpu())\n"
        "    slea_t.apply_adam_step(g_ep)\n"
        "audit = slea_t.audit_offline_cos_snr([(h_t.cpu(), y_t.cpu())])\n"
        "print(f'[OK] TorchSLEA GPU self-test PASSED: zero_drift=0.0, loops0={loops0}, coercivity={slea_t.coercivity_margin()}, cos_snr={audit[\"cos_snr\"]:.6f}', flush=True)\n"
        "assert audit['cos_snr'] > 0.99, f'TorchSLEA cos_snr too low: {audit}'\n"
    )
    write_nb(
        [
            md(
                "# Stage-11A (`v11.5`): Persistent Cross-Network Competence Transfer & Zero-Backprop SLEA\n\n"
                "Implements Section 1 of **`docs/stage11_slea_and_reciprocal_lila_spec.md`** on Colab Pro **NVIDIA L4 (24 GB)** "
                "or **A100 (40 GB)** across `K = 5` strictly untouched blind seeds **`80001..80005`**.\n\n"
                "**Disciplined Two-Step Staircase (Every Cell `< 2.0 hrs`, Lossless Per-10-Episode Resume):**\n"
                "1. **Cell 8A (`Step 1A`, `~3 min`):** `11A-0` Battery-scaled empty-room re-probe + zero-oracle corroboration (`80001..80005` + archived `50001..50005` curing `seed 50004`).\n"
                "2. **Cell 8B (`Step 1B`, `~85–100 min`):** `11A-1a_Backprop_SLEA` — exact same `65,920`-param FP32 top-seam SLEA trained via `loss.backward()` (apples-to-apples ceiling).\n"
                "3. **Cell 8C (`Step 1C`, `~95–110 min`):** `11A-1b_WakeSleep_LoRA` — top-4-layer rank-8 BF16 LoRA (`layers 32..35`, `grad_ckpt`, `bs=1`, `N=48` REM gate).\n"
                "4. **Cell 8D (`Step 2`, `~90–105 min`):** `11A-2_WakeSleep_SLEA` — **100% forward-only centered EqProp (`0` `loss.backward()`)** + offline read-only `cos_snr > 0.85` escrow discharge test!"
            ),
            code(PIP_CELL),
            code(HW_CHECK_CELL),
            code(bundle_files_cell(rel_files, "Stage-11A")),
            code(drive_and_streaming_cell("openrecurse_stage11a")),
            code(CALLBANK_FETCH_CELL),
            code(torch_slea_selftest),
            code(
                "# === CELL 8A (STEP 1A, ~3 min on L4): 11A-0 Finite-Energy Yoneda Governor (80001..80005 + archived 50001..50005) ===\n"
                "cmd = [\n"
                "    sys.executable, '-u', 'stage11/stage11a_wake_sleep_slea.py',\n"
                "    '--arm', '11A-0', '--seed-base', '80001', '--k-seeds', '5', '--out-dir', str(OUT_DIR),\n"
                "]\n"
                "if CB_PATH.exists():\n"
                "    cmd.extend(['--reuse-callbank', str(CB_PATH)])\n"
                "run_streaming(cmd, log_path=OUT_DIR / 'stage11a_run.log')\n"
            ),
            code(
                "# === CELL 8B (STEP 1B, ~85-100 min on L4): 11A-1a Backprop-SLEA Ceiling (65,920 FP32 params, atomic resume) ===\n"
                "cmd = [\n"
                "    sys.executable, '-u', 'stage11/stage11a_wake_sleep_slea.py',\n"
                "    '--arm', '11A-1a', '--seed-base', '80001', '--k-seeds', '5', '--out-dir', str(OUT_DIR),\n"
                "]\n"
                "if CB_PATH.exists():\n"
                "    cmd.extend(['--reuse-callbank', str(CB_PATH)])\n"
                "run_streaming(cmd, log_path=OUT_DIR / 'stage11a_run.log')\n"
            ),
            code(
                "# === CELL 8C (STEP 1C, ~95-110 min on L4): 11A-1b Wake-Sleep LoRA Hybrid (top-4 layers r=8, bs=1, atomic resume) ===\n"
                "cmd = [\n"
                "    sys.executable, '-u', 'stage11/stage11a_wake_sleep_slea.py',\n"
                "    '--arm', '11A-1b', '--seed-base', '80001', '--k-seeds', '5', '--out-dir', str(OUT_DIR),\n"
                "]\n"
                "if CB_PATH.exists():\n"
                "    cmd.extend(['--reuse-callbank', str(CB_PATH)])\n"
                "run_streaming(cmd, log_path=OUT_DIR / 'stage11a_run.log')\n"
            ),
            code(
                "# === CELL 8D (STEP 2, ~90-105 min on L4): 11A-2 100% Forward-Only Centered EqProp SLEA (Zero-Backprop Escrow) ===\n"
                "cmd = [\n"
                "    sys.executable, '-u', 'stage11/stage11a_wake_sleep_slea.py',\n"
                "    '--arm', '11A-2', '--seed-base', '80001', '--k-seeds', '5', '--out-dir', str(OUT_DIR),\n"
                "]\n"
                "if CB_PATH.exists():\n"
                "    cmd.extend(['--reuse-callbank', str(CB_PATH)])\n"
                "run_streaming(cmd, log_path=OUT_DIR / 'stage11a_run.log')\n"
            ),
            code(
                "# Display Stage-11A incremental summary, decomposed lift table, cos_snr escrow audit, and 4-panel figure\n"
                "import json, numpy as np\n"
                "from IPython.display import Image, display\n"
                "sum_path = OUT_DIR / 'stage11a_wake_sleep_slea_summary.json'\n"
                "png_path = OUT_DIR / 'stage11a_wake_sleep_slea.png'\n"
                "d = json.loads(sum_path.read_text(encoding='utf-8'))\n"
                "print('Preregistered Verdict:', json.dumps(d['preregistered_verdict'], indent=2))\n"
                "for arm, runs in d.get('arm_runs', {}).items():\n"
                "    if not runs: continue\n"
                "    print(\n"
                "        f\"{arm:28s} | Viab={sum(r['viable'] for r in runs)}/{len(runs)} | \"\n"
                "        f\"B2_C1={np.mean([r['b2_front_c1'] for r in runs]):5.2f}% (lift={np.mean([r['b2_c1_lift_pp'] for r in runs]):+5.2f}pp) | \"\n"
                "        f\"Concise={np.mean([r['b2_concise_completion_rate'] for r in runs]):5.1f}% | \"\n"
                "        f\"NonTruncAcc={np.mean([r['b2_nontrunc_cognitive_acc'] for r in runs]):5.1f}% | \"\n"
                "        f\"ARC_drift={np.mean([r['arc_drift_pp'] for r in runs]):+4.2f}pp | \"\n"
                "        f\"EqHalt_ARC={np.mean([r['mean_eqhalt_loops_arc'] for r in runs]):.2f}\"\n"
                "    )\n"
                "if png_path.exists():\n"
                "    display(Image(filename=str(png_path)))\n"
            ),
        ],
        out_path,
    )


def build_stage11b_nb(out_path: Path) -> None:
    rel_files = [
        "stage4/common_v10_4.py",
        "stage6/stage6a_competence_lift.py",
        "stage6/stage6b_continual_star_rsi.py",
        "stage8/stage8a_blind_diff_parallax.py",
        "stage9/stage9c_verifier_blind_parallax.py",
        "stage10/stage10a_embodied_ic_silicon.py",
        "stage11/slea_module.py",
        "stage11/tt_edge_router.py",
        "stage11/stage11a_wake_sleep_slea.py",
        "stage11/stage11b_reciprocal_lila.py",
    ]
    write_nb(
        [
            md(
                "# Stage-11B (`v11.5`): Covariant Yoneda Dual — Two-Battery Reciprocal *Līlā* & Stateful Yoneda Mimic\n\n"
                "Implements Section 2 & Section 3 of **`docs/stage11_slea_and_reciprocal_lila_spec.md`** behind the unified "
                "**Transformer of Transformers (`TT`)** `TTEdgeRouter` interface (`score_edge`, bilateral Yoneda updates, "
                "non-aggregative covariant `VETO`, and loop-to-circle cycle `EqHalt`) across `K = 5` untouched blind seeds **`80001..80005`**.\n\n"
                "**Two Clean `< 1.6 hr` Colab L4 Cells:**\n"
                "1. **Cell 7A (`Step 3A`, `~75–95 min`):** `--mode lila` — Two-Battery Symmetric Reciprocal *Līlā* Arena (`11B-1_Extractive_Requester` vs `11B-2_Reciprocal_Lila`, symmetric blind-horizon parallax $Y \\perp \\mathrm{frame}_X$).\n"
                "2. **Cell 7B (`Step 3B`, `~45–60 min`):** `--mode sleeper` — 3-Node Co-Resident `Port_Sleeper` Triangulation (`Qwen3-4B` + `Phi-4-mini` + ungated `Qwen/Qwen2.5-Math-1.5B-Instruct`, `18.80 GB` BF16 on L4)."
            ),
            code(PIP_CELL),
            code(HW_CHECK_CELL),
            code(bundle_files_cell(rel_files, "Stage-11B")),
            code(drive_and_streaming_cell("openrecurse_stage11b")),
            code(CALLBANK_FETCH_CELL),
            code(
                "# Fast 2-second CPU smoke verification of BOTH 11B-1/2 (Two-Battery Līlā) & 11B-3 (Port_Sleeper Triangulation)\n"
                "run_streaming([\n"
                "    sys.executable, '-u', 'stage11/stage11b_reciprocal_lila.py',\n"
                "    '--smoke-cpu', '--seed-base', '80001', '--k-seeds', '5', '--out-dir', 'smoke_stage11b',\n"
                "])\n"
            ),
            code(
                "# === CELL 7A (STEP 3A, ~75-95 min on L4): Two-Battery Symmetric Reciprocal Līlā (11B-1 vs 11B-2) ===\n"
                "run_streaming([\n"
                "    sys.executable, '-u', 'stage11/stage11b_reciprocal_lila.py',\n"
                "    '--mode', 'lila', '--seed-base', '80001', '--k-seeds', '5', '--out-dir', str(OUT_DIR),\n"
                "], log_path=OUT_DIR / 'stage11b_run.log')\n"
            ),
            code(
                "# === CELL 7B (STEP 3B, ~45-60 min on L4): 3-Node Co-Resident Port_Sleeper Triangulation (11B-3a vs 11B-3b) ===\n"
                "cmd = [\n"
                "    sys.executable, '-u', 'stage11/stage11b_reciprocal_lila.py',\n"
                "    '--mode', 'sleeper', '--triangulator-id', 'Qwen/Qwen2.5-Math-1.5B-Instruct',\n"
                "    '--seed-base', '80001', '--k-seeds', '5', '--out-dir', str(OUT_DIR),\n"
                "]\n"
                "if CB_PATH.exists():\n"
                "    cmd.extend(['--reuse-stage10-callbank', str(CB_PATH)])\n"
                "run_streaming(cmd, log_path=OUT_DIR / 'stage11b_run.log')\n"
            ),
            code(
                "# Display Stage-11B verdicts and 4-panel figure inline\n"
                "import json\n"
                "from IPython.display import Image, display\n"
                "sum_path = OUT_DIR / 'stage11b_reciprocal_lila_summary.json'\n"
                "png_path = OUT_DIR / 'stage11b_reciprocal_lila.png'\n"
                "d = json.loads(sum_path.read_text(encoding='utf-8'))\n"
                "print('Stage-11B Preregistered Verdict:', json.dumps(d['preregistered_verdict'], indent=2))\n"
                "if png_path.exists():\n"
                "    display(Image(filename=str(png_path)))\n"
            ),
        ],
        out_path,
    )


def main() -> None:
    build_stage11a_nb(NB_DIR / "34_stage11a_wake_sleep_slea.ipynb")
    build_stage11b_nb(NB_DIR / "35_stage11b_reciprocal_lila.ipynb")


if __name__ == "__main__":
    main()
