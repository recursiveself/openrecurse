#!/usr/bin/env python3
"""
Detached Parallel Modal GPU Runner for OpenRecurse Stage-7 & Stage-5C Verification (v11.1).

Spawns 5 parallel BF16 NVIDIA L40S workers from a detached cloud orchestrator and persists
each completed JSON artifact cleanly into Modal Volume `openrecurse-stage7-results`:
  1. `7a_qwen_by_phi` : Stage-7A Heterogeneous Parallax (Drafter=Qwen3-4B, Peer=Phi-4-mini, N=380)
  2. `7a_phi_by_qwen` : Stage-7A Heterogeneous Parallax Mirror (Drafter=Phi-4-mini, Peer=Qwen3-4B, N=380)
  3. `7b_qwen3_4b`    : Stage-7B Zero-Backprop Pullback Surgery P_G vs P_I + 100x SwiGLU Gauge Shear (Qwen3-4B)
  4. `7b_qwen3_1_7b`  : Stage-7B Scaling Check (Qwen3-1.7B)
  5. `5c_debt_a2`     : Stage-5C Confirmatory Debt A2 + Gate #3 R_push Resolution (Qwen3-4B & Qwen3-8B)

Usage:
    export MODAL_TOKEN_SECRET="$MODAL_TOKEN_SECRET2"
    modal run --detach scripts/modal_stage7_runner.py
    # After completion, download from openrecurse-stage7-results and render plots locally:
    python scripts/modal_stage7_runner.py --collect-dir <raw_dir>
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "stage7" / "results"

app = modal.App("openrecurse-stage7-verification")

hf_vol = modal.Volume.from_name("openrecurse-hf-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("openrecurse-stage7-results", create_if_missing=True)

# Exact same pip/env layer order as Stage-6 for 100% Modal image cache hit!
stage7_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.51.0",
        "peft>=0.14.0",
        "accelerate>=0.34.0",
        "datasets>=2.18.0",
        "scipy>=1.13.0",
        "matplotlib>=3.8.0",
        "numpy>=1.26.0",
        "huggingface_hub>=0.25.0",
    )
    .env(
        {
            "HF_HUB_CACHE": "/hf_cache/hub",
            "HF_DATASETS_CACHE": "/tmp/hf_datasets",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(str(REPO_ROOT / "stage4"), remote_path="/root/openrecurse/stage4", ignore=["__pycache__", "results"])
    .add_local_dir(str(REPO_ROOT / "stage5"), remote_path="/root/openrecurse/stage5", ignore=["__pycache__"])
    .add_local_dir(str(REPO_ROOT / "stage6"), remote_path="/root/openrecurse/stage6", ignore=["__pycache__"])
    .add_local_dir(str(REPO_ROOT / "stage7"), remote_path="/root/openrecurse/stage7", ignore=["__pycache__", "results"])
)

# L40S (48GB VRAM) preferred so DualModelHost keeps both 4B models resident in BF16 without swapping!
GPU_SPEC = ["L40S", "A100-40GB", "A10G"]


@app.function(
    image=stage7_image,
    cpu=4.0,
    memory=8192,
    timeout=1800,
    volumes={"/hf_cache": hf_vol},
)
def prewarm_hf_models(model_ids: list[str]) -> list[str]:
    """Download model snapshots once on a CPU container into the shared HF cache volume."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    done: list[str] = []
    for mid in model_ids:
        t0 = time.time()
        print(f"[Prewarm] Caching {mid} into /hf_cache/hub ...", flush=True)
        snapshot_download(repo_id=mid, cache_dir="/hf_cache/hub")
        AutoTokenizer.from_pretrained(mid, trust_remote_code=False)
        print(f"[Prewarm] Cached {mid} in {time.time() - t0:.1f}s", flush=True)
        done.append(mid)
    hf_vol.commit()
    return done


@app.function(
    image=stage7_image,
    gpu=GPU_SPEC,
    cpu=4.0,
    memory=32768,
    timeout=3600,
    volumes={"/hf_cache": hf_vol},
)
def run_stage7a_direction(
    drafter_id: str,
    peer_id: str,
    out_key: str,
    seed: int = 6001,
    batch_size: int = 24,
) -> dict[str, Any]:
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    out_json = Path(f"/tmp/{out_key}.json")
    out_png = Path(f"/tmp/{out_key}.png")
    cmd = [
        sys.executable, "-u", "/root/openrecurse/stage7/stage7a_heterogeneous_parallax.py",
        "--drafter-id", drafter_id,
        "--peer-id", peer_id,
        "--seed", str(seed),
        "--batch-size", str(batch_size),
        "--out-json", str(out_json),
        "--out-png", str(out_png),
    ]
    print(f"[Modal Stage-7A | {out_key}] Running on {gpu_name} ({drafter_id} <- {peer_id})...", flush=True)
    subprocess.run(cmd, check=True, cwd="/root/openrecurse")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    data["modal_gpu"] = gpu_name
    data["elapsed_min"] = float((time.time() - t0) / 60.0)
    print(f"[Modal Stage-7A | {out_key}] Completed on {gpu_name} in {data['elapsed_min']:.1f}m.", flush=True)
    return data


@app.function(
    image=stage7_image,
    gpu=GPU_SPEC,
    cpu=4.0,
    memory=24576,
    timeout=3600,
    volumes={"/hf_cache": hf_vol},
)
def run_stage7b_model(
    model_id: str,
    out_key: str,
    batch_size: int = 24,
    shear_cond: float = 100.0,
) -> dict[str, Any]:
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    out_json = Path(f"/tmp/{out_key}.json")
    out_png = Path(f"/tmp/{out_key}.png")
    cmd = [
        sys.executable, "-u", "/root/openrecurse/stage7/stage7b_pullback_surgery.py",
        "--model-id", model_id,
        "--batch-size", str(batch_size),
        "--shear-cond", str(shear_cond),
        "--out-json", str(out_json),
        "--out-png", str(out_png),
    ]
    print(f"[Modal Stage-7B | {out_key}] Running on {gpu_name} ({model_id})...", flush=True)
    subprocess.run(cmd, check=True, cwd="/root/openrecurse")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    data["modal_gpu"] = gpu_name
    data["elapsed_min"] = float((time.time() - t0) / 60.0)
    print(f"[Modal Stage-7B | {out_key}] Completed on {gpu_name} in {data['elapsed_min']:.1f}m.", flush=True)
    return data


@app.function(
    image=stage7_image,
    gpu=GPU_SPEC,
    cpu=4.0,
    memory=32768,
    timeout=3600,
    volumes={"/hf_cache": hf_vol},
)
def run_stage5c_worker(
    models: list[str],
    out_key: str = "stage5c_debt_a2_rpush_summary",
) -> dict[str, Any]:
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    out_json = Path(f"/tmp/{out_key}.json")
    out_png = Path(f"/tmp/{out_key}.png")
    cmd = [
        sys.executable, "-u", "/root/openrecurse/stage7/stage5c_debt_a2_rpush.py",
        "--models", *models,
        "--out-json", str(out_json),
        "--out-png", str(out_png),
    ]
    print(f"[Modal Stage-5C | {out_key}] Running on {gpu_name} ({models})...", flush=True)
    subprocess.run(cmd, check=True, cwd="/root/openrecurse")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    data["modal_gpu"] = gpu_name
    data["elapsed_min"] = float((time.time() - t0) / 60.0)
    print(f"[Modal Stage-5C | {out_key}] Completed on {gpu_name} in {data['elapsed_min']:.1f}m.", flush=True)
    return data


@app.function(
    image=stage7_image,
    cpu=2.0,
    memory=4096,
    timeout=4500,
    volumes={"/results": results_vol},
)
def orchestrate_stage7(
    run_7a: bool = True,
    run_7b: bool = True,
    run_5c: bool = True,
    skip_prewarm: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir = Path("/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_vol.reload()

    if not skip_prewarm:
        models_needed = ["Qwen/Qwen3-4B", "Qwen/Qwen3-1.7B", "microsoft/Phi-4-mini-instruct", "Qwen/Qwen3-8B"]
        print(f"[Cloud Orchestrator] Prewarming HF cache for {models_needed}...", flush=True)
        prewarm_hf_models.remote(models_needed)

    jobs: list[tuple[str, Any]] = []

    def _enqueue(key: str, fn_spawn):
        fp = out_dir / f"{key}.json"
        if fp.exists():
            print(f"[Cloud Orchestrator] Skipping already-saved {fp.name}", flush=True)
            return
        jobs.append((key, fn_spawn()))

    if run_7a:
        _enqueue(
            "stage7a_qwen3_4b_by_phi4_mini_summary",
            lambda: run_stage7a_direction.spawn("Qwen/Qwen3-4B", "microsoft/Phi-4-mini-instruct", "stage7a_qwen3_4b_by_phi4_mini_summary"),
        )
        _enqueue(
            "stage7a_phi4_mini_by_qwen3_4b_summary",
            lambda: run_stage7a_direction.spawn("microsoft/Phi-4-mini-instruct", "Qwen/Qwen3-4B", "stage7a_phi4_mini_by_qwen3_4b_summary"),
        )
    if run_7b:
        _enqueue(
            "stage7b_qwen3_4b_summary",
            lambda: run_stage7b_model.spawn("Qwen/Qwen3-4B", "stage7b_qwen3_4b_summary"),
        )
        _enqueue(
            "stage7b_qwen3_1_7b_summary",
            lambda: run_stage7b_model.spawn("Qwen/Qwen3-1.7B", "stage7b_qwen3_1_7b_summary"),
        )
    if run_5c:
        _enqueue(
            "stage5c_debt_a2_rpush_summary",
            lambda: run_stage5c_worker.spawn(["Qwen/Qwen3-4B", "Qwen/Qwen3-8B"], "stage5c_debt_a2_rpush_summary"),
        )

    status_path = out_dir / "status_stage7.json"
    status = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_spawned": len(jobs),
        "completed": [],
        "failed": [],
        "done": False,
    }
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    results_vol.commit()
    print(f"[Cloud Orchestrator] Spawned {len(jobs)} parallel Stage-7/5C GPU workers ({GPU_SPEC})!", flush=True)

    remaining = list(jobs)
    while remaining:
        still = []
        progressed = False
        for key, handle in remaining:
            try:
                res = handle.get(timeout=5)
                fp = out_dir / f"{key}.json"
                fp.write_text(json.dumps(res, indent=2), encoding="utf-8")
                status["completed"].append({"key": key, "gpu": res.get("modal_gpu", "unknown"), "elapsed_min": round(float(res.get("elapsed_min", 0.0)), 2)})
                print(f"[Cloud Orchestrator] SAVED {fp.name} ({res.get('modal_gpu')}, {res.get('elapsed_min', 0):.1f}m) [{len(status['completed'])}/{status['total_spawned']}]", flush=True)
                progressed = True
            except TimeoutError:
                still.append((key, handle))
            except Exception as exc:
                err = f"{key}: {type(exc).__name__}: {exc}"
                status["failed"].append(err)
                print(f"[Cloud Orchestrator] FAILED {err}", flush=True)
                progressed = True
        if progressed:
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
            results_vol.commit()
        remaining = still
        if remaining:
            time.sleep(10)

    status["done"] = True
    status["wall_elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    results_vol.commit()
    print(f"[Cloud Orchestrator] ALL STAGE-7 JOBS FINISHED in {status['wall_elapsed_min']:.1f}m!", flush=True)
    return status


def collect_and_plot_local(raw_dir: Path) -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from stage7.stage7a_heterogeneous_parallax import make_plot_7a, print_summary_7a
    from stage7.stage7b_pullback_surgery import make_plot_7b, print_summary_7b
    from stage7.stage5c_debt_a2_rpush import make_plot_5c, print_summary_5c

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mapping = [
        ("stage7a_qwen3_4b_by_phi4_mini_summary.json", "stage7a_qwen3_4b_by_phi4_mini_parallax.png", make_plot_7a, print_summary_7a),
        ("stage7a_phi4_mini_by_qwen3_4b_summary.json", "stage7a_phi4_mini_by_qwen3_4b_parallax.png", make_plot_7a, print_summary_7a),
        ("stage7b_qwen3_4b_summary.json", "stage7b_qwen3_4b_pullback_surgery.png", make_plot_7b, print_summary_7b),
        ("stage7b_qwen3_1_7b_summary.json", "stage7b_qwen3_1_7b_pullback_surgery.png", make_plot_7b, print_summary_7b),
        ("stage5c_debt_a2_rpush_summary.json", "stage5c_debt_a2_rpush.png", make_plot_5c, print_summary_5c),
    ]
    for jname, pname, plot_fn, print_fn in mapping:
        src = raw_dir / jname
        if not src.exists():
            print(f"[Collect] Missing {src}", flush=True)
            continue
        data = json.loads(src.read_text(encoding="utf-8"))
        out_j = RESULTS_DIR / jname
        out_p = RESULTS_DIR / pname
        out_j.write_text(json.dumps(data, indent=2), encoding="utf-8")
        plot_fn(data, out_p)
        print_fn(data)
        print(f"[Collect] Saved -> {out_j} & {out_p}", flush=True)


@app.local_entrypoint()
def main(
    task: str = "all",
    skip_prewarm: bool = False,
    collect_dir: str = "",
) -> None:
    if collect_dir:
        collect_and_plot_local(Path(collect_dir))
        return
    run_7a = task in ("all", "7a")
    run_7b = task in ("all", "7b")
    run_5c = task in ("all", "5c")
    call = orchestrate_stage7.spawn(run_7a=run_7a, run_7b=run_7b, run_5c=run_5c, skip_prewarm=skip_prewarm)
    print(f"[Local] Spawned DETACHED Stage-7 cloud orchestrator: call_id={call.object_id}", flush=True)
    print("[Local] Monitor with `modal volume get --force openrecurse-stage7-results /status_stage7.json -`.", flush=True)
