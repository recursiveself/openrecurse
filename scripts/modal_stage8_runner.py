#!/usr/bin/env python3
"""
Detached Parallel Modal GPU Runner for OpenRecurse Stage-8 Competence & Uplift Suite
====================================================================================
Spawns 10 parallel BF16 NVIDIA L40S workers from a detached cloud orchestrator and persists
each completed JSON artifact cleanly into Modal Volume `openrecurse-stage8-results`:

  Stage-8A (3 parallel L40S workers — Strict Blind-Horizon Diff-Witness RSP, N=380 each):
    1. `stage8a_qwen3_4b_by_phi4_mini_summary`   : Qwen3-4B <- Phi-4-mini (direct Stage-7A follow-up)
    2. `stage8a_phi4_mini_by_qwen3_4b_summary`   : Phi-4-mini <- Qwen3-4B (mirror — cures 2.37% R->W)
    3. `stage8a_qwen3_8b_by_falcon3_7b_summary`  : Qwen3-8B <- Falcon3-7B-Instruct (8B x 7B scale-up!)

  Stage-8B (3 parallel L40S workers — Dual-Layer P_G x Gate #8 + Multi-Site + FP32 Shear, N=440 each):
    4. `stage8b_qwen3_4b_summary`                : Qwen3-4B + Exact FP32 100x SwiGLU Shear Audit
    5. `stage8b_qwen3_8b_summary`                : Qwen3-8B scaling check
    6. `stage8b_phi4_mini_summary`               : Phi-4-mini-instruct cross-architecture check

  Stage-8C (3 parallel L40S workers — Zero-Oracle Autonomous RSP-STaR on Qwen3-4B, K=3 seeds):
    7. `stage8c_qwen3_4b_seed8301`               : Seed 8301 (240 unseen test items)
    8. `stage8c_qwen3_4b_seed8302`               : Seed 8302 (240 unseen test items)
    9. `stage8c_qwen3_4b_seed8303`               : Seed 8303 (240 unseen test items)

  Stage-8D (1 L40S worker — Non-Saturating Continuous Log-Odds & Hard-Tradeoff Debt A2, 4 models):
   10. `stage8d_continuous_debt_a2_summary`      : Qwen3-4B, Qwen3-8B, Phi-4-mini, Falcon3-7B-Instruct

Usage:
    export MODAL_TOKEN_SECRET="$MODAL_TOKEN_SECRET2"
    modal run --detach scripts/modal_stage8_runner.py
    # After completion, collect & render plots locally:
    python scripts/modal_stage8_runner.py --collect-dir <raw_dir>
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
RESULTS_DIR = REPO_ROOT / "stage8" / "results"

app = modal.App("openrecurse-stage8-competence-uplift")

hf_vol = modal.Volume.from_name("openrecurse-hf-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("openrecurse-stage8-results", create_if_missing=True)

# Identical pip/env layer order as Stage-6/Stage-7 for 100% Modal base image cache hit!
stage8_image = (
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
    .add_local_dir(str(REPO_ROOT / "stage6"), remote_path="/root/openrecurse/stage6", ignore=["__pycache__", "results"])
    .add_local_dir(str(REPO_ROOT / "stage7"), remote_path="/root/openrecurse/stage7", ignore=["__pycache__", "results"])
    .add_local_dir(str(REPO_ROOT / "stage8"), remote_path="/root/openrecurse/stage8", ignore=["__pycache__", "results"])
)

GPU_SPEC = ["L40S", "A100-80GB", "A100-40GB", "H100", "A10G"]


@app.function(
    image=stage8_image,
    cpu=4.0,
    memory=8192,
    timeout=1800,
    volumes={"/hf_cache": hf_vol},
)
def prewarm_hf_models(model_ids: list[str]) -> list[str]:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    done: list[str] = []
    for mid in model_ids:
        t0 = time.time()
        print(f"[Prewarm] Ensuring {mid} is cached in /hf_cache/hub ...", flush=True)
        snapshot_download(repo_id=mid, cache_dir="/hf_cache/hub")
        AutoTokenizer.from_pretrained(mid, trust_remote_code=False)
        print(f"[Prewarm] Cached {mid} in {time.time() - t0:.1f}s", flush=True)
        done.append(mid)
    hf_vol.commit()
    return done


@app.function(
    image=stage8_image,
    gpu=GPU_SPEC,
    cpu=4.0,
    memory=36864,
    timeout=4200,
    volumes={"/hf_cache": hf_vol, "/results": results_vol},
)
def run_stage8a_worker(drafter_id: str, peer_id: str, out_key: str, seed: int = 6001, batch_size: int = 20) -> dict[str, Any]:
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    out_json = Path(f"/tmp/{out_key}.json")
    out_png = Path(f"/tmp/{out_key}.png")
    cmd = [
        sys.executable, "-u", "/root/openrecurse/stage8/stage8a_blind_diff_parallax.py",
        "--drafter-id", drafter_id,
        "--peer-id", peer_id,
        "--seed", str(seed),
        "--batch-size", str(batch_size),
        "--out-json", str(out_json),
        "--out-png", str(out_png),
    ]
    print(f"[Modal Stage-8A | {out_key}] Running on {gpu_name} ({drafter_id} <- {peer_id})...", flush=True)
    subprocess.run(cmd, check=True, cwd="/root/openrecurse")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    data["modal_gpu"] = gpu_name
    data["elapsed_min"] = float((time.time() - t0) / 60.0)
    Path("/results").mkdir(parents=True, exist_ok=True)
    (Path("/results") / f"{out_key}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    results_vol.commit()
    print(f"[Modal Stage-8A | {out_key}] Completed & persisted on {gpu_name} in {data['elapsed_min']:.1f}m.", flush=True)
    return data


@app.function(
    image=stage8_image,
    gpu=GPU_SPEC,
    cpu=4.0,
    memory=32768,
    timeout=4200,
    volumes={"/hf_cache": hf_vol, "/results": results_vol},
)
def run_stage8b_worker(model_id: str, out_key: str, run_fp32_shear: bool = False, batch_size: int = 24) -> dict[str, Any]:
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    out_json = Path(f"/tmp/{out_key}.json")
    out_png = Path(f"/tmp/{out_key}.png")
    cmd = [
        sys.executable, "-u", "/root/openrecurse/stage8/stage8b_dual_layer_pullback_gate8.py",
        "--model-id", model_id,
        "--batch-size", str(batch_size),
        "--out-json", str(out_json),
        "--out-png", str(out_png),
    ]
    if run_fp32_shear:
        cmd.append("--run-fp32-shear")
    print(f"[Modal Stage-8B | {out_key}] Running on {gpu_name} ({model_id}, fp32_shear={run_fp32_shear})...", flush=True)
    subprocess.run(cmd, check=True, cwd="/root/openrecurse")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    data["modal_gpu"] = gpu_name
    data["elapsed_min"] = float((time.time() - t0) / 60.0)
    Path("/results").mkdir(parents=True, exist_ok=True)
    (Path("/results") / f"{out_key}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    results_vol.commit()
    print(f"[Modal Stage-8B | {out_key}] Completed & persisted on {gpu_name} in {data['elapsed_min']:.1f}m.", flush=True)
    return data


@app.function(
    image=stage8_image,
    gpu=GPU_SPEC,
    cpu=4.0,
    memory=32768,
    timeout=4200,
    volumes={"/hf_cache": hf_vol, "/results": results_vol},
)
def run_stage8c_seed_worker(model_id: str, seed: int, out_key: str, batch_size: int = 24) -> dict[str, Any]:
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    out_json = Path(f"/tmp/{out_key}.json")
    cmd = [
        sys.executable, "-u", "/root/openrecurse/stage8/stage8c_autonomous_rsp_star.py",
        "--model-id", model_id,
        "--seeds", str(seed),
        "--batch-size", str(batch_size),
        "--out-json", str(out_json),
    ]
    print(f"[Modal Stage-8C | {out_key}] Running on {gpu_name} ({model_id}, seed={seed})...", flush=True)
    subprocess.run(cmd, check=True, cwd="/root/openrecurse")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    data["modal_gpu"] = gpu_name
    data["elapsed_min"] = float((time.time() - t0) / 60.0)
    Path("/results").mkdir(parents=True, exist_ok=True)
    (Path("/results") / f"{out_key}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    results_vol.commit()
    print(f"[Modal Stage-8C | {out_key}] Completed & persisted on {gpu_name} in {data['elapsed_min']:.1f}m.", flush=True)
    return data


@app.function(
    image=stage8_image,
    gpu=GPU_SPEC,
    cpu=4.0,
    memory=32768,
    timeout=3600,
    volumes={"/hf_cache": hf_vol, "/results": results_vol},
)
def run_stage8d_worker(models: list[str], out_key: str = "stage8d_continuous_debt_a2_summary") -> dict[str, Any]:
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    out_json = Path(f"/tmp/{out_key}.json")
    out_png = Path(f"/tmp/{out_key}.png")
    cmd = [
        sys.executable, "-u", "/root/openrecurse/stage8/stage8d_continuous_debt_a2.py",
        "--models", *models,
        "--out-json", str(out_json),
        "--out-png", str(out_png),
    ]
    print(f"[Modal Stage-8D | {out_key}] Running on {gpu_name} ({models})...", flush=True)
    subprocess.run(cmd, check=True, cwd="/root/openrecurse")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    data["modal_gpu"] = gpu_name
    data["elapsed_min"] = float((time.time() - t0) / 60.0)
    Path("/results").mkdir(parents=True, exist_ok=True)
    (Path("/results") / f"{out_key}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    results_vol.commit()
    print(f"[Modal Stage-8D | {out_key}] Completed & persisted on {gpu_name} in {data['elapsed_min']:.1f}m.", flush=True)
    return data


@app.function(
    image=stage8_image,
    cpu=2.0,
    memory=4096,
    timeout=5400,
    volumes={"/results": results_vol},
)
def orchestrate_stage8(
    run_8a: bool = True,
    run_8b: bool = True,
    run_8c: bool = True,
    run_8d: bool = True,
    skip_prewarm: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir = Path("/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_vol.reload()

    if not skip_prewarm:
        models_needed = [
            "Qwen/Qwen3-4B",
            "Qwen/Qwen3-8B",
            "microsoft/Phi-4-mini-instruct",
            "tiiuae/Falcon3-7B-Instruct",
        ]
        print(f"[Stage-8 Cloud Orchestrator] Prewarming HF cache for {models_needed}...", flush=True)
        prewarm_hf_models.remote(models_needed)

    jobs: list[tuple[str, Any]] = []

    def _enqueue(key: str, fn_spawn):
        fp = out_dir / f"{key}.json"
        if fp.exists():
            print(f"[Stage-8 Cloud Orchestrator] Skipping already-saved {fp.name}", flush=True)
            return
        jobs.append((key, fn_spawn()))

    if run_8a:
        _enqueue(
            "stage8a_qwen3_4b_by_phi4_mini_summary",
            lambda: run_stage8a_worker.spawn("Qwen/Qwen3-4B", "microsoft/Phi-4-mini-instruct", "stage8a_qwen3_4b_by_phi4_mini_summary", 6001, 20),
        )
        _enqueue(
            "stage8a_phi4_mini_by_qwen3_4b_summary",
            lambda: run_stage8a_worker.spawn("microsoft/Phi-4-mini-instruct", "Qwen/Qwen3-4B", "stage8a_phi4_mini_by_qwen3_4b_summary", 6001, 20),
        )
        _enqueue(
            "stage8a_qwen3_8b_by_falcon3_7b_summary",
            lambda: run_stage8a_worker.spawn("Qwen/Qwen3-8B", "tiiuae/Falcon3-7B-Instruct", "stage8a_qwen3_8b_by_falcon3_7b_summary", 6001, 14),
        )
    if run_8b:
        _enqueue(
            "stage8b_qwen3_4b_summary",
            lambda: run_stage8b_worker.spawn("Qwen/Qwen3-4B", "stage8b_qwen3_4b_summary", True, 24),
        )
        _enqueue(
            "stage8b_qwen3_8b_summary",
            lambda: run_stage8b_worker.spawn("Qwen/Qwen3-8B", "stage8b_qwen3_8b_summary", False, 16),
        )
        _enqueue(
            "stage8b_phi4_mini_summary",
            lambda: run_stage8b_worker.spawn("microsoft/Phi-4-mini-instruct", "stage8b_phi4_mini_summary", False, 24),
        )
    if run_8c:
        for s in (8301, 8302, 8303):
            _enqueue(
                f"stage8c_qwen3_4b_seed{s}",
                lambda s=s: run_stage8c_seed_worker.spawn("Qwen/Qwen3-4B", s, f"stage8c_qwen3_4b_seed{s}", 24),
            )
    if run_8d:
        _enqueue(
            "stage8d_continuous_debt_a2_summary",
            lambda: run_stage8d_worker.spawn(
                ["Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "microsoft/Phi-4-mini-instruct", "tiiuae/Falcon3-7B-Instruct"],
                "stage8d_continuous_debt_a2_summary",
            ),
        )

    run_tag = f"{'8a' if run_8a else ''}{'8b' if run_8b else ''}{'8c' if run_8c else ''}{'8d' if run_8d else ''}_{int(t0)}"
    status_path = out_dir / f"orchestrator_status_{run_tag}.json"
    status: dict[str, Any] = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "queued": [k for k, _ in jobs],
        "completed": [],
        "failed": [],
        "done": False,
    }
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    results_vol.commit()

    # Wait on each spawned job cleanly (workers already persist /results/<key>.json directly!)
    for key, call in jobs:
        try:
            res = call.get()
            results_vol.reload()
            fp = out_dir / f"{key}.json"
            if not fp.exists():
                fp.write_text(json.dumps(res, indent=2), encoding="utf-8")
            status["completed"].append({"key": key, "elapsed_min": res.get("elapsed_min"), "gpu": res.get("modal_gpu")})
            print(f"[Stage-8 Cloud Orchestrator] Verified {fp.name} persisted cleanly!", flush=True)
        except Exception as exc:
            status["failed"].append({"key": key, "error": str(exc)})
            print(f"[Stage-8 Cloud Orchestrator] ERROR on {key}: {exc}", flush=True)
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        results_vol.commit()

    status["done"] = True
    status["total_wall_min"] = round((time.time() - t0) / 60.0, 2)
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    results_vol.commit()
    print(f"[Stage-8 Cloud Orchestrator] ALL DONE in {status['total_wall_min']}m! Failed={len(status['failed'])}", flush=True)
    return status


@app.local_entrypoint()
def main(
    run_8a: bool = True,
    run_8b: bool = True,
    run_8c: bool = True,
    run_8d: bool = True,
    skip_prewarm: bool = False,
) -> None:
    print("[Modal Stage-8] Launching detached cloud orchestrator...", flush=True)
    res = orchestrate_stage8.remote(
        run_8a=run_8a, run_8b=run_8b, run_8c=run_8c, run_8d=run_8d, skip_prewarm=skip_prewarm
    )
    print("[Modal Stage-8] Orchestrator result:", json.dumps(res, indent=2), flush=True)


def collect_and_render_local(raw_dir: Path, out_dir: Path = RESULTS_DIR) -> None:
    """Copy canonical JSONs from downloaded Modal volume dir, aggregate Stage-8C seeds, and render all PNGs."""
    sys.path.insert(0, str(REPO_ROOT))
    from stage8.stage8a_blind_diff_parallax import render_stage8a_plot
    from stage8.stage8b_dual_layer_pullback_gate8 import render_stage8b_plot
    from stage8.stage8c_autonomous_rsp_star import aggregate_stage8c_seeds, render_stage8c_plot
    from stage8.stage8d_continuous_debt_a2 import render_stage8d_plot

    out_dir.mkdir(parents=True, exist_ok=True)

    # 8A (3 plots)
    for k, png_name in [
        ("stage8a_qwen3_4b_by_phi4_mini_summary", "stage8a_qwen3_4b_by_phi4_mini_parallax.png"),
        ("stage8a_phi4_mini_by_qwen3_4b_summary", "stage8a_phi4_mini_by_qwen3_4b_parallax.png"),
        ("stage8a_qwen3_8b_by_falcon3_7b_summary", "stage8a_qwen3_8b_by_falcon3_7b_parallax.png"),
    ]:
        src = raw_dir / f"{k}.json"
        if src.exists():
            d = json.loads(src.read_text(encoding="utf-8"))
            (out_dir / f"{k}.json").write_text(json.dumps(d, indent=2), encoding="utf-8")
            render_stage8a_plot(d, out_dir / png_name)
            print(f"[Collect] Rendered {png_name}", flush=True)

    # 8B (3 plots)
    for k, png_name in [
        ("stage8b_qwen3_4b_summary", "stage8b_qwen3_4b_dual_layer.png"),
        ("stage8b_qwen3_8b_summary", "stage8b_qwen3_8b_dual_layer.png"),
        ("stage8b_phi4_mini_summary", "stage8b_phi4_mini_dual_layer.png"),
    ]:
        src = raw_dir / f"{k}.json"
        if src.exists():
            d = json.loads(src.read_text(encoding="utf-8"))
            (out_dir / f"{k}.json").write_text(json.dumps(d, indent=2), encoding="utf-8")
            render_stage8b_plot(d, out_dir / png_name)
            print(f"[Collect] Rendered {png_name}", flush=True)

    # 8C (aggregate K=3 seeds -> 1 canonical JSON + 1 plot)
    seed_files = sorted(raw_dir.glob("stage8c_qwen3_4b_seed*.json"))
    if seed_files:
        seed_runs = [json.loads(p.read_text(encoding="utf-8")) for p in seed_files]
        agg8c = aggregate_stage8c_seeds(seed_runs)
        (out_dir / "stage8c_qwen3_4b_summary.json").write_text(json.dumps(agg8c, indent=2), encoding="utf-8")
        render_stage8c_plot(agg8c, out_dir / "stage8c_qwen3_4b_autonomous_rsp_star.png")
        print(f"[Collect] Aggregated {len(seed_runs)} Stage-8C seeds & rendered stage8c_qwen3_4b_autonomous_rsp_star.png", flush=True)

    # 8D (1 plot)
    src8d = raw_dir / "stage8d_continuous_debt_a2_summary.json"
    if src8d.exists():
        d8d = json.loads(src8d.read_text(encoding="utf-8"))
        (out_dir / "stage8d_continuous_debt_a2_summary.json").write_text(json.dumps(d8d, indent=2), encoding="utf-8")
        render_stage8d_plot(d8d, out_dir / "stage8d_continuous_debt_a2.png")
        print("[Collect] Rendered stage8d_continuous_debt_a2.png", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Collect Stage-8 Modal results and render plots locally.")
    parser.add_argument("--collect-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    collect_and_render_local(args.collect_dir, args.out_dir)
