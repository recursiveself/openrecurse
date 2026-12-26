#!/usr/bin/env python3
"""
Detached Parallel Modal GPU Runner for OpenRecurse Stage-6 Competence & Intelligence Lift.

Architecture (immune to local shell timeouts and concurrent volume write races):
  1. Uses native-BF16 GPU fallback list ["L40S", "A10G", "L4"] for instant scheduling
     and high throughput (~6-10 min wall-clock per seed on L40S, ~$1.40 total).
  2. Reads prewarmed HuggingFace weights from shared Modal Volume `openrecurse-hf-cache`
     (read-only access on GPU workers, datasets cached in ephemeral /tmp).
  3. Runs a lightweight detached CPU orchestrator (`orchestrate_stage6`) inside Modal's
     cloud that spawns all K=4 Stage-6B workers + K=3 Stage-6C workers in parallel and
     persists each completed seed JSON into Modal Volume `openrecurse-stage6-results`.
  4. Local `--collect-only` downloads all seed JSONs from `openrecurse-stage6-results`,
     computes multi-seed Holm-Bonferroni McNemar / paired-t / TOST statistics, and
     writes final summaries + plots directly into `stage6/results/`.

Usage:
    # Detached cloud launch (returns in ~5s; all 7 GPUs run safely in Modal cloud):
    modal run --detach scripts/modal_stage6_runner.py --task both --skip-prewarm

    # Download finished seed JSONs from Modal Volume & aggregate/plot locally:
    modal run scripts/modal_stage6_runner.py --collect-only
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
RESULTS_DIR = REPO_ROOT / "stage6" / "results"

app = modal.App("openrecurse-stage6-competence")

hf_vol = modal.Volume.from_name("openrecurse-hf-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("openrecurse-stage6-results", create_if_missing=True)

# Keep exact pip/env layer order for 100% Modal image cache hit!
stage6_image = (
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
    .add_local_dir(str(REPO_ROOT / "stage6"), remote_path="/root/openrecurse/stage6", ignore=["__pycache__", "results"])
)

GPU_FALLBACK = ["L40S", "A10G", "L4"]


@app.function(
    image=stage6_image,
    cpu=4.0,
    memory=8192,
    timeout=1800,
    volumes={"/hf_cache": hf_vol},
)
def prewarm_hf_models(model_ids: list[str]) -> list[str]:
    """Download model snapshots once on a CPU container into the shared HF volume."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    done: list[str] = []
    for mid in model_ids:
        t0 = time.time()
        print(f"[Prewarm] Downloading {mid} into /hf_cache/hub ...", flush=True)
        AutoTokenizer.from_pretrained(mid, trust_remote_code=False)
        snapshot_download(mid)
        print(f"[Prewarm] Cached {mid} in {time.time() - t0:.1f}s.", flush=True)
        done.append(mid)
    hf_vol.commit()
    return done


@app.function(
    image=stage6_image,
    gpu=GPU_FALLBACK,
    cpu=4.0,
    memory=24576,
    timeout=3600,
    volumes={"/hf_cache": hf_vol},
)
def run_stage6b_seed(
    seed: int,
    model_id: str = "Qwen/Qwen3-1.7B",
    n_train: int = 100,
    n_test: int = 80,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Execute one seed of Stage-6B (all 5 equal-rank r=16 arms x 4 phases) on BF16 GPU."""
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    out_json = Path(f"/tmp/stage6b_seed_{seed}.json")
    out_png = Path(f"/tmp/stage6b_seed_{seed}.png")
    cmd = [
        sys.executable,
        "-u",
        "/root/openrecurse/stage6/stage6b_continual_star_rsi.py",
        "--model-id",
        model_id,
        "--seeds",
        str(seed),
        "--n-train",
        str(n_train),
        "--n-test",
        str(n_test),
        "--batch-size",
        str(batch_size),
        "--out-json",
        str(out_json),
        "--out-png",
        str(out_png),
    ]
    print(f"[Modal Stage-6B | Seed {seed}] Running on {gpu_name} ({model_id})...", flush=True)
    subprocess.run(cmd, check=True, cwd="/root/openrecurse")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    elapsed_min = (time.time() - t0) / 60.0
    print(f"[Modal Stage-6B | Seed {seed}] Completed on {gpu_name} in {elapsed_min:.1f} min.", flush=True)
    return {"task": "6b", "seed": seed, "model_id": model_id, "gpu": gpu_name, "elapsed_min": elapsed_min, "per_seed": data["per_seed"]}


@app.function(
    image=stage6_image,
    gpu=GPU_FALLBACK,
    cpu=4.0,
    memory=24576,
    timeout=3600,
    volumes={"/hf_cache": hf_vol},
)
def run_stage6c_seed(
    seed: int,
    model_id: str = "Qwen/Qwen3-4B",
    n_train: int = 480,
    max_steps: int = 100,
    lr: float = 1.4e-4,
    batch_size: int = 24,
    cosine_schedule: bool = False,
    tag_6c: str = "",
) -> dict[str, Any]:
    """Execute one seed of Stage-6C (4 matched-budget DPO arms x 340 eval items) on BF16 GPU."""
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    pfx = f"stage6c_{tag_6c}" if tag_6c else "stage6c"
    out_json = Path(f"/tmp/{pfx}_seed_{seed}.json")
    out_png = Path(f"/tmp/{pfx}_seed_{seed}.png")
    cmd = [
        sys.executable,
        "-u",
        "/root/openrecurse/stage6/stage6c_cognitive_flexibility_dpo.py",
        "--model-id",
        model_id,
        "--seeds",
        str(seed),
        "--n-train",
        str(n_train),
        "--max-steps",
        str(max_steps),
        "--lr",
        str(lr),
        "--batch-size",
        str(batch_size),
        "--out-json",
        str(out_json),
        "--out-png",
        str(out_png),
    ]
    if cosine_schedule:
        cmd.append("--cosine-schedule")
    if tag_6c:
        cmd.extend(["--suite-tag", tag_6c])
    label = f"Stage-6C{' ' + tag_6c if tag_6c else ''}"
    print(f"[Modal {label} | Seed {seed}] Running on {gpu_name} ({model_id}, lr={lr}, steps={max_steps}, cosine={cosine_schedule})...", flush=True)
    subprocess.run(cmd, check=True, cwd="/root/openrecurse")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    elapsed_min = (time.time() - t0) / 60.0
    print(f"[Modal {label} | Seed {seed}] Completed on {gpu_name} in {elapsed_min:.1f} min.", flush=True)
    return {
        "task": "6c",
        "tag": tag_6c,
        "seed": seed,
        "model_id": model_id,
        "gpu": gpu_name,
        "elapsed_min": elapsed_min,
        "train_hparams": data.get("train_hparams"),
        "per_seed": data["per_seed"],
    }


@app.function(
    image=stage6_image,
    cpu=2.0,
    memory=4096,
    timeout=4500,
    volumes={"/results": results_vol},
)
def orchestrate_stage6(
    run_6b: bool,
    run_6c: bool,
    model_6b: str,
    model_6c: str,
    s6b_list: list[int],
    s6c_list: list[int],
    lr_6c: float = 1.4e-4,
    max_steps_6c: int = 100,
    cosine_6c: bool = False,
    tag_6c: str = "",
) -> dict[str, Any]:
    """Detached cloud orchestrator: spawns all GPU workers in parallel & persists each seed JSON safely."""
    t0 = time.time()
    out_dir = Path("/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_vol.reload()

    tag_pfx_6c = f"stage6c_{tag_6c}" if tag_6c else "stage6c"
    pending: list[tuple[str, str, int, Any]] = []
    if run_6b:
        for s in s6b_list:
            fp = out_dir / f"stage6b_seed_{s}.json"
            if fp.exists():
                print(f"[Cloud Orchestrator] Skipping already-saved {fp.name}", flush=True)
                continue
            pending.append(("6b", "stage6b", s, run_stage6b_seed.spawn(seed=s, model_id=model_6b)))
    if run_6c:
        for s in s6c_list:
            fp = out_dir / f"{tag_pfx_6c}_seed_{s}.json"
            if fp.exists():
                print(f"[Cloud Orchestrator] Skipping already-saved {fp.name}", flush=True)
                continue
            pending.append((
                "6c",
                tag_pfx_6c,
                s,
                run_stage6c_seed.spawn(
                    seed=s,
                    model_id=model_6c,
                    max_steps=max_steps_6c,
                    lr=lr_6c,
                    cosine_schedule=cosine_6c,
                    tag_6c=tag_6c,
                ),
            ))

    print(f"[Cloud Orchestrator] Spawned {len(pending)} parallel GPU workers ({GPU_FALLBACK})!", flush=True)
    status_name = f"status_6c_{tag_6c}.json" if (tag_6c and run_6c and not run_6b) else "status.json"
    status_path = out_dir / status_name
    status = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_spawned": len(pending),
        "completed": [],
        "failed": [],
        "done": False,
    }
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    results_vol.commit()

    # Poll non-blockingly so results are saved to Volume the instant ANY worker finishes!
    remaining = list(pending)
    while remaining:
        still_running = []
        progressed = False
        for tag, pfx, seed, handle in remaining:
            try:
                res = handle.get(timeout=5)
                fp = out_dir / f"{pfx}_seed_{seed}.json"
                fp.write_text(json.dumps(res, indent=2), encoding="utf-8")
                status["completed"].append(
                    {"task": tag, "pfx": pfx, "seed": seed, "gpu": res["gpu"], "elapsed_min": round(res["elapsed_min"], 2)}
                )
                print(
                    f"[Cloud Orchestrator] SAVED {fp.name} ({res['gpu']}, {res['elapsed_min']:.1f}m) "
                    f"[{len(status['completed'])}/{status['total_spawned']}]",
                    flush=True,
                )
                progressed = True
            except TimeoutError:
                still_running.append((tag, pfx, seed, handle))
            except Exception as exc:
                err_msg = f"{pfx}_seed_{seed}: {type(exc).__name__}: {exc}"
                status["failed"].append(err_msg)
                print(f"[Cloud Orchestrator] FAILED {err_msg}", flush=True)
                progressed = True
        if progressed:
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
            results_vol.commit()
        remaining = still_running
        if remaining:
            time.sleep(10)

    status["done"] = True
    status["wall_elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    results_vol.commit()
    print(f"[Cloud Orchestrator] ALL FINISHED in {status['wall_elapsed_min']:.1f} min!", flush=True)
    return status


def _slug(model_id: str) -> str:
    return model_id.split("/")[-1].lower().replace("-", "_").replace(".", "_")


def collect_and_aggregate_local(
    model_6b: str,
    model_6c: str,
    s6b_list: list[int],
    s6c_list: list[int],
    raw_dir: Path,
    tag_6c: str = "",
) -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from stage6.stage6b_continual_star_rsi import (
        aggregate_stage6b,
        make_plot as make_plot_6b,
        print_summary as print_summary_6b,
    )
    from stage6.stage6c_cognitive_flexibility_dpo import (
        aggregate_stage6c,
        make_plot as make_plot_6c,
        print_summary as print_summary_6c,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Stage-6B
    files_6b = [raw_dir / f"stage6b_seed_{s}.json" for s in s6b_list if (raw_dir / f"stage6b_seed_{s}.json").exists()]
    if len(files_6b) == len(s6b_list):
        merged_6b: dict[str, Any] = {}
        mins_6b, gpus_6b = [], []
        for fp in files_6b:
            d = json.loads(fp.read_text(encoding="utf-8"))
            merged_6b.update(d["per_seed"])
            mins_6b.append(float(d["elapsed_min"]))
            gpus_6b.append(d.get("gpu", "unknown"))
        summary_6b = aggregate_stage6b(merged_6b, model_6b, s6b_list, elapsed_min=max(mins_6b))
        summary_6b["modal_gpus"] = gpus_6b
        summary_6b["per_seed_gpu_min"] = mins_6b
        summary_6b["total_gpu_hours"] = float(sum(mins_6b) / 60.0)
        slug_6b = _slug(model_6b)
        out_json_6b = RESULTS_DIR / f"stage6b_{slug_6b}_summary.json"
        out_png_6b = RESULTS_DIR / f"stage6b_{slug_6b}_continual_star.png"
        out_json_6b.write_text(json.dumps(summary_6b, indent=2), encoding="utf-8")
        make_plot_6b(summary_6b, out_png_6b)
        print_summary_6b(summary_6b)
        print(f"[Collect] Saved Stage-6B -> {out_json_6b} & {out_png_6b}", flush=True)
    else:
        print(f"[Collect] Stage-6B incomplete: {len(files_6b)}/{len(s6b_list)} seeds present.", flush=True)

    # Stage-6C
    tag_pfx_6c = f"stage6c_{tag_6c}" if tag_6c else "stage6c"
    files_6c = [raw_dir / f"{tag_pfx_6c}_seed_{s}.json" for s in s6c_list if (raw_dir / f"{tag_pfx_6c}_seed_{s}.json").exists()]
    if len(files_6c) == len(s6c_list):
        merged_6c: dict[str, Any] = {}
        mins_6c, gpus_6c = [], []
        train_hparams = None
        for fp in files_6c:
            d = json.loads(fp.read_text(encoding="utf-8"))
            merged_6c.update(d["per_seed"])
            mins_6c.append(float(d["elapsed_min"]))
            gpus_6c.append(d.get("gpu", "unknown"))
            if train_hparams is None and d.get("train_hparams") is not None:
                train_hparams = d["train_hparams"]
        summary_6c = aggregate_stage6c(
            merged_6c,
            model_6c,
            s6c_list,
            elapsed_min=max(mins_6c),
            train_hparams=train_hparams,
            suite_tag=tag_6c,
        )
        summary_6c["modal_gpus"] = gpus_6c
        summary_6c["per_seed_gpu_min"] = mins_6c
        summary_6c["total_gpu_hours"] = float(sum(mins_6c) / 60.0)
        slug_6c = _slug(model_6c)
        out_json_6c = RESULTS_DIR / f"{tag_pfx_6c}_{slug_6c}_summary.json"
        out_png_6c = RESULTS_DIR / f"{tag_pfx_6c}_{slug_6c}_cognitive_flexibility.png"
        out_json_6c.write_text(json.dumps(summary_6c, indent=2), encoding="utf-8")
        make_plot_6c(summary_6c, out_png_6c)
        print_summary_6c(summary_6c)
        print(f"[Collect] Saved Stage-6C -> {out_json_6c} & {out_png_6c}", flush=True)
    else:
        print(f"[Collect] Stage-6C incomplete ({tag_pfx_6c}): {len(files_6c)}/{len(s6c_list)} seeds present.", flush=True)


@app.local_entrypoint()
def main(
    task: str = "both",
    model_6b: str = "Qwen/Qwen3-1.7B",
    model_6c: str = "Qwen/Qwen3-4B",
    seeds_6b: str = "6201,6202,6203,6204",
    seeds_6c: str = "6301,6302,6303",
    lr_6c: float = 1.4e-4,
    max_steps_6c: int = 100,
    cosine_6c: bool = False,
    tag_6c: str = "",
    skip_prewarm: bool = False,
    collect_dir: str = "",
) -> None:
    s6b_list = [int(x.strip()) for x in seeds_6b.split(",") if x.strip()]
    s6c_list = [int(x.strip()) for x in seeds_6c.split(",") if x.strip()]

    if collect_dir:
        collect_and_aggregate_local(model_6b, model_6c, s6b_list, s6c_list, Path(collect_dir), tag_6c=tag_6c)
        return

    run_6b = task in ("both", "6b")
    run_6c = task in ("both", "6c")
    if not (run_6b or run_6c):
        raise ValueError(f"Unsupported --task={task!r}; choose 'both', '6b', or '6c'.")

    if not skip_prewarm:
        models_to_cache: list[str] = []
        if run_6b:
            models_to_cache.append(model_6b)
        if run_6c and model_6c not in models_to_cache:
            models_to_cache.append(model_6c)
        print(f"[Local] Prewarming HF cache for {models_to_cache}...", flush=True)
        prewarm_hf_models.remote(models_to_cache)

    call = orchestrate_stage6.spawn(
        run_6b=run_6b,
        run_6c=run_6c,
        model_6b=model_6b,
        model_6c=model_6c,
        s6b_list=s6b_list,
        s6c_list=s6c_list,
        lr_6c=lr_6c,
        max_steps_6c=max_steps_6c,
        cosine_6c=cosine_6c,
        tag_6c=tag_6c,
    )
    print(f"[Local] Spawned DETACHED cloud orchestrator: call_id={call.object_id}", flush=True)
    status_name = f"status_6c_{tag_6c}.json" if (tag_6c and run_6c and not run_6b) else "status.json"
    print(f"[Local] Returning immediately; monitor with `modal volume get --force openrecurse-stage6-results /{status_name} -`.", flush=True)
