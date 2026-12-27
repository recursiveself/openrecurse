#!/usr/bin/env python3
"""
Automated Kaggle Free-GPU Runner for OpenRecurse Suites (Bearer Token Auth via kagglesdk)
=========================================================================================
Pushes notebooks to Kaggle with GPU + Internet enabled, polls until completion, and
downloads all generated JSON/PNG/log outputs directly into results/.

Requires KAGGLE_API_TOKEN in environment (proxy-swapped HTTP Bearer secret).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
import requests
from kagglesdk import KaggleClient
from kagglesdk.kernels.types.kernels_api_service import (
    ApiDownloadKernelOutputRequest,
    ApiGetKernelSessionStatusRequest,
    ApiListKernelSessionOutputRequest,
    ApiSaveKernelRequest,
)


def get_client() -> KaggleClient:
    token = os.environ.get("KAGGLE_API_TOKEN")
    if not token:
        raise RuntimeError("KAGGLE_API_TOKEN environment variable is not set.")
    return KaggleClient(api_token=token)


def get_username() -> str:
    token = os.environ["KAGGLE_API_TOKEN"]
    resp = requests.get(
        "https://www.kaggle.com/api/v1/hello",
        headers={"Authorization": f"Bearer {token}"},
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()["userName"]


def push_notebook(client: KaggleClient, username: str, slug_name: str, title: str, nb_path: Path, enable_gpu: bool = True) -> dict:
    req = ApiSaveKernelRequest()
    req.slug = f"{username}/{slug_name}"
    req.new_title = title
    req.text = nb_path.read_text(encoding="utf-8")
    req.language = "python"
    req.kernel_type = "notebook"
    req.is_private = True
    req.enable_gpu = enable_gpu
    req.enable_internet = True
    resp = client.kernels.kernels_api_client.save_kernel(req)
    return resp.to_dict()


def get_status(client: KaggleClient, username: str, slug_name: str) -> dict:
    token = os.environ.get("KAGGLE_API_TOKEN")
    if token:
        try:
            r = requests.get(
                "https://www.kaggle.com/api/v1/kernels/status",
                params={"userName": username, "kernelSlug": slug_name},
                headers={"Authorization": f"Bearer {token}"},
                timeout=20,
            )
            if r.ok:
                return r.json()
        except Exception:
            pass
    req = ApiGetKernelSessionStatusRequest()
    req.user_name = username
    req.kernel_slug = slug_name
    resp = client.kernels.kernels_api_client.get_kernel_session_status(req)
    return resp.to_dict()


def download_outputs(client: KaggleClient, username: str, slug_name: str, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    req = ApiListKernelSessionOutputRequest()
    req.user_name = username
    req.kernel_slug = slug_name
    req.page_size = 100
    listing = client.kernels.kernels_api_client.list_kernel_session_output(req).to_dict()
    files = listing.get("files", [])
    log_url = listing.get("log")
    saved: list[Path] = []
    token = os.environ["KAGGLE_API_TOKEN"]

    for f in files:
        fname = f.get("fileName")
        url = f.get("url")
        if not fname:
            continue
        dest = out_dir / fname
        dest.parent.mkdir(parents=True, exist_ok=True)
        if url:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            dest.write_bytes(r.content)
        else:
            dreq = ApiDownloadKernelOutputRequest()
            dreq.owner_slug = username
            dreq.kernel_slug = slug_name
            dreq.file_path = fname
            raw = client.kernels.kernels_api_client.download_kernel_output(dreq)
            dest.write_bytes(raw.content if hasattr(raw, "content") else bytes(raw))
        saved.append(dest)
        print(f"  Downloaded: {dest} ({dest.stat().st_size} bytes)")

    if log_url:
        try:
            r = requests.get(log_url, headers={"Authorization": f"Bearer {token}"}, timeout=30)
            if r.ok:
                log_dest = out_dir / f"{slug_name}_kaggle.log"
                log_dest.write_text(r.text, encoding="utf-8")
                saved.append(log_dest)
        except Exception as exc:
            print(f"  [WARN] Could not fetch log: {exc}")

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Push, monitor, and download OpenRecurse Kaggle GPU runs.")
    parser.add_argument("action", choices=["push", "status", "wait", "pull", "run"])
    parser.add_argument("--slug", required=True, help="Kernel slug (without username prefix)")
    parser.add_argument("--title", default=None)
    parser.add_argument("--notebook", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("results/kaggle_runs"))
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--timeout-minutes", type=int, default=45)
    args = parser.parse_args()

    username = get_username()
    with get_client() as client:
        if args.action in ("push", "run"):
            assert args.notebook is not None, "--notebook is required for push/run"
            title = args.title or args.slug.replace("-", " ").title()
            res = push_notebook(client, username, args.slug, title, args.notebook, enable_gpu=True)
            print(f"[PUSHED] {username}/{args.slug} -> {res}")

        if args.action == "status":
            st = get_status(client, username, args.slug)
            print(f"[STATUS] {username}/{args.slug}: {st}")

        if args.action in ("wait", "run"):
            deadline = time.time() + args.timeout_minutes * 60
            last_st = None
            while time.time() < deadline:
                st = get_status(client, username, args.slug)
                state = str(st.get("status", "")).upper()
                if state != last_st:
                    print(f"[{time.strftime('%H:%M:%S')}] {username}/{args.slug} -> {state} | {st.get('failureMessage', '')}", flush=True)
                    last_st = state
                if any(k in state for k in ("COMPLETE", "ERROR", "CANCEL")):
                    break
                time.sleep(args.poll_seconds)
            if "ERROR" in str(last_st):
                print(f"[FAILED] {username}/{args.slug} ended in {last_st}. Attempting log/output pull...")
                download_outputs(client, username, args.slug, args.out_dir / args.slug)
                sys.exit(1)

        if args.action in ("pull", "run"):
            saved = download_outputs(client, username, args.slug, args.out_dir / args.slug)
            print(f"[PULLED] {len(saved)} files into {args.out_dir / args.slug}")


if __name__ == "__main__":
    main()
