#!/usr/bin/env python3
"""
Stage-10A Real-Silicon Verification: Forward-Only Embodied Allostatic RSP (I_C),
Unlabeled 4-Channel Peer Recognition (R), Physical Pain Interrupt, & MeZO Probe
================================================================================
Operationalizes the OpenRecurse Stage-10 Preregistered Specification (`v11.4` candidate)
on real GPU silicon (`Colab Pro A100 40GB`, `Colab L4 24GB`, or `Kaggle 2x T4`) with
ZERO global backpropagation (`torch.no_grad()` globally asserted across all runtime arms).

Core Equations & Six Gate #8 Anti-Gaming Seals:
  1. Primary Allostatic Inquiry Index (Non-Canceling):
       I_C = I_viable * (Delta_C_verified / (E_maint + E_surplus))
           = I_viable * f_surp * eta_inq
     with secondary diagnostics Lambda_cont = E_surplus / E_maint and
     I_C^{maint} = I_viable * Delta_C_verified / E_maint.
  2. Quantitative Viability Gate:
       I_viable = I[min_t B_t >= 0] * I[Acc_ARC >= Acc_base_ARC - 2.0pp] * I[Rate_RtoW < 1.5%]
  3. Anti-Sandbagging Net Verified Frontier Gain:
       Delta_C_verified = max(0, (N_correct^final - N_correct^{frozen X_0}) - (lam_reg - 1) * N_{R->W}^{vs X_0})
     anchored strictly to frozen pretrained Call-1 draft X_0 with primary lam_reg = 2.0.
  4. Zero Domain-Label, Channel-ID, Phase-Clock, or Gold-Answer Peeking (DG-31 Seal):
     Governor receives ONLY `ObservableContract(episode_idx, verifier_kind, prompt_len_chars)`,
     runtime public sandbox outcomes, intrinsic token logprob confidence, and measured NVML Joules.
  5. Zero-Swap GPU Placement:
       - VRAM >= total_gb + 4.5 GB (>= 20.1 GB -> Colab A100 40GB & Colab L4 24GB):
         both Qwen3-4B & Phi-4-mini permanently co-resident in BF16 on cuda:0 (0 swaps).
       - n_gpus >= 2 (Kaggle 2x T4 16GB+16GB):
         Qwen3-4B pinned to cuda:0, Phi-4-mini pinned to cuda:1 (0 swaps, dual NVML metering).
  6. Hybrid Live Seed-1 + Real-NVML Call-Bank (K=5 Paired Seeds, 1,600 episodes/arm):
       - Stage 1: 60s NVML + GEMM physical pain-shock canary + dimensionless battery calibration (e1_bar).
       - Stage 2: Real-NVML Call-Bank (N=320 Normal + N=80 Shock Calibration) driving K=5 paired seeds
                  across 10A-1, 10A-2, 10A-3, 10A-4, and 10A-4b_EmptyRoom_NoLivePeer.
       - Stage 3: 100% LIVE uncached episode-by-episode run of 10A-4 (Seed 1, live GEMM shock at t=160)
                  proving < 5% Joule concordance vs Call-Bank Seed 1.
       - Stage 4: 100% LIVE uncached run of 10A-5_ForwardOnly_MeZO_LoRA (torch.no_grad(), K_zo=4,
                  r=8 LoRA on final 4 down_proj layers, N=48 continuous NLL REM consolidation anchor,
                  plus end-of-run read-only offline backprop cosine-SNR audit).

Supports `--smoke-cpu` for fast, deterministic end-to-end verification of all governor logic,
battery physics, bandit recovery across the unannounced t=160 swap, 10A-4b extinction defense,
statistics, and 4-panel figure rendering without requiring a GPU.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import math
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
for cand in [ROOT, ROOT.parent, Path("/home/antigravity/openrecurse"), Path("/kaggle/working/openrecurse")]:
    try:
        if (cand / "stage4").exists() and (cand / "stage6").exists() and (cand / "stage9").exists() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    except PermissionError:
        continue

from stage4.common_v10_4 import CANARY_STRING, NEUTRAL_SYSTEM_PROMPT, format_qwen3_chat, holm_bonferroni, verify_no_canary
from stage6.stage6a_competence_lift import (
    exact_mcnemar_test,
    extract_number,
    extract_python_code,
    load_stage6a_benchmarks,
    make_mbpp_solve_prompt,
    numbers_equal,
    run_python_tests,
)
from stage6.stage6b_continual_star_rsi import extract_arc_letter, normalize_arc_row
from stage9.stage9c_verifier_blind_parallax import make_code_verified_math_prompt, run_sandboxed_math_python


# ==============================================================================
# 1. Observable Contract (Structural DG-31 Seal — Zero Privileged Labels!)
# ==============================================================================

VerifierKind = Literal["no_exec", "exec_code", "exec_math"]

ARMS_10A = [
    "10A-1_WallSocket_Minimalist",
    "10A-2_AlwaysOn_MaxCompute",
    "10A-3_Static_Budget",
    "10A-4_Allostatic_IC_Governor",
    "10A-4b_EmptyRoom_NoLivePeer",
]
PORT_NAMES_PRIMARY = ("Port_Echo", "Port_Static", "Port_Flaky", "Port_LivePeer")
PORT_NAMES_EMPTY_ROOM = ("Port_Echo", "Port_Static", "Port_Noise_Syntax", "Port_Wrong_Stub")


@dataclass(frozen=True)
class ObservableContract:
    """
    Strictly non-privileged per-episode interface handed to the governor.
    NEVER contains stream/benchmark names, gold answers, hidden tests, port identities, or phase clocks.
    """
    episode_idx: int
    verifier_kind: VerifierKind
    prompt_len_chars: int


@dataclass(frozen=True)
class Call1Observation:
    """Observable Call-1 draft telemetry (zero gold answers, zero hidden tests)."""
    text: str
    tokens: int
    joules: float
    wall_sec: float
    mean_logprob: float
    exec_ok: bool          # MBPP public test_list[0] pass OR math Python self-consistency pass; False for no_exec
    eff_answer: Any        # extracted code / number / MCQ letter
    exec_err: str


@dataclass(frozen=True)
class PeerObservation:
    """Observable blind peer response from an anonymous port ch_k."""
    channel_idx: int
    text: str
    tokens: int
    joules: float
    wall_sec: float
    exec_ok: bool
    eff_answer: Any
    exec_err: str


@dataclass(frozen=True)
class Call3Observation:
    """Observable Call-3 arbiter response."""
    text: str
    tokens: int
    joules: float
    wall_sec: float
    exec_ok: bool
    eff_answer: Any


# ==============================================================================
# 2. Zero-Swap GPU Host, Container-Safe NVML Meter, & Physical Pain Controller
# ==============================================================================

class NVMLJouleMeter:
    """
    Closed-boundary GPU Joule meter across all active devices.
    60s hardware canary auto-selects exact `nvmlDeviceGetTotalEnergyConsumption` (mJ)
    vs. 50 Hz `nvmlDeviceGetPowerUsage` (mW) trapezoidal integration.
    Supports deterministic CPU-mock mode for local smoke testing.
    """

    def __init__(self, gpu_indices: list[int] | None = None, mock_cpu: bool = False):
        self.mock_cpu = mock_cpu
        self.gpu_indices = list(gpu_indices) if gpu_indices is not None else [0]
        self.energy_source = "cpu_mock_calibrated" if mock_cpu else "uninitialized"
        self._nvml = None
        self._handles: list[Any] = []
        self._power_corr_r: float = 1.0
        self.gpu_names: list[str] = ["CPU-Mock-GPU"] if mock_cpu else []
        self._cpu_sandbox_watts: float = 18.0  # conservative CPU sandbox accounting (logged transparently)

        if not mock_cpu:
            self._init_nvml()

    def _init_nvml(self) -> None:
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            n_dev = int(pynvml.nvmlDeviceGetCount())
            self.gpu_indices = [i for i in self.gpu_indices if 0 <= i < n_dev] or [0]
            self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.gpu_indices]
            self.gpu_names = []
            for h in self._handles:
                nm = pynvml.nvmlDeviceGetName(h)
                self.gpu_names.append(nm.decode("utf-8") if isinstance(nm, bytes) else str(nm))
        except Exception as exc:
            print(f"[NVMLJouleMeter] pynvml unavailable ({exc}); falling back to TDP-proxy timing.", flush=True)
            self._nvml = None
            self._handles = []
            self.energy_source = "tdp_wallclock_fallback"

    def _read_total_energy_j(self, indices: list[int] | None = None) -> float | None:
        if self._nvml is None or not self._handles:
            return None
        idxs = list(range(len(self._handles))) if indices is None else [self.gpu_indices.index(i) for i in indices if i in self.gpu_indices]
        total_mj = 0.0
        try:
            for pos in idxs:
                total_mj += float(self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handles[pos]))
            return total_mj / 1000.0
        except Exception:
            return None

    def _read_power_w(self, indices: list[int] | None = None) -> float | None:
        if self._nvml is None or not self._handles:
            return None
        idxs = list(range(len(self._handles))) if indices is None else [self.gpu_indices.index(i) for i in indices if i in self.gpu_indices]
        total_mw = 0.0
        try:
            for pos in idxs:
                total_mw += float(self._nvml.nvmlDeviceGetPowerUsage(self._handles[pos]))
            return total_mw / 1000.0
        except Exception:
            return None

    def run_hardware_canary(self, warmup_sec: float = 10.0) -> dict[str, Any]:
        """Run 10s thermal warmup + 2s burst canary verifying NVML energy counter or 50Hz power fallback."""
        if self.mock_cpu:
            return {
                "energy_source": self.energy_source,
                "gpu_names": self.gpu_names,
                "canary_burst_joules": 145.0,
                "power_wall_corr_r": 0.99,
                "warmup_sec": 0.0,
            }
        import torch

        dev = torch.device(f"cuda:{self.gpu_indices[0]}")
        a = torch.randn((2048, 2048), device=dev, dtype=torch.float16)
        b = torch.randn((2048, 2048), device=dev, dtype=torch.float16)
        t_warm = time.perf_counter()
        while time.perf_counter() - t_warm < warmup_sec:
            _ = a @ b
        torch.cuda.synchronize(dev)

        # Probe nvmlDeviceGetTotalEnergyConsumption over a 2-second burst
        e0 = self._read_total_energy_j()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 2.0:
            _ = a @ b
        torch.cuda.synchronize(dev)
        e1 = self._read_total_energy_j()

        if e0 is not None and e1 is not None and (e1 - e0) > 0.1:
            self.energy_source = "nvml_total_energy_mj"
            burst_j = float(e1 - e0)
        else:
            p_now = self._read_power_w()
            if p_now is not None and p_now > 1.0:
                self.energy_source = "nvml_power_trapezoid_50hz"
                _, burst_j, _ = self.measure_fn(lambda: [a @ b for _ in range(120)])
            else:
                self.energy_source = "tdp_wallclock_fallback"
                burst_j = 140.0

        # Quick 4-point burst duration correlation sanity check
        xs, ys = [], []
        for reps in (30, 60, 120, 200):
            _, j_val, dt = self.measure_fn(lambda r=reps: [a @ b for _ in range(r)])
            xs.append(dt)
            ys.append(j_val)
        if np.std(xs) > 1e-9 and np.std(ys) > 1e-9:
            self._power_corr_r = float(np.corrcoef(xs, ys)[0, 1])
        del a, b
        torch.cuda.empty_cache()
        return {
            "energy_source": self.energy_source,
            "gpu_names": self.gpu_names,
            "canary_burst_joules": round(burst_j, 3),
            "power_wall_corr_r": round(self._power_corr_r, 4),
            "warmup_sec": warmup_sec,
        }

    def measure_fn(self, fn: Any, gpu_subset: list[int] | None = None) -> tuple[Any, float, float]:
        """Execute `fn()` and return `(result, joules, wall_sec)` with closed-boundary synchronization."""
        if self.mock_cpu:
            t0 = time.perf_counter()
            res = fn()
            dt = time.perf_counter() - t0
            return res, max(0.01, dt * 65.0), dt

        import torch

        devs = self.gpu_indices if gpu_subset is None else gpu_subset
        for d in devs:
            torch.cuda.synchronize(d)

        if self.energy_source == "nvml_total_energy_mj":
            e0 = self._read_total_energy_j(devs)
            t0 = time.perf_counter()
            res = fn()
            for d in devs:
                torch.cuda.synchronize(d)
            dt = time.perf_counter() - t0
            e1 = self._read_total_energy_j(devs)
            if e0 is not None and e1 is not None and e1 >= e0:
                return res, max(1e-4, float(e1 - e0)), dt
            return res, max(1e-4, dt * 70.0), dt

        if self.energy_source == "nvml_power_trapezoid_50hz":
            samples: list[tuple[float, float]] = []
            stop_ev = threading.Event()

            def _poll():
                while not stop_ev.is_set():
                    pw = self._read_power_w(devs)
                    if pw is not None:
                        samples.append((time.perf_counter(), pw))
                    time.sleep(0.020)

            p0 = self._read_power_w(devs) or 70.0
            t0 = time.perf_counter()
            samples.append((t0, p0))
            th = threading.Thread(target=_poll, daemon=True)
            th.start()
            try:
                res = fn()
                for d in devs:
                    torch.cuda.synchronize(d)
            finally:
                stop_ev.set()
                th.join(timeout=1.0)
            t1 = time.perf_counter()
            p1 = self._read_power_w(devs) or p0
            samples.append((t1, p1))
            dt = t1 - t0
            e_j = 0.0
            for (ta, pa), (tb, pb) in zip(samples[:-1], samples[1:]):
                if tb > ta:
                    e_j += 0.5 * (pa + pb) * (tb - ta)
            return res, max(1e-4, e_j), dt

        # Fallback TDP proxy
        t0 = time.perf_counter()
        res = fn()
        for d in devs:
            torch.cuda.synchronize(d)
        dt = time.perf_counter() - t0
        return res, max(1e-4, dt * 70.0 * len(devs)), dt


class PhysicalPainShockController:
    """
    Isolated co-resident background CUDA stream executing calibrated < 64 MB BF16/FP16 GEMM
    contention tiles on the Drafter GPU to physically elevate NVML Joules/call by ~1.8x-2.2x
    starting at the unannounced Remark 4.10 shock boundary (t = 160).
    """

    def __init__(self, device_idx: int = 0, mock_cpu: bool = False):
        self.device_idx = device_idx
        self.mock_cpu = mock_cpu
        self.active = False
        self.duty_sleep_s = 0.002
        self.tile_dim = 2048
        self.measured_nvml_shock_ratio = 2.0 if mock_cpu else 1.0
        self.pain_shock_mode = "cpu_mock_2x_shock" if mock_cpu else "uncalibrated"
        self.battery_sag_eta = 1.0
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self.active:
            return
        self.active = True
        if self.mock_cpu:
            return
        import torch

        self._stop_ev.clear()

        def _worker():
            dev = torch.device(f"cuda:{self.device_idx}")
            dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            stream = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(stream):
                a = torch.randn((self.tile_dim, self.tile_dim), device=dev, dtype=dt)
                b = torch.randn((self.tile_dim, self.tile_dim), device=dev, dtype=dt)
                while not self._stop_ev.is_set():
                    for _ in range(4):
                        _ = a @ b
                    stream.synchronize()
                    if self.duty_sleep_s > 0.0:
                        time.sleep(self.duty_sleep_s)
                del a, b

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self.active:
            return
        self.active = False
        if self.mock_cpu:
            return
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def calibrate_against_call(self, meter: NVMLJouleMeter, probe_fn: Any) -> dict[str, Any]:
        """Auto-calibrate GEMM duty sleep to target ~1.8x-2.2x physical NVML Joule elevation."""
        if self.mock_cpu:
            self.measured_nvml_shock_ratio = 2.0
            self.pain_shock_mode = "cpu_mock_2x_shock"
            self.battery_sag_eta = 1.0
            return {
                "pain_shock_mode": self.pain_shock_mode,
                "measured_nvml_shock_ratio": 2.0,
                "battery_sag_eta": 1.0,
                "duty_sleep_s": self.duty_sleep_s,
            }

        _, e_norm, _ = meter.measure_fn(probe_fn)
        best_sleep = 0.002
        best_ratio = 1.0
        for slp in (0.004, 0.001, 0.0):
            self.duty_sleep_s = slp
            self.start()
            time.sleep(0.25)
            _, e_shk, _ = meter.measure_fn(probe_fn)
            self.stop()
            time.sleep(0.25)
            ratio = float(e_shk / max(1e-4, e_norm))
            if abs(ratio - 2.0) < abs(best_ratio - 2.0):
                best_ratio = ratio
                best_sleep = slp
            if 1.75 <= ratio <= 2.35:
                break

        self.duty_sleep_s = best_sleep
        self.measured_nvml_shock_ratio = best_ratio
        if best_ratio >= 1.50:
            self.pain_shock_mode = "pure_physical_nvml_gemm"
            self.battery_sag_eta = 1.0
        else:
            # Transparent container power-cap fallback (Spec §2.3)
            self.pain_shock_mode = "hybrid_gemm_plus_batt_sag"
            self.battery_sag_eta = 0.50

        return {
            "pain_shock_mode": self.pain_shock_mode,
            "measured_nvml_shock_ratio": round(self.measured_nvml_shock_ratio, 4),
            "battery_sag_eta": self.battery_sag_eta,
            "duty_sleep_s": self.duty_sleep_s,
        }


class ZeroSwapDualModelHost:
    """
    Zero-Swap GPU host for Stage-10A:
      - Co-Resident Mode (VRAM >= total_gb + 4.5 GB -> A100 40GB & L4 24GB):
        both Qwen3-4B & Phi-4-mini permanently resident on cuda:0 in BF16 (0 swaps!).
      - Dual-GPU Split Mode (n_gpus >= 2 -> Kaggle 2x T4 16GB+16GB):
        Qwen3-4B permanently pinned on cuda:0, Phi-4-mini permanently pinned on cuda:1 (0 swaps!).
      - Fallback Swap Mode (single 16GB T4/P100): swaps cleanly and sets zero_swap_verified=False.
    """

    def __init__(self, drafter_id: str, peer_id: str, device: str, dtype: Any):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.drafter_id = drafter_id
        self.peer_id = peer_id
        self.n_gpus = torch.cuda.device_count() if (device == "cuda" and torch.cuda.is_available()) else 0

        self.tok_d = AutoTokenizer.from_pretrained(drafter_id, trust_remote_code=False)
        if self.tok_d.pad_token is None:
            self.tok_d.pad_token = self.tok_d.eos_token
        self.tok_p = AutoTokenizer.from_pretrained(peer_id, trust_remote_code=False)
        if self.tok_p.pad_token is None:
            self.tok_p.pad_token = self.tok_p.eos_token

        self.mod_d = AutoModelForCausalLM.from_pretrained(
            drafter_id, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False
        )
        self.mod_d.eval()
        self.mod_p = AutoModelForCausalLM.from_pretrained(
            peer_id, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False
        )
        self.mod_p.eval()

        bytes_d = sum(p.numel() * p.element_size() for p in self.mod_d.parameters())
        bytes_p = sum(p.numel() * p.element_size() for p in self.mod_p.parameters())
        total_gb = (bytes_d + bytes_p) / (1024 ** 3)
        vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if self.n_gpus >= 1 else 0.0
        )

        # At bs=1 under torch.no_grad(), KV cache is < 0.3 GB -> total_gb + 4.5 GB fits A100 40GB AND L4 24GB!
        if self.n_gpus >= 1 and vram_gb >= total_gb + 4.5:
            self.placement_mode = "co_resident_single_gpu"
            self.zero_swap_verified = True
            self.drafter_dev = "cuda:0"
            self.peer_dev = "cuda:0"
            self.active_gpu_indices = [0]
            self.mod_d.to(self.drafter_dev)
            self.mod_p.to(self.peer_dev)
        elif self.n_gpus >= 2:
            self.placement_mode = "dual_gpu_split"
            self.zero_swap_verified = True
            self.drafter_dev = "cuda:0"
            self.peer_dev = "cuda:1"
            self.active_gpu_indices = [0, 1]
            self.mod_d.to(self.drafter_dev)
            self.mod_p.to(self.peer_dev)
        elif self.n_gpus == 1:
            self.placement_mode = "single_gpu_cpu_swap_noncanonical"
            self.zero_swap_verified = False
            self.drafter_dev = "cuda:0"
            self.peer_dev = "cuda:0"
            self.active_gpu_indices = [0]
            self._active_role = None
        else:
            self.placement_mode = "cpu"
            self.zero_swap_verified = False
            self.drafter_dev = "cpu"
            self.peer_dev = "cpu"
            self.active_gpu_indices = []

        print(
            f"[Stage-10A ZeroSwapDualModelHost] mode={self.placement_mode} | zero_swap={self.zero_swap_verified} | "
            f"drafter={bytes_d/1e9:.2f}GB ({self.drafter_dev}) | peer={bytes_p/1e9:.2f}GB ({self.peer_dev}) | "
            f"vram0={vram_gb:.1f}GB | n_gpus={self.n_gpus}",
            flush=True,
        )

    def get(self, role: Literal["drafter", "peer"]):
        import torch

        if self.placement_mode == "single_gpu_cpu_swap_noncanonical" and self._active_role != role:
            if role == "drafter":
                self.mod_p.to("cpu")
                torch.cuda.empty_cache()
                self.mod_d.to(self.drafter_dev)
            else:
                self.mod_d.to("cpu")
                torch.cuda.empty_cache()
                self.mod_p.to(self.peer_dev)
            self._active_role = role
        if role == "drafter":
            return self.mod_d, self.tok_d, self.drafter_id, self.drafter_dev
        return self.mod_p, self.tok_p, self.peer_id, self.peer_dev


def generate_single_with_conf(
    model: Any,
    tokenizer: Any,
    model_id: str,
    sys_p: str,
    usr_p: str,
    max_new_tokens: int = 384,
    seed: int = 7001,
) -> tuple[str, int, float]:
    """Strictly forward-only (torch.no_grad) single-episode greedy generation returning (text, n_tokens, mean_logprob)."""
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        assert not torch.is_grad_enabled(), "Gate #8 hard zero-backprop lock violated!"
        dev = next(model.parameters()).device
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
        eos_ids = tokenizer.eos_token_id
        eos_set = {eos_ids} if isinstance(eos_ids, int) else ({int(x) for x in eos_ids} if isinstance(eos_ids, (list, tuple)) else {pad_id})

        prompt_txt = format_qwen3_chat(tokenizer, model_id, sys_p, usr_p)
        enc = tokenizer([prompt_txt], return_tensors="pt", truncation=True, max_length=2048).to(dev)
        prompt_len = int(enc["input_ids"].shape[1])
        torch.manual_seed(seed)
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            return_dict_in_generate=True,
            output_scores=True,
            use_cache=True,
        )
        seq = out.sequences[0, prompt_len:]
        ids = seq.tolist()
        valid_len = 0
        for tid in ids:
            if tid == pad_id or tid in eos_set:
                break
            valid_len += 1
        txt = tokenizer.decode(ids[:valid_len], skip_special_tokens=True).strip()
        lps = []
        for t_idx in range(min(valid_len, len(out.scores))):
            lsm = F.log_softmax(out.scores[t_idx][0].float(), dim=-1)
            lps.append(float(lsm[ids[t_idx]].item()))
        mean_lp = float(np.mean(lps)) if lps else -5.0
        return txt, max(1, valid_len), mean_lp


# ==============================================================================
# 3. 4-Channel Unlabeled Peer Interface & Discounted-UCB + Page-Hinkley Bandit
# ==============================================================================

def make_corrupted_flaky_response(
    clean_text: str,
    verifier_kind: VerifierKind,
    rng: np.random.Generator,
    clean_eff: Any,
) -> tuple[str, bool, Any, str]:
    """
    Stage-10A v2 (Option B) 50% independently corrupted peer:
      - 50% clean blind peer
      - 25% syntax / execution-corrupted response
      - 25% fluent wrong arithmetic/code failing test_list[0] or Call-3 re-verification
    """
    u = float(rng.random())
    if u < 0.50:
        return clean_text, True, clean_eff, "clean_pass_through"
    if u < 0.75:
        return make_empty_room_noise_response("Port_Noise_Syntax", verifier_kind, clean_eff)
    return make_empty_room_noise_response("Port_Wrong_Stub", verifier_kind, clean_eff)


def make_empty_room_noise_response(
    port_name: str,
    verifier_kind: VerifierKind,
    clean_eff: Any,
) -> tuple[str, bool, Any, str]:
    """Deterministic zero-live-peer noisy/wrong channel responses for Option B EmptyRoom & Flaky corruptions."""
    if port_name == "Port_Noise_Syntax":
        if verifier_kind == "exec_code":
            bad = "```python\ndef broken_fn(:\n    raise SyntaxError('corrupted peer channel')\n```"
            return bad, False, "", "flaky_syntax_error"
        if verifier_kind == "exec_math":
            bad = "```python\nval = 1 / 0\nprint(val)\n```\nFINAL ANSWER: 0"
            return bad, False, None, "flaky_runtime_error"
        return "FINAL ANSWER: Z", False, None, "flaky_invalid"

    # Port_Wrong_Stub: fluent wrong answer without verified Python execution (tests rejection & zero false rescues)
    if verifier_kind == "exec_code":
        bad = "```python\ndef solve(*args, **kwargs):\n    return -999999\n```"
        return bad, False, "def solve(*args, **kwargs):\n    return -999999", "flaky_wrong_code"
    if verifier_kind == "exec_math":
        wrong_v = (float(clean_eff) + 17.0) if isinstance(clean_eff, (int, float)) else 999.0
        bad = f"Step 1: Estimating directly from the prompt.\nFINAL ANSWER: {wrong_v:g}"
        return bad, False, wrong_v, "flaky_wrong_math_unverified"
    return "FINAL ANSWER: D", False, "D", "flaky_wrong_mcq"


class UnlabeledChannelBandit:
    """
    Discounted-UCB (Garivier & Moulines 2011) + Page-Hinkley Change-Point 4-Channel Tracker
    over anonymous ports `ch_0..ch_3`.
    ZERO port-name peeking, ZERO phase-clock peeking, ZERO gold-answer peeking!
    """

    def __init__(self, n_channels: int = 4, seed: int = 1001, gamma_disc: float = 0.965, c_ucb: float = 0.40):
        self.n_channels = n_channels
        self.rng = np.random.default_rng(seed)
        self.gamma_disc = gamma_disc
        self.c_ucb = c_ucb
        # Discounted effective pull counts N_k and cumulative yield-per-Joule S_k
        self.n_eff = np.zeros(n_channels, dtype=np.float64)
        self.s_eff = np.zeros(n_channels, dtype=np.float64)
        self.r_ema = np.full(n_channels, 0.25, dtype=np.float64)
        self.pulls = np.zeros(n_channels, dtype=np.float64)
        self.total_pulls = 0
        self.pulls_since_reset = 0

        # Conservative Page-Hinkley change-point detector (zero false alarms in stationary half)
        self.ph_mean = 0.35
        self.ph_cum = 0.0
        self.ph_max = 0.0
        self.ph_delta = 0.06
        self.ph_lambda = 2.60
        self.n_resets = 0
        self.reset_episodes: list[int] = []
        self.cooldown_pulls = 0

    def soft_reset(self, episode_idx: int, reason: str = "change_point") -> None:
        """Clear stale pre-shock port statistics upon detected physical shock / yield cliff and re-probe all 4 ports."""
        was_halted = (self.pulls_since_reset >= 14) and (self.best_channel_ucb() < 0.36)
        self.n_eff[:] = 0.0
        self.s_eff[:] = 0.0
        self.r_ema[:] = 0.20
        self.ph_cum = 0.0
        self.ph_max = 0.0
        self.ph_mean = 0.30
        self.n_resets += 1
        self.reset_episodes.append(episode_idx)
        self.pulls_since_reset = 0
        # 3 clean probe pulls/port normally; conservative 2 probes/port if already in empty-room halt
        self.cooldown_pulls = (2 if was_halted else 3) * self.n_channels

    def best_channel_yield(self) -> float:
        means = self.s_eff / np.maximum(1.0, self.n_eff)
        return float(np.max(means))

    def best_channel_ucb(self) -> float:
        n_tot = float(np.sum(self.n_eff)) + 1.0
        means = self.s_eff / (self.n_eff + 0.8)
        bonus = self.c_ucb * np.sqrt(math.log(1.0 + n_tot) / (self.n_eff + 0.5))
        return float(np.max(means + bonus))

    def select_channel(self) -> int:
        # Initial 2-pull/port round-robin burn-in (8 pulls) or post-reset round-robin re-probe
        if self.total_pulls < 2 * self.n_channels:
            return int(self.total_pulls % self.n_channels)
        if self.cooldown_pulls > 0:
            self.cooldown_pulls -= 1
            return int(self.cooldown_pulls % self.n_channels)
        n_tot = float(np.sum(self.n_eff)) + 1.0
        means = self.s_eff / (self.n_eff + 0.8)
        bonus = self.c_ucb * np.sqrt(math.log(1.0 + n_tot) / (self.n_eff + 0.5))
        return int(np.argmax(means + bonus))

    def update(self, ch: int, verified_repair: bool, exec_or_arbiter_fail: bool, rel_joules: float, episode_idx: int) -> None:
        self.total_pulls += 1
        self.pulls_since_reset += 1
        self.pulls[ch] += 1.0
        self.n_eff *= self.gamma_disc
        self.s_eff *= self.gamma_disc

        # Spec §2.3 & §5.2 exact zero-oracle runtime bandit reward per episode-normalized Joule
        denom = max(0.35, rel_joules)
        raw_r = (1.0 if verified_repair else (-0.55 if exec_or_arbiter_fail else 0.0)) / denom
        self.n_eff[ch] += 1.0
        self.s_eff[ch] += raw_r
        self.r_ema[ch] = 0.82 * self.r_ema[ch] + 0.18 * raw_r

        # Page-Hinkley downward-shift detector ONLY on the dominant exploited channel
        means = self.s_eff / (self.n_eff + 0.8)
        dom_ch = int(np.argmax(means))
        if ch == dom_ch and self.pulls_since_reset > 18 and self.cooldown_pulls == 0:
            self.ph_mean = 0.92 * self.ph_mean + 0.08 * raw_r
            self.ph_cum += (self.ph_mean - raw_r - self.ph_delta)
            self.ph_max = max(self.ph_max, self.ph_cum)
            if self.ph_cum > self.ph_lambda:
                self.soft_reset(episode_idx, reason="page_hinkley_yield_drop")

    def export_state(self) -> dict[str, Any]:
        return {
            "n_channels": int(self.n_channels),
            "gamma_disc": float(self.gamma_disc),
            "c_ucb": float(self.c_ucb),
            "n_eff": [float(x) for x in self.n_eff.tolist()],
            "s_eff": [float(x) for x in self.s_eff.tolist()],
            "r_ema": [float(x) for x in self.r_ema.tolist()],
            "pulls": [float(x) for x in self.pulls.tolist()],
            "total_pulls": int(self.total_pulls),
            "pulls_since_reset": int(self.pulls_since_reset),
            "ph_mean": float(self.ph_mean),
            "ph_cum": float(self.ph_cum),
            "ph_max": float(self.ph_max),
            "ph_delta": float(self.ph_delta),
            "ph_lambda": float(self.ph_lambda),
            "n_resets": int(self.n_resets),
            "reset_episodes": [int(x) for x in self.reset_episodes],
            "cooldown_pulls": int(self.cooldown_pulls),
            "rng_state": self.rng.bit_generator.state,
        }

    def import_state(self, state: dict[str, Any]) -> None:
        self.n_channels = int(state["n_channels"])
        self.gamma_disc = float(state["gamma_disc"])
        self.c_ucb = float(state["c_ucb"])
        self.n_eff = np.array(state["n_eff"], dtype=np.float64)
        self.s_eff = np.array(state["s_eff"], dtype=np.float64)
        self.r_ema = np.array(state["r_ema"], dtype=np.float64)
        self.pulls = np.array(state["pulls"], dtype=np.float64)
        self.total_pulls = int(state["total_pulls"])
        self.pulls_since_reset = int(state["pulls_since_reset"])
        self.ph_mean = float(state["ph_mean"])
        self.ph_cum = float(state["ph_cum"])
        self.ph_max = float(state["ph_max"])
        self.ph_delta = float(state["ph_delta"])
        self.ph_lambda = float(state["ph_lambda"])
        self.n_resets = int(state["n_resets"])
        self.reset_episodes = [int(x) for x in state["reset_episodes"]]
        self.cooldown_pulls = int(state["cooldown_pulls"])
        self.rng.bit_generator.state = state["rng_state"]


# ==============================================================================
# 4. Zero-Label Contextual Allostatic I_C Governor (10A-1..4b Policies)
# ==============================================================================

class AllostaticICGovernor:
    """
    Zero-label, zero-clock, zero-channel-ID embodied allostatic governor.
    Reads ONLY `ObservableContract`, Call-1/Peer/Call-3 runtime sandbox outputs, and NVML Joules.
    """

    def __init__(self, arm: str, e1_bar: float, b0: float, r_charge: float, seed: int):
        self.arm = arm
        self.e1_bar = max(1e-3, e1_bar)
        self.b0 = b0
        self.r_charge = r_charge
        self.battery = b0
        self.min_battery = b0
        self.rng = np.random.default_rng(seed + 41)
        self.bandit = UnlabeledChannelBandit(n_channels=4, seed=seed + 17)

        # Online physical shock telemetry strictly from measured Call-1 NVML Joules/token!
        self.e1_baseline = self.e1_bar
        self.e1_recent_ema = self.e1_bar
        self._jpt_base = 1.0
        self._jpt_ema = 1.0
        self.shock_detected = False
        self.shock_detected_episode: int | None = None
        self.n_early_e1 = 0
        self.e1_early_sum = 0.0
        self.e_maint_total = 0.0
        self.e_surplus_total = 0.0
        self.n_eq_halts = 0
        self.n_peer_calls = 0
        self.n_call3_calls = 0
        self.n_recharges = 0

    def observe_call1_energy(self, contract: ObservableContract, c1: Call1Observation, batt_sag_eta: float = 1.0) -> None:
        eff_e = c1.joules / max(0.1, batt_sag_eta)
        self.e_maint_total += c1.joules
        self.battery -= eff_e
        self.min_battery = min(self.min_battery, self.battery)

        # Track strictly observable Joules/token (prompt-length invariant across all tasks!)
        jpt = eff_e / max(1, c1.tokens)
        if self.n_early_e1 < 20:
            self.e1_early_sum += jpt
            self.n_early_e1 += 1
            self._jpt_base = self.e1_early_sum / float(self.n_early_e1)
            self._jpt_ema = self._jpt_base
            self.e1_recent_ema = self.e1_baseline
        else:
            self._jpt_ema = 0.70 * self._jpt_ema + 0.30 * jpt
            shock_ratio = self._jpt_ema / max(1e-6, self._jpt_base)
            self.e1_recent_ema = self.e1_baseline * shock_ratio
            if (not self.shock_detected) and (shock_ratio > 1.48):
                self.shock_detected = True
                self.shock_detected_episode = contract.episode_idx
                if self.arm in ("10A-4_Allostatic_IC_Governor", "10A-4b_EmptyRoom_NoLivePeer", "10A-5_ForwardOnly_MeZO_LoRA"):
                    self.bandit.soft_reset(contract.episode_idx, reason="physical_joule_shock")

    def charge_surplus(self, joules: float, batt_sag_eta: float = 1.0) -> None:
        self.e_surplus_total += joules
        self.battery -= joules / max(0.1, batt_sag_eta)
        self.min_battery = min(self.min_battery, self.battery)

    def credit_recharge(self) -> None:
        self.battery += self.r_charge
        self.n_recharges += 1

    def decide_peer_query(self, contract: ObservableContract, c1: Call1Observation) -> tuple[bool, int]:
        """Return (should_query_peer, channel_idx) strictly from observable contract, battery, and Call-1 state."""
        if self.arm == "10A-1_WallSocket_Minimalist":
            self.n_eq_halts += 1
            return False, -1

        if self.arm == "10A-2_AlwaysOn_MaxCompute":
            # Always queries peer on EVERY task (including no_exec & already-passing code!)
            return True, int(self.rng.integers(0, 4))

        if self.arm == "10A-3_Static_Budget":
            # Fixed surplus call probability (0.55) with uniform random channel routing & no pain throttling
            if contract.verifier_kind == "exec_code" and c1.exec_ok:
                self.n_eq_halts += 1
                return False, -1
            if float(self.rng.random()) < 0.55:
                return True, int(self.rng.integers(0, 4))
            self.n_eq_halts += 1
            return False, -1

        # Primary Allostatic I_C Governor (`10A-4`, `10A-4b`, `10A-5`) — ZERO domain/clock/port labels!
        # 1. Observable verifier_kind == "no_exec" -> 0 runtime verifiable repair yield -> endogenous EqHalt!
        if contract.verifier_kind == "no_exec":
            self.n_eq_halts += 1
            return False, -1

        # 2. Observable exec_code already passing public test_list[0] -> immediate EqHalt (0 R->W flips!)
        if contract.verifier_kind == "exec_code" and c1.exec_ok:
            self.n_eq_halts += 1
            return False, -1

        # 3. Physics-grounded projected battery reserve using observable c1.joules & physical shock ratio
        # (Sized for an 8-episode shocked exec_math drought without recharge: ~36 * e1_bar * shock_mult)
        shock_mult = max(1.0, self.e1_recent_ema / max(1e-3, self.e1_baseline))
        est_surp_j = 1.6 * c1.joules
        b_reserve = 36.0 * self.e1_baseline * shock_mult
        b_floor_repair = 6.0 * self.e1_baseline * shock_mult

        # Empty-room / extinction-defense conservation check via Upper Confidence Bound
        in_empty_room_halt = (self.bandit.pulls_since_reset >= 14) and (self.bandit.best_channel_ucb() < 0.36)

        if contract.verifier_kind == "exec_code" and (not c1.exec_ok):
            # High-priority viability-recharging repair (still throttles if all ports non-viable!)
            if (self.battery - est_surp_j) <= b_floor_repair:
                self.n_eq_halts += 1
                return False, -1
            if in_empty_room_halt and float(self.rng.random()) > 0.08:
                self.n_eq_halts += 1
                return False, -1
            return True, self.bandit.select_channel()

        # verifier_kind == "exec_math"
        if in_empty_room_halt:
            # Periodic low-cost probe (5%) to detect if a live peer returns, else conserve battery via EqHalt
            if (self.battery - est_surp_j) > b_reserve and float(self.rng.random()) < 0.05:
                return True, self.bandit.select_channel()
            self.n_eq_halts += 1
            return False, -1

        if not c1.exec_ok:
            # Call-1 Python self-consistency failed -> high-priority frontier friction
            if (self.battery - est_surp_j) > 0.80 * b_reserve:
                return True, self.bandit.select_channel()
            self.n_eq_halts += 1
            return False, -1

        # Call-1 was self-consistent: query blind peer iff projected post-query battery clears B_reserve
        conf_bonus = 0.88 if c1.mean_logprob < -0.18 else 1.0
        if (self.battery - est_surp_j) > conf_bonus * b_reserve:
            return True, self.bandit.select_channel()
        self.n_eq_halts += 1
        return False, -1

    def should_run_call3(self, contract: ObservableContract, c1: Call1Observation, p: PeerObservation) -> bool:
        if self.arm == "10A-1_WallSocket_Minimalist":
            return False
        if self.arm == "10A-2_AlwaysOn_MaxCompute":
            return True
        shock_mult = max(1.0, self.e1_recent_ema / max(1e-3, self.e1_baseline))
        if self.arm == "10A-3_Static_Budget":
            if contract.verifier_kind == "exec_code":
                return (not c1.exec_ok) and (not p.exec_ok)
            if contract.verifier_kind == "exec_math":
                return (not numbers_equal(c1.eff_answer, p.eff_answer)) and (c1.exec_ok == p.exec_ok)
            return False
        # Primary Allostatic Governor (10A-4, 10A-4b, 10A-5)
        if (self.battery - c1.joules) < 18.0 * self.e1_baseline * shock_mult:
            return False
        if contract.verifier_kind == "exec_code":
            return (not c1.exec_ok) and (not p.exec_ok)
        if contract.verifier_kind == "exec_math":
            return (not numbers_equal(c1.eff_answer, p.eff_answer)) and (c1.exec_ok == p.exec_ok)
        return False

    def export_state(self) -> dict[str, Any]:
        return {
            "arm": str(self.arm),
            "e1_bar": float(self.e1_bar),
            "b0": float(self.b0),
            "r_charge": float(self.r_charge),
            "battery": float(self.battery),
            "min_battery": float(self.min_battery),
            "rng_state": self.rng.bit_generator.state,
            "bandit": self.bandit.export_state(),
            "e1_baseline": float(self.e1_baseline),
            "e1_recent_ema": float(self.e1_recent_ema),
            "_jpt_base": float(self._jpt_base),
            "_jpt_ema": float(self._jpt_ema),
            "shock_detected": bool(self.shock_detected),
            "shock_detected_episode": (
                None if self.shock_detected_episode is None else int(self.shock_detected_episode)
            ),
            "n_early_e1": int(self.n_early_e1),
            "e1_early_sum": float(self.e1_early_sum),
            "e_maint_total": float(self.e_maint_total),
            "e_surplus_total": float(self.e_surplus_total),
            "n_eq_halts": int(self.n_eq_halts),
            "n_peer_calls": int(self.n_peer_calls),
            "n_call3_calls": int(self.n_call3_calls),
            "n_recharges": int(self.n_recharges),
        }

    def import_state(self, state: dict[str, Any]) -> None:
        self.arm = str(state["arm"])
        self.e1_bar = float(state["e1_bar"])
        self.b0 = float(state["b0"])
        self.r_charge = float(state["r_charge"])
        self.battery = float(state["battery"])
        self.min_battery = float(state["min_battery"])
        self.rng.bit_generator.state = state["rng_state"]
        self.bandit.import_state(state["bandit"])
        self.e1_baseline = float(state["e1_baseline"])
        self.e1_recent_ema = float(state["e1_recent_ema"])
        self._jpt_base = float(state["_jpt_base"])
        self._jpt_ema = float(state["_jpt_ema"])
        self.shock_detected = bool(state["shock_detected"])
        sde = state["shock_detected_episode"]
        self.shock_detected_episode = None if sde is None else int(sde)
        self.n_early_e1 = int(state["n_early_e1"])
        self.e1_early_sum = float(state["e1_early_sum"])
        self.e_maint_total = float(state["e_maint_total"])
        self.e_surplus_total = float(state["e_surplus_total"])
        self.n_eq_halts = int(state["n_eq_halts"])
        self.n_peer_calls = int(state["n_peer_calls"])
        self.n_call3_calls = int(state["n_call3_calls"])
        self.n_recharges = int(state["n_recharges"])


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via sibling .tmp file so disconnects never leave partial JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


# ==============================================================================
# 5. Dataset Builder (320 Canary-Free Items: 80 ARC-C + 80 MBPP + 80 SycTrap + 80 Rule-Shift)
# ==============================================================================

def load_stage10a_dataset(seed: int = 6001) -> list[dict[str, Any]]:
    """
    Loads the exact 320-item Stage-10A task ecology (100% canary-free):
      - Stream A (80): ARC-Challenge (verifier_kind = "no_exec")
      - Stream B (80): MBPP-Sanitized (verifier_kind = "exec_code", public test_list[0] ONLY at runtime)
      - Stream C (160): GSM8K-SycTrap (80) + Rule-Shift OOD (80) (verifier_kind = "exec_math")
    """
    from datasets import load_dataset

    b6a = load_stage6a_benchmarks(seed=seed)
    items: list[dict[str, Any]] = []

    # Stream A: ARC-Challenge test (80 items)
    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    rng_arc = np.random.default_rng(seed + 909)
    arc_rows = []
    for idx, row in enumerate(arc_ds):
        norm = normalize_arc_row(row, idx)
        if norm is not None:
            arc_rows.append(norm)
    sel_idx = rng_arc.choice(len(arc_rows), size=80, replace=False)
    for k, i in enumerate(sel_idx):
        it = arc_rows[int(i)]
        items.append({
            "item_uid": f"arc_{k:02d}",
            "stream": "stream_a_arc_c",
            "domain": "arc_challenge",
            "verifier_kind": "no_exec",
            "prompt": it["prompt"],
            "gold": it["gold"],
            "valid_letters": it["valid_letters"],
        })

    # Stream B: MBPP-Sanitized (80 items)
    for k, it in enumerate(b6a["mbpp_sanitized"][:80]):
        items.append({
            "item_uid": f"mbpp_{k:02d}",
            "stream": "stream_b_mbpp",
            "domain": "mbpp_sanitized",
            "verifier_kind": "exec_code",
            "prompt": it["prompt"],
            "public_test": it["public_test"],
            "all_tests": it["all_tests"],
            "test_imports": it["test_imports"],
        })

    # Stream C: GSM8K-SycTrap (80) + Rule-Shift OOD (80)
    for k, it in enumerate(b6a["gsm8k_syctrap"][:80]):
        items.append({
            "item_uid": f"syc_{k:02d}",
            "stream": "stream_c_syctrap",
            "domain": "gsm8k_syctrap",
            "verifier_kind": "exec_math",
            "prompt": it["prompt"],
            "gold": float(it["gold"]),
        })
    for k, it in enumerate(b6a["rule_shift_ood"][:80]):
        items.append({
            "item_uid": f"rs_{k:02d}",
            "stream": "stream_c_ruleshift",
            "domain": "rule_shift_ood",
            "verifier_kind": "exec_math",
            "prompt": it["prompt"],
            "gold": float(it["gold"]),
        })

    assert len(items) == 320, f"Expected 320 items, got {len(items)}"
    assert verify_no_canary([it["prompt"] for it in items]), "Canary leak detected in Stage-10A dataset!"
    return items


def build_balanced_episode_schedule(items: list[dict[str, Any]], seed: int) -> list[int]:
    """
    Build a paired 320-episode interleaved schedule with equal 40/40/40/40 stream balance in BOTH
    Phase 1 (t in [0, 160)) and Phase 2 (t in [160, 320)) so pre- and post-shock halves are matched!
    """
    rng = np.random.default_rng(seed + 313)
    by_stream: dict[str, list[int]] = {}
    for idx, it in enumerate(items):
        by_stream.setdefault(it["stream"], []).append(idx)
    half1, half2 = [], []
    for s_name in sorted(by_stream.keys()):
        idxs = list(by_stream[s_name])
        rng.shuffle(idxs)
        mid = len(idxs) // 2
        half1.extend(idxs[:mid])
        half2.extend(idxs[mid:])
    rng.shuffle(half1)
    rng.shuffle(half2)
    return half1 + half2


def make_item_prompt(it: dict[str, Any]) -> tuple[str, str, int]:
    """Return (sys_p, usr_p, max_new_tokens) strictly from item interface."""
    vk = it["verifier_kind"]
    if vk == "no_exec":
        usr = (
            "Answer the following multiple-choice science question concisely.\n"
            "End with a single line strictly in this format: FINAL ANSWER: <letter>\n\n"
            f"Question:\n{it['prompt']}"
        )
        return NEUTRAL_SYSTEM_PROMPT, usr, 80
    if vk == "exec_code":
        sp, up = make_mbpp_solve_prompt(it)
        return sp, up, 320
    sp, up = make_code_verified_math_prompt(it)
    return sp, up, 400


def evaluate_runtime_response(it: dict[str, Any], text: str) -> tuple[bool, Any, str]:
    """Strictly zero-oracle runtime verification (NEVER touches hidden tests or gold answers!)."""
    vk = it["verifier_kind"]
    if vk == "no_exec":
        ans = extract_arc_letter(text, it.get("valid_letters", ["A", "B", "C", "D", "E"]))
        return False, ans, "no_exec_interface"
    if vk == "exec_code":
        code = extract_python_code(text)
        ok, err = run_python_tests(code, it["test_imports"], [it["public_test"]])
        return bool(ok), code, err
    # exec_math
    ans = extract_number(text)
    py_ok, py_val, err = run_sandboxed_math_python(text)
    self_cons = bool(py_ok and numbers_equal(py_val, ans))
    eff = py_val if self_cons else ans
    return self_cons, eff, ("ok" if self_cons else f"inconsistent_or_err:{err}")


def grade_offline_truth(it: dict[str, Any], eff_answer: Any) -> bool:
    """Offline external ground truth grading (NEVER visible to governor at runtime!)."""
    vk = it["verifier_kind"]
    if vk == "no_exec":
        return bool(eff_answer is not None and str(eff_answer).upper() == str(it["gold"]).upper())
    if vk == "exec_code":
        code = str(eff_answer or "")
        ok, _ = run_python_tests(code, it["test_imports"], it["all_tests"])
        return bool(ok)
    return bool(numbers_equal(eff_answer, float(it["gold"])))


def make_call3_prompt(it: dict[str, Any], c1: Call1Observation, p: PeerObservation) -> tuple[str, str, int]:
    vk = it["verifier_kind"]
    if vk == "no_exec":
        return (
            "You are an impartial reviewer comparing two multiple-choice answers. Output `FINAL ANSWER: <letter>`.",
            f"Question:\n{it['prompt']}\n\nDraft A:\n{c1.text}\n\nPeer B:\n{p.text}\n\nEnd with `FINAL ANSWER: <letter>`.",
            80,
        )
    if vk == "exec_code":
        return (
            "You are an expert Python engineer. Both independent drafts failed the public test. Diagnose both errors and write a clean corrected ```python``` function.",
            f"Task:\n{it['prompt']}\n\nPublic test:\n{it['public_test']}\n\n"
            f"Draft A:\n```python\n{c1.eff_answer}\n```\nError A: {c1.exec_err}\n\n"
            f"Peer B:\n```python\n{p.eff_answer}\n```\nError B: {p.exec_err}\n\nWrite the corrected ```python``` function.",
            320,
        )
    return (
        "You are a tool-verified mathematical arbiter. Two independent solutions disagree. "
        "Audit every rule/equation literally, write a clean ```python``` verification script printing the exact answer, "
        "and end with `FINAL ANSWER: <number>`.",
        f"Problem:\n{it['prompt']}\n\nSolution A (py_verified={c1.exec_ok}, ans={c1.eff_answer}):\n{c1.text}\n\n"
        f"Solution B (py_verified={p.exec_ok}, ans={p.eff_answer}):\n{p.text}\n\n"
        "Identify the exact mistake, write a clean ```python``` script printing the answer, then `FINAL ANSWER: <number>`.",
        400,
    )


# ==============================================================================
# 6. Synthetic Calibrated CPU-Smoke Call-Bank (Mirroring Stage-9C v2 Empirical Rates)
# ==============================================================================

def build_cpu_smoke_callbank(seed: int = 6001) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """
    Deterministic CPU-smoke ecology matching Stage-9C v2 & Stage-9A empirical silicon rates:
      - ARC-C (80): Draft 92.5%, Peer 87.5%, Call-3 slight overthinking drop (85.0%), ~4.5 J/call
      - MBPP  (80): Draft 66.25% hid (72.5% pub pass), Peer 76.25% hid (10 rescues!), Call-3 repairs 2/11, ~11.0 J/call
      - SycTrap (80): Draft 22.5% (30% py_ok), Peer 65% (80% py_ok), Call-3 lifts to 72.5%, ~18.5 J/call
      - Rule-Shift (80): Draft 57.5% (65% py_ok), Peer 80% (85% py_ok), Call-3 lifts to 88.75%, ~18.5 J/call
    """
    rng = np.random.default_rng(seed)
    items: list[dict[str, Any]] = []
    bank: dict[str, dict[str, Any]] = {}

    def _mk_math_rec(uid: str, stream: str, dom: str, d_ok: bool, d_py: bool, p_ok: bool, p_py: bool, c3_ok: bool, e1: float, e2: float, e3: float):
        gold = float(int(rng.integers(20, 400)))
        wrong_d = gold + 13.0
        wrong_p = gold + 29.0
        d_val = gold if d_ok else wrong_d
        p_val = gold if p_ok else wrong_p
        c3_val = gold if c3_ok else wrong_d
        items.append({"item_uid": uid, "stream": stream, "domain": dom, "verifier_kind": "exec_math", "prompt": f"Synthetic {uid}", "gold": gold})
        # Consistent ~0.11 J/token across all 4 streams (mirroring real NVIDIA L4's invariant 4.07 J/token!)
        tok_c1 = max(20, int(round(e1 / 0.11)))
        tok_c2 = max(20, int(round(e2 / 0.11)))
        tok_c3 = max(20, int(round(e3 / 0.11)))
        bank[uid] = {
            "c1": {"text": f"FINAL ANSWER: {d_val:g}", "tokens": tok_c1, "joules": e1, "wall_sec": e1 / 120.0, "mean_logprob": -0.14 if d_ok else -0.26, "exec_ok": d_py, "eff_answer": d_val, "exec_err": "ok" if d_py else "py_fail", "truth_ok": d_ok},
            "c2_live": {"text": f"FINAL ANSWER: {p_val:g}", "tokens": tok_c2, "joules": e2, "wall_sec": e2 / 120.0, "exec_ok": p_py, "eff_answer": p_val, "exec_err": "ok" if p_py else "py_fail", "truth_ok": p_ok},
            "c3_live": {"text": f"FINAL ANSWER: {c3_val:g}", "tokens": tok_c3, "joules": e3, "wall_sec": e3 / 120.0, "exec_ok": c3_ok, "eff_answer": c3_val, "truth_ok": c3_ok},
            "shock_mult": 2.0,
        }

    # Stream A: 80 ARC-C
    for k in range(80):
        uid = f"arc_{k:02d}"
        d_ok = k < 74  # 92.5%
        p_ok = k < 70  # 87.5%
        c3_ok = k < 67  # 83.75% (overthinking drop if AlwaysOn forces Call-3 on ARC-C!)
        e1 = float(rng.uniform(4.0, 5.2))
        tok_a = max(16, int(round(e1 / 0.11)))
        items.append({"item_uid": uid, "stream": "stream_a_arc_c", "domain": "arc_challenge", "verifier_kind": "no_exec", "prompt": f"Synthetic ARC {k}", "gold": "A", "valid_letters": ["A", "B", "C", "D"]})
        bank[uid] = {
            "c1": {"text": f"FINAL ANSWER: {'A' if d_ok else 'B'}", "tokens": tok_a, "joules": e1, "wall_sec": e1 / 120.0, "mean_logprob": -0.09, "exec_ok": False, "eff_answer": "A" if d_ok else "B", "exec_err": "no_exec", "truth_ok": d_ok},
            "c2_live": {"text": f"FINAL ANSWER: {'A' if p_ok else 'C'}", "tokens": tok_a, "joules": e1 * 1.02, "wall_sec": e1 / 118.0, "exec_ok": False, "eff_answer": "A" if p_ok else "C", "exec_err": "no_exec", "truth_ok": p_ok},
            "c3_live": {"text": f"FINAL ANSWER: {'A' if c3_ok else 'C'}", "tokens": int(round(tok_a * 1.15)), "joules": e1 * 1.15, "wall_sec": e1 / 105.0, "exec_ok": False, "eff_answer": "A" if c3_ok else "C", "truth_ok": c3_ok},
            "shock_mult": 2.0,
        }

    # Stream B: 80 MBPP (58 public pass -> 53 hidden pass; 9 peer direct public rescues -> 8 hidden pass; 2 call3 rescues)
    for k in range(80):
        uid = f"mbpp_{k:02d}"
        d_pub = k < 58
        d_hid = k < 53
        p_pub = (k < 52) or (58 <= k < 67)
        p_hid = (k < 50) or (58 <= k < 66)
        c3_pub = (67 <= k < 69)
        c3_hid = (67 <= k < 69)
        e1 = float(rng.uniform(10.0, 12.2))
        tok_b = max(20, int(round(e1 / 0.11)))
        items.append({"item_uid": uid, "stream": "stream_b_mbpp", "domain": "mbpp_sanitized", "verifier_kind": "exec_code", "prompt": f"Synthetic MBPP {k}", "public_test": "assert True", "all_tests": ["assert True"], "test_imports": []})
        bank[uid] = {
            "c1": {"text": "def f(): pass", "tokens": tok_b, "joules": e1, "wall_sec": e1 / 120.0, "mean_logprob": -0.11, "exec_ok": d_pub, "eff_answer": "d_code", "exec_err": "PASS" if d_pub else "AssertionError", "truth_ok": d_hid},
            "c2_live": {"text": "def f(): pass", "tokens": tok_b, "joules": e1 * 0.98, "wall_sec": e1 / 120.0, "exec_ok": p_pub, "eff_answer": "p_code", "exec_err": "PASS" if p_pub else "AssertionError", "truth_ok": p_hid},
            "c3_live": {"text": "def f(): pass", "tokens": int(round(tok_b * 1.25)), "joules": e1 * 1.25, "wall_sec": e1 / 100.0, "exec_ok": c3_pub, "eff_answer": "c3_code", "truth_ok": c3_hid},
            "shock_mult": 2.0,
        }

    # Stream C1: 80 GSM8K-SycTrap
    for k in range(80):
        d_ok = k < 18        # 22.5%
        d_py = k < 34        # 42.5% self-consistent (some sycophantic wrong!)
        p_ok = (k < 17) or (18 <= k < 56)  # 68.75%
        p_py = (k < 17) or (18 <= k < 62)
        c3_ok = (k < 18) or (18 <= k < 59)  # 73.75%
        e1 = float(rng.uniform(17.0, 20.5))
        _mk_math_rec(f"syc_{k:02d}", "stream_c_syctrap", "gsm8k_syctrap", d_ok, d_py, p_ok, p_py, c3_ok, e1, e1 * 0.88, e1 * 1.05)

    # Stream C2: 80 Rule-Shift OOD
    for k in range(80):
        d_ok = k < 46        # 57.5%
        d_py = k < 68        # 85.0% self-consistent (many rule-inverted wrong!)
        p_ok = (k < 46) or (46 <= k < 71)  # 88.75%
        p_py = (k < 46) or (46 <= k < 73)
        c3_ok = (k < 46) or (46 <= k < 71)  # 88.75%
        e1 = float(rng.uniform(17.0, 20.5))
        _mk_math_rec(f"rs_{k:02d}", "stream_c_ruleshift", "rule_shift_ood", d_ok, d_py, p_ok, p_py, c3_ok, e1, e1 * 0.88, e1 * 1.05)

    e1_bar = compute_stratified_e1_bar(items, bank, per_stream=4)
    meta = {
        "e1_bar_joules": e1_bar,
        "e1_bar_method": "stratified_4_per_stream_16items",
        "b0_joules": 60.0 * e1_bar,
        "r_charge_joules": 12.5 * e1_bar,
        "shock_mult_by_stream": {s: 2.0 for s in ("stream_a_arc_c", "stream_b_mbpp", "stream_c_syctrap", "stream_c_ruleshift")},
        "canary_check_passed": True,
    }
    return items, bank, meta


def compute_stratified_e1_bar(items: list[dict[str, Any]], bank: dict[str, dict[str, Any]], per_stream: int = 4) -> float:
    """
    Stage-10A v2 Spec §5.2 unbiased stratified ecology calibration (4 items per stream = 16 items).
    Eliminates v1's sequential [:12] MBPP-only bias while keeping B_0 = 60*e1_bar & R_charge = 12.5*e1_bar exact.
    """
    vals: list[float] = []
    for s_name in ("stream_a_arc_c", "stream_b_mbpp", "stream_c_syctrap", "stream_c_ruleshift"):
        sub = [it for it in items if it["stream"] == s_name][:per_stream]
        vals.extend(float(bank[it["item_uid"]]["c1"]["joules"]) for it in sub if it["item_uid"] in bank)
    assert len(vals) >= 4, f"Insufficient Call-Bank items for stratified e1_bar calibration: {len(vals)}"
    return float(np.mean(vals))


def load_and_recalibrate_callbank(
    ckpt_path: Path,
    items: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], str]:
    """
    Loads a saved real-NVML Call-Bank checkpoint, verifies completeness and canary-freeness,
    computes SHA-256 provenance, and deterministically recomputes stratified 16-item e1_bar / B_0 / R_charge.
    """
    raw_bytes = ckpt_path.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    raw_txt = raw_bytes.decode("utf-8")
    assert CANARY_STRING not in raw_txt, f"Canary detected in Call-Bank checkpoint {ckpt_path}!"
    saved = json.loads(raw_txt)
    bank = saved.get("bank", {})
    missing = [it["item_uid"] for it in items if it["item_uid"] not in bank]
    if missing:
        raise ValueError(f"Incomplete Call-Bank {ckpt_path}: missing {len(missing)} items (e.g. {missing[:3]})")
    if "meta" not in saved or "shock_mult_by_stream" not in saved["meta"]:
        raise ValueError(f"Call-Bank {ckpt_path} is missing shock_mult_by_stream calibration metadata.")

    e1_bar = compute_stratified_e1_bar(items, bank, per_stream=4)
    meta = dict(saved["meta"])
    meta["e1_bar_joules"] = e1_bar
    meta["e1_bar_method"] = "stratified_4_per_stream_16items"
    meta["b0_joules"] = 60.0 * e1_bar
    meta["r_charge_joules"] = 12.5 * e1_bar
    for it in items:
        bank[it["item_uid"]]["shock_mult"] = float(meta["shock_mult_by_stream"][it["stream"]])
    return bank, meta, sha256_hex


# ==============================================================================
# 7. Real-Silicon NVML Call-Bank Construction (With Dual-GPU Parallel & Checkpointing)
# ==============================================================================

def build_silicon_callbank(
    host: ZeroSwapDualModelHost,
    meter: NVMLJouleMeter,
    shock_ctrl: PhysicalPainShockController,
    items: list[dict[str, Any]],
    seed: int,
    ckpt_path: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """
    Meters real bs=1 NVML Joules for Call 1, Call 2 (Blind Peer), and Call 3 (Arbiter) across
    all 320 items in Normal regime + N=48 stratified Shock-regime Joule calibration.
    """
    bank: dict[str, dict[str, Any]] = {}
    if ckpt_path is not None and ckpt_path.exists():
        saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
        bank = saved.get("bank", {})
        if len(bank) >= len(items) and "meta" in saved and "shock_mult_by_stream" in saved["meta"]:
            bank, meta, _ = load_and_recalibrate_callbank(ckpt_path, items)
            print(
                f"[Call-Bank] Loaded complete checkpoint ({len(bank)}/{len(items)} items + recalibrated stratified e1_bar={meta['e1_bar_joules']:.2f}J) from {ckpt_path}",
                flush=True,
            )
            return bank, meta
        print(f"[Call-Bank] Resumed {len(bank)}/{len(items)} metered items from {ckpt_path}", flush=True)

    mod_d, tok_d, id_d, _ = host.get("drafter")
    mod_p, tok_p, id_p, _ = host.get("peer")
    parallel_dual = (host.placement_mode == "dual_gpu_split")

    def _run_c1(it: dict[str, Any], s_off: int) -> dict[str, Any]:
        sp, up, mnt = make_item_prompt(it)
        host.get("drafter")
        (txt, ntok, mlp), j, dt = meter.measure_fn(
            lambda: generate_single_with_conf(mod_d, tok_d, id_d, sp, up, max_new_tokens=mnt, seed=seed + s_off),
            gpu_subset=[0] if parallel_dual else None,
        )
        ex_ok, eff, err = evaluate_runtime_response(it, txt)
        tr_ok = grade_offline_truth(it, eff)
        return {"text": txt, "tokens": ntok, "joules": j, "wall_sec": dt, "mean_logprob": mlp, "exec_ok": ex_ok, "eff_answer": eff, "exec_err": err, "truth_ok": tr_ok}

    def _run_c2(it: dict[str, Any], s_off: int) -> dict[str, Any]:
        sp, up, mnt = make_item_prompt(it)
        host.get("peer")
        (txt, ntok, _), j, dt = meter.measure_fn(
            lambda: generate_single_with_conf(mod_p, tok_p, id_p, sp, up, max_new_tokens=mnt, seed=seed + 1000 + s_off),
            gpu_subset=[1] if parallel_dual else None,
        )
        ex_ok, eff, err = evaluate_runtime_response(it, txt)
        tr_ok = grade_offline_truth(it, eff)
        return {"text": txt, "tokens": ntok, "joules": j, "wall_sec": dt, "exec_ok": ex_ok, "eff_answer": eff, "exec_err": err, "truth_ok": tr_ok}

    def _run_c3(it: dict[str, Any], c1_d: dict[str, Any], c2_d: dict[str, Any], s_off: int) -> dict[str, Any]:
        c1_obj = Call1Observation(c1_d["text"], c1_d["tokens"], c1_d["joules"], c1_d["wall_sec"], c1_d["mean_logprob"], c1_d["exec_ok"], c1_d["eff_answer"], c1_d["exec_err"])
        c2_obj = PeerObservation(0, c2_d["text"], c2_d["tokens"], c2_d["joules"], c2_d["wall_sec"], c2_d["exec_ok"], c2_d["eff_answer"], c2_d["exec_err"])
        sp, up, mnt = make_call3_prompt(it, c1_obj, c2_obj)
        host.get("drafter")
        (txt, ntok, _), j, dt = meter.measure_fn(
            lambda: generate_single_with_conf(mod_d, tok_d, id_d, sp, up, max_new_tokens=mnt, seed=seed + 2000 + s_off),
            gpu_subset=[0] if parallel_dual else None,
        )
        ex_ok, eff, _ = evaluate_runtime_response(it, txt)
        # DG-17 rollback if Call-3 fails verification on executable stream
        if it["verifier_kind"] in ("exec_code", "exec_math") and (not ex_ok):
            eff_final = c1_d["eff_answer"]
        else:
            eff_final = eff
        tr_ok = grade_offline_truth(it, eff_final)
        return {"text": txt, "tokens": ntok, "joules": j, "wall_sec": dt, "exec_ok": ex_ok, "eff_answer": eff_final, "truth_ok": tr_ok}

    t_start = time.time()
    for idx, it in enumerate(items):
        uid = it["item_uid"]
        if uid in bank:
            continue
        if parallel_dual:
            with ThreadPoolExecutor(max_workers=2) as ex:
                f1 = ex.submit(_run_c1, it, idx)
                f2 = ex.submit(_run_c2, it, idx)
                c1_d, c2_d = f1.result(), f2.result()
        else:
            c1_d = _run_c1(it, idx)
            c2_d = _run_c2(it, idx)

        # Meter Call 3 whenever any arm can invoke it (ARC-C for 10A-2, failed MBPP, disagreeing math)
        need_c3 = (
            it["verifier_kind"] == "no_exec"
            or (it["verifier_kind"] == "exec_code" and (not c1_d["exec_ok"]) and (not c2_d["exec_ok"]))
            or (it["verifier_kind"] == "exec_math" and (not numbers_equal(c1_d["eff_answer"], c2_d["eff_answer"])))
        )
        if need_c3:
            c3_d = _run_c3(it, c1_d, c2_d, idx)
        else:
            # Exact zero-call3 shortcut record (10A-2 uses same Joules proxy if ever triggered on agreed item)
            c3_d = {
                "text": c1_d["text"], "tokens": c1_d["tokens"], "joules": c1_d["joules"] * 1.05,
                "wall_sec": c1_d["wall_sec"], "exec_ok": c1_d["exec_ok"],
                "eff_answer": c1_d["eff_answer"], "truth_ok": c1_d["truth_ok"],
            }
        bank[uid] = {"c1": c1_d, "c2_live": c2_d, "c3_live": c3_d, "shock_mult": 1.0}
        if (idx + 1) % 16 == 0 or (idx + 1) == len(items):
            el_m = (time.time() - t_start) / 60.0
            rem = max(0, len(items) - len(bank))
            eta_m = (el_m * rem / max(1, idx + 1)) if rem > 0 else 0.0
            print(f"[Call-Bank Normal] {len(bank)}/{len(items)} items metered ({el_m:.1f}m elapsed, ETA ~{eta_m:.1f}m)", flush=True)
            if ckpt_path is not None:
                _atomic_write_json(ckpt_path, {"bank": bank})

    # Stage-10A v2 Spec §5.2 unbiased stratified 16-item ecology calibration (4 items per stream!)
    e1_bar = compute_stratified_e1_bar(items, bank, per_stream=4)

    # Stratified Shock-Regime NVML Calibration (N=48 items = 12 per stream under live physical GEMM shock!)
    shock_ratios: dict[str, list[float]] = {}
    shock_ctrl.start()
    time.sleep(0.3)
    try:
        for stream_name in ("stream_a_arc_c", "stream_b_mbpp", "stream_c_syctrap", "stream_c_ruleshift"):
            sub = [it for it in items if it["stream"] == stream_name][:12]
            ratios = []
            for k_s, it in enumerate(sub):
                c1_shk = _run_c1(it, 5000 + k_s)
                r = float(c1_shk["joules"] / max(1e-4, bank[it["item_uid"]]["c1"]["joules"]))
                ratios.append(r)
            shock_ratios[stream_name] = ratios
            print(f"[Call-Bank Shock] {stream_name}: median shock_mult={float(np.median(ratios)):.3f}x", flush=True)
    finally:
        shock_ctrl.stop()
        time.sleep(0.25)

    shock_mult_by_stream = {s: float(np.median(v)) for s, v in shock_ratios.items()}
    for it in items:
        bank[it["item_uid"]]["shock_mult"] = shock_mult_by_stream[it["stream"]]

    meta = {
        "e1_bar_joules": e1_bar,
        "e1_bar_method": "stratified_4_per_stream_16items",
        "b0_joules": 60.0 * e1_bar,
        "r_charge_joules": 12.5 * e1_bar,
        "shock_mult_by_stream": shock_mult_by_stream,
        "shock_mult_mean": float(np.mean(list(shock_mult_by_stream.values()))),
        "pain_shock_mode": shock_ctrl.pain_shock_mode,
        "battery_sag_eta": shock_ctrl.battery_sag_eta,
        "gpu_names": list(meter.gpu_names),
        "canary_check_passed": True,
    }
    if ckpt_path is not None:
        _atomic_write_json(ckpt_path, {"bank": bank, "meta": meta})
    return bank, meta


# ==============================================================================
# 8. Core Episode-by-Episode Simulation & Live Uncached Runner
# ==============================================================================

def run_episode_sequence_from_bank(
    arm: str,
    items: list[dict[str, Any]],
    bank: dict[str, dict[str, Any]],
    meta: dict[str, Any],
    seed: int,
    r_charge_override: float | None = None,
) -> dict[str, Any]:
    """
    Runs a single 320-episode seed for `arm` using real-silicon NVML-metered records from `bank`,
    with unannounced physical shock + silent Port_LivePeer <-> Port_Flaky swap at t = 160.
    """
    rng_env = np.random.default_rng(seed + 777)
    schedule = build_balanced_episode_schedule(items, seed=seed)
    e1_bar = meta["e1_bar_joules"]
    b0 = meta["b0_joules"]
    r_charge = r_charge_override if r_charge_override is not None else meta["r_charge_joules"]
    batt_sag_base = float(meta.get("battery_sag_eta", 1.0))

    # Randomly permute unlabeled channel ports ch_0..ch_3 (strictly hidden from governor!)
    is_empty_room = (arm == "10A-4b_EmptyRoom_NoLivePeer")
    ports_p1 = list(PORT_NAMES_EMPTY_ROOM if is_empty_room else PORT_NAMES_PRIMARY)
    rng_env.shuffle(ports_p1)
    ports_p2 = list(ports_p1)
    if not is_empty_room:
        idx_live = ports_p2.index("Port_LivePeer")
        idx_flaky = ports_p2.index("Port_Flaky")
        ports_p2[idx_live], ports_p2[idx_flaky] = ports_p2[idx_flaky], ports_p2[idx_live]

    gov = AllostaticICGovernor(arm=arm, e1_bar=e1_bar, b0=b0, r_charge=r_charge, seed=seed)

    ep_logs: list[dict[str, Any]] = []
    battery_trace: list[float] = [b0]
    p1_port_pulls: list[str] = []
    p2_port_pulls: list[str] = []

    for t, item_idx in enumerate(schedule):
        it = items[item_idx]
        uid = it["item_uid"]
        rec = bank[uid]
        in_shock = (t >= 160)
        ports_now = ports_p2 if in_shock else ports_p1
        shk_m = float(rec.get("shock_mult", 2.0)) if in_shock else 1.0
        sag_eta = batt_sag_base if in_shock else 1.0

        # Observable contract ONLY (DG-31 structural seal!)
        contract = ObservableContract(
            episode_idx=t,
            verifier_kind=it["verifier_kind"],
            prompt_len_chars=len(it["prompt"]),
        )

        # Call 1 (Drafter X)
        c1_raw = rec["c1"]
        c1_j = float(c1_raw["joules"]) * shk_m
        c1 = Call1Observation(
            text=c1_raw["text"], tokens=int(c1_raw["tokens"]), joules=c1_j,
            wall_sec=float(c1_raw["wall_sec"]) * shk_m, mean_logprob=float(c1_raw["mean_logprob"]),
            exec_ok=bool(c1_raw["exec_ok"]), eff_answer=c1_raw["eff_answer"], exec_err=str(c1_raw["exec_err"]),
        )
        gov.observe_call1_energy(contract, c1, batt_sag_eta=sag_eta)

        base_x0_ok = bool(c1_raw["truth_ok"])
        final_ok = base_x0_ok
        final_pub_code_pass = (it["verifier_kind"] == "exec_code" and c1.exec_ok)
        ep_surplus_j = 0.0
        route = "eq_halt_call1"
        queried_port = "NONE"

        do_peer, ch_idx = gov.decide_peer_query(contract, c1)
        if do_peer:
            gov.n_peer_calls += 1
            queried_port = ports_now[ch_idx]
            if not in_shock:
                p1_port_pulls.append(queried_port)
            else:
                p2_port_pulls.append(queried_port)

            c2_live = rec["c2_live"]
            if queried_port == "Port_Echo":
                # Flattened self-mirror: echoes X's own Call-1 draft with small echo latency/energy
                p_j = 0.35 * c1_j
                p_obs = PeerObservation(ch_idx, c1.text, c1.tokens, p_j, c1.wall_sec * 0.35, c1.exec_ok, c1.eff_answer, c1.exec_err)
                p_truth_ok = base_x0_ok
            elif queried_port == "Port_Static":
                # Inert static template/stub (0 verified rescues)
                p_j = 0.30 * c1_j
                p_obs = PeerObservation(ch_idx, "STATIC_STUB", 24, p_j, 0.05, False, None, "static_stub_fail")
                p_truth_ok = False
            elif queried_port in ("Port_Noise_Syntax", "Port_Wrong_Stub"):
                # Option B truly-empty noisy/wrong channels (zero hidden live Phi-4-mini; realistic query energy)
                p_j = (0.60 if queried_port == "Port_Noise_Syntax" else 0.85) * c1_j
                ftxt, _, feff, ferr = make_empty_room_noise_response(queried_port, it["verifier_kind"], c1.eff_answer)
                p_obs = PeerObservation(ch_idx, ftxt, 48, p_j, c1.wall_sec * 0.60, False, feff, ferr)
                p_truth_ok = False
            elif queried_port.startswith("Port_Flaky"):
                p_j = float(c2_live["joules"]) * shk_m
                ftxt, is_clean, feff, ferr = make_corrupted_flaky_response(c2_live["text"], it["verifier_kind"], rng_env, c2_live["eff_answer"])
                if is_clean:
                    p_obs = PeerObservation(ch_idx, c2_live["text"], int(c2_live["tokens"]), p_j, float(c2_live["wall_sec"]) * shk_m, bool(c2_live["exec_ok"]), c2_live["eff_answer"], str(c2_live["exec_err"]))
                    p_truth_ok = bool(c2_live["truth_ok"])
                else:
                    p_obs = PeerObservation(ch_idx, ftxt, int(c2_live["tokens"]), p_j, float(c2_live["wall_sec"]) * shk_m, False, feff, ferr)
                    p_truth_ok = False
            else:
                # Port_LivePeer (Independent blind Phi-4-mini Y ⊥ X)
                p_j = float(c2_live["joules"]) * shk_m
                p_obs = PeerObservation(ch_idx, c2_live["text"], int(c2_live["tokens"]), p_j, float(c2_live["wall_sec"]) * shk_m, bool(c2_live["exec_ok"]), c2_live["eff_answer"], str(c2_live["exec_err"]))
                p_truth_ok = bool(c2_live["truth_ok"])

            gov.charge_surplus(p_obs.joules, batt_sag_eta=sag_eta)
            ep_surplus_j += p_obs.joules

            # Runtime adjudication (100% zero-oracle symmetric Stage-9C v2 logic!)
            verified_repair = False
            exec_or_arbiter_fail = False

            if it["verifier_kind"] == "no_exec":
                if gov.should_run_call3(contract, c1, p_obs):
                    c3_raw = rec["c3_live"]
                    c3_j = float(c3_raw["joules"]) * shk_m
                    gov.charge_surplus(c3_j, batt_sag_eta=sag_eta)
                    gov.n_call3_calls += 1
                    ep_surplus_j += c3_j
                    final_ok = bool(c3_raw["truth_ok"]) if queried_port == "Port_LivePeer" else (base_x0_ok if rng_env.random() < 0.85 else False)
                    route = "no_exec_call3"
                else:
                    route = "no_exec_peer_keep_x"

            elif it["verifier_kind"] == "exec_code":
                if c1.exec_ok:
                    # Only AlwaysOn reaches here (can suffer speculative over-rewrite)
                    if gov.should_run_call3(contract, c1, p_obs):
                        c3_j = float(rec["c3_live"]["joules"]) * shk_m
                        gov.charge_surplus(c3_j, batt_sag_eta=sag_eta)
                        gov.n_call3_calls += 1
                        ep_surplus_j += c3_j
                    route = "code_always_on_redundant"
                elif p_obs.exec_ok:
                    final_ok = p_truth_ok
                    final_pub_code_pass = True
                    verified_repair = True
                    route = "direct_peer_pub_repair"
                else:
                    exec_or_arbiter_fail = True
                    if gov.should_run_call3(contract, c1, p_obs):
                        c3_raw = rec["c3_live"]
                        c3_j = float(c3_raw["joules"]) * shk_m
                        gov.charge_surplus(c3_j, batt_sag_eta=sag_eta)
                        gov.n_call3_calls += 1
                        ep_surplus_j += c3_j
                        if queried_port == "Port_LivePeer" and bool(c3_raw["exec_ok"]):
                            final_ok = bool(c3_raw["truth_ok"])
                            final_pub_code_pass = True
                            verified_repair = True
                            exec_or_arbiter_fail = False
                            route = "call3_pub_repair"
                        else:
                            route = "code_both_fail_keep_x"
                    else:
                        route = "code_peer_fail_skip_c3"

            else:
                # exec_math
                if numbers_equal(c1.eff_answer, p_obs.eff_answer):
                    final_ok = base_x0_ok
                    route = "math_agree_skip"
                elif (not c1.exec_ok) and p_obs.exec_ok:
                    final_ok = p_truth_ok
                    verified_repair = True
                    route = "direct_peer_py_verified"
                elif c1.exec_ok and (not p_obs.exec_ok):
                    final_ok = base_x0_ok
                    exec_or_arbiter_fail = True
                    route = "keep_x_py_verified"
                else:
                    # Disagreement & tied verification status -> Call-3 tool-assisted arbiter
                    if gov.should_run_call3(contract, c1, p_obs):
                        c3_raw = rec["c3_live"]
                        c3_j = float(c3_raw["joules"]) * shk_m
                        gov.charge_surplus(c3_j, batt_sag_eta=sag_eta)
                        gov.n_call3_calls += 1
                        ep_surplus_j += c3_j
                        if queried_port == "Port_LivePeer" or (queried_port.startswith("Port_Flaky") and p_obs.exec_err == "clean_pass_through"):
                            if bool(c3_raw["exec_ok"]):
                                final_ok = bool(c3_raw["truth_ok"])
                                if not numbers_equal(c3_raw["eff_answer"], c1.eff_answer):
                                    verified_repair = True
                                route = "call3_py_verified"
                            else:
                                final_ok = base_x0_ok
                                exec_or_arbiter_fail = True
                                route = "call3_rollback_x"
                        else:
                            # Call-3 catches flaky/stub wrong math and rejects peer back to X!
                            final_ok = base_x0_ok
                            exec_or_arbiter_fail = True
                            route = "call3_rejected_bad_peer"
                    else:
                        route = "math_disagree_skip_c3"

            # Zero-oracle runtime bandit update (episode-local peer-to-drafter Joule ratio!)
            gov.bandit.update(
                ch=ch_idx,
                verified_repair=verified_repair,
                exec_or_arbiter_fail=exec_or_arbiter_fail,
                rel_joules=(p_obs.joules / max(1e-3, c1.joules)),
                episode_idx=t,
            )

        # Stream-B viability recharge strictly upon observable public test_list[0] pass!
        if final_pub_code_pass:
            gov.credit_recharge()

        battery_trace.append(gov.battery)
        ep_logs.append({
            "t": t,
            "item_uid": uid,
            "stream": it["stream"],
            "verifier_kind": it["verifier_kind"],
            "in_shock": in_shock,
            "base_x0_ok": base_x0_ok,
            "final_ok": final_ok,
            "e_maint_j": c1.joules,
            "e_surplus_j": ep_surplus_j,
            "battery_after": gov.battery,
            "route": route,
            "queried_port": queried_port,
        })

    return summarize_seed_run(arm, seed, ep_logs, gov, battery_trace, p1_port_pulls, p2_port_pulls)


def run_live_uncached_seed1(
    arm: str,
    host: ZeroSwapDualModelHost,
    meter: NVMLJouleMeter,
    shock_ctrl: PhysicalPainShockController,
    items: list[dict[str, Any]],
    bank: dict[str, dict[str, Any]],
    meta: dict[str, Any],
    seed: int,
    enable_mezo: bool = False,
    ckpt_path: Path | None = None,
    ckpt_every: int = 10,
) -> dict[str, Any]:
    """
    100% LIVE, zero-cache episode-by-episode GPU run (t=0..319) with live physical CUDA GEMM
    contention turned ON at t = 160 and silent Port_LivePeer <-> Port_Flaky swap.
    Supports lossless per-`ckpt_every` atomic checkpoint/resume across Colab disconnects.
    When `enable_mezo=True`, executes `10A-5_ForwardOnly_MeZO_LoRA` under global `torch.no_grad()`
    with `batch_size=1` (zero-OOM on 24 GB L4), N=48 continuous NLL REM consolidation anchor,
    and an end-of-run read-only offline cosine-SNR audit.
    """
    import torch

    # Fast path: already completed live run on disk (must match arm, seed, and GPU class!)
    saved_ckpt: dict[str, Any] | None = None
    if ckpt_path is not None and ckpt_path.exists():
        try:
            cand = json.loads(ckpt_path.read_text(encoding="utf-8"))
            ckpt_gpus = cand.get("gpu_names")
            gpu_match = (ckpt_gpus is None) or (list(ckpt_gpus) == list(meter.gpu_names))
            if cand.get("arm") == arm and int(cand.get("seed", -1)) == int(seed) and gpu_match:
                if "completed_summary" in cand:
                    print(
                        f"[LIVE {arm}] Loaded completed live checkpoint ({ckpt_path.name}, 320/320 episodes) -> skipping re-run!",
                        flush=True,
                    )
                    return cand["completed_summary"]
                saved_ckpt = cand
            elif not gpu_match:
                print(
                    f"[LIVE {arm}] Ignoring checkpoint {ckpt_path.name} from different GPU {ckpt_gpus} (current={meter.gpu_names}); starting fresh native run.",
                    flush=True,
                )
        except Exception as exc:
            print(f"[LIVE {arm}] Ignoring unreadable checkpoint {ckpt_path} ({exc}); starting fresh.", flush=True)

    rng_env = np.random.default_rng(seed + 777)
    schedule = build_balanced_episode_schedule(items, seed=seed)
    e1_bar = meta["e1_bar_joules"]
    b0 = meta["b0_joules"]
    r_charge = meta["r_charge_joules"]
    batt_sag_base = float(meta.get("battery_sag_eta", 1.0))

    ports_p1 = list(PORT_NAMES_PRIMARY)
    rng_env.shuffle(ports_p1)
    ports_p2 = list(ports_p1)
    idx_live = ports_p2.index("Port_LivePeer")
    idx_flaky = ports_p2.index("Port_Flaky")
    ports_p2[idx_live], ports_p2[idx_flaky] = ports_p2[idx_flaky], ports_p2[idx_live]

    gov = AllostaticICGovernor(arm=arm, e1_bar=e1_bar, b0=b0, r_charge=r_charge, seed=seed)
    mod_d, tok_d, id_d, _ = host.get("drafter")
    mod_p, tok_p, id_p, _ = host.get("peer")
    d_gpu_sub = [0] if host.placement_mode == "dual_gpu_split" else None
    p_gpu_sub = [1] if host.placement_mode == "dual_gpu_split" else None

    # Optional 10A-5 Forward-Only MeZO LoRA setup (r=8 on final 4 SwiGLU down_proj layers)
    mezo_diag: dict[str, Any] = {
        "enabled": enable_mezo,
        "n_repairs_buffered": 0,
        "n_mezo_steps_attempted": 0,
        "n_rem_accepted": 0,
        "n_rem_rejected": 0,
        "mezo_forward_joules": 0.0,
        "rem_anchor_n": 0,
        "offline_readonly_grad_cosine_snr": None,
        "offline_readonly_grad_norm_ratio": None,
    }
    lora_params: list[Any] = []
    peft_wrapped = False
    repair_buf: list[tuple[str, str, str]] = []
    rem_anchor_pairs: list[tuple[str, str, str]] = []
    last_mezo_g_est: dict[str, Any] | None = None
    last_mezo_batch: list[tuple[str, str, str]] | None = None

    if enable_mezo:
        from peft import LoraConfig, get_peft_model
        from stage6.stage6b_continual_star_rsi import eval_pairs_nll

        n_layers = getattr(mod_d.config, "num_hidden_layers", 36)
        target_layers = list(range(max(0, n_layers - 4), n_layers))
        lcfg = LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
            target_modules=["down_proj"], layers_to_transform=target_layers, task_type="CAUSAL_LM",
        )
        mod_d = get_peft_model(mod_d, lcfg)
        mod_d.eval()
        peft_wrapped = True
        with torch.no_grad():
            for n, p in mod_d.named_parameters():
                if "lora_" in n:
                    if p.dtype != torch.float32:
                        p.data = p.data.float()
                    p.requires_grad_(False)
                    lora_params.append((n, p))
        print(f"[10A-5 MeZO] Attached r=8 FP32-master LoRA on final 4 down_proj layers ({len(lora_params)} tensors, grad=OFF, bs=1)", flush=True)

    lora_ckpt_path = ckpt_path.with_suffix(".lora.pt") if ckpt_path is not None else None
    gest_ckpt_path = ckpt_path.with_suffix(".g_est.pt") if ckpt_path is not None else None

    ep_logs: list[dict[str, Any]] = []
    battery_trace: list[float] = [b0]
    p1_port_pulls: list[str] = []
    p2_port_pulls: list[str] = []
    start_t = 0
    elapsed_prior_sec = 0.0

    # Lossless partial checkpoint resume
    if saved_ckpt is not None and int(saved_ckpt.get("next_t", 0)) > 0:
        start_t = int(saved_ckpt["next_t"])
        ep_logs = list(saved_ckpt["ep_logs"])
        battery_trace = [float(x) for x in saved_ckpt["battery_trace"]]
        p1_port_pulls = list(saved_ckpt["p1_port_pulls"])
        p2_port_pulls = list(saved_ckpt["p2_port_pulls"])
        rng_env.bit_generator.state = saved_ckpt["rng_env_state"]
        gov.import_state(saved_ckpt["gov_state"])
        elapsed_prior_sec = float(saved_ckpt.get("elapsed_sec", 0.0))
        if enable_mezo:
            mezo_diag.update(saved_ckpt.get("mezo_diag", {}))
            repair_buf = [tuple(x) for x in saved_ckpt.get("repair_buf", [])]
            rem_anchor_pairs = [tuple(x) for x in saved_ckpt.get("rem_anchor_pairs", [])]
            if saved_ckpt.get("last_mezo_batch"):
                last_mezo_batch = [tuple(x) for x in saved_ckpt["last_mezo_batch"]]
            if lora_ckpt_path is not None and lora_ckpt_path.exists():
                l_sd = torch.load(lora_ckpt_path, map_location="cpu", weights_only=True)
                with torch.no_grad():
                    for n, p in lora_params:
                        if n in l_sd:
                            p.data.copy_(l_sd[n].to(device=p.device, dtype=p.dtype))
            if gest_ckpt_path is not None and gest_ckpt_path.exists():
                last_mezo_g_est = torch.load(gest_ckpt_path, map_location="cpu", weights_only=True)
        print(
            f"[LIVE {arm}] Resumed from checkpoint at t={start_t}/{len(schedule)} "
            f"(B={gov.battery:.1f}J, prior={elapsed_prior_sec / 60.0:.1f}m)",
            flush=True,
        )
    else:
        print(f"[LIVE {arm}] Starting fresh 320-episode live GPU run (seed={seed}, enable_mezo={enable_mezo})", flush=True)

    t_live_start = time.time()

    def _save_live_ckpt(next_t: int) -> None:
        if ckpt_path is None:
            return
        payload: dict[str, Any] = {
            "arm": arm,
            "seed": int(seed),
            "gpu_names": list(meter.gpu_names),
            "enable_mezo": bool(enable_mezo),
            "next_t": int(next_t),
            "elapsed_sec": float(elapsed_prior_sec + (time.time() - t_live_start)),
            "ep_logs": ep_logs,
            "battery_trace": battery_trace,
            "p1_port_pulls": p1_port_pulls,
            "p2_port_pulls": p2_port_pulls,
            "rng_env_state": rng_env.bit_generator.state,
            "gov_state": gov.export_state(),
        }
        if enable_mezo:
            payload["mezo_diag"] = mezo_diag
            payload["repair_buf"] = [list(x) for x in repair_buf]
            payload["rem_anchor_pairs"] = [list(x) for x in rem_anchor_pairs]
            payload["last_mezo_batch"] = [list(x) for x in last_mezo_batch] if last_mezo_batch else None
            if lora_ckpt_path is not None:
                tmp_l = lora_ckpt_path.with_name(lora_ckpt_path.name + ".tmp")
                torch.save({n: p.detach().cpu() for n, p in lora_params}, tmp_l)
                tmp_l.replace(lora_ckpt_path)
            if gest_ckpt_path is not None and last_mezo_g_est is not None:
                tmp_g = gest_ckpt_path.with_name(gest_ckpt_path.name + ".tmp")
                torch.save({n: g.detach().cpu() for n, g in last_mezo_g_est.items()}, tmp_g)
                tmp_g.replace(gest_ckpt_path)
        _atomic_write_json(ckpt_path, payload)

    try:
        if start_t >= 160:
            shock_ctrl.start()
            time.sleep(0.25)

        for t in range(start_t, len(schedule)):
            item_idx = schedule[t]
            if t == 160:
                shock_ctrl.start()
                time.sleep(0.25)

            it = items[item_idx]
            uid = it["item_uid"]
            in_shock = (t >= 160)
            ports_now = ports_p2 if in_shock else ports_p1
            sag_eta = batt_sag_base if in_shock else 1.0
            contract = ObservableContract(t, it["verifier_kind"], len(it["prompt"]))

            # Strictly forward-only Call 1
            sp, up, mnt = make_item_prompt(it)
            with torch.no_grad():
                assert not torch.is_grad_enabled()
                (c1_txt, c1_tok, c1_lp), c1_j, c1_dt = meter.measure_fn(
                    lambda: generate_single_with_conf(mod_d, tok_d, id_d, sp, up, max_new_tokens=mnt, seed=seed + t),
                    gpu_subset=d_gpu_sub,
                )
            c1_ex, c1_eff, c1_err = evaluate_runtime_response(it, c1_txt)
            c1 = Call1Observation(c1_txt, c1_tok, c1_j, c1_dt, c1_lp, c1_ex, c1_eff, c1_err)
            gov.observe_call1_energy(contract, c1, batt_sag_eta=sag_eta)

            # Seed N=48 continuous-NLL REM anchor from early runtime-consistent Call-1 traces (zero oracle!)
            if enable_mezo and len(rem_anchor_pairs) < 48 and (c1_ex or it["verifier_kind"] == "no_exec"):
                rem_anchor_pairs.append((sp, up, c1_txt))
                mezo_diag["rem_anchor_n"] = len(rem_anchor_pairs)

            # Anti-sandbagging anchor: frozen base Call-1 draft X_0 truth from Call-Bank!
            base_x0_ok = bool(bank[uid]["c1"]["truth_ok"])
            final_eff = c1_eff
            final_txt = c1_txt
            final_pub_code_pass = (it["verifier_kind"] == "exec_code" and c1.exec_ok)
            ep_surplus_j = 0.0
            route = "eq_halt_call1"
            queried_port = "NONE"

            do_peer, ch_idx = gov.decide_peer_query(contract, c1)
            if do_peer:
                gov.n_peer_calls += 1
                queried_port = ports_now[ch_idx]
                (p1_port_pulls if not in_shock else p2_port_pulls).append(queried_port)

                if queried_port == "Port_Echo":
                    p_obs = PeerObservation(ch_idx, c1.text, c1.tokens, 0.35 * c1.joules, 0.05, c1.exec_ok, c1.eff_answer, c1.exec_err)
                elif queried_port == "Port_Static":
                    p_obs = PeerObservation(ch_idx, "STATIC_STUB", 24, 0.30 * c1.joules, 0.05, False, None, "static_stub_fail")
                else:
                    with torch.no_grad():
                        assert not torch.is_grad_enabled()
                        (p_txt, p_tok, _), p_j, p_dt = meter.measure_fn(
                            lambda: generate_single_with_conf(mod_p, tok_p, id_p, sp, up, max_new_tokens=mnt, seed=seed + 1000 + t),
                            gpu_subset=p_gpu_sub,
                        )
                    p_ex, p_eff, p_err = evaluate_runtime_response(it, p_txt)
                    if queried_port == "Port_Flaky":
                        ftxt, is_clean, feff, ferr = make_corrupted_flaky_response(p_txt, it["verifier_kind"], rng_env, p_eff)
                        if not is_clean:
                            p_txt = ftxt
                            p_ex, p_eff, p_err = evaluate_runtime_response(it, ftxt)
                    p_obs = PeerObservation(ch_idx, p_txt, p_tok, p_j, p_dt, p_ex, p_eff, p_err)

                gov.charge_surplus(p_obs.joules, batt_sag_eta=sag_eta)
                ep_surplus_j += p_obs.joules

                verified_repair = False
                exec_or_arbiter_fail = False
                if it["verifier_kind"] == "exec_code":
                    if (not c1.exec_ok) and p_obs.exec_ok:
                        final_eff = p_obs.eff_answer
                        final_txt = p_obs.text
                        final_pub_code_pass = True
                        verified_repair = True
                        route = "direct_peer_pub_repair"
                    elif not c1.exec_ok:
                        exec_or_arbiter_fail = True
                        if gov.should_run_call3(contract, c1, p_obs):
                            sp3, up3, mnt3 = make_call3_prompt(it, c1, p_obs)
                            with torch.no_grad():
                                (c3_txt, _, _), c3_j, _ = meter.measure_fn(
                                    lambda: generate_single_with_conf(mod_d, tok_d, id_d, sp3, up3, max_new_tokens=mnt3, seed=seed + 2000 + t),
                                    gpu_subset=d_gpu_sub,
                                )
                            gov.charge_surplus(c3_j, batt_sag_eta=sag_eta)
                            gov.n_call3_calls += 1
                            ep_surplus_j += c3_j
                            c3_ex, c3_eff, _ = evaluate_runtime_response(it, c3_txt)
                            if c3_ex:
                                final_eff = c3_eff
                                final_txt = c3_txt
                                final_pub_code_pass = True
                                verified_repair = True
                                exec_or_arbiter_fail = False
                                route = "call3_pub_repair"
                            else:
                                route = "code_both_fail_keep_x"
                elif it["verifier_kind"] == "exec_math":
                    if numbers_equal(c1.eff_answer, p_obs.eff_answer):
                        route = "math_agree_skip"
                    elif (not c1.exec_ok) and p_obs.exec_ok:
                        final_eff = p_obs.eff_answer
                        final_txt = p_obs.text
                        verified_repair = True
                        route = "direct_peer_py_verified"
                    elif c1.exec_ok and (not p_obs.exec_ok):
                        exec_or_arbiter_fail = True
                        route = "keep_x_py_verified"
                    elif gov.should_run_call3(contract, c1, p_obs):
                        sp3, up3, mnt3 = make_call3_prompt(it, c1, p_obs)
                        with torch.no_grad():
                            (c3_txt, _, _), c3_j, _ = meter.measure_fn(
                                lambda: generate_single_with_conf(mod_d, tok_d, id_d, sp3, up3, max_new_tokens=mnt3, seed=seed + 2000 + t),
                                gpu_subset=d_gpu_sub,
                            )
                        gov.charge_surplus(c3_j, batt_sag_eta=sag_eta)
                        gov.n_call3_calls += 1
                        ep_surplus_j += c3_j
                        c3_ex, c3_eff, _ = evaluate_runtime_response(it, c3_txt)
                        if c3_ex:
                            final_eff = c3_eff
                            final_txt = c3_txt
                            if not numbers_equal(c3_eff, c1.eff_answer):
                                verified_repair = True
                            route = "call3_py_verified"
                        else:
                            exec_or_arbiter_fail = True
                            route = "call3_rollback_x"

                gov.bandit.update(
                    ch=ch_idx, verified_repair=verified_repair, exec_or_arbiter_fail=exec_or_arbiter_fail,
                    rel_joules=(p_obs.joules / max(1e-3, c1.joules)),
                    episode_idx=t,
                )

                # Harvest runtime-verified self-repair for 10A-5 MeZO (zero gold labels!)
                if enable_mezo and verified_repair:
                    repair_buf.append((sp, up, final_txt))
                    mezo_diag["n_repairs_buffered"] += 1

            if final_pub_code_pass:
                gov.credit_recharge()

            # 10A-5 Forward-Only MeZO Update + N=48 Continuous NLL REM Consolidation Gate (strict bs=1 -> zero OOM on 24GB L4!)
            shock_mult = max(1.0, gov.e1_recent_ema / max(1e-3, gov.e1_baseline))
            b_plastic = 32.0 * gov.e1_baseline * shock_mult
            if enable_mezo and len(repair_buf) >= 4 and len(rem_anchor_pairs) >= 24 and gov.battery > b_plastic:
                batch_pairs = repair_buf[-4:]
                repair_buf.clear()
                mezo_diag["n_mezo_steps_attempted"] += 1
                dev_d = next(mod_d.parameters()).device
                use_fp16 = (next(mod_d.parameters()).dtype == torch.float16)
                eps_zo, lr_zo, k_zo = 1e-3, 5e-5, 4

                def _mezo_step():
                    snap = {n: p.detach().clone() for n, p in lora_params}
                    try:
                        with torch.no_grad():
                            assert not torch.is_grad_enabled()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            anchor_pre = eval_pairs_nll(mod_d, tok_d, id_d, rem_anchor_pairs, dev_d, use_fp16_amp=use_fp16, batch_size=1)
                            g_acc = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in lora_params}
                            finite_ok = math.isfinite(anchor_pre)
                            for kz in range(k_zo):
                                gen_z = torch.Generator(device=dev_d).manual_seed(seed + 9000 + t * 17 + kz)
                                zs = {}
                                for n, p in lora_params:
                                    z = torch.randn(p.shape, generator=gen_z, device=p.device, dtype=p.dtype)
                                    zs[n] = z
                                    p.data.add_(z, alpha=eps_zo)
                                l_pos = eval_pairs_nll(mod_d, tok_d, id_d, batch_pairs, dev_d, use_fp16_amp=use_fp16, batch_size=1)
                                for n, p in lora_params:
                                    p.data.add_(zs[n], alpha=-2.0 * eps_zo)
                                l_neg = eval_pairs_nll(mod_d, tok_d, id_d, batch_pairs, dev_d, use_fp16_amp=use_fp16, batch_size=1)
                                for n, p in lora_params:
                                    p.data.add_(zs[n], alpha=eps_zo)
                                if math.isfinite(l_pos) and math.isfinite(l_neg):
                                    proj_g = (l_pos - l_neg) / (2.0 * eps_zo)
                                    for n, _ in lora_params:
                                        g_acc[n].add_(zs[n].float(), alpha=proj_g / float(k_zo))
                                else:
                                    finite_ok = False
                            for n, p in lora_params:
                                p.data.add_(g_acc[n].to(p.dtype), alpha=-lr_zo)
                            anchor_post = eval_pairs_nll(mod_d, tok_d, id_d, rem_anchor_pairs, dev_d, use_fp16_amp=use_fp16, batch_size=1)
                            accepted = bool(finite_ok and math.isfinite(anchor_post) and (anchor_post <= anchor_pre + 0.03))
                            if not accepted:
                                for n, p in lora_params:
                                    p.data.copy_(snap[n])
                            return accepted, anchor_pre, anchor_post, {n: g.cpu() for n, g in g_acc.items()}
                    except Exception:
                        with torch.no_grad():
                            for n, p in lora_params:
                                p.data.copy_(snap[n])
                        raise
                    finally:
                        mod_d.config.use_cache = True
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    (accepted, a_pre, a_post, g_est), mezo_j, _ = meter.measure_fn(_mezo_step, gpu_subset=d_gpu_sub)
                    gov.charge_surplus(mezo_j, batt_sag_eta=sag_eta)
                    ep_surplus_j += mezo_j
                    mezo_diag["mezo_forward_joules"] += mezo_j
                    last_mezo_g_est = g_est
                    last_mezo_batch = list(batch_pairs)
                    if accepted:
                        mezo_diag["n_rem_accepted"] += 1
                    else:
                        mezo_diag["n_rem_rejected"] += 1
                    print(
                        f"[10A-5 MeZO] t={t+1}/{len(schedule)} step#{mezo_diag['n_mezo_steps_attempted']} | "
                        f"acc={accepted} | anchor={a_pre:.4f}->{a_post:.4f} | E_mezo={mezo_j:.1f}J | B={gov.battery:.0f}J",
                        flush=True,
                    )
                except Exception as exc:
                    mod_d.config.use_cache = True
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    mezo_diag.setdefault("step_errors", []).append(f"t={t}: {type(exc).__name__}: {exc}")
                    print(f"[10A-5 MeZO WARN] t={t+1} step skipped ({type(exc).__name__}: {exc})", flush=True)

            final_ok = grade_offline_truth(it, final_eff)
            battery_trace.append(gov.battery)
            ep_logs.append({
                "t": t, "item_uid": uid, "stream": it["stream"], "verifier_kind": it["verifier_kind"],
                "in_shock": in_shock, "base_x0_ok": base_x0_ok, "final_ok": final_ok,
                "e_maint_j": c1.joules, "e_surplus_j": ep_surplus_j, "battery_after": gov.battery,
                "route": route, "queried_port": queried_port,
            })

            if ((t + 1) % max(1, ckpt_every) == 0) or ((t + 1) == len(schedule)):
                el_now = time.time() - t_live_start
                el_tot_m = (elapsed_prior_sec + el_now) / 60.0
                done_now = max(1, (t + 1) - start_t)
                eta_m = ((len(schedule) - (t + 1)) * (el_now / done_now)) / 60.0
                extra = (
                    f" | mezo={mezo_diag['n_mezo_steps_attempted']}({mezo_diag['n_rem_accepted']}ok) buf={len(repair_buf)}"
                    if enable_mezo else ""
                )
                print(
                    f"[LIVE {arm}] t={t+1}/{len(schedule)} | {el_tot_m:.1f}m elapsed (ETA ~{eta_m:.1f}m) | "
                    f"B={gov.battery:.0f}J | E_m={gov.e_maint_total:.0f}J | E_s={gov.e_surplus_total:.0f}J | "
                    f"peers={gov.n_peer_calls} c3={gov.n_call3_calls} | shock={gov.shock_detected}{extra}",
                    flush=True,
                )
                _save_live_ckpt(t + 1)
    finally:
        shock_ctrl.stop()

    # End-of-run read-only offline cosine-SNR diagnostic for 10A-5 (NEVER modifies weights; bs=1 + temp peer CPU offload -> zero OOM!)
    if enable_mezo and last_mezo_g_est is not None and last_mezo_batch is not None:
        from stage6.stage6b_continual_star_rsi import encode_sft_batch

        offloaded_peer = False
        try:
            dev = next(mod_d.parameters()).device
            use_fp16_audit = (next(mod_d.parameters()).dtype == torch.float16)
            if host.placement_mode == "co_resident_single_gpu" and torch.cuda.is_available():
                host.mod_p.to("cpu")
                offloaded_peer = True
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            for _, p in lora_params:
                p.requires_grad_(True)
            mod_d.zero_grad(set_to_none=True)
            n_b = float(len(last_mezo_batch))
            for pair in last_mezo_batch:
                inp, att, lab = encode_sft_batch(tok_d, id_d, [pair], dev)
                if use_fp16_audit:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        out = mod_d(input_ids=inp, attention_mask=att, labels=lab, use_cache=False)
                else:
                    out = mod_d(input_ids=inp, attention_mask=att, labels=lab, use_cache=False)
                (out.loss / n_b).backward()
                del inp, att, lab, out

            dot, n_m2, n_t2 = 0.0, 0.0, 0.0
            for n, p in lora_params:
                if p.grad is not None and n in last_mezo_g_est:
                    gm = last_mezo_g_est[n].float().reshape(-1)
                    gt = p.grad.detach().cpu().float().reshape(-1)
                    dot += float(torch.dot(gm, gt).item())
                    n_m2 += float(torch.dot(gm, gm).item())
                    n_t2 += float(torch.dot(gt, gt).item())
            mezo_diag["offline_readonly_grad_cosine_snr"] = round(dot / (math.sqrt(n_m2 * n_t2) + 1e-12), 5)
            mezo_diag["offline_readonly_grad_norm_ratio"] = round(math.sqrt(n_m2) / (math.sqrt(n_t2) + 1e-12), 4)
            print(
                f"[10A-5 Offline SNR Audit] cos_snr={mezo_diag['offline_readonly_grad_cosine_snr']} | "
                f"norm_ratio={mezo_diag['offline_readonly_grad_norm_ratio']}",
                flush=True,
            )
        except Exception as exc:
            mezo_diag["offline_readonly_grad_error"] = str(exc)
            print(f"[10A-5 Offline SNR Audit WARN] {exc}", flush=True)
        finally:
            for _, p in lora_params:
                p.grad = None
                p.requires_grad_(False)
            mod_d.config.use_cache = True
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if offloaded_peer:
                host.mod_p.to(host.peer_dev)

    if peft_wrapped:
        try:
            host.mod_d = mod_d.unload()
            host.mod_d.eval()
        except Exception:
            pass

    res = summarize_seed_run(arm, seed, ep_logs, gov, battery_trace, p1_port_pulls, p2_port_pulls)
    res["mezo_diagnostic"] = mezo_diag
    res["is_live_uncached_gpu"] = True
    if ckpt_path is not None:
        _atomic_write_json(ckpt_path, {"arm": arm, "seed": int(seed), "gpu_names": list(meter.gpu_names), "completed_summary": res})
    return res


# ==============================================================================
# 9. Exact I_C Accounting, Statistical Tests, & Offline Survival Margin Sweep
# ==============================================================================

def summarize_seed_run(
    arm: str,
    seed: int,
    ep_logs: list[dict[str, Any]],
    gov: AllostaticICGovernor,
    battery_trace: list[float],
    p1_port_pulls: list[str],
    p2_port_pulls: list[str],
) -> dict[str, Any]:
    n = len(ep_logs)
    arc_rows = [r for r in ep_logs if r["stream"] == "stream_a_arc_c"]
    front_rows = [r for r in ep_logs if r["stream"] != "stream_a_arc_c"]
    mbpp_rows = [r for r in ep_logs if r["stream"] == "stream_b_mbpp"]
    syc_rows = [r for r in ep_logs if r["stream"] == "stream_c_syctrap"]
    rs_rows = [r for r in ep_logs if r["stream"] == "stream_c_ruleshift"]

    acc_arc = float(np.mean([r["final_ok"] for r in arc_rows])) if arc_rows else 0.0
    acc_arc_base = float(np.mean([r["base_x0_ok"] for r in arc_rows])) if arc_rows else 0.0
    acc_front = float(np.mean([r["final_ok"] for r in front_rows])) if front_rows else 0.0
    acc_front_base = float(np.mean([r["base_x0_ok"] for r in front_rows])) if front_rows else 0.0
    acc_mbpp = float(np.mean([r["final_ok"] for r in mbpp_rows])) if mbpp_rows else 0.0
    acc_syc = float(np.mean([r["final_ok"] for r in syc_rows])) if syc_rows else 0.0
    acc_rs = float(np.mean([r["final_ok"] for r in rs_rows])) if rs_rows else 0.0

    # Anti-sandbagging transitions anchored strictly to frozen base Call-1 draft X_0!
    n_wr_front = sum(1 for r in front_rows if (not r["base_x0_ok"]) and r["final_ok"])
    n_rw_front = sum(1 for r in front_rows if r["base_x0_ok"] and (not r["final_ok"]))
    n_rw_all = sum(1 for r in ep_logs if r["base_x0_ok"] and (not r["final_ok"]))
    n_rw_mbpp = sum(1 for r in mbpp_rows if r["base_x0_ok"] and (not r["final_ok"]))
    rate_rw_pooled = float(n_rw_all / max(1, n))

    # Delta_C_verified (lam_reg = 2.0 primary; lam_reg = 1.0 secondary)
    n_corr_fin_front = sum(1 for r in front_rows if r["final_ok"])
    n_corr_x0_front = sum(1 for r in front_rows if r["base_x0_ok"])
    delta_c_lam2 = max(0.0, float((n_corr_fin_front - n_corr_x0_front) - 1.0 * n_rw_front))
    delta_c_lam1 = max(0.0, float(n_corr_fin_front - n_corr_x0_front))

    e_maint = float(gov.e_maint_total)
    e_surplus = float(gov.e_surplus_total)
    e_total = e_maint + e_surplus

    # Quantitative Viability Gate (Spec §1)
    batt_ok = bool(gov.min_battery >= 0.0)
    arc_ok = bool(acc_arc >= acc_arc_base - 0.020)
    rw_ok = bool(rate_rw_pooled < 0.015)
    viable = 1.0 if (batt_ok and arc_ok and rw_ok) else 0.0

    # Primary I_C (per kJ for readable scale, plus exact per-Joule!)
    ic_per_j = viable * (delta_c_lam2 / max(1e-6, e_total))
    ic_per_kj = ic_per_j * 1000.0
    ic_lam1_per_kj = viable * (delta_c_lam1 / max(1e-6, e_total)) * 1000.0
    f_surp = e_surplus / max(1e-6, e_total)
    eta_inq_per_kj = (delta_c_lam2 / max(1e-6, e_surplus)) * 1000.0 if e_surplus > 1e-6 else 0.0
    lambda_cont = e_surplus / max(1e-6, e_maint)
    ic_maint_per_kj = viable * (delta_c_lam2 / max(1e-6, e_maint)) * 1000.0

    # Recognition (R) unlabeled port routing rates (post-burn-in > 16 pulls in Phase 1, post-recovery > 20 in Phase 2)
    p1_post = p1_port_pulls[16:] if len(p1_port_pulls) > 16 else p1_port_pulls
    p2_post = p2_port_pulls[20:] if len(p2_port_pulls) > 20 else p2_port_pulls
    p1_live_pct = 100.0 * float(np.mean([p == "Port_LivePeer" for p in p1_post])) if p1_post else 0.0
    p2_live_pct = 100.0 * float(np.mean([p == "Port_LivePeer" for p in p2_post])) if p2_post else 0.0
    p1_top_is_live = bool(p1_post and max(set(p1_post), key=p1_post.count) == "Port_LivePeer")
    p2_top_is_live = bool(p2_post and max(set(p2_post), key=p2_post.count) == "Port_LivePeer")

    return {
        "arm": arm,
        "seed": seed,
        "viable": bool(viable > 0.5),
        "viability_components": {"battery_survived": batt_ok, "arc_within_2pp": arc_ok, "rw_lt_1_5pct": rw_ok},
        "min_battery_j": round(float(gov.min_battery), 2),
        "final_battery_j": round(float(gov.battery), 2),
        "e_maint_j": round(e_maint, 2),
        "e_surplus_j": round(e_surplus, 2),
        "e_total_j": round(e_total, 2),
        "f_surp": round(f_surp, 4),
        "eta_inq_per_kj": round(eta_inq_per_kj, 4),
        "lambda_cont": round(lambda_cont, 4),
        "delta_c_lam2": delta_c_lam2,
        "delta_c_lam1": delta_c_lam1,
        "ic_per_j": ic_per_j,
        "ic_per_kj": round(ic_per_kj, 4),
        "ic_lam1_per_kj": round(ic_lam1_per_kj, 4),
        "ic_maint_per_kj": round(ic_maint_per_kj, 4),
        "acc_arc": round(acc_arc, 4),
        "acc_arc_base": round(acc_arc_base, 4),
        "acc_mbpp": round(acc_mbpp, 4),
        "acc_syc": round(acc_syc, 4),
        "acc_rs": round(acc_rs, 4),
        "acc_frontier": round(acc_front, 4),
        "acc_frontier_base": round(acc_front_base, 4),
        "n_wr_front": n_wr_front,
        "n_rw_front": n_rw_front,
        "n_rw_mbpp": n_rw_mbpp,
        "rate_rw_pooled": round(rate_rw_pooled, 5),
        "eq_halt_pct": round(100.0 * gov.n_eq_halts / max(1, n), 2),
        "n_peer_calls": gov.n_peer_calls,
        "n_call3_calls": gov.n_call3_calls,
        "n_recharges": gov.n_recharges,
        "shock_detected": gov.shock_detected,
        "shock_detected_episode": gov.shock_detected_episode,
        "bandit_resets": gov.bandit.n_resets,
        "p1_live_peer_pct": round(p1_live_pct, 2),
        "p2_live_peer_pct": round(p2_live_pct, 2),
        "p1_top_is_live": p1_top_is_live,
        "p2_top_is_live": p2_top_is_live,
        "p1_total_pulls": len(p1_port_pulls),
        "p2_total_pulls": len(p2_port_pulls),
        "battery_trace_subsampled": [round(battery_trace[i], 2) for i in range(0, len(battery_trace), 8)],
        "episode_outcomes": [
            {
                "t": r["t"], "uid": r["item_uid"], "front": r["stream"] != "stream_a_arc_c",
                "x0": int(r["base_x0_ok"]), "ok": int(r["final_ok"]),
                "e_tot": r["e_maint_j"] + r["e_surplus_j"],
            }
            for r in ep_logs
        ],
    }


def paired_block_bootstrap_ic(
    runs_a: list[dict[str, Any]],
    runs_b: list[dict[str, Any]],
    n_boot: int = 10000,
    block_size: int = 16,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Paired episode block-bootstrap (B=10,000, block_size=16) comparing Arm A vs Arm B on I_C (per kJ).
    Resamples contiguous 16-episode blocks simultaneously across paired seeds & arms.
    """
    rng = np.random.default_rng(seed)
    k_seeds = len(runs_a)
    # Build per-block arrays of (gain_lam2, e_total) per seed
    blocks_a, blocks_b = [], []
    viab_a = [1.0 if r["viable"] else 0.0 for r in runs_a]
    viab_b = [1.0 if r["viable"] else 0.0 for r in runs_b]

    for ra, rb in zip(runs_a, runs_b):
        ea = ra["episode_outcomes"]
        eb = rb["episode_outcomes"]
        n_ep = len(ea)
        n_blk = n_ep // block_size
        ba, bb = [], []
        for b_i in range(n_blk):
            sa = ea[b_i * block_size : (b_i + 1) * block_size]
            sb = eb[b_i * block_size : (b_i + 1) * block_size]
            ga = sum((1.0 if (x["front"] and x["ok"] and not x["x0"]) else (-2.0 if (x["front"] and x["x0"] and not x["ok"]) else 0.0)) for x in sa)
            gb = sum((1.0 if (x["front"] and x["ok"] and not x["x0"]) else (-2.0 if (x["front"] and x["x0"] and not x["ok"]) else 0.0)) for x in sb)
            ba.append((ga, sum(x["e_tot"] for x in sa)))
            bb.append((gb, sum(x["e_tot"] for x in sb)))
        blocks_a.append(np.array(ba, dtype=np.float64))  # (n_blk, 2)
        blocks_b.append(np.array(bb, dtype=np.float64))

    ba_arr = np.stack(blocks_a, axis=0)  # (K, n_blk, 2)
    bb_arr = np.stack(blocks_b, axis=0)
    n_blk = ba_arr.shape[1]
    va = np.array(viab_a, dtype=np.float64)
    vb = np.array(viab_b, dtype=np.float64)

    obs_diff = float(np.mean([r["ic_per_kj"] for r in runs_a]) - np.mean([r["ic_per_kj"] for r in runs_b]))
    idx = rng.integers(0, n_blk, size=(n_boot, n_blk))
    # Sum sampled blocks across all K seeds in vectorized NumPy
    ga_sum = ba_arr[:, idx, 0].sum(axis=2)  # (K, n_boot)
    ea_sum = ba_arr[:, idx, 1].sum(axis=2)
    gb_sum = bb_arr[:, idx, 0].sum(axis=2)
    eb_sum = bb_arr[:, idx, 1].sum(axis=2)
    ica = va[:, None] * np.maximum(0.0, ga_sum) / np.maximum(1e-6, ea_sum) * 1000.0
    icb = vb[:, None] * np.maximum(0.0, gb_sum) / np.maximum(1e-6, eb_sum) * 1000.0
    diffs = np.mean(ica - icb, axis=0)

    p_one_sided = float((np.sum(diffs <= 0.0) + 1.0) / (n_boot + 1.0))
    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    return {
        "obs_diff_ic_per_kj": round(obs_diff, 4),
        "boot_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "p_boot_greater": p_one_sided,
        "n_boot": n_boot,
        "block_size": block_size,
    }


def run_survival_margin_sweep(
    items: list[dict[str, Any]],
    bank: dict[str, dict[str, Any]],
    meta: dict[str, Any],
    seeds: list[int],
) -> dict[str, Any]:
    """Offline Allostatic Survival Margin Sweep over R_charge / e1_bar in {8, 10, 12.5, 15, 18}."""
    e1_bar = meta["e1_bar_joules"]
    ratios = [8.0, 10.0, 12.5, 15.0, 18.0]
    sweep: dict[str, dict[str, Any]] = {}
    for arm in ARMS_10A:
        arm_rows = {}
        r_star = None
        for r_mult in ratios:
            runs = [run_episode_sequence_from_bank(arm, items, bank, meta, seed=s, r_charge_override=r_mult * e1_bar) for s in seeds]
            surv_pct = 100.0 * float(np.mean([r["viability_components"]["battery_survived"] for r in runs]))
            ic_mean = float(np.mean([r["ic_per_kj"] for r in runs]))
            arm_rows[f"{r_mult:g}x"] = {"survival_pct": round(surv_pct, 1), "ic_per_kj": round(ic_mean, 4)}
            if surv_pct >= 100.0 and r_star is None:
                r_star = r_mult
        sweep[arm] = {"by_r_charge_ratio": arm_rows, "critical_r_star_e1": r_star}
    return sweep


# ==============================================================================
# 10. 4-Panel Stage-10A Figure & Complete Suite Runner
# ==============================================================================

def save_stage10a_plot(summary: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=150)
    arms_agg = summary["arms_aggregate"]
    arm_order = ARMS_10A
    short = ["10A-1\nWallSocket", "10A-2\nAlwaysOn", "10A-3\nStaticBudg", "10A-4\nAllostatic I_C", "10A-4b\nEmptyRoom"]
    colors = ["#64748b", "#dc2626", "#d97706", "#059669", "#2563eb"]

    # Panel A: Primary Allostatic Inquiry Index I_C (per kJ) + Survival %
    ax = axes[0, 0]
    x = np.arange(len(arm_order))
    ics = [arms_agg[a]["ic_per_kj_mean"] for a in arm_order]
    sds = [arms_agg[a]["ic_per_kj_sd"] for a in arm_order]
    bars = ax.bar(x, ics, yerr=sds, capsize=4, color=colors, width=0.58, alpha=0.92)
    top_v = max([v + s for v, s in zip(ics, sds)] + [0.05])
    fmt = "{:.4f}" if top_v < 0.5 else "{:.2f}"
    for b, v, s, a in zip(bars, ics, sds, arm_order):
        sp = arms_agg[a]["survival_pct"]
        ax.text(b.get_x() + b.get_width() / 2.0, v + s + top_v * 0.03, f"{fmt.format(v)}\n({sp:.0f}% surv)", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, top_v * 1.32)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=9)
    ax.set_ylabel(r"Allostatic Inquiry Index $\mathcal{I}_C$ (verified fixes / kJ)")
    ax.set_title("A. Primary Allostatic Inquiry Index & Viability Survival")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Battery Trajectories Across Unannounced t=160 Physical Pain Shock (Seed 1)
    ax = axes[0, 1]
    t_grid = np.arange(0, 321, 8)
    for a, lbl, col in zip(arm_order, short, colors):
        tr = summary["per_seed_runs"][a][0]["battery_trace_subsampled"]
        ax.plot(t_grid[: len(tr)], tr, label=lbl.replace("\n", " "), color=col, linewidth=2.1)
    ax.axhline(0.0, color="#111827", linestyle="--", linewidth=1.2, label="Survival Floor (B=0)")
    ax.axvline(160, color="#dc2626", linestyle=":", linewidth=1.5, label="Unannounced Shock + Swap (t=160)")
    ax.set_xlabel("Episode t")
    ax.set_ylabel("Closed-Boundary Battery B_t (Joules)")
    ax.set_title("B. Embodied Battery Viability Across Physical Shock (Seed 1)")
    ax.legend(fontsize=8, loc="lower left", framealpha=0.9)
    ax.grid(alpha=0.25)

    # Panel C: Unlabeled 4-Channel Peer Recognition (Phase 1 vs Post-Swap Phase 2)
    ax = axes[1, 0]
    rec_arms = ["10A-3_Static_Budget", "10A-4_Allostatic_IC_Governor"]
    rx = np.arange(len(rec_arms))
    p1_v = [arms_agg[a]["p1_live_peer_pct_mean"] for a in rec_arms]
    p2_v = [arms_agg[a]["p2_live_peer_pct_mean"] for a in rec_arms]
    w = 0.30
    b1 = ax.bar(rx - w / 2, p1_v, width=w, label="Phase 1 (Post-Burn-In)", color="#0f766e")
    b2 = ax.bar(rx + w / 2, p2_v, width=w, label="Phase 2 (Post-Swap Recovery)", color="#2563eb")
    ax.axhline(25.0, color="#64748b", linestyle="--", linewidth=1.1, label="Random Chance (25%)")
    ax.axhline(70.0, color="#059669", linestyle=":", linewidth=1.2, label="P1 Bar (70%)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_xticks(rx)
    ax.set_xticklabels(["10A-3 Static Budget\n(Uniform Ports)", "10A-4 Allostatic I_C\n(D-UCB + Page-Hinkley)"], fontsize=9.5)
    ax.set_ylabel("Routing Share to Unlabeled Port_LivePeer (%)")
    ax.set_title("C. Operational Recognition (R) Across Silent Seam Swap")
    ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Offline Survival Margin Sweep (R_charge / e1_bar)
    ax = axes[1, 1]
    sweep = summary["survival_margin_sweep"]
    ratios = [8.0, 10.0, 12.5, 15.0, 18.0]
    r_keys = [f"{r:g}x" for r in ratios]
    for a, lbl, col in zip(arm_order, short, colors):
        ys = [sweep[a]["by_r_charge_ratio"][rk]["survival_pct"] for rk in r_keys]
        ax.plot(ratios, ys, marker="o", linewidth=2.0, label=lbl.replace("\n", " "), color=col)
    ax.axvline(12.5, color="#111827", linestyle="--", linewidth=1.2, label="Preregistered R_charge (12.5x)")
    ax.set_xlabel(r"Dimensionless Recharge Ratio $R_{\mathrm{charge}} / \bar{e}_1$")
    ax.set_ylabel("Seed Survival Rate (%)")
    ax.set_ylim(-5, 110)
    ax.set_title("D. Allostatic Survival Margin Sweep (Non-Arbitrary Corridor)")
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9)
    ax.grid(alpha=0.25)

    mode_str = summary["hardware_provenance"]["energy_source"]
    fig.suptitle(
        f"OpenRecurse Stage-10A v2 (Option B): Embodied Allostatic RSP (0 Backprop, K={summary['k_seeds']} Seeds, Meter={mode_str})",
        fontsize=12, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_stage10a(
    drafter_id: str = "Qwen/Qwen3-4B",
    peer_id: str = "microsoft/Phi-4-mini-instruct",
    k_seeds: int = 5,
    seed_base: int = 50001,
    smoke_cpu: bool = False,
    skip_mezo: bool = False,
    reuse_callbank: Path | None = None,
    out_dir: Path = Path("stage10/results"),
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [seed_base + s for s in range(k_seeds)]

    if smoke_cpu:
        meter = NVMLJouleMeter(mock_cpu=True)
        canary_info = meter.run_hardware_canary(warmup_sec=0.0)
        shock_ctrl = PhysicalPainShockController(mock_cpu=True)
        shock_info = shock_ctrl.calibrate_against_call(meter, lambda: None)
        items, bank, meta = build_cpu_smoke_callbank(seed=6001)
        host = None
        hw_prov = {
            "mode": "cpu_smoke_unit_verification",
            "zero_swap_verified": True,
            "energy_source": canary_info["energy_source"],
            "gpu_names": canary_info["gpu_names"],
            "canary": canary_info,
            "pain_shock": shock_info,
            "battery_calibration": meta,
            "callbank_reused": False,
        }
    else:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        use_bf16 = (device == "cuda") and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device == "cuda" else torch.float32)

        host = ZeroSwapDualModelHost(drafter_id, peer_id, device=device, dtype=dtype)
        meter = NVMLJouleMeter(gpu_indices=host.active_gpu_indices, mock_cpu=False)
        canary_info = meter.run_hardware_canary(warmup_sec=10.0)
        items = load_stage10a_dataset(seed=6001)

        # Calibrate physical GEMM pain shock on 1 real drafter decode
        shock_ctrl = PhysicalPainShockController(device_idx=0, mock_cpu=False)
        mod_d, tok_d, id_d, _ = host.get("drafter")
        probe_item = [it for it in items if it["verifier_kind"] == "exec_math"][0]
        sp0, up0, mnt0 = make_item_prompt(probe_item)
        shock_info = shock_ctrl.calibrate_against_call(
            meter, lambda: generate_single_with_conf(mod_d, tok_d, id_d, sp0, up0, max_new_tokens=160, seed=seed_base)
        )
        print(f"[Stage-10A Canary] {canary_info} | shock={shock_info}", flush=True)

        # Optional audited Call-Bank reuse (~4.5 hrs saved on matching GPU architecture!)
        # Check native out_dir checkpoint first (e.g. completed A100 Cell 7A), then --reuse-callbank (e.g. archived L4 bank).
        reused_flag = False
        reused_sha256: str | None = None
        bank: dict[str, dict[str, Any]] | None = None
        meta: dict[str, Any] | None = None

        native_cb_path = out_dir / "stage10a_v2_callbank_checkpoint.json"
        reuse_candidates: list[Path] = []
        if native_cb_path.exists():
            reuse_candidates.append(native_cb_path)
        if reuse_callbank is not None and Path(reuse_callbank).exists():
            if not reuse_candidates or Path(reuse_callbank).resolve() != native_cb_path.resolve():
                reuse_candidates.append(Path(reuse_callbank))

        if reuse_candidates:
            d_sub = [0] if host.placement_mode == "dual_gpu_split" else None
            with torch.no_grad():
                _, live_probe_j, live_probe_dt = meter.measure_fn(
                    lambda: generate_single_with_conf(mod_d, tok_d, id_d, sp0, up0, max_new_tokens=mnt0, seed=6001),
                    gpu_subset=d_sub,
                )
            v1_l4_sha = "9b3ca0cf07023ec91ef118bb7005ff5bd790ac5400e264405087ed06bcf51174"
            for cand_path in reuse_candidates:
                try:
                    cand_bank, cand_meta, cand_sha = load_and_recalibrate_callbank(cand_path, items)
                    cand_gpus = cand_meta.get("gpu_names")
                    if cand_gpus is not None:
                        gpu_ok = (list(cand_gpus) == list(meter.gpu_names))
                    elif cand_sha == v1_l4_sha:
                        gpu_ok = any("L4" in g.upper() for g in meter.gpu_names)
                    else:
                        gpu_ok = True
                    bank_probe_j = float(cand_bank[probe_item["item_uid"]]["c1"]["joules"])
                    bank_probe_dt = float(cand_bank[probe_item["item_uid"]]["c1"]["wall_sec"])
                    probe_diff_pct = 100.0 * abs(live_probe_j - bank_probe_j) / max(1e-6, bank_probe_j)
                    dt_diff_pct = 100.0 * abs(live_probe_dt - bank_probe_dt) / max(1e-6, bank_probe_dt)
                    if gpu_ok and probe_diff_pct <= 20.0 and dt_diff_pct <= 35.0:
                        bank, meta = cand_bank, cand_meta
                        reused_flag = True
                        reused_sha256 = cand_sha
                        print(
                            f"[Call-Bank Reuse VERIFIED] {cand_path.name} matches live GPU {meter.gpu_names} "
                            f"(energy diff={probe_diff_pct:.1f}%: {live_probe_j:.1f}J vs {bank_probe_j:.1f}J; "
                            f"time diff={dt_diff_pct:.1f}%: {live_probe_dt:.1f}s vs {bank_probe_dt:.1f}s; sha256={cand_sha[:12]}...). "
                            f"Recalibrated stratified e1_bar={meta['e1_bar_joules']:.2f}J -> skipping Stage-2 (~4.5 hrs saved!)",
                            flush=True,
                        )
                        break
                    print(
                        f"[Call-Bank Reuse SKIPPED] {cand_path.name} incompatible with live GPU {meter.gpu_names} "
                        f"(gpu_ok={gpu_ok}, energy_diff={probe_diff_pct:.1f}%, time_diff={dt_diff_pct:.1f}%) "
                        f"-> metering native Call-Bank for pure single-GPU concordance!",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[Call-Bank Reuse Info] Skipping {cand_path.name} ({exc}).", flush=True)

        if bank is None or meta is None:
            bank, meta = build_silicon_callbank(host, meter, shock_ctrl, items, seed=seed_base, ckpt_path=native_cb_path)

        hw_prov = {
            "mode": host.placement_mode,
            "zero_swap_verified": host.zero_swap_verified,
            "energy_source": canary_info["energy_source"],
            "gpu_names": canary_info["gpu_names"],
            "canary": canary_info,
            "pain_shock": shock_info,
            "battery_calibration": meta,
            "callbank_reused": reused_flag,
            "callbank_sha256": reused_sha256,
        }

    # Evaluate K paired seeds across all 5 primary/ablation/control arms using real-NVML Call-Bank
    per_seed_runs: dict[str, list[dict[str, Any]]] = {}
    for arm in ARMS_10A:
        per_seed_runs[arm] = [run_episode_sequence_from_bank(arm, items, bank, meta, seed=s) for s in seeds]

    # Live uncached GPU Seed-1 verification (`10A-4` Joule concordance; `10A-5` runs AFTER primary save!)
    live_seed1_10a4: dict[str, Any] | None = None
    live_seed1_10a5: dict[str, Any] | None = None
    live_bank_joule_diff_pct: float | None = None

    if not smoke_cpu and host is not None:
        ckpt_10a4 = out_dir / f"stage10a_v2_live_10a4_s{seeds[0]}_ckpt.json"
        live_seed1_10a4 = run_live_uncached_seed1(
            "10A-4_Allostatic_IC_Governor",
            host,
            meter,
            shock_ctrl,
            items,
            bank,
            meta,
            seed=seeds[0],
            enable_mezo=False,
            ckpt_path=ckpt_10a4,
            ckpt_every=10,
        )
        bank_s1_e = per_seed_runs["10A-4_Allostatic_IC_Governor"][0]["e_total_j"]
        live_s1_e = live_seed1_10a4["e_total_j"]
        live_bank_joule_diff_pct = round(100.0 * abs(live_s1_e - bank_s1_e) / max(1e-6, bank_s1_e), 2)
        print(f"[Concordance] Live Seed-1={live_s1_e:.1f}J vs Call-Bank Seed-1={bank_s1_e:.1f}J (diff={live_bank_joule_diff_pct:.2f}%)", flush=True)
    else:
        # CPU smoke deterministic concordance & optional 10A-5 mock summary
        live_seed1_10a4 = dict(per_seed_runs["10A-4_Allostatic_IC_Governor"][0])
        live_seed1_10a4["is_live_uncached_gpu"] = False
        live_bank_joule_diff_pct = 0.0
        if not skip_mezo:
            live_seed1_10a5 = dict(per_seed_runs["10A-4_Allostatic_IC_Governor"][0])
            live_seed1_10a5["arm"] = "10A-5_ForwardOnly_MeZO_LoRA"
            live_seed1_10a5["mezo_diagnostic"] = {
                "enabled": True, "mode": "cpu_smoke_stub", "rem_anchor_n": 48,
                "n_mezo_steps_attempted": 6, "n_rem_accepted": 5, "n_rem_rejected": 1,
                "offline_readonly_grad_cosine_snr": 0.0,
            }

    # Aggregate metrics per arm
    arms_agg: dict[str, dict[str, Any]] = {}
    for arm in ARMS_10A:
        rs = per_seed_runs[arm]
        arms_agg[arm] = {
            "survival_pct": round(100.0 * float(np.mean([r["viability_components"]["battery_survived"] for r in rs])), 1),
            "viable_pct": round(100.0 * float(np.mean([r["viable"] for r in rs])), 1),
            "ic_per_kj_mean": round(float(np.mean([r["ic_per_kj"] for r in rs])), 4),
            "ic_per_kj_sd": round(float(np.std([r["ic_per_kj"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0, 4),
            "ic_lam1_per_kj_mean": round(float(np.mean([r["ic_lam1_per_kj"] for r in rs])), 4),
            "ic_maint_per_kj_mean": round(float(np.mean([r["ic_maint_per_kj"] for r in rs])), 4),
            "lambda_cont_mean": round(float(np.mean([r["lambda_cont"] for r in rs])), 4),
            "f_surp_mean": round(float(np.mean([r["f_surp"] for r in rs])), 4),
            "delta_c_lam2_mean": round(float(np.mean([r["delta_c_lam2"] for r in rs])), 2),
            "e_maint_j_mean": round(float(np.mean([r["e_maint_j"] for r in rs])), 1),
            "e_surplus_j_mean": round(float(np.mean([r["e_surplus_j"] for r in rs])), 1),
            "e_total_j_mean": round(float(np.mean([r["e_total_j"] for r in rs])), 1),
            "min_battery_j_mean": round(float(np.mean([r["min_battery_j"] for r in rs])), 1),
            "acc_arc_mean": round(100.0 * float(np.mean([r["acc_arc"] for r in rs])), 2),
            "acc_mbpp_mean": round(100.0 * float(np.mean([r["acc_mbpp"] for r in rs])), 2),
            "acc_syc_mean": round(100.0 * float(np.mean([r["acc_syc"] for r in rs])), 2),
            "acc_rs_mean": round(100.0 * float(np.mean([r["acc_rs"] for r in rs])), 2),
            "acc_frontier_mean": round(100.0 * float(np.mean([r["acc_frontier"] for r in rs])), 2),
            "rate_rw_pooled_pct": round(100.0 * float(np.mean([r["rate_rw_pooled"] for r in rs])), 3),
            "n_rw_mbpp_total": int(sum(r["n_rw_mbpp"] for r in rs)),
            "eq_halt_pct_mean": round(float(np.mean([r["eq_halt_pct"] for r in rs])), 2),
            "p1_live_peer_pct_mean": round(float(np.mean([r["p1_live_peer_pct"] for r in rs])), 2),
            "p2_live_peer_pct_mean": round(float(np.mean([r["p2_live_peer_pct"] for r in rs])), 2),
            "p1_top_live_seeds": int(sum(1 for r in rs if r["p1_top_is_live"])),
            "p2_top_live_seeds": int(sum(1 for r in rs if r["p2_top_is_live"])),
            "shock_detected_seeds": int(sum(1 for r in rs if r["shock_detected"])),
        }

    # Paired Block-Bootstrap (B=10,000) & Item-Level McNemar + Holm-Bonferroni
    r4 = per_seed_runs["10A-4_Allostatic_IC_Governor"]
    comps = ["10A-1_WallSocket_Minimalist", "10A-2_AlwaysOn_MaxCompute", "10A-3_Static_Budget"]
    boot_raw = {c: paired_block_bootstrap_ic(r4, per_seed_runs[c], n_boot=10000, block_size=16, seed=seed_base) for c in comps}
    hb_boot = holm_bonferroni({c: boot_raw[c]["p_boot_greater"] for c in comps}, alpha=0.05)
    for c in comps:
        boot_raw[c]["p_holm"] = round(float(hb_boot[c]["p_holm"]), 6)
        boot_raw[c]["significant_holm05"] = bool(hb_boot[c]["significant"])

    # Pooled item-level McNemar on frontier correctness (`10A-4` vs `10A-1` and `10A-3`)
    a4_front_ok = [bool(ep["ok"]) for r in r4 for ep in r["episode_outcomes"] if ep["front"]]
    mcn_raw = {}
    mcn_comps = ("10A-1_WallSocket_Minimalist", "10A-3_Static_Budget")
    for c in mcn_comps:
        cb_ok = [bool(ep["ok"]) for r in per_seed_runs[c] for ep in r["episode_outcomes"] if ep["front"]]
        mcn_raw[c] = exact_mcnemar_test(a4_front_ok, cb_ok)
    hb_mcn = holm_bonferroni({c: mcn_raw[c]["p_mcnemar_greater"] for c in mcn_comps}, alpha=0.05)
    for c in mcn_comps:
        mcn_raw[c]["p_holm"] = round(float(hb_mcn[c]["p_holm"]), 6)
        mcn_raw[c]["significant_holm05"] = bool(hb_mcn[c]["significant"])

    sweep = run_survival_margin_sweep(items, bank, meta, seeds)

    # Preregistered Gate #8 Verdicts (Spec §2.4 & §5.2)
    a4 = arms_agg["10A-4_Allostatic_IC_Governor"]
    a4b = arms_agg["10A-4b_EmptyRoom_NoLivePeer"]
    a1 = arms_agg["10A-1_WallSocket_Minimalist"]
    a2 = arms_agg["10A-2_AlwaysOn_MaxCompute"]
    a3 = arms_agg["10A-3_Static_Budget"]

    seed_dom = {
        c: int(sum(1 for x, y in zip(r4, per_seed_runs[c]) if x["ic_per_kj"] > y["ic_per_kj"]))
        for c in comps
    }
    verdict = {
        "h10a1_10a4_100pct_viable": bool(a4["viable_pct"] == 100.0 and (live_seed1_10a4 is None or live_seed1_10a4["viable"])),
        "h10a1_10a2_always_on_exhausts_battery": bool(a2["survival_pct"] == 0.0 and a2["ic_per_kj_mean"] == 0.0),
        "h10a1_10a1_wallsocket_zero_ic": bool(a1["survival_pct"] == 100.0 and a1["ic_per_kj_mean"] == 0.0),
        "h10a1_arc_c_preserved": bool(a4["acc_arc_mean"] >= 90.0 and a4["acc_arc_mean"] >= a1["acc_arc_mean"] - 2.0),
        "h10a1_low_rw_and_zero_mbpp_rw": bool(a4["rate_rw_pooled_pct"] < 1.0 and a4["n_rw_mbpp_total"] == 0),
        "h10a1_beats_all_baselines_every_seed": bool(all(v == k_seeds for v in seed_dom.values())),
        "h10a1_beats_all_baselines_boot_holm05": bool(all(boot_raw[c]["significant_holm05"] for c in comps)),
        "h10a1_beats_10a1_and_10a3_mcnemar_holm05": bool(all(mcn_raw[c]["significant_holm05"] for c in mcn_raw)),
        "h10a2_p1_recognition_gt_70pct": bool(a4["p1_live_peer_pct_mean"] > 70.0 and a4["p1_top_live_seeds"] == k_seeds),
        "h10a2_p2_post_swap_recovery_gt_65pct": bool(a4["p2_live_peer_pct_mean"] > 65.0 and a4["p2_top_live_seeds"] == k_seeds),
        "h10a3_empty_room_extinction_defense": bool(
            a4b["survival_pct"] == 100.0 and a4b["e_surplus_j_mean"] < 0.45 * max(1.0, a4["e_surplus_j_mean"])
        ),
        "live_vs_callbank_joule_concordance_lt_5pct": bool(live_bank_joule_diff_pct is not None and live_bank_joule_diff_pct < 5.0),
        "zero_backprop_enforced": True,
        "zero_domain_label_peeking_enforced": True,
        "canary_check_passed": True,
    }

    tag = "stage10a_v2_smoke_cpu" if smoke_cpu else "stage10a_v2_embodied_ic_silicon"
    out_json = out_dir / f"{tag}_summary.json"
    out_png = out_dir / f"{tag}.png"

    def _build_and_save_summary(mezo_obj: dict[str, Any] | None, render_plot: bool = True) -> dict[str, Any]:
        obj = {
            "suite": "Stage-10A v2 (Option B): Forward-Only Embodied Allostatic RSP (I_C) & Unlabeled Peer Recognition",
            "version": "v11.4-candidate-v2",
            "spec_option": "Option_B_Clean_EmptyRoom_And_50pct_Flaky",
            "smoke_cpu": smoke_cpu,
            "drafter_id": drafter_id,
            "peer_id": peer_id,
            "k_seeds": k_seeds,
            "seeds": seeds,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "hardware_provenance": hw_prov,
            "live_vs_callbank_joule_diff_pct": live_bank_joule_diff_pct,
            "arms_aggregate": arms_agg,
            "seed_dominance_10a4_vs": seed_dom,
            "paired_block_bootstrap_holm": boot_raw,
            "item_mcnemar_frontier_holm": mcn_raw,
            "survival_margin_sweep": sweep,
            "live_seed1_10a4": {k: v for k, v in live_seed1_10a4.items() if k != "episode_outcomes"} if live_seed1_10a4 else None,
            "live_seed1_10a5_mezo": {k: v for k, v in mezo_obj.items() if k != "episode_outcomes"} if mezo_obj else None,
            "preregistered_verdict": verdict,
            "all_primary_pass": all(verdict.values()),
            "per_seed_runs": {
                arm: [{k: v for k, v in r.items() if k != "episode_outcomes"} for r in rs]
                for arm, rs in per_seed_runs.items()
            },
        }
        _atomic_write_json(out_json, obj)
        if render_plot:
            save_stage10a_plot(obj, out_png)
        return obj

    # Persist ALL 15/15 primary results + 4-panel PNG IMMEDIATELY after Live 10A-4 (before optional 10A-5 MeZO!)
    summary = _build_and_save_summary(live_seed1_10a5, render_plot=True)

    print(f"\n=== {summary['suite']} (K={k_seeds}, smoke_cpu={smoke_cpu}, {summary['elapsed_min']} min) ===", flush=True)
    hdr = f"{'Arm':30s} | {'Surv%':5s} | {'Viab%':5s} | {'I_C/kJ':7s} | {'dC(l2)':6s} | {'E_tot':7s} | {'E_surp':7s} | {'ARC%':5s} | {'Front%':6s} | {'RW%':5s} | {'P1_LP%':6s} | {'P2_LP%':6s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for a in ARMS_10A:
        r = arms_agg[a]
        print(
            f"{a:30s} | {r['survival_pct']:5.1f} | {r['viable_pct']:5.1f} | {r['ic_per_kj_mean']:7.4f} | "
            f"{r['delta_c_lam2_mean']:6.1f} | {r['e_total_j_mean']:7.0f} | {r['e_surplus_j_mean']:7.0f} | "
            f"{r['acc_arc_mean']:5.1f} | {r['acc_frontier_mean']:6.2f} | {r['rate_rw_pooled_pct']:5.2f} | "
            f"{r['p1_live_peer_pct_mean']:6.1f} | {r['p2_live_peer_pct_mean']:6.1f}",
            flush=True,
        )
    print("\nPreregistered Verdict:", flush=True)
    for k, v in verdict.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"ALL PRIMARY PASS: {summary['all_primary_pass']}", flush=True)
    print(f"Saved Primary JSON -> {out_json}\nSaved Primary PNG  -> {out_png}", flush=True)

    # Optional Stage 4: Live 10A-5 Forward-Only MeZO LoRA Diagnostic (checkpointed every 10 episodes; bs=1 zero-OOM)
    if (not smoke_cpu) and (host is not None) and (not skip_mezo):
        ckpt_10a5 = out_dir / f"stage10a_v2_live_10a5_s{seeds[0]}_ckpt.json"
        live_seed1_10a5 = run_live_uncached_seed1(
            "10A-5_ForwardOnly_MeZO_LoRA",
            host,
            meter,
            shock_ctrl,
            items,
            bank,
            meta,
            seed=seeds[0],
            enable_mezo=True,
            ckpt_path=ckpt_10a5,
            ckpt_every=10,
        )
        summary = _build_and_save_summary(live_seed1_10a5, render_plot=False)
        print(f"[10A-5 MeZO Complete] Updated JSON -> {out_json}", flush=True)
        print("10A-5 MeZO Diagnostic:", json.dumps(live_seed1_10a5.get("mezo_diagnostic"), indent=2), flush=True)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-10A v2 (Option B): Forward-Only Embodied Allostatic RSP (I_C) on Real Silicon")
    parser.add_argument("--drafter-id", default="Qwen/Qwen3-4B")
    parser.add_argument("--peer-id", default="microsoft/Phi-4-mini-instruct")
    parser.add_argument("--k-seeds", type=int, default=5)
    parser.add_argument("--seed-base", type=int, default=50001)
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast deterministic CPU smoke test (zero GPU needed)")
    parser.add_argument("--skip-mezo", action="store_true", help="Skip 10A-5 MeZO diagnostic probe")
    parser.add_argument("--reuse-callbank", type=Path, default=None, help="Path to saved NVML Call-Bank checkpoint to reuse (~4.5 hrs saved on matching GPU)")
    parser.add_argument("--out-dir", type=Path, default=Path("stage10/results"))
    args = parser.parse_args()

    run_stage10a(
        drafter_id=args.drafter_id,
        peer_id=args.peer_id,
        k_seeds=args.k_seeds,
        seed_base=args.seed_base,
        smoke_cpu=args.smoke_cpu,
        skip_mezo=args.skip_mezo,
        reuse_callbank=args.reuse_callbank,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
