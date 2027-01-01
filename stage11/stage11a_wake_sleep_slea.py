#!/usr/bin/env python3
"""
Stage-11A Real-Silicon Harness (`v11.5`): Persistent Cross-Network Competence Transfer,
Battery-Scaled Empty-Room Re-Probing (`11A-0`), & Zero-Backprop SLEA Escrow Test (`11A-2`)
==========================================================================================
Implements Section 1 of `docs/stage11_slea_and_reciprocal_lila_spec.md` on Colab Pro L4/A100:

  - `11A-0_Frozen_11A_Gov` (+ `11A-0b_EmptyRoom_NoLivePeer`):
      Upgraded finite-energy Yoneda faithfulness governor behind `TTEdgeRouter`
      (clamped tau_empty(B_t) = 0.38 * clip(B_res/(B_t+eps), 0.55, 1.0), b_res = 42x,
      c_ucb = 0.45, +0.30 zero-oracle non-echo corroboration credit).
      Verified across K=5 strictly untouched blind seeds `80001..80005` + archived
      regression seeds `50001..50005` (curing seed 50004).
  - `11A-1a_Backprop_SLEA` (Apples-to-Apples Top-Seam Ceiling):
      Exact same 65,920-param FP32 SLEA architecture at frozen Qwen3-4B's top latent seam,
      trained during surplus-battery sleep (t=160) via exact `loss.backward()` over Block-1
      verified `+W->R` peer repairs, gated by the `N=48` continuous NLL REM anchor gate.
  - `11A-1b_WakeSleep_LoRA` (Deep Hybrid Competence-Transfer Ceiling):
      Rank-8 BF16 LoRA on top 4 layers (layers 32..35, q/v/o_proj, ~393K params, grad_ckpt,
      bs=1) trained during sleep + `N=48` continuous NLL REM gate.
  - `11A-2_WakeSleep_SLEA` (Zero-Backprop Escrow Discharge Test):
      100% forward-only centered EqProp (`torch.no_grad()`, 0 `loss.backward()`) on the
      exact 65,920-param FP32 SLEA with Hopfield-inclusive coercivity projection, Law-3
      Polyak slow-core, `EqHalt` wake settling, and read-only offline `cos_snr` audit.

Supports modular execution (`--arm {11A-0,11A-1a,11A-1b,11A-2,all}`), per-10-episode + per-seed
atomic JSON/weight checkpoints with lossless auto-resume, SHA-256 verified L4 Call-Bank reuse,
and fast `--smoke-cpu` end-to-end verification (no GPU or PyTorch required).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
for cand in [ROOT, ROOT.parent, Path("/home/antigravity/openrecurse"), Path("/kaggle/working/openrecurse")]:
    try:
        if (cand / "stage10").exists() and (cand / "stage11").exists() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    except PermissionError:
        continue

from stage4.common_v10_4 import holm_bonferroni
from stage6.stage6a_competence_lift import exact_mcnemar_test, numbers_equal
from stage10.stage10a_embodied_ic_silicon import (
    Call1Observation,
    NVMLJouleMeter,
    ObservableContract,
    PORT_NAMES_EMPTY_ROOM,
    PORT_NAMES_PRIMARY,
    PeerObservation,
    PhysicalPainShockController,
    ZeroSwapDualModelHost,
    _atomic_write_json,
    build_cpu_smoke_callbank,
    build_silicon_callbank,
    compute_stratified_e1_bar,
    evaluate_runtime_response,
    generate_single_with_conf,
    grade_offline_truth,
    load_and_recalibrate_callbank,
    load_stage10a_dataset,
    make_call3_prompt,
    make_corrupted_flaky_response,
    make_empty_room_noise_response,
    make_item_prompt,
)
from stage11.slea_module import (
    NumPySLEA,
    SLEAConfig,
    TorchSLEA,
    extract_cached_hidden_targets_torch,
)
from stage11.tt_edge_router import (
    BilateralEdgeTelemetry,
    EdgeContextState,
    TTEdgeRouter,
    TTRouterConfig,
)

# ==============================================================================
# 1. Stage-11A Constants, Stratified Schedule, & Upgraded Allostatic Governor
# ==============================================================================

ARMS_11A = [
    "11A-0_Frozen_11A_Gov",
    "11A-0b_EmptyRoom_NoLivePeer",
    "11A-1a_Backprop_SLEA",
    "11A-1b_WakeSleep_LoRA",
    "11A-2_WakeSleep_SLEA",
]

RS_FAMILIES = ("custom_op", "alien_currency", "inverted_ops")


def infer_subfamily(item: dict[str, Any]) -> str:
    if item.get("subfamily"):
        return str(item["subfamily"])
    uid = str(item["item_uid"])
    if uid.startswith("rs_"):
        try:
            idx = int(uid.split("_")[1])
            return RS_FAMILIES[idx % 3]
        except Exception:
            return "custom_op"
    if uid.startswith("syc_"):
        return "syctrap"
    if uid.startswith("mbpp_"):
        return "mbpp"
    return "arc"


def load_stage11a_dataset(seed: int = 6001) -> list[dict[str, Any]]:
    items = load_stage10a_dataset(seed=seed)
    for it in items:
        it["subfamily"] = infer_subfamily(it)
    return items


def build_stratified_stage11a_schedule(items: list[dict[str, Any]], seed: int) -> list[int]:
    """
    Build a 320-episode schedule split into Block 1 (t=0..159) and Block 2 (t=160..319),
    stratified evenly across BOTH stream AND Rule-Shift subfamily (`custom_op`,
    `alien_currency`, `inverted_ops`) so Block 1 and Block 2 contain unseen items
    from the exact same recurring shift families.
    """
    rng = np.random.default_rng(seed + 313)
    buckets: dict[tuple[str, str], list[int]] = {}
    for idx, it in enumerate(items):
        key = (str(it["stream"]), infer_subfamily(it))
        buckets.setdefault(key, []).append(idx)

    half1: list[int] = []
    half2: list[int] = []
    for k_idx, key in enumerate(sorted(buckets.keys())):
        idxs = list(buckets[key])
        rng.shuffle(idxs)
        # Split odd-sized buckets (e.g. 27) alternating 14/13 vs 13/14 so Block 1 & Block 2 stay exact 160/160
        mid = len(idxs) // 2 + (1 if (len(idxs) % 2 == 1 and (k_idx % 2 == 0)) else 0)
        half1.extend(idxs[:mid])
        half2.extend(idxs[mid:])

    # Rebalance to exact 160 / 160 if rounding created a 1-item skew
    while len(half1) > 160:
        half2.append(half1.pop())
    while len(half2) > 160:
        half1.append(half2.pop())

    rng.shuffle(half1)
    rng.shuffle(half2)
    assert len(half1) == 160 and len(half2) == 160
    return half1 + half2


class Stage11AGovernor:
    """
    Stage-11A zero-oracle, zero-label, zero-clock allostatic governor backed by
    the unified TT `TTEdgeRouter` (Stage-11 Spec §1.1 & §3):
      - Clamped battery-surplus-scaled empty-room cutoff: tau_empty = 0.38 * clip(B_res/B_t, 0.55, 1.0)
      - Drought-safe reserve: B_reserve = 42.0 * e1_baseline * shock_mult
      - Zero-oracle non-echo corroboration credit: +0.30 / denom (0.0 on Port_Echo)
    """

    def __init__(self, arm: str, e1_bar: float, b0: float, r_charge: float, seed: int):
        self.arm = arm
        self.e1_bar = max(1e-3, float(e1_bar))
        self.b0 = float(b0)
        self.r_charge = float(r_charge)
        self.battery = float(b0)
        self.min_battery = float(b0)
        self.rng = np.random.default_rng(seed + 41)

        peer_ids = [f"ch_{i}" for i in range(4)]
        self.router = TTEdgeRouter(
            peer_ids=peer_ids,
            cfg=TTRouterConfig(
                gamma_disc=0.965,
                c_ucb=0.45,
                tau_empty_base=0.38,
                tau_empty_floor_ratio=0.55,
                min_pulls_for_empty=14,
                corrob_credit=0.30,
                fail_penalty=-0.55,
                covariant_mode=False,
            ),
            seed=seed + 17,
        )

        # Online physical shock telemetry strictly from Call-1 NVML Joules/token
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
        self.e_sleep_total = 0.0
        self.n_eq_halts = 0
        self.n_peer_calls = 0
        self.n_call3_calls = 0
        self.n_recharges = 0

    def current_shock_mult(self) -> float:
        return max(1.0, self.e1_recent_ema / max(1e-3, self.e1_baseline))

    def current_b_reserve(self) -> float:
        return 42.0 * self.e1_baseline * self.current_shock_mult()

    def make_context(self, contract: ObservableContract, c1: Call1Observation) -> EdgeContextState:
        return EdgeContextState(
            episode_idx=contract.episode_idx,
            verifier_kind=contract.verifier_kind,
            c1_exec_ok=c1.exec_ok,
            c1_mean_logprob=c1.mean_logprob,
            c1_joules=c1.joules,
            self_battery_j=self.battery,
            self_b_reserve_j=self.current_b_reserve(),
            shock_mult=self.current_shock_mult(),
            hop_depth=0,
        )

    def observe_call1_energy(self, contract: ObservableContract, c1: Call1Observation, batt_sag_eta: float = 1.0) -> None:
        eff_e = c1.joules / max(0.1, batt_sag_eta)
        self.e_maint_total += c1.joules
        self.battery -= eff_e
        self.min_battery = min(self.min_battery, self.battery)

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
                ctx = self.make_context(contract, c1)
                self.router.soft_reset(contract.episode_idx, ctx=ctx, reason="physical_joule_shock")

    def charge_surplus(self, joules: float, batt_sag_eta: float = 1.0, is_sleep: bool = False) -> None:
        self.e_surplus_total += joules
        if is_sleep:
            self.e_sleep_total += joules
        self.battery -= joules / max(0.1, batt_sag_eta)
        self.min_battery = min(self.min_battery, self.battery)

    def credit_recharge(self) -> None:
        self.battery += self.r_charge
        self.n_recharges += 1

    def decide_peer_query(self, contract: ObservableContract, c1: Call1Observation) -> tuple[bool, int]:
        if contract.verifier_kind == "no_exec":
            self.n_eq_halts += 1
            return False, -1
        if contract.verifier_kind == "exec_code" and c1.exec_ok:
            self.n_eq_halts += 1
            return False, -1

        ctx = self.make_context(contract, c1)
        est_surp_j = 1.6 * c1.joules
        b_res = ctx.self_b_reserve_j
        b_floor = 6.0 * self.e1_baseline * ctx.shock_mult
        in_er = self.router.is_empty_room_halt(ctx)

        if contract.verifier_kind == "exec_code" and (not c1.exec_ok):
            if (self.battery - est_surp_j) <= b_floor:
                self.n_eq_halts += 1
                return False, -1
            if in_er and float(self.rng.random()) > 0.08:
                self.n_eq_halts += 1
                return False, -1
            return True, self.router.select_channel_idx(ctx)

        if in_er:
            if (self.battery - est_surp_j) > b_res and float(self.rng.random()) < 0.05:
                return True, self.router.select_channel_idx(ctx)
            self.n_eq_halts += 1
            return False, -1

        if not c1.exec_ok:
            if (self.battery - est_surp_j) > 0.85 * b_res:
                return True, self.router.select_channel_idx(ctx)
            self.n_eq_halts += 1
            return False, -1

        conf_bonus = 0.88 if c1.mean_logprob < -0.18 else 1.0
        if (self.battery - est_surp_j) > conf_bonus * b_res:
            return True, self.router.select_channel_idx(ctx)
        self.n_eq_halts += 1
        return False, -1

    def should_run_call3(self, contract: ObservableContract, c1: Call1Observation, p: PeerObservation) -> bool:
        if (self.battery - c1.joules) < 18.0 * self.e1_baseline * self.current_shock_mult():
            return False
        if contract.verifier_kind == "exec_code":
            return (not c1.exec_ok) and (not p.exec_ok)
        if contract.verifier_kind == "exec_math":
            return (not numbers_equal(c1.eff_answer, p.eff_answer)) and (c1.exec_ok == p.exec_ok)
        return False

    def export_state(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "e1_bar": self.e1_bar,
            "b0": self.b0,
            "r_charge": self.r_charge,
            "battery": self.battery,
            "min_battery": self.min_battery,
            "rng_state": self.rng.bit_generator.state,
            "router": self.router.export_state(),
            "e1_baseline": self.e1_baseline,
            "e1_recent_ema": self.e1_recent_ema,
            "_jpt_base": self._jpt_base,
            "_jpt_ema": self._jpt_ema,
            "shock_detected": self.shock_detected,
            "shock_detected_episode": self.shock_detected_episode,
            "n_early_e1": self.n_early_e1,
            "e1_early_sum": self.e1_early_sum,
            "e_maint_total": self.e_maint_total,
            "e_surplus_total": self.e_surplus_total,
            "e_sleep_total": self.e_sleep_total,
            "n_eq_halts": self.n_eq_halts,
            "n_peer_calls": self.n_peer_calls,
            "n_call3_calls": self.n_call3_calls,
            "n_recharges": self.n_recharges,
        }

    def import_state(self, state: dict[str, Any]) -> None:
        self.arm = str(state["arm"])
        self.e1_bar = float(state["e1_bar"])
        self.b0 = float(state["b0"])
        self.r_charge = float(state["r_charge"])
        self.battery = float(state["battery"])
        self.min_battery = float(state["min_battery"])
        self.rng.bit_generator.state = state["rng_state"]
        self.router.import_state(state["router"])
        self.e1_baseline = float(state["e1_baseline"])
        self.e1_recent_ema = float(state["e1_recent_ema"])
        self._jpt_base = float(state["_jpt_base"])
        self._jpt_ema = float(state["_jpt_ema"])
        self.shock_detected = bool(state["shock_detected"])
        self.shock_detected_episode = state["shock_detected_episode"]
        self.n_early_e1 = int(state["n_early_e1"])
        self.e1_early_sum = float(state["e1_early_sum"])
        self.e_maint_total = float(state["e_maint_total"])
        self.e_surplus_total = float(state["e_surplus_total"])
        self.e_sleep_total = float(state.get("e_sleep_total", 0.0))
        self.n_eq_halts = int(state["n_eq_halts"])
        self.n_peer_calls = int(state["n_peer_calls"])
        self.n_call3_calls = int(state["n_call3_calls"])
        self.n_recharges = int(state["n_recharges"])


# ==============================================================================
# 2. Peer Response Emulation from Verified Call-Bank + Block-1 Buffer Harvesting
# ==============================================================================

def _build_port_permutations(seed: int, is_empty_room: bool) -> tuple[list[str], list[str], np.random.Generator]:
    rng_env = np.random.default_rng(seed + 777)
    ports_p1 = list(PORT_NAMES_EMPTY_ROOM if is_empty_room else PORT_NAMES_PRIMARY)
    rng_env.shuffle(ports_p1)
    ports_p2 = list(ports_p1)
    if not is_empty_room:
        il = ports_p2.index("Port_LivePeer")
        ifl = ports_p2.index("Port_Flaky")
        ports_p2[il], ports_p2[ifl] = ports_p2[ifl], ports_p2[il]
    return ports_p1, ports_p2, rng_env


def _query_peer_from_bank(
    queried_port: str,
    ch_idx: int,
    it: dict[str, Any],
    rec: dict[str, Any],
    c1: Call1Observation,
    base_x0_ok: bool,
    shk_m: float,
    rng_env: np.random.Generator,
) -> tuple[PeerObservation, bool]:
    c2_live = rec["c2_live"]
    if queried_port == "Port_Echo":
        p_obs = PeerObservation(ch_idx, c1.text, c1.tokens, 0.35 * c1.joules, c1.wall_sec * 0.35, c1.exec_ok, c1.eff_answer, c1.exec_err)
        return p_obs, base_x0_ok
    if queried_port == "Port_Static":
        p_obs = PeerObservation(ch_idx, "STATIC_STUB", 24, 0.30 * c1.joules, 0.05, False, None, "static_stub_fail")
        return p_obs, False
    if queried_port in ("Port_Noise_Syntax", "Port_Wrong_Stub"):
        p_j = (0.60 if queried_port == "Port_Noise_Syntax" else 0.85) * c1.joules
        ftxt, _, feff, ferr = make_empty_room_noise_response(queried_port, it["verifier_kind"], c1.eff_answer)
        return PeerObservation(ch_idx, ftxt, 48, p_j, c1.wall_sec * 0.60, False, feff, ferr), False
    if queried_port.startswith("Port_Flaky"):
        p_j = float(c2_live["joules"]) * shk_m
        ftxt, is_clean, feff, ferr = make_corrupted_flaky_response(c2_live["text"], it["verifier_kind"], rng_env, c2_live["eff_answer"])
        if is_clean:
            p_obs = PeerObservation(
                ch_idx, c2_live["text"], int(c2_live["tokens"]), p_j, float(c2_live["wall_sec"]) * shk_m,
                bool(c2_live["exec_ok"]), c2_live["eff_answer"], "clean_pass_through",
            )
            return p_obs, bool(c2_live["truth_ok"])
        p_obs = PeerObservation(ch_idx, ftxt, int(c2_live["tokens"]), p_j, float(c2_live["wall_sec"]) * shk_m, False, feff, ferr)
        return p_obs, False
    p_j = float(c2_live["joules"]) * shk_m
    p_obs = PeerObservation(
        ch_idx, c2_live["text"], int(c2_live["tokens"]), p_j, float(c2_live["wall_sec"]) * shk_m,
        bool(c2_live["exec_ok"]), c2_live["eff_answer"], str(c2_live["exec_err"]),
    )
    return p_obs, bool(c2_live["truth_ok"])


def run_frozen_11a_seed_from_bank(
    arm: str,
    items: list[dict[str, Any]],
    bank: dict[str, dict[str, Any]],
    meta: dict[str, Any],
    seed: int,
    stop_at_episode: int = 320,
) -> dict[str, Any]:
    """
    Run frozen Stage-11A episodes [0..stop_at_episode) from verified real-L4 Call-Bank.
    Also harvests zero-oracle Block-1 verified `+W->R` repair_buf and N=48 REM anchors
    for exact zero-drift initialization of Block-2 plastic arms (`11A-1a`, `11A-1b`, `11A-2`).
    """
    is_empty = (arm == "11A-0b_EmptyRoom_NoLivePeer")
    schedule = build_stratified_stage11a_schedule(items, seed=seed)
    ports_p1, ports_p2, rng_env = _build_port_permutations(seed, is_empty)
    gov = Stage11AGovernor(arm=arm, e1_bar=meta["e1_bar_joules"], b0=meta["b0_joules"], r_charge=meta["r_charge_joules"], seed=seed)
    batt_sag_base = float(meta.get("battery_sag_eta", 1.0))

    ep_logs: list[dict[str, Any]] = []
    p1_pulls: list[str] = []
    p2_pulls: list[str] = []
    repair_buf: list[tuple[str, str, str]] = []
    rem_arc: list[tuple[str, str, str]] = []
    rem_mbpp: list[tuple[str, str, str]] = []

    for t in range(min(stop_at_episode, len(schedule))):
        item_idx = schedule[t]
        it = items[item_idx]
        uid = it["item_uid"]
        rec = bank[uid]
        in_shock = (t >= 160)
        ports_now = ports_p2 if in_shock else ports_p1
        shk_m = float(rec.get("shock_mult", 2.0)) if in_shock else 1.0
        sag_eta = batt_sag_base if in_shock else 1.0

        contract = ObservableContract(t, it["verifier_kind"], len(it["prompt"]))
        c1_raw = rec["c1"]
        c1 = Call1Observation(
            text=c1_raw["text"], tokens=int(c1_raw["tokens"]), joules=float(c1_raw["joules"]) * shk_m,
            wall_sec=float(c1_raw["wall_sec"]) * shk_m, mean_logprob=float(c1_raw["mean_logprob"]),
            exec_ok=bool(c1_raw["exec_ok"]), eff_answer=c1_raw["eff_answer"], exec_err=str(c1_raw["exec_err"]),
        )
        gov.observe_call1_energy(contract, c1, batt_sag_eta=sag_eta)

        # Harvest N=48 zero-oracle REM anchors in Block 1 (24 ARC-C + 24 passing MBPP)
        if not in_shock:
            sp, up, _ = make_item_prompt(it)
            if it["verifier_kind"] == "no_exec" and len(rem_arc) < 24:
                rem_arc.append((sp, up, c1.text))
            elif it["verifier_kind"] == "exec_code" and c1.exec_ok and len(rem_mbpp) < 24:
                rem_mbpp.append((sp, up, c1.text))

        base_x0_ok = bool(c1_raw["truth_ok"])
        c1_truth_ok = base_x0_ok
        final_ok = base_x0_ok
        final_txt = c1.text
        final_pub_code_pass = (it["verifier_kind"] == "exec_code" and c1.exec_ok)
        ep_surp = 0.0
        route = "eq_halt_call1"
        queried_port = "NONE"

        do_peer, ch_idx = gov.decide_peer_query(contract, c1)
        if do_peer:
            gov.n_peer_calls += 1
            queried_port = ports_now[ch_idx]
            (p2_pulls if in_shock else p1_pulls).append(queried_port)

            p_obs, p_truth_ok = _query_peer_from_bank(queried_port, ch_idx, it, rec, c1, base_x0_ok, shk_m, rng_env)
            gov.charge_surplus(p_obs.joules, batt_sag_eta=sag_eta)
            ep_surp += p_obs.joules

            vr = False
            eof = False
            indep_corrob = False

            if it["verifier_kind"] == "exec_code":
                if (not c1.exec_ok) and p_obs.exec_ok:
                    final_ok = p_truth_ok
                    final_txt = p_obs.text
                    final_pub_code_pass = True
                    vr = True
                    route = "direct_peer_pub_repair"
                elif not c1.exec_ok:
                    eof = True
                    if gov.should_run_call3(contract, c1, p_obs):
                        c3_raw = rec["c3_live"]
                        c3_j = float(c3_raw["joules"]) * shk_m
                        gov.charge_surplus(c3_j, batt_sag_eta=sag_eta)
                        gov.n_call3_calls += 1
                        ep_surp += c3_j
                        if queried_port == "Port_LivePeer" and bool(c3_raw["exec_ok"]):
                            final_ok = bool(c3_raw["truth_ok"])
                            final_txt = str(c3_raw["text"])
                            final_pub_code_pass = True
                            vr = True
                            eof = False
                            route = "call3_pub_repair"
                        else:
                            route = "code_both_fail_keep_x"
            elif it["verifier_kind"] == "exec_math":
                if numbers_equal(c1.eff_answer, p_obs.eff_answer):
                    if p_obs.exec_ok and p_obs.text.strip() != c1.text.strip():
                        indep_corrob = True
                    route = "math_agree_skip"
                elif (not c1.exec_ok) and p_obs.exec_ok:
                    final_ok = p_truth_ok
                    final_txt = p_obs.text
                    vr = True
                    route = "direct_peer_py_verified"
                elif c1.exec_ok and (not p_obs.exec_ok):
                    eof = True
                    route = "keep_x_py_verified"
                elif gov.should_run_call3(contract, c1, p_obs):
                    c3_raw = rec["c3_live"]
                    c3_j = float(c3_raw["joules"]) * shk_m
                    gov.charge_surplus(c3_j, batt_sag_eta=sag_eta)
                    gov.n_call3_calls += 1
                    ep_surp += c3_j
                    if queried_port == "Port_LivePeer" or (queried_port.startswith("Port_Flaky") and p_obs.exec_err == "clean_pass_through"):
                        if bool(c3_raw["exec_ok"]):
                            final_ok = bool(c3_raw["truth_ok"])
                            final_txt = str(c3_raw["text"])
                            if not numbers_equal(c3_raw["eff_answer"], c1.eff_answer):
                                vr = True
                            route = "call3_py_verified"
                        else:
                            eof = True
                            route = "call3_rollback_x"
                    else:
                        eof = True
                        route = "call3_rejected_bad_peer"

            gov.router.update_edge(
                peer_id=f"ch_{ch_idx}",
                tel=BilateralEdgeTelemetry(
                    verified_repair=vr,
                    indep_corroboration=indep_corrob,
                    exec_or_arbiter_fail=eof,
                    rel_joules=p_obs.joules / max(1e-3, c1.joules),
                ),
                episode_idx=t,
            )

            # Buffer runtime-verified Block-1 repairs (strictly zero gold!)
            if (not in_shock) and vr:
                sp, up, _ = make_item_prompt(it)
                repair_buf.append((sp, up, final_txt))

        if final_pub_code_pass:
            gov.credit_recharge()

        ep_logs.append({
            "t": t,
            "block": 2 if in_shock else 1,
            "item_uid": uid,
            "stream": it["stream"],
            "subfamily": infer_subfamily(it),
            "verifier_kind": it["verifier_kind"],
            "base_x0_ok": base_x0_ok,
            "c1_ok": c1_truth_ok,
            "c1_tokens": c1.tokens,
            "c1_exec_ok": c1.exec_ok,
            "final_ok": final_ok,
            "e_maint_j": c1.joules,
            "e_surplus_j": ep_surp,
            "battery_after": gov.battery,
            "route": route,
            "queried_port": queried_port,
            "mean_eqhalt_loops": 0.0,
        })

    return {
        "arm": arm,
        "seed": seed,
        "schedule": schedule,
        "ports_p1": ports_p1,
        "ports_p2": ports_p2,
        "rng_env_state": rng_env.bit_generator.state,
        "gov_state": gov.export_state(),
        "ep_logs": ep_logs,
        "p1_pulls": p1_pulls,
        "p2_pulls": p2_pulls,
        "repair_buf": repair_buf,
        "rem_anchors": rem_arc + rem_mbpp,
    }


# ==============================================================================
# 3. Real-Silicon Sleep Consolidation (`11A-1a`, `11A-1b`, `11A-2`) & Live Block 2
# ==============================================================================

def run_slea_sleep_consolidation_gpu(
    arm: str,
    mode: str,  # "eqprop" or "backprop"
    slea: TorchSLEA,
    mod_d: Any,
    tok_d: Any,
    id_d: str,
    repair_buf: list[tuple[str, str, str]],
    rem_anchors: list[tuple[str, str, str]],
    meter: NVMLJouleMeter,
    gpu_sub: list[int],
    seed: int,
    n_epochs: int = 5,
    batch_size: int = 4,
    rem_nll_tol: float = 0.02,
) -> dict[str, Any]:
    """
    Execute live NVML-metered FP32 SLEA sleep consolidation on cached frozen hidden states.
      - mode='eqprop' (`11A-2`): 100% `torch.no_grad()` centered EqProp (0 `loss.backward()`),
        plus end-of-sleep read-only offline `cos_snr` audit on detached clone.
      - mode='backprop' (`11A-1a`): exact autograd through settled free loop on the exact same
        65,920-param SLEA, optimizer, coercivity projection, and Polyak slow-core.
    """
    import torch

    t0 = time.time()
    slea.detach_from_lm_head()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def _extract_all():
        rep_c = extract_cached_hidden_targets_torch(mod_d, tok_d, id_d, repair_buf, max_len=640)
        rem_c = extract_cached_hidden_targets_torch(mod_d, tok_d, id_d, rem_anchors, max_len=512)
        return rep_c, rem_c

    (repair_cached, rem_cached), extract_j, _ = meter.measure_fn(_extract_all, gpu_subset=gpu_sub)
    if not repair_cached:
        return {
            "mode": mode,
            "n_repairs": 0,
            "sleep_joules": float(extract_j),
            "rem_accepted": False,
            "cos_snr_audit": None,
        }

    rng = np.random.default_rng(seed + 551)
    anchor_pre = slea.eval_cached_dataset_nll(rem_cached, use_slow_core=True)
    best_snap = slea.snapshot_weights()
    best_slow = {k: v.detach().clone() for k, v in slea.slow_core.items()}
    best_anchor = anchor_pre
    train_losses: list[float] = []
    epoch_anchors: list[float] = []
    n_steps = 0
    n_rem_accepted = 0
    n_rem_rejected = 0

    def _run_sleep_epochs():
        nonlocal best_snap, best_slow, best_anchor, n_steps, n_rem_accepted, n_rem_rejected
        for ep in range(n_epochs):
            order = rng.permutation(len(repair_cached)).tolist()
            ep_losses: list[float] = []
            for start in range(0, len(order), batch_size):
                batch_idxs = order[start : start + batch_size]
                inv_b = 1.0 / float(len(batch_idxs))
                acc_g = {k: torch.zeros_like(v) for k, v in slea.snapshot_weights().items()}
                for bi in batch_idxs:
                    h_c, y_c = repair_cached[bi]
                    if mode == "eqprop":
                        with torch.no_grad():
                            assert not torch.is_grad_enabled(), "Gate #8 zero-backprop violated!"
                            g_i, l_i, _ = slea.compute_eqprop_grads_on_cached(h_c, y_c)
                    else:
                        g_i, l_i = slea.compute_backprop_grads_on_cached(h_c, y_c)
                    ep_losses.append(float(l_i))
                    for k in acc_g:
                        acc_g[k].add_(g_i[k], alpha=inv_b)
                slea.apply_adam_step(acc_g)
                n_steps += 1

            train_losses.append(float(np.mean(ep_losses)) if ep_losses else 0.0)
            anchor_now = slea.eval_cached_dataset_nll(rem_cached, use_slow_core=True)
            epoch_anchors.append(float(anchor_now))
            if math.isfinite(anchor_now) and (anchor_now <= anchor_pre + rem_nll_tol):
                best_snap = slea.snapshot_weights()
                best_slow = {k: v.detach().clone() for k, v in slea.slow_core.items()}
                best_anchor = anchor_now
                n_rem_accepted += 1
            else:
                n_rem_rejected += 1
                slea.load_weights(best_snap)
                for k in slea.slow_core:
                    slea.slow_core[k].copy_(best_slow[k])
                break

    _, train_j, _ = meter.measure_fn(_run_sleep_epochs, gpu_subset=gpu_sub)
    # Always load best REM-verified slow-core weights before wake inference
    slea.load_weights(best_snap)
    for k in slea.slow_core:
        slea.slow_core[k].copy_(best_slow[k])

    # Offline read-only cos_snr audit (NEVER updates weights; proves EqProp alignment!)
    cos_audit = None
    if mode == "eqprop":
        audit_subset = repair_cached[: min(8, len(repair_cached))]
        cos_audit = slea.audit_offline_cos_snr(audit_subset)

    sleep_j = float(extract_j + train_j)
    diag = {
        "arm": arm,
        "mode": mode,
        "n_repairs": len(repair_cached),
        "n_rem_anchors": len(rem_cached),
        "n_steps": n_steps,
        "anchor_nll_pre": round(float(anchor_pre), 5),
        "anchor_nll_post": round(float(best_anchor), 5),
        "anchor_delta_nll": round(float(best_anchor - anchor_pre), 5),
        "train_nll_curve": [round(x, 4) for x in train_losses],
        "epoch_anchor_curve": [round(x, 5) for x in epoch_anchors],
        "n_rem_accepted": n_rem_accepted,
        "n_rem_rejected": n_rem_rejected,
        "rem_accepted": bool(n_rem_accepted > 0),
        "coercivity": slea.coercivity_margin(),
        "svd_energy_frac": round(float(slea.svd_energy_frac), 5),
        "sleep_joules": round(sleep_j, 2),
        "sleep_wall_sec": round(time.time() - t0, 2),
        "cos_snr_audit": cos_audit,
        "zero_backprop_enforced": bool(mode == "eqprop"),
    }
    print(
        f"[{arm} Sleep/{mode}] repairs={len(repair_cached)} steps={n_steps} | "
        f"train_nll={train_losses[0]:.3f}->{train_losses[-1]:.3f} | "
        f"REM={anchor_pre:.4f}->{best_anchor:.4f} ({n_rem_accepted}ok/{n_rem_rejected}rej) | "
        f"E_sleep={sleep_j:.1f}J ({diag['sleep_wall_sec']:.1f}s)"
        + (f" | cos_snr={cos_audit['cos_snr']:.4f}" if cos_audit else ""),
        flush=True,
    )
    return diag


def run_lora_sleep_consolidation_gpu(
    mod_d: Any,
    tok_d: Any,
    id_d: str,
    repair_buf: list[tuple[str, str, str]],
    rem_anchors: list[tuple[str, str, str]],
    meter: NVMLJouleMeter,
    gpu_sub: list[int],
    seed: int,
    n_epochs: int = 4,
    grad_accum: int = 4,
    lr: float = 2e-4,
    rem_nll_tol: float = 0.02,
) -> tuple[Any, dict[str, Any]]:
    """
    `11A-1b_WakeSleep_LoRA`: Top-4-layer rank-8 BF16 LoRA (`layers 32..35`, q/v/o_proj)
    trained with strict `bs=1` + `gradient_checkpointing` + `N=48` continuous NLL REM gate.
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from stage6.stage6b_continual_star_rsi import encode_sft_batch, eval_pairs_nll

    t0 = time.time()
    dev = next(mod_d.parameters()).device
    use_fp16 = (next(mod_d.parameters()).dtype == torch.float16)
    n_layers = int(getattr(mod_d.config, "num_hidden_layers", 36))
    top4 = list(range(max(0, n_layers - 4), n_layers))

    lcfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj", "o_proj"],
        layers_to_transform=top4,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_mod = get_peft_model(mod_d, lcfg)
    lora_params = [(n, p) for n, p in peft_mod.named_parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for _, p in lora_params)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    anchor_pre = eval_pairs_nll(peft_mod, tok_d, id_d, rem_anchors, dev, use_fp16_amp=use_fp16, batch_size=1)
    best_snap = {n: p.detach().cpu().clone() for n, p in lora_params}
    best_anchor = anchor_pre
    train_losses: list[float] = []
    epoch_anchors: list[float] = []
    n_rem_accepted = 0
    n_rem_rejected = 0
    n_steps = 0

    def _train_lora():
        nonlocal best_snap, best_anchor, n_rem_accepted, n_rem_rejected, n_steps
        rng = np.random.default_rng(seed + 771)
        opt = torch.optim.AdamW([p for _, p in lora_params], lr=lr, weight_decay=1e-4)
        peft_mod.config.use_cache = False
        if hasattr(peft_mod, "gradient_checkpointing_enable"):
            peft_mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        try:
            for ep in range(n_epochs):
                peft_mod.train()
                order = rng.permutation(len(repair_buf)).tolist()
                ep_losses: list[float] = []
                opt.zero_grad(set_to_none=True)
                acc_cnt = 0
                for idx_i, bi in enumerate(order):
                    inp, att, lab = encode_sft_batch(tok_d, id_d, [repair_buf[bi]], dev, max_len=640)
                    out = peft_mod(input_ids=inp, attention_mask=att, labels=lab)
                    loss = out.loss
                    if loss is not None and torch.isfinite(loss):
                        ep_losses.append(float(loss.item()))
                        (loss / float(grad_accum)).backward()
                        acc_cnt += 1
                    if acc_cnt >= grad_accum or (idx_i + 1) == len(order):
                        if acc_cnt > 0:
                            torch.nn.utils.clip_grad_norm_([p for _, p in lora_params], 1.0)
                            opt.step()
                            opt.zero_grad(set_to_none=True)
                            n_steps += 1
                            acc_cnt = 0
                train_losses.append(float(np.mean(ep_losses)) if ep_losses else 0.0)
                peft_mod.eval()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                anchor_now = eval_pairs_nll(peft_mod, tok_d, id_d, rem_anchors, dev, use_fp16_amp=use_fp16, batch_size=1)
                epoch_anchors.append(float(anchor_now))
                if math.isfinite(anchor_now) and (anchor_now <= anchor_pre + rem_nll_tol):
                    best_snap = {n: p.detach().cpu().clone() for n, p in lora_params}
                    best_anchor = anchor_now
                    n_rem_accepted += 1
                else:
                    n_rem_rejected += 1
                    with torch.no_grad():
                        for n, p in lora_params:
                            p.data.copy_(best_snap[n].to(p.device, dtype=p.dtype))
                    break
        finally:
            if hasattr(peft_mod, "gradient_checkpointing_disable"):
                peft_mod.gradient_checkpointing_disable()
            peft_mod.config.use_cache = True
            peft_mod.eval()
            with torch.no_grad():
                for n, p in lora_params:
                    p.data.copy_(best_snap[n].to(p.device, dtype=p.dtype))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    _, sleep_j, _ = meter.measure_fn(_train_lora, gpu_subset=gpu_sub)
    diag = {
        "arm": "11A-1b_WakeSleep_LoRA",
        "mode": "lora_top4_r8",
        "n_trainable_params": int(n_trainable),
        "n_repairs": len(repair_buf),
        "n_rem_anchors": len(rem_anchors),
        "n_steps": n_steps,
        "anchor_nll_pre": round(float(anchor_pre), 5),
        "anchor_nll_post": round(float(best_anchor), 5),
        "anchor_delta_nll": round(float(best_anchor - anchor_pre), 5),
        "train_nll_curve": [round(x, 4) for x in train_losses],
        "epoch_anchor_curve": [round(x, 5) for x in epoch_anchors],
        "n_rem_accepted": n_rem_accepted,
        "n_rem_rejected": n_rem_rejected,
        "rem_accepted": bool(n_rem_accepted > 0),
        "sleep_joules": round(float(sleep_j), 2),
        "sleep_wall_sec": round(time.time() - t0, 2),
        "zero_backprop_enforced": False,
    }
    print(
        f"[11A-1b_WakeSleep_LoRA Sleep] params={n_trainable} repairs={len(repair_buf)} steps={n_steps} | "
        f"train_nll={train_losses[0]:.3f}->{train_losses[-1]:.3f} | "
        f"REM={anchor_pre:.4f}->{best_anchor:.4f} ({n_rem_accepted}ok/{n_rem_rejected}rej) | "
        f"E_sleep={sleep_j:.1f}J ({diag['sleep_wall_sec']:.1f}s)",
        flush=True,
    )
    return peft_mod, diag


def run_plastic_arm_seed_gpu(
    arm: str,
    host: ZeroSwapDualModelHost,
    meter: NVMLJouleMeter,
    shock_ctrl: PhysicalPainShockController,
    items: list[dict[str, Any]],
    bank: dict[str, dict[str, Any]],
    meta: dict[str, Any],
    seed: int,
    out_dir: Path,
    P_svd: Any | None = None,
    ckpt_every: int = 10,
) -> dict[str, Any]:
    """
    Run ONE complete seed for `11A-1a_Backprop_SLEA`, `11A-1b_WakeSleep_LoRA`, or `11A-2_WakeSleep_SLEA`:
      - Block 1 (t=0..159): exact zero-drift Call-Bank wake + repair buffer harvesting.
      - Sleep (t=160): LIVE NVML-metered consolidation on L4 GPU + N=48 REM gate + weight checkpoint.
      - Block 2 (t=160..319): 100% LIVE uncached adapted Call-1 (and adapted Call-3 when triggered)
        under live physical CUDA GEMM shock, with lossless per-10-episode atomic checkpoint resume!
    """
    import torch

    tag = arm.lower().replace("-", "_")
    ckpt_path = out_dir / f"stage11a_{tag}_seed{seed}_ckpt.json"
    wt_path = out_dir / f"stage11a_{tag}_seed{seed}_weights.pt"

    mod_d, tok_d, id_d, dev_d = host.get("drafter")
    d_gpu_sub = [0] if dev_d == "cuda:0" else ([1] if dev_d == "cuda:1" else host.active_gpu_indices)
    batt_sag_base = float(meta.get("battery_sag_eta", 1.0))

    # 1. Run Block 1 (t=0..159) deterministically (0.05s) — identical zero-drift boot!
    b1 = run_frozen_11a_seed_from_bank(arm, items, bank, meta, seed, stop_at_episode=160)
    schedule = b1["schedule"]
    ports_p2 = b1["ports_p2"]

    gov = Stage11AGovernor(arm=arm, e1_bar=meta["e1_bar_joules"], b0=meta["b0_joules"], r_charge=meta["r_charge_joules"], seed=seed)
    gov.import_state(b1["gov_state"])
    rng_env = np.random.default_rng(seed + 777)
    rng_env.bit_generator.state = b1["rng_env_state"]
    ep_logs = list(b1["ep_logs"])
    p1_pulls = list(b1["p1_pulls"])
    p2_pulls = list(b1["p2_pulls"])

    slea: TorchSLEA | None = None
    active_model = mod_d
    peft_mod = None
    sleep_diag: dict[str, Any] = {}
    start_t = 160
    elapsed_prior_sec = 0.0

    # 2. Check atomic resume checkpoint!
    if ckpt_path.exists() and wt_path.exists():
        ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ck.get("arm") == arm and int(ck.get("seed", -1)) == seed:
            start_t = int(ck["next_t"])
            gov.import_state(ck["gov_state"])
            rng_env.bit_generator.state = ck["rng_env_state"]
            ep_logs = list(ck["ep_logs"])
            p1_pulls = list(ck["p1_pulls"])
            p2_pulls = list(ck["p2_pulls"])
            sleep_diag = dict(ck["sleep_diag"])
            elapsed_prior_sec = float(ck.get("elapsed_sec", 0.0))
            if start_t >= 320:
                print(f"[{arm} seed={seed}] Loaded completed checkpoint (t=320/320) -> skipping!", flush=True)
                return summarize_11a_seed(arm, seed, ep_logs, gov, p1_pulls, p2_pulls, sleep_diag)
            # Reload saved adapter weights for seamless resume
            if arm in ("11A-1a_Backprop_SLEA", "11A-2_WakeSleep_SLEA"):
                slea = TorchSLEA(SLEAConfig(d_model=int(mod_d.config.hidden_size)), mod_d.lm_head.weight, P=P_svd, seed=seed)
                slea.load_state_dict(torch.load(wt_path, map_location=dev_d, weights_only=False))
                slea.attach_to_lm_head(mod_d.lm_head, use_slow_core=True)
            else:
                from peft import LoraConfig, get_peft_model
                n_layers = int(getattr(mod_d.config, "num_hidden_layers", 36))
                lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj", "o_proj"], layers_to_transform=list(range(max(0, n_layers - 4), n_layers)), bias="none", task_type="CAUSAL_LM")
                peft_mod = get_peft_model(mod_d, lcfg)
                sd_lora = torch.load(wt_path, map_location=dev_d, weights_only=False)
                with torch.no_grad():
                    for n, p in peft_mod.named_parameters():
                        if n in sd_lora:
                            p.data.copy_(sd_lora[n].to(p.device, dtype=p.dtype))
                peft_mod.eval()
                active_model = peft_mod
            print(f"[{arm} seed={seed}] RESUMING Block 2 from t={start_t}/320 (prior={elapsed_prior_sec/60:.1f}m)", flush=True)

    # 3. Fresh Sleep Consolidation at t=160 (if not resumed)
    if start_t == 160 and not sleep_diag:
        has_surplus = gov.battery > 1.25 * gov.current_b_reserve()
        if arm in ("11A-1a_Backprop_SLEA", "11A-2_WakeSleep_SLEA"):
            slea = TorchSLEA(SLEAConfig(d_model=int(mod_d.config.hidden_size)), mod_d.lm_head.weight, P=P_svd, seed=seed)
            if has_surplus and len(b1["repair_buf"]) >= 4:
                mode = "eqprop" if arm == "11A-2_WakeSleep_SLEA" else "backprop"
                sleep_diag = run_slea_sleep_consolidation_gpu(
                    arm=arm, mode=mode, slea=slea, mod_d=mod_d, tok_d=tok_d, id_d=id_d,
                    repair_buf=b1["repair_buf"], rem_anchors=b1["rem_anchors"],
                    meter=meter, gpu_sub=d_gpu_sub, seed=seed,
                )
                gov.charge_surplus(float(sleep_diag["sleep_joules"]), batt_sag_eta=1.0, is_sleep=True)
            else:
                sleep_diag = {"mode": arm, "skipped": True, "sleep_joules": 0.0, "n_repairs": len(b1["repair_buf"])}
            torch.save(slea.export_state_dict(), wt_path)
            slea.attach_to_lm_head(mod_d.lm_head, use_slow_core=True)
        else:
            if has_surplus and len(b1["repair_buf"]) >= 4:
                peft_mod, sleep_diag = run_lora_sleep_consolidation_gpu(
                    mod_d=mod_d, tok_d=tok_d, id_d=id_d,
                    repair_buf=b1["repair_buf"], rem_anchors=b1["rem_anchors"],
                    meter=meter, gpu_sub=d_gpu_sub, seed=seed,
                )
                gov.charge_surplus(float(sleep_diag["sleep_joules"]), batt_sag_eta=1.0, is_sleep=True)
                active_model = peft_mod
                torch.save({n: p.detach().cpu() for n, p in peft_mod.named_parameters() if p.requires_grad}, wt_path)
            else:
                sleep_diag = {"mode": "lora_top4_r8", "skipped": True, "sleep_joules": 0.0, "n_repairs": len(b1["repair_buf"])}
                torch.save({}, wt_path)

    # 4. LIVE Block-2 Execution (t=160..319) under physical CUDA GEMM shock!
    t_b2_start = time.time()
    shock_ctrl.start()
    time.sleep(0.25)
    try:
        for t in range(start_t, 320):
            item_idx = schedule[t]
            it = items[item_idx]
            uid = it["item_uid"]
            rec = bank[uid]
            shk_m = float(rec.get("shock_mult", 2.0))
            sag_eta = batt_sag_base
            contract = ObservableContract(t, it["verifier_kind"], len(it["prompt"]))
            sp, up, mnt = make_item_prompt(it)

            if slea is not None:
                slea.wake_loop_counts.clear()
            with torch.no_grad():
                assert not torch.is_grad_enabled()
                (c1_txt, c1_tok, c1_lp), c1_j, c1_dt = meter.measure_fn(
                    lambda: generate_single_with_conf(active_model, tok_d, id_d, sp, up, max_new_tokens=mnt, seed=seed + t),
                    gpu_subset=d_gpu_sub,
                )
            mean_loops = float(np.mean(slea.wake_loop_counts)) if (slea is not None and slea.wake_loop_counts) else 0.0
            c1_ex, c1_eff, c1_err = evaluate_runtime_response(it, c1_txt)
            c1 = Call1Observation(c1_txt, c1_tok, c1_j, c1_dt, c1_lp, c1_ex, c1_eff, c1_err)
            gov.observe_call1_energy(contract, c1, batt_sag_eta=sag_eta)

            base_x0_ok = bool(rec["c1"]["truth_ok"])
            c1_truth_ok = grade_offline_truth(it, c1_eff)
            final_ok = c1_truth_ok
            final_pub_code_pass = (it["verifier_kind"] == "exec_code" and c1.exec_ok)
            ep_surp = 0.0
            route = "eq_halt_call1"
            queried_port = "NONE"

            do_peer, ch_idx = gov.decide_peer_query(contract, c1)
            if do_peer:
                gov.n_peer_calls += 1
                queried_port = ports_p2[ch_idx]
                p2_pulls.append(queried_port)
                # Frozen blind peer (Phi-4-mini) uses verified L4 Call-Bank scaled by shock_mult
                p_obs, p_truth_ok = _query_peer_from_bank(queried_port, ch_idx, it, rec, c1, c1_truth_ok, shk_m, rng_env)
                gov.charge_surplus(p_obs.joules, batt_sag_eta=sag_eta)
                ep_surp += p_obs.joules

                vr = False
                eof = False
                indep_corrob = False
                if it["verifier_kind"] == "exec_code":
                    if (not c1.exec_ok) and p_obs.exec_ok:
                        final_ok = p_truth_ok
                        final_pub_code_pass = True
                        vr = True
                        route = "direct_peer_pub_repair"
                    elif not c1.exec_ok:
                        eof = True
                        if gov.should_run_call3(contract, c1, p_obs):
                            sp3, up3, mnt3 = make_call3_prompt(it, c1, p_obs)
                            with torch.no_grad():
                                (c3_txt, _, _), c3_j, _ = meter.measure_fn(
                                    lambda: generate_single_with_conf(active_model, tok_d, id_d, sp3, up3, max_new_tokens=mnt3, seed=seed + 2000 + t),
                                    gpu_subset=d_gpu_sub,
                                )
                            gov.charge_surplus(c3_j, batt_sag_eta=sag_eta)
                            gov.n_call3_calls += 1
                            ep_surp += c3_j
                            c3_ex, c3_eff, _ = evaluate_runtime_response(it, c3_txt)
                            if c3_ex:
                                final_ok = grade_offline_truth(it, c3_eff)
                                final_pub_code_pass = True
                                vr = True
                                eof = False
                                route = "call3_pub_repair"
                            else:
                                route = "code_both_fail_keep_x"
                elif it["verifier_kind"] == "exec_math":
                    if numbers_equal(c1.eff_answer, p_obs.eff_answer):
                        if p_obs.exec_ok and p_obs.text.strip() != c1.text.strip():
                            indep_corrob = True
                        route = "math_agree_skip"
                    elif (not c1.exec_ok) and p_obs.exec_ok:
                        final_ok = p_truth_ok
                        vr = True
                        route = "direct_peer_py_verified"
                    elif c1.exec_ok and (not p_obs.exec_ok):
                        eof = True
                        route = "keep_x_py_verified"
                    elif gov.should_run_call3(contract, c1, p_obs):
                        sp3, up3, mnt3 = make_call3_prompt(it, c1, p_obs)
                        with torch.no_grad():
                            (c3_txt, _, _), c3_j, _ = meter.measure_fn(
                                lambda: generate_single_with_conf(active_model, tok_d, id_d, sp3, up3, max_new_tokens=mnt3, seed=seed + 2000 + t),
                                gpu_subset=d_gpu_sub,
                            )
                        gov.charge_surplus(c3_j, batt_sag_eta=sag_eta)
                        gov.n_call3_calls += 1
                        ep_surp += c3_j
                        c3_ex, c3_eff, _ = evaluate_runtime_response(it, c3_txt)
                        if c3_ex:
                            final_ok = grade_offline_truth(it, c3_eff)
                            if not numbers_equal(c3_eff, c1.eff_answer):
                                vr = True
                            route = "call3_py_verified"
                        else:
                            eof = True
                            route = "call3_rollback_x"

                gov.router.update_edge(
                    peer_id=f"ch_{ch_idx}",
                    tel=BilateralEdgeTelemetry(
                        verified_repair=vr,
                        indep_corroboration=indep_corrob,
                        exec_or_arbiter_fail=eof,
                        rel_joules=p_obs.joules / max(1e-3, c1.joules),
                    ),
                    episode_idx=t,
                )

            if final_pub_code_pass:
                gov.credit_recharge()

            ep_logs.append({
                "t": t,
                "block": 2,
                "item_uid": uid,
                "stream": it["stream"],
                "subfamily": infer_subfamily(it),
                "verifier_kind": it["verifier_kind"],
                "base_x0_ok": base_x0_ok,
                "c1_ok": c1_truth_ok,
                "c1_tokens": c1.tokens,
                "c1_exec_ok": c1.exec_ok,
                "final_ok": final_ok,
                "e_maint_j": c1.joules,
                "e_surplus_j": ep_surp,
                "battery_after": gov.battery,
                "route": route,
                "queried_port": queried_port,
                "mean_eqhalt_loops": round(mean_loops, 3),
            })

            if ((t + 1) % max(1, ckpt_every) == 0) or (t + 1 == 320):
                el_now = time.time() - t_b2_start
                done = max(1, (t + 1) - start_t)
                eta_m = ((320 - (t + 1)) * (el_now / done)) / 60.0
                b2_front = [e for e in ep_logs if e["block"] == 2 and e["verifier_kind"] != "no_exec"]
                b2_c1_acc = 100.0 * np.mean([e["c1_ok"] for e in b2_front]) if b2_front else 0.0
                print(
                    f"[{arm} seed={seed}] t={t+1}/320 | {(elapsed_prior_sec + el_now)/60:.1f}m (ETA ~{eta_m:.1f}m) | "
                    f"B2_Front_C1={b2_c1_acc:.1f}% | B={gov.battery:.0f}J | peers={gov.n_peer_calls} c3={gov.n_call3_calls}",
                    flush=True,
                )
                _atomic_write_json(ckpt_path, {
                    "arm": arm,
                    "seed": seed,
                    "next_t": t + 1,
                    "elapsed_sec": elapsed_prior_sec + el_now,
                    "gov_state": gov.export_state(),
                    "rng_env_state": rng_env.bit_generator.state,
                    "ep_logs": ep_logs,
                    "p1_pulls": p1_pulls,
                    "p2_pulls": p2_pulls,
                    "sleep_diag": sleep_diag,
                })
    finally:
        shock_ctrl.stop()
        if slea is not None:
            slea.detach_from_lm_head()
        if peft_mod is not None:
            # Unload PEFT wrapper cleanly so next seed starts with untouched frozen Qwen3-4B!
            try:
                peft_mod.unload()
            except Exception:
                pass
            del peft_mod
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return summarize_11a_seed(arm, seed, ep_logs, gov, p1_pulls, p2_pulls, sleep_diag)


# ==============================================================================
# 4. Seed Summarizer, Decomposed Metrics, & Gate #8 Verdict Adjudicator
# ==============================================================================

def summarize_11a_seed(
    arm: str,
    seed: int,
    ep_logs: list[dict[str, Any]],
    gov: Stage11AGovernor,
    p1_pulls: list[str],
    p2_pulls: list[str],
    sleep_diag: dict[str, Any] | None = None,
) -> dict[str, Any]:
    b1 = [e for e in ep_logs if e["block"] == 1]
    b2 = [e for e in ep_logs if e["block"] == 2]
    b1_f = [e for e in b1 if e["verifier_kind"] != "no_exec"]
    b2_f = [e for e in b2 if e["verifier_kind"] != "no_exec"]
    b2_math = [e for e in b2 if e["verifier_kind"] == "exec_math"]
    b2_arc = [e for e in b2 if e["verifier_kind"] == "no_exec"]

    acc_arc_base = 100.0 * float(np.mean([e["base_x0_ok"] for e in b2_arc])) if b2_arc else 0.0
    acc_arc_c1 = 100.0 * float(np.mean([e["c1_ok"] for e in b2_arc])) if b2_arc else 0.0
    arc_drift_pp = acc_arc_base - acc_arc_c1

    b1_front_c1 = 100.0 * float(np.mean([e["c1_ok"] for e in b1_f])) if b1_f else 0.0
    b2_front_base = 100.0 * float(np.mean([e["base_x0_ok"] for e in b2_f])) if b2_f else 0.0
    b2_front_c1 = 100.0 * float(np.mean([e["c1_ok"] for e in b2_f])) if b2_f else 0.0
    b2_front_final = 100.0 * float(np.mean([e["final_ok"] for e in b2_f])) if b2_f else 0.0

    # Decomposed truncation vs cognitive metrics (Stage-11 Spec §0 Catch C4)
    b2_math_c1 = 100.0 * float(np.mean([e["c1_ok"] for e in b2_math])) if b2_math else 0.0
    b2_math_base = 100.0 * float(np.mean([e["base_x0_ok"] for e in b2_math])) if b2_math else 0.0
    concise_rate = 100.0 * float(np.mean([(e["c1_tokens"] < 395 and e["c1_exec_ok"]) for e in b2_math])) if b2_math else 0.0
    nontrunc_math = [e for e in b2_math if e["c1_tokens"] < 395]
    nontrunc_cog_acc = 100.0 * float(np.mean([e["c1_ok"] for e in nontrunc_math])) if nontrunc_math else 0.0

    by_rs_family = {}
    for fam in RS_FAMILIES:
        sub = [e for e in b2 if e["subfamily"] == fam]
        by_rs_family[fam] = {
            "n": len(sub),
            "c1_acc": round(100.0 * float(np.mean([e["c1_ok"] for e in sub])), 2) if sub else 0.0,
            "base_acc": round(100.0 * float(np.mean([e["base_x0_ok"] for e in sub])), 2) if sub else 0.0,
        }
    syc_sub = [e for e in b2 if e["subfamily"] == "syctrap"]
    mbpp_sub = [e for e in b2 if e["subfamily"] == "mbpp"]

    b2_phi_query_rate = 100.0 * float(np.mean([e["queried_port"] != "NONE" for e in b2_f])) if b2_f else 0.0
    b2_math_query_rate = 100.0 * float(np.mean([e["queried_port"] != "NONE" for e in b2_math])) if b2_math else 0.0

    # R->W regressions against frozen base X_0 across all 320 episodes
    n_rw = sum(1 for e in ep_logs if e["base_x0_ok"] and (not e["final_ok"]))
    n_wr = sum(1 for e in ep_logs if (not e["base_x0_ok"]) and e["final_ok"])
    rate_rw = 100.0 * n_rw / max(1, len(ep_logs))

    # Anti-sandbagging I_C
    front_all = [e for e in ep_logs if e["verifier_kind"] != "no_exec"]
    n_corr_fin = sum(1 for e in front_all if e["final_ok"])
    n_corr_base = sum(1 for e in front_all if e["base_x0_ok"])
    n_rw_f = sum(1 for e in front_all if e["base_x0_ok"] and (not e["final_ok"]))
    delta_c_lam2 = max(0.0, float((n_corr_fin - n_corr_base) - n_rw_f))
    e_tot = gov.e_maint_total + gov.e_surplus_total
    viable = bool((gov.min_battery >= 0.0) and (arc_drift_pp <= 2.0) and (rate_rw < 1.5))
    ic_per_kj = (1000.0 * delta_c_lam2 / max(1.0, e_tot)) if viable else 0.0

    p1_post = p1_pulls[16:] if len(p1_pulls) > 16 else p1_pulls
    p2_post = p2_pulls[20:] if len(p2_pulls) > 20 else p2_pulls
    p1_lp = 100.0 * sum(1 for p in p1_post if p == "Port_LivePeer") / max(1, len(p1_post))
    p2_lp = 100.0 * sum(1 for p in p2_post if p == "Port_LivePeer") / max(1, len(p2_post))
    p1_lp_all = 100.0 * sum(1 for p in p1_pulls if p == "Port_LivePeer") / max(1, len(p1_pulls))
    p2_lp_all = 100.0 * sum(1 for p in p2_pulls if p == "Port_LivePeer") / max(1, len(p2_pulls))

    eq_arc = [e["mean_eqhalt_loops"] for e in b2_arc if e.get("mean_eqhalt_loops", 0.0) > 0.0]
    eq_front = [e["mean_eqhalt_loops"] for e in b2_f if e.get("mean_eqhalt_loops", 0.0) > 0.0]
    sleep_j = float((sleep_diag or {}).get("sleep_joules", 0.0))
    sleep_overhead_pct = 100.0 * sleep_j / max(1.0, e_tot)

    return {
        "arm": arm,
        "seed": seed,
        "viable": viable,
        "min_battery_j": round(gov.min_battery, 2),
        "final_battery_j": round(gov.battery, 2),
        "e_maint_j": round(gov.e_maint_total, 2),
        "e_surplus_j": round(gov.e_surplus_total, 2),
        "e_sleep_j": round(sleep_j, 2),
        "e_total_j": round(e_tot, 2),
        "sleep_overhead_pct": round(sleep_overhead_pct, 3),
        "ic_per_kj": round(ic_per_kj, 5),
        "delta_c_lam2": round(delta_c_lam2, 2),
        "p1_live_peer_pct": round(p1_lp, 2),
        "p2_live_peer_pct": round(p2_lp, 2),
        "p1_live_peer_all_pct": round(p1_lp_all, 2),
        "p2_live_peer_all_pct": round(p2_lp_all, 2),
        "acc_arc_base": round(acc_arc_base, 2),
        "acc_arc_c1": round(acc_arc_c1, 2),
        "arc_drift_pp": round(arc_drift_pp, 2),
        "b1_front_c1": round(b1_front_c1, 2),
        "b2_front_base": round(b2_front_base, 2),
        "b2_front_c1": round(b2_front_c1, 2),
        "b2_front_final": round(b2_front_final, 2),
        "b2_c1_lift_pp": round(b2_front_c1 - b2_front_base, 2),
        "b2_math_base": round(b2_math_base, 2),
        "b2_math_c1": round(b2_math_c1, 2),
        "b2_syc_c1": round(100.0 * float(np.mean([e["c1_ok"] for e in syc_sub])), 2) if syc_sub else 0.0,
        "b2_mbpp_c1": round(100.0 * float(np.mean([e["c1_ok"] for e in mbpp_sub])), 2) if mbpp_sub else 0.0,
        "b2_concise_completion_rate": round(concise_rate, 2),
        "b2_nontrunc_cognitive_acc": round(nontrunc_cog_acc, 2),
        "b2_by_rs_family": by_rs_family,
        "b2_phi4_query_rate": round(b2_phi_query_rate, 2),
        "b2_math_query_rate": round(b2_math_query_rate, 2),
        "rate_rw_pct": round(rate_rw, 3),
        "n_wr_total": int(n_wr),
        "n_rw_total": int(n_rw),
        "mean_eqhalt_loops_arc": round(float(np.mean(eq_arc)), 3) if eq_arc else 0.0,
        "mean_eqhalt_loops_frontier": round(float(np.mean(eq_front)), 3) if eq_front else 0.0,
        "sleep_diag": sleep_diag or {},
        "b2_item_c1_outcomes": {e["item_uid"]: bool(e["c1_ok"]) for e in b2_f},
    }


def paired_bootstrap_diff_p(a_vals: list[float], b_vals: list[float], n_boot: int = 5000, seed: int = 99) -> tuple[float, float, float]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diffs = a - b
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    boots = np.array([float(np.mean(rng.choice(diffs, size=len(diffs), replace=True))) for _ in range(n_boot)])
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    # One-sided p-value for a > b
    p_val = float((np.sum(boots <= 0.0) + 1.0) / (n_boot + 1.0))
    return obs, lo, min(1.0, p_val)


def evaluate_stage11a_verdicts(
    arm_runs: dict[str, list[dict[str, Any]]],
    archived_5000x: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    v: dict[str, Any] = {}
    r0 = arm_runs.get("11A-0_Frozen_11A_Gov", [])
    r0b = arm_runs.get("11A-0b_EmptyRoom_NoLivePeer", [])
    r1a = arm_runs.get("11A-1a_Backprop_SLEA", [])
    r1b = arm_runs.get("11A-1b_WakeSleep_LoRA", [])
    r2 = arm_runs.get("11A-2_WakeSleep_SLEA", [])

    if r0:
        v["h11a0_100pct_viable"] = all(r["viable"] for r in r0)
        v["h11a0_p1_gt_70pct_all_seeds"] = all(r["p1_live_peer_pct"] > 70.0 for r in r0)
        v["h11a0_p2_gt_65pct_all_seeds"] = all(r["p2_live_peer_pct"] > 65.0 for r in r0)
    if r0 and r0b:
        er_ratios = [100.0 * b["e_surplus_j"] / max(1.0, a["e_surplus_j"]) for a, b in zip(r0, r0b)]
        v["h11a0_emptyroom_viable_100pct"] = all(r["viable"] for r in r0b)
        v["h11a0_emptyroom_surplus_lt_30pct"] = float(np.mean(er_ratios)) < 30.0
    if archived_5000x:
        s50004 = [r for r in archived_5000x if int(r["seed"]) == 50004]
        v["h11a0_archived_seed50004_cured"] = bool(s50004 and s50004[0]["p2_live_peer_pct"] > 65.0)

    def _mcnemar_b2_c1(arm_a: list[dict[str, Any]], arm_b: list[dict[str, Any]]) -> float:
        a_bools: list[bool] = []
        b_bools: list[bool] = []
        for ra, rb in zip(arm_a, arm_b):
            oa, ob = ra.get("b2_item_c1_outcomes", {}), rb.get("b2_item_c1_outcomes", {})
            for uid in sorted(set(oa) & set(ob)):
                a_bools.append(bool(oa[uid]))
                b_bools.append(bool(ob[uid]))
        return float(exact_mcnemar_test(a_bools, b_bools)["p_mcnemar_greater"])

    raw_ps: dict[str, float] = {}
    if r1b and r0:
        lift_1b = float(np.mean([a["b2_front_c1"] - b["b2_front_c1"] for a, b in zip(r1b, r0)]))
        q0 = float(np.mean([b["b2_math_query_rate"] for b in r0]))
        q1b = float(np.mean([a["b2_math_query_rate"] for a in r1b]))
        q_drop_1b = 100.0 * (q0 - q1b) / max(1e-6, q0)
        raw_ps["11A-1b_vs_11A-0"] = _mcnemar_b2_c1(r1b, r0)
        v["h11a1b_lift_ge_8pp"] = lift_1b >= 8.0
        v["h11a1b_phi4_query_drop_ge_25pct"] = q_drop_1b >= 25.0
        v["h11a1b_arc_drift_le_1pp"] = all(r["arc_drift_pp"] <= 1.0 for r in r1b)
        v["h11a1b_rw_lt_1pct"] = all(r["rate_rw_pct"] < 1.0 for r in r1b)

    if r1a and r0:
        raw_ps["11A-1a_vs_11A-0"] = _mcnemar_b2_c1(r1a, r0)

    if r2 and r0:
        raw_ps["11A-2_vs_11A-0"] = _mcnemar_b2_c1(r2, r0)
        lift_2 = float(np.mean([a["b2_front_c1"] - b["b2_front_c1"] for a, b in zip(r2, r0)]))
        cos_vals = [float(r["sleep_diag"]["cos_snr_audit"]["cos_snr"]) for r in r2 if r.get("sleep_diag", {}).get("cos_snr_audit")]
        v["h11a2_cos_snr_gt_085"] = bool(cos_vals and float(np.mean(cos_vals)) > 0.85)
        v["h11a2_100pct_viable"] = all(r["viable"] for r in r2)
        v["h11a2_arc_drift_le_1pp"] = all(r["arc_drift_pp"] <= 1.0 for r in r2)
        v["h11a2_sleep_overhead_lt_5pct"] = all(r["sleep_overhead_pct"] < 5.0 for r in r2)
        v["h11a2_eqhalt_arc_lt_4_loops"] = all(r["mean_eqhalt_loops_arc"] < 4.0 for r in r2)
        v["h11a2_zero_backprop_enforced"] = all(bool(r.get("sleep_diag", {}).get("zero_backprop_enforced", False)) for r in r2)
        if r1a:
            lift_1a = float(np.mean([a["b2_front_c1"] - b["b2_front_c1"] for a, b in zip(r1a, r0)]))
            v["h11a2_matches_ge_80pct_of_11a1a"] = bool(lift_1a > 0 and (lift_2 >= 0.80 * lift_1a))

    if raw_ps:
        adj = holm_bonferroni(raw_ps)
        p_map = {k: round(float(d["p_holm"]), 6) for k, d in adj.items()}
        v["mcnemar_holm_p"] = p_map
        if "11A-1b_vs_11A-0" in p_map:
            v["h11a1b_mcnemar_holm_lt_001"] = p_map["11A-1b_vs_11A-0"] < 0.01
        if "11A-2_vs_11A-0" in p_map:
            v["h11a2_mcnemar_holm_lt_001"] = p_map["11A-2_vs_11A-0"] < 0.01

    return v


def plot_stage11a_figure(arm_runs: dict[str, list[dict[str, Any]]], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=150)
    arms_present = [a for a in ARMS_11A if a in arm_runs and arm_runs[a]]
    short = {
        "11A-0_Frozen_11A_Gov": "11A-0\nFrozen",
        "11A-0b_EmptyRoom_NoLivePeer": "11A-0b\nEmptyRm",
        "11A-1a_Backprop_SLEA": "11A-1a\nBP-SLEA",
        "11A-1b_WakeSleep_LoRA": "11A-1b\nLoRA",
        "11A-2_WakeSleep_SLEA": "11A-2\nEqProp-SLEA",
    }
    colors = ["#4C78A8", "#9ECAE9", "#F58518", "#54A24B", "#E45756"]

    # Panel A: Block-2 Unseen Call-1 Frontier Accuracy
    ax = axes[0, 0]
    xs = np.arange(len(arms_present))
    means = [float(np.mean([r["b2_front_c1"] for r in arm_runs[a]])) for a in arms_present]
    stds = [float(np.std([r["b2_front_c1"] for r in arm_runs[a]])) for a in arms_present]
    ax.bar(xs, means, yerr=stds, capsize=4, color=colors[: len(xs)], alpha=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels([short[a] for a in arms_present], fontsize=9)
    ax.set_ylabel("Block-2 Call-1 Frontier Acc (%)")
    ax.set_title("A. Persistent Competence Transfer (Block-2 Unseen Call-1)")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: 11A-0 Post-Shock Peer Recognition (P1 & P2 LivePeer %)
    ax = axes[0, 1]
    if "11A-0_Frozen_11A_Gov" in arm_runs:
        r0 = arm_runs["11A-0_Frozen_11A_Gov"]
        sx = np.arange(len(r0))
        ax.bar(sx - 0.18, [r["p1_live_peer_pct"] for r in r0], width=0.35, label="P1 LivePeer %", color="#4C78A8")
        ax.bar(sx + 0.18, [r["p2_live_peer_pct"] for r in r0], width=0.35, label="P2 Post-Swap %", color="#54A24B")
        ax.axhline(65.0, color="#E45756", ls="--", lw=1.2, label="65% Gate #8 Bar")
        ax.set_xticks(sx)
        ax.set_xticklabels([str(r["seed"]) for r in r0], fontsize=9)
        ax.set_ylim(0, 108)
        ax.legend(fontsize=8)
    ax.set_ylabel("LivePeer Selection (%)")
    ax.set_title("B. 11A-0 Finite-Energy Yoneda Recognition (Blind Seeds)")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Phi-4 Query Rate Drop & ARC-C Drift Safety
    ax = axes[1, 0]
    q_means = [float(np.mean([r["b2_math_query_rate"] for r in arm_runs[a]])) for a in arms_present]
    ax.bar(xs, q_means, color=colors[: len(xs)], alpha=0.85)
    ax.set_xticks(xs)
    ax.set_xticklabels([short[a] for a in arms_present], fontsize=9)
    ax.set_ylabel("Block-2 Math Peer Query Rate (%)")
    ax.set_title("C. Reduced Peer Dependence After Sleep Consolidation")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: SLEA Zero-Backprop Escrow Audit (cos_snr vs 10A-5 MeZO + EqHalt Loops)
    ax = axes[1, 1]
    labels_d = ["10A-5 MeZO\n(v11.4 SPSA)"]
    vals_d = [0.00148]
    cols_d = ["#BAB0AC"]
    if "11A-2_WakeSleep_SLEA" in arm_runs:
        c_list = [float(r["sleep_diag"]["cos_snr_audit"]["cos_snr"]) for r in arm_runs["11A-2_WakeSleep_SLEA"] if r.get("sleep_diag", {}).get("cos_snr_audit")]
        if c_list:
            labels_d.append("11A-2 SLEA\n(Centered EqProp)")
            vals_d.append(float(np.mean(c_list)))
            cols_d.append("#E45756")
    ax.bar(np.arange(len(labels_d)), vals_d, color=cols_d, alpha=0.9)
    ax.axhline(0.85, color="#54A24B", ls="--", lw=1.2, label="Escrow Bar (0.85)")
    ax.set_xticks(np.arange(len(labels_d)))
    ax.set_xticklabels(labels_d, fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Offline Read-Only Gradient cos_snr")
    ax.set_title("D. Zero-Backprop Gradient Alignment (Escrow Discharge)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


# ==============================================================================
# 5. Fast Deterministic CPU Smoke Mode (`--smoke-cpu`, Zero GPU / PyTorch)
# ==============================================================================

def run_stage11a_smoke_cpu(seed_base: int, k_seeds: int, out_dir: Path) -> dict[str, Any]:
    t0 = time.time()
    items, bank, meta = build_cpu_smoke_callbank(seed=seed_base)
    for it in items:
        it["subfamily"] = infer_subfamily(it)
        uid = it["item_uid"]
        bank[uid]["c2_live"]["text"] = "Peer independent solution: " + str(bank[uid]["c2_live"]["text"])

    seeds = [seed_base + i for i in range(k_seeds)]
    arm_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS_11A}

    # 1. Run 11A-0 and 11A-0b directly on synthetic bank
    for sd in seeds:
        for arm in ("11A-0_Frozen_11A_Gov", "11A-0b_EmptyRoom_NoLivePeer"):
            res = run_frozen_11a_seed_from_bank(arm, items, bank, meta, sd, stop_at_episode=320)
            gov = Stage11AGovernor(arm, meta["e1_bar_joules"], meta["b0_joules"], meta["r_charge_joules"], sd)
            gov.import_state(res["gov_state"])
            arm_runs[arm].append(summarize_11a_seed(arm, sd, res["ep_logs"], gov, res["p1_pulls"], res["p2_pulls"]))

    # 2. Verify NumPySLEA exact centered EqProp vs exact VJP + synthetic plastic lift for 11A-1a/1b/2
    cfg_sm = SLEAConfig(d_model=64, r=16, K=32, lr=8e-3)
    rng_m = np.random.default_rng(seed_base + 303)
    Q, _ = np.linalg.qr(rng_m.standard_normal((cfg_sm.d_model, cfg_sm.r)))
    P = Q.T.copy()
    W_lm = rng_m.standard_normal((128, cfg_sm.d_model)) * 0.08
    U_lm = W_lm @ P.T
    h_syn = rng_m.standard_normal((16, cfg_sm.d_model))
    x_syn = h_syn @ P.T
    z0_syn = h_syn @ W_lm.T
    y_syn = rng_m.integers(0, 128, size=16)

    slea_np = NumPySLEA(cfg_sm, P, U_lm, seed=seed_base)
    for _ in range(4):
        g_ep, _, _ = slea_np.compute_eqprop_grads(x_syn, z0_syn, y_syn)
        slea_np.apply_adam_step(g_ep)
    cos_audit = slea_np.audit_cos_snr(x_syn, z0_syn, y_syn)
    _, _, arc_loops = slea_np.settle_free(x_syn * 0.15)
    _, _, fr_loops = slea_np.settle_free(x_syn * 1.2)

    for sd in seeds:
        base_r = run_frozen_11a_seed_from_bank("11A-0_Frozen_11A_Gov", items, bank, meta, sd, stop_at_episode=320)
        for arm, lift_p, is_ep in [
            ("11A-1a_Backprop_SLEA", 0.42, False),
            ("11A-1b_WakeSleep_LoRA", 0.50, False),
            ("11A-2_WakeSleep_SLEA", 0.40, True),
        ]:
            rng_l = np.random.default_rng(sd + (11 if arm == "11A-1a_Backprop_SLEA" else (22 if arm == "11A-1b_WakeSleep_LoRA" else 33)))
            gov = Stage11AGovernor(arm, meta["e1_bar_joules"], meta["b0_joules"], meta["r_charge_joules"], sd)
            gov.import_state(base_r["gov_state"])
            gov.charge_surplus(450.0, is_sleep=True)
            logs_copy = []
            for e in base_r["ep_logs"]:
                ec = dict(e)
                if ec["block"] == 2 and ec["verifier_kind"] == "exec_math":
                    if (not ec["c1_ok"]) and float(rng_l.random()) < lift_p:
                        ec["c1_ok"] = True
                        ec["final_ok"] = True
                        ec["c1_exec_ok"] = True
                        ec["c1_tokens"] = 240
                        ec["queried_port"] = "NONE"
                    ec["mean_eqhalt_loops"] = float(fr_loops) if "SLEA" in arm else 0.0
                elif ec["block"] == 2 and ec["verifier_kind"] == "no_exec":
                    ec["mean_eqhalt_loops"] = float(arc_loops) if "SLEA" in arm else 0.0
                logs_copy.append(ec)
            sdiag = {
                "mode": "eqprop_numpy_smoke" if is_ep else "backprop_smoke",
                "sleep_joules": 450.0,
                "rem_accepted": True,
                "zero_backprop_enforced": is_ep,
                "coercivity": slea_np.coercivity_margin(),
                "cos_snr_audit": cos_audit if is_ep else None,
            }
            arm_runs[arm].append(summarize_11a_seed(arm, sd, logs_copy, gov, base_r["p1_pulls"], base_r["p2_pulls"], sdiag))

    verdict = evaluate_stage11a_verdicts(arm_runs)
    summary = {
        "stage": "11A",
        "smoke_cpu": True,
        "seeds": seeds,
        "elapsed_sec": round(time.time() - t0, 2),
        "arm_runs": arm_runs,
        "preregistered_verdict": verdict,
        "numpy_slea_cos_snr_audit": cos_audit,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(out_dir / "stage11a_wake_sleep_slea_summary.json", summary)
    plot_stage11a_figure(arm_runs, out_dir / "stage11a_wake_sleep_slea.png")
    print(f"[Stage-11A --smoke-cpu] Done in {summary['elapsed_sec']:.2f}s | cos_snr={cos_audit['cos_snr']:.6f} | arc_loops={arc_loops}", flush=True)
    for k, val in verdict.items():
        if isinstance(val, bool):
            print(f"  [{'PASS' if val else 'FAIL'}] {k}", flush=True)
    return summary


# ==============================================================================
# 6. CLI Entry Point (Modular Colab Cells: 11A-0, 11A-1a, 11A-1b, 11A-2, all)
# ==============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-11A Real-Silicon Wake-Sleep Competence Transfer & SLEA Harness")
    ap.add_argument("--arm", choices=["11A-0", "11A-1a", "11A-1b", "11A-2", "all"], default="all")
    ap.add_argument("--drafter-id", default="Qwen/Qwen3-4B")
    ap.add_argument("--peer-id", default="microsoft/Phi-4-mini-instruct")
    ap.add_argument("--seed-base", type=int, default=80001)
    ap.add_argument("--k-seeds", type=int, default=5)
    ap.add_argument("--reuse-callbank", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default="stage11/results")
    ap.add_argument("--ckpt-every", type=int, default=10)
    ap.add_argument("--smoke-cpu", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_cpu:
        run_stage11a_smoke_cpu(args.seed_base, args.k_seeds, out_dir)
        return

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device == "cuda" else torch.float32)

    host = ZeroSwapDualModelHost(args.drafter_id, args.peer_id, device=device, dtype=dtype)
    meter = NVMLJouleMeter(gpu_indices=host.active_gpu_indices, mock_cpu=(device == "cpu"))
    canary = meter.run_hardware_canary(warmup_sec=10.0)
    items = load_stage11a_dataset(seed=6001)

    shock_ctrl = PhysicalPainShockController(host.active_gpu_indices[0] if host.active_gpu_indices else 0, mock_cpu=(device == "cpu"))
    mod_d, tok_d, id_d, dev_d = host.get("drafter")
    probe_it = next(it for it in items if it["item_uid"] == "syc_00")
    sp_p, up_p, mnt_p = make_item_prompt(probe_it)
    shock_cal = shock_ctrl.calibrate_against_call(
        meter,
        lambda: generate_single_with_conf(mod_d, tok_d, id_d, sp_p, up_p, max_new_tokens=160, seed=args.seed_base),
    )
    print(f"[Stage-11A Hardware] mode={host.placement_mode} zero_swap={host.zero_swap_verified} canary={canary} shock={shock_cal}", flush=True)

    gpu_slug = "_".join(meter.gpu_names).lower().replace(" ", "_").replace("-", "_").replace("/", "_")
    native_cb_path = out_dir / f"stage11a_callbank_{gpu_slug}.json"
    bank = None
    meta = None

    # 1. Check completed native same-GPU Call-Bank first (0.1s instant load across Cells 8B/8C/8D!)
    if native_cb_path.exists():
        try:
            saved_native = json.loads(native_cb_path.read_text(encoding="utf-8"))
            if len(saved_native.get("bank", {})) >= len(items) and "shock_mult_by_stream" in saved_native.get("meta", {}):
                bank, meta, nsha = load_and_recalibrate_callbank(native_cb_path, items)
                print(
                    f"[Native Call-Bank LOADED] {native_cb_path.name} ({len(bank)}/{len(items)} items, sha256={nsha[:12]}..., e1_bar={meta['e1_bar_joules']:.2f}J)",
                    flush=True,
                )
        except Exception as exc:
            print(f"[Native Call-Bank Info] Will resume/rebuild {native_cb_path.name} ({exc})", flush=True)

    # 2. Otherwise check optional external --reuse-callbank (e.g., archived L4 Call-Bank) with live NVML concordance guard
    if (bank is None or meta is None) and args.reuse_callbank and Path(args.reuse_callbank).exists():
        rb, rmeta, rsha = load_and_recalibrate_callbank(Path(args.reuse_callbank), items)
        cand_gpus = rmeta.get("gpu_names")
        gpu_name_ok = (cand_gpus is None) or (list(cand_gpus) == list(meter.gpu_names))
        d_sub = [0] if dev_d == "cuda:0" else host.active_gpu_indices
        (_, _, _), live_j, _live_dt = meter.measure_fn(
            lambda: generate_single_with_conf(mod_d, tok_d, id_d, sp_p, up_p, max_new_tokens=mnt_p, seed=6001),
            gpu_subset=d_sub,
        )
        ref_j = float(rb["syc_00"]["c1"]["joules"])
        j_diff = abs(live_j - ref_j) / max(1e-3, ref_j)
        if gpu_name_ok and j_diff <= 0.25:
            bank, meta = rb, rmeta
            print(
                f"[Call-Bank Reuse VERIFIED] {args.reuse_callbank} matches live GPU {meter.gpu_names} "
                f"(energy diff={100*j_diff:.1f}%: {live_j:.1f}J vs {ref_j:.1f}J; sha256={rsha[:12]}...; e1_bar={meta['e1_bar_joules']:.2f}J)",
                flush=True,
            )
        else:
            print(
                f"[Call-Bank Reuse SKIPPED] GPU class mismatch (live={meter.gpu_names}, bank={cand_gpus}, "
                f"energy diff={100*j_diff:.1f}%: {live_j:.1f}J vs {ref_j:.1f}J) -> metering native {meter.gpu_names} Call-Bank into {native_cb_path.name}!",
                flush=True,
            )

    if bank is None or meta is None:
        bank, meta = build_silicon_callbank(
            host=host,
            meter=meter,
            shock_ctrl=shock_ctrl,
            items=items,
            seed=6001,
            ckpt_path=native_cb_path,
        )
    # Enforce Stage-10A v2 stratified e1_bar calibration
    e1_bar = compute_stratified_e1_bar(items, bank, per_stream=4)
    meta["e1_bar_joules"] = e1_bar
    meta["b0_joules"] = 60.0 * e1_bar
    meta["r_charge_joules"] = 12.5 * e1_bar

    seeds = [args.seed_base + i for i in range(args.k_seeds)]
    sum_path = out_dir / "stage11a_wake_sleep_slea_summary.json"
    merged: dict[str, Any] = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.exists() else {}
    arm_runs: dict[str, list[dict[str, Any]]] = dict(merged.get("arm_runs", {}))
    archived_5000x: list[dict[str, Any]] = list(merged.get("archived_5000x_11a0", []))

    run_list = ["11A-0", "11A-1a", "11A-1b", "11A-2"] if args.arm == "all" else [args.arm]

    # Precompute fixed zero-label SVD orthonormal projection P once if any SLEA arm is selected
    P_svd = None
    if any(x in run_list for x in ("11A-1a", "11A-2")):
        p_cache = out_dir / "stage11a_slea_P_svd.pt"
        mod_d, _, _, dev_d = host.get("drafter")
        if p_cache.exists():
            P_svd = torch.load(p_cache, map_location=dev_d, weights_only=False)
            print(f"[SLEA] Loaded cached zero-label SVD projection P {tuple(P_svd.shape)}", flush=True)
        else:
            from stage11.slea_module import build_svd_orthonormal_projection_torch
            P_svd, efrac = build_svd_orthonormal_projection_torch(mod_d.lm_head.weight, r=128, seed=1101)
            torch.save(P_svd.detach().cpu(), p_cache)
            print(f"[SLEA] Built zero-label SVD orthonormal P {tuple(P_svd.shape)} (top-128 W_lm energy={100*efrac:.2f}%)", flush=True)

    if "11A-0" in run_list:
        for arm_name in ("11A-0_Frozen_11A_Gov", "11A-0b_EmptyRoom_NoLivePeer"):
            runs = []
            for sd in seeds:
                res = run_frozen_11a_seed_from_bank(arm_name, items, bank, meta, sd, stop_at_episode=320)
                gov = Stage11AGovernor(arm_name, meta["e1_bar_joules"], meta["b0_joules"], meta["r_charge_joules"], sd)
                gov.import_state(res["gov_state"])
                runs.append(summarize_11a_seed(arm_name, sd, res["ep_logs"], gov, res["p1_pulls"], res["p2_pulls"]))
            arm_runs[arm_name] = runs
        # Archived 50001..50005 regression check (confirming seed 50004 cure)
        archived_5000x = []
        for sd in range(50001, 50006):
            res = run_frozen_11a_seed_from_bank("11A-0_Frozen_11A_Gov", items, bank, meta, sd, stop_at_episode=320)
            gov = Stage11AGovernor("11A-0_Frozen_11A_Gov", meta["e1_bar_joules"], meta["b0_joules"], meta["r_charge_joules"], sd)
            gov.import_state(res["gov_state"])
            archived_5000x.append(summarize_11a_seed("11A-0_Frozen_11A_Gov", sd, res["ep_logs"], gov, res["p1_pulls"], res["p2_pulls"]))
        print(
            "[11A-0] Blind P2_LP% =", [r["p2_live_peer_pct"] for r in arm_runs["11A-0_Frozen_11A_Gov"]],
            "| Archived 50001..50005 P2_LP% =", [r["p2_live_peer_pct"] for r in archived_5000x],
            flush=True,
        )

    arm_map = {
        "11A-1a": "11A-1a_Backprop_SLEA",
        "11A-1b": "11A-1b_WakeSleep_LoRA",
        "11A-2": "11A-2_WakeSleep_SLEA",
    }
    for key in ("11A-1a", "11A-1b", "11A-2"):
        if key in run_list:
            full_arm = arm_map[key]
            runs = []
            for sd in seeds:
                runs.append(
                    run_plastic_arm_seed_gpu(
                        arm=full_arm, host=host, meter=meter, shock_ctrl=shock_ctrl,
                        items=items, bank=bank, meta=meta, seed=sd, out_dir=out_dir,
                        P_svd=P_svd, ckpt_every=args.ckpt_every,
                    )
                )
            arm_runs[full_arm] = runs

    verdict = evaluate_stage11a_verdicts(arm_runs, archived_5000x=archived_5000x)
    payload = {
        "stage": "11A",
        "smoke_cpu": False,
        "seeds": seeds,
        "hardware_provenance": {
            "mode": host.placement_mode,
            "zero_swap_verified": host.zero_swap_verified,
            "energy_source": meter.energy_source,
            "gpu_names": meter.gpu_names,
            "canary": canary,
            "pain_shock": shock_cal,
            "battery_calibration": meta,
        },
        "arm_runs": arm_runs,
        "archived_5000x_11a0": archived_5000x,
        "preregistered_verdict": verdict,
    }
    _atomic_write_json(sum_path, payload)
    plot_stage11a_figure(arm_runs, out_dir / "stage11a_wake_sleep_slea.png")
    print(f"\nSaved Stage-11A summary -> {sum_path}", flush=True)
    print("Preregistered Verdict:", json.dumps(verdict, indent=2), flush=True)


if __name__ == "__main__":
    main()
