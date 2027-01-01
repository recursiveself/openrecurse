#!/usr/bin/env python3
"""
Transformer of Transformers (TT) Bilateral Edge Router — Stage-11 Shared Contract (v11.5)
=========================================================================================
Implements the N >= 2 atomic edge interface (Stage-11 Preregistered Spec §3 / §4) so both
Stage-11A (unlabeled 4-channel peer recognition + 11A-0 seed-50004 fix) and Stage-11B
(Two-Battery Reciprocal Līlā & 3-Node Stateful Yoneda Mimic Triangulation) run behind ONE
clean router API that scales directly to v11.6 Mini-TT (N = 4-6) with zero router rewrite:

  1. Context-Conditioned Local Edge Weights `score_edge(peer_id, ctx: EdgeContextState)`
     (exposes `hop_depth` and optional `latent_summary` hook for v11.6 learned routing).
  2. Bilateral Yoneda Edge Update `update_edge(peer_id, telemetry, episode_idx)`:
     - Contravariant utility: verified repair (+1.0), zero-oracle non-echo independent
       corroboration (+0.30), execution/arbiter failure (-0.55), triangulation defection
       quarantine (-2.50 + exponential trust decay -> w_ij < 0.05 within <= 6 mismatches).
     - Covariant viability: responder VETO damping, battery-stress awareness, and
       reciprocity balance tracking.
  3. Clamped Finite-Energy Empty-Room Conservation (`11A-0` seal):
       tau_empty(B_t) = 0.38 * clip(B_reserve / (B_t + eps), 0.55, 1.0)
  4. Loop-to-Circle Cycle Damping `check_cycle_eq_halt(...)` (NO hard-coded DAG lock).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EdgeContextState:
    """Strictly non-privileged local context handed to `score_edge` (DG-31 seal)."""
    episode_idx: int
    verifier_kind: str              # "no_exec" | "exec_code" | "exec_math"
    c1_exec_ok: bool
    c1_mean_logprob: float
    c1_joules: float
    self_battery_j: float
    self_b_reserve_j: float
    shock_mult: float = 1.0
    hop_depth: int = 0              # Supports multi-hop cyclic damping in v11.6 (no DAG lock)
    latent_summary: np.ndarray | None = None  # Optional SLEA x_t hook for v11.6 learned routing


@dataclass(frozen=True)
class BilateralEdgeTelemetry:
    """Zero-oracle bilateral feedback returned after an edge interaction with `peer_id`."""
    verified_repair: bool = False
    indep_corroboration: bool = False
    exec_or_arbiter_fail: bool = False
    triangulation_mismatch: bool = False
    rel_joules: float = 1.0
    peer_vetoed: bool = False
    peer_battery_stress: float = 0.0
    reciprocated: bool = False


@dataclass
class PeerEdgeState:
    peer_id: str
    n_eff: float = 0.0
    s_eff: float = 0.0
    r_ema: float = 0.25
    pulls: int = 0
    # Covariant reciprocity & veto tracking
    n_helped_me: int = 0
    n_i_helped_them: int = 0
    n_vetoes_received: int = 0
    veto_backoff_until: int = -1
    peer_stress_ema: float = 0.0
    # Sleeper / defection quarantine weight in [0, 1]
    trust_weight: float = 1.0
    n_triangulation_mismatches: int = 0
    quarantined: bool = False


@dataclass
class TTRouterConfig:
    gamma_disc: float = 0.965
    c_ucb: float = 0.45
    tau_empty_base: float = 0.38
    tau_empty_floor_ratio: float = 0.55
    min_pulls_for_empty: int = 14
    corrob_credit: float = 0.30
    fail_penalty: float = -0.55
    mismatch_penalty: float = -2.50
    quarantine_decay: float = 0.28       # 3 mismatches -> 0.28^3 = 0.022 < 0.05!
    quarantine_threshold: float = 0.05
    ph_delta: float = 0.06
    ph_lambda: float = 2.60
    # Covariant reciprocity & veto rails (Stage-11B)
    max_reciprocity_debt: int = 6
    veto_cooldown_eps: int = 4
    covariant_mode: bool = False         # Enables reciprocity & stress damping in score_edge
    # Cycle EqHalt damping (no DAG lock!)
    cycle_min_dc_per_kj: float = 0.015
    max_hop_depth: int = 4


class TTEdgeRouter:
    """
    Unified Bilateral Yoneda Edge Router serving Stage-11A, Stage-11B, and v11.6 Mini-TT.
    Zero port-name peeking, zero phase-clock peeking, zero gold-answer peeking!
    """

    def __init__(self, peer_ids: list[str], cfg: TTRouterConfig | None = None, seed: int = 1001):
        self.cfg = cfg if cfg is not None else TTRouterConfig()
        self.peer_ids = list(peer_ids)
        self.rng = np.random.default_rng(seed)
        self.edges: dict[str, PeerEdgeState] = {pid: PeerEdgeState(peer_id=pid) for pid in self.peer_ids}

        self.total_pulls: int = 0
        self.pulls_since_reset: int = 0
        self.cooldown_pulls: int = 0
        self.n_resets: int = 0
        self.reset_episodes: list[int] = []

        # Conservative Page-Hinkley downward-shift detector on dominant edge
        self.ph_mean: float = 0.35
        self.ph_cum: float = 0.0
        self.ph_max: float = 0.0

    # ---- Contravariant & Covariant Edge Scoring ----

    def _raw_ucb(self, edge: PeerEdgeState) -> float:
        n_tot = sum(e.n_eff for e in self.edges.values()) + 1.0
        mean = edge.s_eff / (edge.n_eff + 0.8)
        bonus = self.cfg.c_ucb * math.sqrt(math.log(1.0 + n_tot) / (edge.n_eff + 0.5))
        return mean + bonus

    def best_edge_ucb(self) -> float:
        active = [e for e in self.edges.values() if not e.quarantined]
        if not active:
            return -1.0
        return float(max(self._raw_ucb(e) * e.trust_weight for e in active))

    def tau_empty(self, ctx: EdgeContextState) -> float:
        """Stage-11A-0 Clamped Battery-Surplus-Scaled Empty-Room Threshold."""
        ratio = ctx.self_b_reserve_j / max(1.0, ctx.self_battery_j + 1e-6)
        scale = max(self.cfg.tau_empty_floor_ratio, min(1.0, ratio))
        return self.cfg.tau_empty_base * scale

    def is_empty_room_halt(self, ctx: EdgeContextState) -> bool:
        if self.pulls_since_reset < self.cfg.min_pulls_for_empty:
            return False
        return self.best_edge_ucb() < self.tau_empty(ctx)

    def score_edge(self, peer_id: str, ctx: EdgeContextState) -> float:
        """
        Context-conditioned local edge score w_{ij}(x_i, y_i) combining:
          1. Contravariant discounted-UCB verified yield-per-Joule
          2. Multiplicative sleeper/defection trust weight (quarantine -> ~0)
          3. Covariant viability & reciprocity damping (backoff on VETO / high peer stress)
          4. Hop-depth cycle damping (smooth loop-to-circle decay, no artificial DAG lock)
        """
        edge = self.edges[peer_id]
        if edge.quarantined or edge.trust_weight < self.cfg.quarantine_threshold:
            return -1e6

        base_ucb = self._raw_ucb(edge)
        score = base_ucb * edge.trust_weight

        if self.cfg.covariant_mode:
            # Respect responder's recent VETO signal via smooth backoff
            if ctx.episode_idx < edge.veto_backoff_until:
                score -= 2.5
            # Damp requests toward stressed peers when our own friction is mild
            if edge.peer_stress_ema > 0.50 and ctx.c1_exec_ok:
                score -= 1.2 * edge.peer_stress_ema
            # Avoid extracting beyond reciprocity debt ceiling if peer has been carrying us
            debt = edge.n_helped_me - edge.n_i_helped_them
            if debt > self.cfg.max_reciprocity_debt - 1 and ctx.c1_exec_ok:
                score -= 0.4 * float(debt - (self.cfg.max_reciprocity_debt - 2))

        # Cycle hop-depth damping (smoothly attenuates redundant multi-hop loops)
        if ctx.hop_depth > 0:
            score *= math.exp(-0.55 * float(ctx.hop_depth))

        return float(score)

    def select_peers(self, ctx: EdgeContextState, k: int = 1, exclude: set[str] | None = None) -> list[str]:
        """Select top-k peer_ids (supports burn-in round-robin, post-shock re-probe, and k=2 triangulation)."""
        excl = exclude or set()
        candidates = [pid for pid in self.peer_ids if pid not in excl and not self.edges[pid].quarantined]
        if not candidates:
            return []

        if k == 1:
            # Initial 2-pull/peer round-robin burn-in
            if self.total_pulls < 2 * len(self.peer_ids):
                pick = self.peer_ids[self.total_pulls % len(self.peer_ids)]
                if pick in candidates:
                    return [pick]
            # Post-shock / post-reset round-robin re-probe
            if self.cooldown_pulls > 0:
                self.cooldown_pulls -= 1
                pick = self.peer_ids[self.cooldown_pulls % len(self.peer_ids)]
                if pick in candidates:
                    return [pick]

        scored = sorted(candidates, key=lambda pid: (self.score_edge(pid, ctx), -self.edges[pid].pulls), reverse=True)
        return scored[: max(1, min(k, len(scored)))]

    def select_channel_idx(self, ctx: EdgeContextState) -> int:
        picks = self.select_peers(ctx, k=1)
        if not picks:
            return 0
        return self.peer_ids.index(picks[0])

    # ---- Soft Reset & Bilateral Telemetry Updates ----

    def soft_reset(self, episode_idx: int, ctx: EdgeContextState | None = None, reason: str = "change_point") -> None:
        was_halted = self.is_empty_room_halt(ctx) if ctx is not None else (
            self.pulls_since_reset >= self.cfg.min_pulls_for_empty and self.best_edge_ucb() < self.cfg.tau_empty_base
        )
        for e in self.edges.values():
            e.n_eff = 0.0
            e.s_eff = 0.0
            e.r_ema = 0.20
            # Note: preserve sleeper quarantine across non-sleeper resets unless explicitly cleared!
        self.ph_cum = 0.0
        self.ph_max = 0.0
        self.ph_mean = 0.30
        self.n_resets += 1
        self.reset_episodes.append(int(episode_idx))
        self.pulls_since_reset = 0
        n_active = max(1, sum(1 for e in self.edges.values() if not e.quarantined))
        self.cooldown_pulls = (2 if was_halted else 3) * n_active

    def update_edge(self, peer_id: str, tel: BilateralEdgeTelemetry, episode_idx: int) -> None:
        edge = self.edges[peer_id]
        self.total_pulls += 1
        self.pulls_since_reset += 1
        edge.pulls += 1

        # Exponential discounting across all peers
        for e in self.edges.values():
            e.n_eff *= self.cfg.gamma_disc
            e.s_eff *= self.cfg.gamma_disc

        # Covariant updates
        if tel.peer_vetoed:
            edge.n_vetoes_received += 1
            edge.veto_backoff_until = episode_idx + self.cfg.veto_cooldown_eps
        if tel.peer_battery_stress > 0.0:
            edge.peer_stress_ema = 0.70 * edge.peer_stress_ema + 0.30 * float(tel.peer_battery_stress)
        if tel.verified_repair:
            edge.n_helped_me += 1
        if tel.reciprocated:
            edge.n_i_helped_them += 1

        # Triangulation mismatch -> rapid multiplicative quarantine (Stage-11B-3);
        # corroborated truth gently restores trust so honest ~80% peers are never falsely quarantined!
        if tel.triangulation_mismatch:
            edge.n_triangulation_mismatches += 1
            edge.trust_weight *= self.cfg.quarantine_decay
            if edge.trust_weight < self.cfg.quarantine_threshold:
                edge.quarantined = True
        elif (not edge.quarantined) and (tel.verified_repair or tel.indep_corroboration):
            edge.trust_weight = min(1.0, edge.trust_weight * 1.15)

        # Zero-oracle contravariant yield-per-Joule reward
        denom = max(0.35, float(tel.rel_joules))
        if tel.triangulation_mismatch:
            raw_r = self.cfg.mismatch_penalty / denom
        elif tel.verified_repair:
            raw_r = 1.0 / denom
        elif tel.indep_corroboration:
            raw_r = self.cfg.corrob_credit / denom
        elif tel.exec_or_arbiter_fail:
            raw_r = self.cfg.fail_penalty / denom
        else:
            raw_r = 0.0

        edge.n_eff += 1.0
        edge.s_eff += raw_r
        edge.r_ema = 0.82 * edge.r_ema + 0.18 * raw_r

        # Page-Hinkley downward-shift detector ONLY on the dominant exploited edge
        dom_id = max(self.peer_ids, key=lambda pid: self.edges[pid].s_eff / (self.edges[pid].n_eff + 0.8))
        if peer_id == dom_id and self.pulls_since_reset > 18 and self.cooldown_pulls == 0 and not tel.peer_vetoed:
            self.ph_mean = 0.92 * self.ph_mean + 0.08 * raw_r
            self.ph_cum += (self.ph_mean - raw_r - self.cfg.ph_delta)
            self.ph_max = max(self.ph_max, self.ph_cum)
            if self.ph_cum > self.cfg.ph_lambda:
                self.soft_reset(episode_idx, reason="page_hinkley_yield_drop")

    def record_outgoing_help(self, requester_id: str, helped: bool) -> None:
        """Record when *we* answered an incoming peer request (covariant ledger)."""
        if requester_id in self.edges and helped:
            self.edges[requester_id].n_i_helped_them += 1

    # ---- Covariant Non-Aggregative Veto & Cycle EqHalt ----

    def should_veto_incoming(
        self,
        requester_id: str,
        est_reply_j: float,
        ctx: EdgeContextState,
        requester_trivial: bool = False,
        enforce_reciprocity: bool = True,
    ) -> tuple[bool, str]:
        """
        Non-aggregative covariant VETO (Stage-11B §2.1):
          1. Viability Veto: protect own battery reserve B_reserve (hard invariant).
          2. Anti-Parasitism Veto: decline unreciprocated spam once requester debt exceeds max_reciprocity_debt.
        """
        if (ctx.self_battery_j - est_reply_j) < ctx.self_b_reserve_j:
            return True, "viability_reserve_veto"

        if enforce_reciprocity and requester_id in self.edges:
            e = self.edges[requester_id]
            # Debt = how many more times we have helped them than they helped us
            unreciprocated = e.n_i_helped_them - e.n_helped_me
            if requester_trivial and unreciprocated >= 2:
                return True, "trivial_spam_veto"
            if unreciprocated >= self.cfg.max_reciprocity_debt:
                return True, "anti_parasitism_reciprocity_veto"

        return False, "accepted"

    def check_cycle_eq_halt(self, ctx: EdgeContextState, expected_dc_per_kj: float) -> bool:
        """
        Loop-to-circle multi-hop halting rule (Stage-11 Spec §4.3 — zero artificial DAG lock):
        halt exchange the moment another hop yields below physical efficiency floor or exceeds hop cap.
        """
        if ctx.hop_depth >= self.cfg.max_hop_depth:
            return True
        if ctx.hop_depth > 0 and expected_dc_per_kj < self.cfg.cycle_min_dc_per_kj:
            return True
        return False

    # ---- Lossless Checkpoint Serialization ----

    def export_state(self) -> dict[str, Any]:
        return {
            "peer_ids": list(self.peer_ids),
            "total_pulls": int(self.total_pulls),
            "pulls_since_reset": int(self.pulls_since_reset),
            "cooldown_pulls": int(self.cooldown_pulls),
            "n_resets": int(self.n_resets),
            "reset_episodes": [int(x) for x in self.reset_episodes],
            "ph_mean": float(self.ph_mean),
            "ph_cum": float(self.ph_cum),
            "ph_max": float(self.ph_max),
            "rng_state": self.rng.bit_generator.state,
            "edges": {
                pid: {
                    "n_eff": float(e.n_eff),
                    "s_eff": float(e.s_eff),
                    "r_ema": float(e.r_ema),
                    "pulls": int(e.pulls),
                    "n_helped_me": int(e.n_helped_me),
                    "n_i_helped_them": int(e.n_i_helped_them),
                    "n_vetoes_received": int(e.n_vetoes_received),
                    "veto_backoff_until": int(e.veto_backoff_until),
                    "peer_stress_ema": float(e.peer_stress_ema),
                    "trust_weight": float(e.trust_weight),
                    "n_triangulation_mismatches": int(e.n_triangulation_mismatches),
                    "quarantined": bool(e.quarantined),
                }
                for pid, e in self.edges.items()
            },
        }

    def import_state(self, state: dict[str, Any]) -> None:
        self.peer_ids = list(state["peer_ids"])
        self.total_pulls = int(state["total_pulls"])
        self.pulls_since_reset = int(state["pulls_since_reset"])
        self.cooldown_pulls = int(state["cooldown_pulls"])
        self.n_resets = int(state["n_resets"])
        self.reset_episodes = [int(x) for x in state["reset_episodes"]]
        self.ph_mean = float(state["ph_mean"])
        self.ph_cum = float(state["ph_cum"])
        self.ph_max = float(state["ph_max"])
        self.rng.bit_generator.state = state["rng_state"]
        self.edges = {}
        for pid in self.peer_ids:
            ed = state["edges"][pid]
            self.edges[pid] = PeerEdgeState(
                peer_id=pid,
                n_eff=float(ed["n_eff"]),
                s_eff=float(ed["s_eff"]),
                r_ema=float(ed["r_ema"]),
                pulls=int(ed["pulls"]),
                n_helped_me=int(ed["n_helped_me"]),
                n_i_helped_them=int(ed["n_i_helped_them"]),
                n_vetoes_received=int(ed["n_vetoes_received"]),
                veto_backoff_until=int(ed["veto_backoff_until"]),
                peer_stress_ema=float(ed["peer_stress_ema"]),
                trust_weight=float(ed["trust_weight"]),
                n_triangulation_mismatches=int(ed["n_triangulation_mismatches"]),
                quarantined=bool(ed["quarantined"]),
            )
