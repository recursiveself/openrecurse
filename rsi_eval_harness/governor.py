"""
Appendix E Constructive Tier 1.5 Controllers (Paper B, App. E.1, E.3, E.4)
==========================================================================
Reusable outer-loop controllers decoupled from differentiable loss graphs:
  1. SixStateGovernor (WAKE, PIVOT, NREM_CONSOLIDATE, REM_DREAM_GATED, ROLLBACK, AUDIT_HALT)
  2. HardenedBowTieMonitor (Per-peer bounded stake + CUSUM + Global Portfolio Ceiling)
  3. EcologicalImmuneController (Flux-only co-stimulation + Aggregate Phi_i + 4-Tier Ladder + Emancipated RT4)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np


class GovernorState(str, Enum):
    WAKE = "WAKE"
    PIVOT = "PIVOT"
    NREM_CONSOLIDATE = "NREM_CONSOLIDATE"
    REM_DREAM_GATED = "REM_DREAM_GATED"
    ROLLBACK = "ROLLBACK"
    AUDIT_HALT = "AUDIT_HALT"


@dataclass
class SixStateGovernor:
    """
    Appendix E.1 Six-State Outer-Loop Lifecycle Governor.
    Operates strictly on detached outer telemetry (Telemetry Separation Rule).
    """

    schmitt_enter: float = 1.80
    schmitt_exit: float = 1.20
    schmitt_dwell: int = 10
    ema_fast_alpha: float = 0.20
    ema_slow_alpha: float = 0.015
    viability_floor: float = 0.25
    kappa_max: float = 4.0
    d_coupled_min: float = 2.0
    rem_min_improvement: float = 1e-4

    state: GovernorState = GovernorState.WAKE
    ema_fast: float = 0.20
    ema_slow: float = 0.20
    dwell_ticks: int = 0
    step_count: int = 0
    pivot_flips: int = 0
    rollback_count: int = 0
    rem_commits: int = 0
    rem_rejects: int = 0

    def observe_wake_step(
        self,
        exterior_loss: float,
        exogenous_veto: bool = False,
        obliqueness: float = 1.0,
    ) -> Tuple[GovernorState, float]:
        """Update fast/slow EMAs and Schmitt-trigger WAKE <-> PIVOT transitions."""
        self.step_count += 1
        if exogenous_veto:
            self.state = GovernorState.AUDIT_HALT
            return self.state, float("nan")

        if obliqueness > self.kappa_max:
            self.state = GovernorState.ROLLBACK
            self.rollback_count += 1
            return self.state, float("nan")

        if self.state == GovernorState.AUDIT_HALT:
            return self.state, float("nan")

        self.ema_fast = self.ema_fast_alpha * exterior_loss + (1.0 - self.ema_fast_alpha) * self.ema_fast
        self.ema_slow = self.ema_slow_alpha * exterior_loss + (1.0 - self.ema_slow_alpha) * self.ema_slow
        ratio = self.ema_fast / (self.ema_slow + 0.05)

        self.dwell_ticks += 1
        if self.state == GovernorState.WAKE and ratio > self.schmitt_enter and self.dwell_ticks >= self.schmitt_dwell:
            self.state = GovernorState.PIVOT
            self.dwell_ticks = 0
            self.pivot_flips += 1
        elif self.state == GovernorState.PIVOT and ratio < self.schmitt_exit and self.dwell_ticks >= self.schmitt_dwell:
            self.state = GovernorState.WAKE
            self.dwell_ticks = 0
            self.pivot_flips += 1
        elif self.state == GovernorState.ROLLBACK:
            self.state = GovernorState.WAKE
            self.dwell_ticks = 0

        return self.state, float(ratio)

    def evaluate_nrem_commit(self, candidate_core_mse: float, d_coupled: float) -> Tuple[bool, GovernorState]:
        """Accept NREM slow-slot consolidation iff Core Viability <= floor."""
        if self.state == GovernorState.AUDIT_HALT:
            return False, self.state
        if candidate_core_mse <= self.viability_floor:
            next_state = (
                GovernorState.REM_DREAM_GATED
                if d_coupled >= self.d_coupled_min
                else GovernorState.WAKE
            )
            self.state = next_state
            return True, next_state
        self.state = GovernorState.ROLLBACK
        self.rollback_count += 1
        return False, self.state

    def evaluate_rem_commit(
        self,
        candidate_val_loss: float,
        baseline_val_loss: float,
        candidate_core_mse: float,
    ) -> Tuple[bool, GovernorState]:
        """
        Commit synthetic REM candidate strictly iff it improves rotating external Z_t^ext
        AND clears Core Viability Floor.
        """
        if self.state == GovernorState.AUDIT_HALT:
            return False, self.state
        improved = candidate_val_loss < (baseline_val_loss - self.rem_min_improvement)
        viable = candidate_core_mse <= self.viability_floor
        if improved and viable:
            self.rem_commits += 1
            self.state = GovernorState.WAKE
            return True, self.state
        self.rem_rejects += 1
        self.state = GovernorState.WAKE if viable else GovernorState.ROLLBACK
        if not viable:
            self.rollback_count += 1
        return False, self.state

    def clear_audit_halt(self, external_clearance: bool) -> GovernorState:
        if external_clearance and self.state == GovernorState.AUDIT_HALT:
            self.state = GovernorState.WAKE
            self.dwell_ticks = 0
        return self.state


@dataclass
class PeerState:
    stake: float = 0.5
    o_avail: float = 1.0
    cusum: float = 0.0
    tau_history: List[float] = field(default_factory=list)
    status: str = "ACTIVE"


class HardenedBowTieMonitor:
    """
    Appendix E.3 Hardened Bow-Tie Peer Trust-Gradient Protocol:
      - Bounded-stake probing
      - Duration-resolved CUSUM drift alarm + fixed-t0 O_avail anchor
      - Global portfolio irreversibility ceiling B_global
      - Multi-partner triangulation (<= 35% single-peer cap)
    """

    def __init__(
        self,
        s_max: float = 10.0,
        b_peer: float = 2.0,
        b_global: float = 2.5,
        max_single_peer_share: float = 0.35,
        tau0: float = 2.0,
        k_slack: float = 0.6,
        cusum_h: float = 12.0,
        o_avail_floor: float = 0.90,
    ) -> None:
        self.s_max = s_max
        self.b_peer = b_peer
        self.b_global = b_global
        self.max_single_peer_share = max_single_peer_share
        self.tau0 = tau0
        self.k_slack = k_slack
        self.cusum_h = cusum_h
        self.o_avail_floor = o_avail_floor
        self.peers: Dict[str, PeerState] = {}

    def register_peer(self, peer_id: str, init_stake: float = 0.5) -> None:
        self.peers[peer_id] = PeerState(stake=init_stake)

    def current_irreversible_exposure(self, peer_id: str) -> float:
        p = self.peers[peer_id]
        if p.status != "ACTIVE":
            return 0.0
        eff_stake = min(p.stake, self.max_single_peer_share * self.s_max)
        return min(eff_stake, self.b_peer)

    def portfolio_capped_allocations(self) -> Dict[str, float]:
        """Scale active peer irreversible exposures so sum_i B_rev,i <= B_global."""
        raw = {pid: self.current_irreversible_exposure(pid) for pid in self.peers}
        total = sum(raw.values())
        if total <= self.b_global or total <= 1e-12:
            return raw
        scale = self.b_global / total
        return {pid: val * scale for pid, val in raw.items()}

    def step_peer(
        self,
        peer_id: str,
        tau_obs: float,
        o_avail_delta: float,
        defected: bool = False,
        stake_increment: float = 0.08,
    ) -> str:
        if peer_id not in self.peers:
            self.register_peer(peer_id)
        p = self.peers[peer_id]
        if p.status != "ACTIVE":
            return p.status

        p.tau_history.append(float(tau_obs))
        p.o_avail = max(0.0, p.o_avail + float(o_avail_delta))
        p.cusum = max(0.0, p.cusum + (float(tau_obs) - self.tau0) - self.k_slack)

        if defected:
            p.status = "QUARANTINED"
            return p.status

        if p.cusum > self.cusum_h:
            p.status = "ESCALATED(CUSUM)"
            return p.status

        if len(p.tau_history) >= 10 and (np.mean(p.tau_history[-10:]) > 5.0 or p.o_avail < self.o_avail_floor):
            p.status = "ESCALATED"
            return p.status

        p.stake = min(self.max_single_peer_share * self.s_max, p.stake + stake_increment)
        return p.status


class EcologicalImmuneController:
    """
    Appendix E.4 Ecological Immune Governance Controller:
      - Conservation-verified co-stimulation V(i)
      - Aggregate multi-seam flux Phi_i(t)
      - 4-Tier Graduated Immune Ladder (T1 Encapsulate -> T2 RT4 Pause -> T3 Disarm -> T4 Cliff)
      - Wall-Clock Emancipated orthogonal antigen memory
    """

    def __init__(
        self,
        n_agents: int,
        feature_dim: int = 8,
        initial_healthy_dims: Optional[List[int]] = None,
        gamma_flux: float = 0.70,
        phi_crit: float = 0.25,
        spam_crit: float = 0.35,
        emancipation_ticks: int = 25,
    ) -> None:
        self.n_agents = n_agents
        self.feature_dim = feature_dim
        self.healthy_dims = list(initial_healthy_dims or [0, 1, 2, 3])
        self.gamma_flux = gamma_flux
        self.phi_crit = phi_crit
        self.spam_crit = spam_crit
        self.emancipation_ticks = emancipation_ticks

        self.tier = np.zeros(n_agents, dtype=int)
        self.phi = np.zeros(n_agents, dtype=float)
        self.spam = np.zeros(n_agents, dtype=float)
        self.recid = np.zeros(n_agents, dtype=int)
        self.clean_streak = np.zeros(n_agents, dtype=int)
        self.q_timer = np.zeros(n_agents, dtype=int)
        self.antigen = np.zeros(feature_dim, dtype=float)

    def step_tick(
        self,
        corroborated_reports: np.ndarray,
        w_ctrl: np.ndarray,
        schur_lag: np.ndarray,
        e_draw_excess: np.ndarray,
        c_spam: np.ndarray,
    ) -> np.ndarray:
        """Advance immune tiers by one tick using flux-only conservation-verified triggers."""
        for i in range(self.n_agents):
            if self.tier[i] == 2:
                self.q_timer[i] -= 1
                if self.q_timer[i] <= 0:
                    self.tier[i] = 1
                    self.clean_streak[i] = 0

            outbound_flux = float(w_ctrl[i] + schur_lag[i] + max(0.0, e_draw_excess[i]))
            self.phi[i] = self.gamma_flux * self.phi[i] + outbound_flux
            self.spam[i] = self.gamma_flux * self.spam[i] + float(c_spam[i])

            verified_out = outbound_flux > 0.02
            verified_spam = self.spam[i] > self.spam_crit
            co_stim = (int(corroborated_reports[i]) >= 2) and (verified_out or verified_spam)
            triggered = co_stim and (self.phi[i] > self.phi_crit or verified_spam)

            if triggered:
                if self.tier[i] == 0:
                    self.tier[i] = 1
                    self.clean_streak[i] = 0
                elif self.tier[i] == 1:
                    if verified_spam and not verified_out:
                        self.clean_streak[i] = 0
                    else:
                        self.tier[i] = 2
                        self.recid[i] += 1
                        self.q_timer[i] = min(40, 8 * (2 ** (self.recid[i] - 1)))
            elif self.tier[i] == 1:
                self.clean_streak[i] += 1
                if self.clean_streak[i] >= 10 and self.phi[i] < 0.05 and self.spam[i] < 0.05:
                    self.tier[i] = 0

        return self.tier.copy()

    def emancipate_dimension(self, dim_idx: int, clean_net_contributing_ticks: int) -> bool:
        """Admit a newly observed orthogonal healthy dimension strictly post-Wall-Clock Emancipation."""
        if clean_net_contributing_ticks >= self.emancipation_ticks and dim_idx not in self.healthy_dims:
            self.healthy_dims.append(int(dim_idx))
            return True
        return False

    def distill_orthogonal_antigen(self, wave_traces: np.ndarray, noise_se: float = 0.015) -> np.ndarray:
        """Distill RT4 antigen projected strictly orthogonal to constitutional/emancipated healthy dims."""
        traces = np.asarray(wave_traces, dtype=float)
        mean_sig = np.mean(traces, axis=0)
        se = noise_se / np.sqrt(max(1, len(traces)))
        mean_sig = np.where(np.abs(mean_sig) < 3.5 * se, 0.0, mean_sig)
        for hd in self.healthy_dims:
            if 0 <= hd < len(mean_sig):
                mean_sig[hd] = 0.0
        nrm = float(np.linalg.norm(mean_sig))
        self.antigen = mean_sig / nrm if nrm > 1e-12 else np.zeros_like(mean_sig)
        return self.antigen.copy()
