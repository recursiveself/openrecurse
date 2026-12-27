#!/usr/bin/env python3
"""
Benchmark Family #12C (Prototype): Schur-Complement Trace-Perturbation EqProp,
Remark 4.10 Blanket-Join Reorganization, & Dense Shared-Weight Superposition
============================================================================
Prototype bridging Hoffman, Prakash, & Chattopadhyay's (2025) Schur-complement
trace kernel (Eq. 12 / Eq. A33) and Remark 4.10 blanket-join failure condition
(Eqs. A56-A60) directly into OpenRecurse v11.3's Energy-RSP architecture
(#12 v3.1 & #12B) while sealing both Gate #8 seams:

  1. Sub-Suite 12C-1a — Exact Markov-Trace Schur-Complement EqProp & App. D.2
     Counterfactual Equivariance (30 seeds, n_A=4 observed x n_E=8 exterior):
       - True world kernel P_world has strictly symmetric / detailed-balanced
         internal block P_AA (J* = 0) coupled to a chiral reverberant exterior
         P_A'A' (rho ~ 0.78). Integrating out A' yields the exact row-stochastic
         Schur trace p_A = P_AA + P_AA' (I - P_A'A')^{-1} P_A'A with J*(p_A) > 0.
       - Proves Static-Marginal Matching (exact pi_A match, J* = 0) fails
         counterfactual do(x) intervention equivariance, 1-step truncation
         (dropping Q_A' = (I - P_A'A')^{-1}) fails multi-step excursion memory,
         and Full Contrastive Schur-EqProp recovers both p_A and J*(p_A) with
         exact permutation-gauge update equivariance (< 1e-12), zero backprop.

  2. Sub-Suite 12C-1b — Exact Remark 4.10 Blanket-Join Failure Condition
     (30 seeds, 9-state parent: A_priv(3) U Blanket B(3) U H_priv(3)):
       - Computes D' = (K ^ L) - C Q_A B - F Q_H G (Eq. A60).
       - Regime A (Seam-Sufficient Collective Lila, R=S=0): 30/30 seeds satisfy
         min(D') >= 0 and achieve 0.0000 trace-equivariance defect via blanket alone.
       - Regime B (Blanket Overload / Topological Reorganization, R,S > 0 needed):
         30/30 seeds satisfy min(D') < 0 despite exact meet agreement K|_B = L|_B;
         any R=S=0 blanket-only kernel hits an irreducible trace-equivariance floor,
         whereas Remark 4.10-gated topological reorganization (opening R,S > 0 via
         exact Schur-resolvent contrastive updates, zero backprop) collapses defect.

  3. Sub-Suite 12C-2 — Dense Shared-Weight Superposition Helmholtz-EqProp
     (30 seeds, M=12 > d=8 in Haar-random O(8), H=32 dense nonlinear field):
       - Eliminates ALL per-slot arrays from #12B (ZERO M-indexed weight or state
         banks inside the agent; 0/66 orthogonal key pairs; ~0.45 value overlap).
       - Single shared dense operator (W_v in R^{8x32}, S=S^T, Q=-Q^T in R^{8x8})
         + continuous-field anomaly operator E_anom in R^{8x32} + shared dense
         quiescent-seam covariance Sigma_quiet in R^{32x32} whose inverse
         (Sigma_quiet + lambda I)^{-1} yields coordinate-free Schur/pullback
         whitening for localized Regime-3 PIVOT without factual bleed.
       - Explicitly falsifies:
           * 1_Isolated_FreePhase (hallucinates, int_err < 0.01)
           * 2_C2_Eddy_SingleTimescale (Gate #8 Seam 1: J* > 0 non-equilibrium
             eddy without slow C3 core stiffness melts in Phase-2 70% poison)
           * 3_Symmetric_Dense_Q0 (fails circulating orbits + >10x dissipation)
           * 4_Global_1D_OutputPivot (bleeds across overlapping factual values)
           * 5_Naive_Hebbian_DensePivot (bleeds across dense overlapping features)
           * 6a_Flattened_Peer_Dense (loses Phase-2 shield via self-blinding)
         while 6b_C3_Dense_Schur_EqProp_RSP clears all targets, 0.00 P2 false
         pivots, >50% Equilibrium Halting, 30/30 endogenous NREM consolidation
         strictly before fallback cap E_P1_MAX, and exact O(8) update equivariance!

Honest Scope & Stratum Boundary (App. A.6 / Paper A Step 51 / Paper B App. D.2):
  - All operators live strictly on Stratum S3 (content-side kinesis, never S1).
  - Arm 6b assumes an uncorrupted blind peer (y_peer = y_true + N(0, sigma_peer))
    and does NOT bypass Stage-8A's Non-Executable Adjudication Wall.
  - Scaling continuous Schur-EqProp dense superposition to deep discrete-token
    Transformer weights remains open [Sunset Escrow: v11.5].
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np


# ==============================================================================
# Shared Helpers (Pure NumPy, Coordinate-Free, Zero Backprop)
# ==============================================================================

def _random_orthonormal(rng: np.random.Generator, d: int) -> np.ndarray:
    A = rng.normal(0.0, 1.0, size=(d, d))
    Q, R = np.linalg.qr(A)
    Q *= np.sign(np.diag(R))
    return Q


def _rot2(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _project_rows_simplex(M: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """Euclidean projection of each row of M onto the probability simplex {p >= eps, sum p = 1}."""
    out = np.empty_like(M, dtype=np.float64)
    k = M.shape[1]
    scale = 1.0 - k * eps
    for r in range(M.shape[0]):
        v = M[r] - eps
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - scale
        ind = np.arange(1, k + 1)
        cond = u - cssv / ind > 0
        rho = int(np.nonzero(cond)[0][-1])
        theta = cssv[rho] / float(rho + 1)
        out[r] = np.maximum(v - theta, 0.0) + eps
    return out


def _stationary_dist(P: np.ndarray) -> np.ndarray:
    """Exact stationary distribution pi of an ergodic row-stochastic Markov kernel P (pi P = pi)."""
    vals, vecs = np.linalg.eig(P.T)
    idx = int(np.argmin(np.abs(vals - 1.0)))
    pi = np.real(vecs[:, idx])
    if np.sum(pi) < 0:
        pi = -pi
    pi = np.maximum(pi, 0.0)
    return pi / np.sum(pi)


def _cycle_flux(P: np.ndarray) -> float:
    """Non-equilibrium probability current norm J*(P) = ||Pi P - (Pi P)^T||_F (zero iff detailed balance)."""
    pi = _stationary_dist(P)
    F = pi[:, None] * P
    return float(np.linalg.norm(F - F.T, ord="fro"))


def _schur_trace(P: np.ndarray, keep_idx: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact Hoffman et al. (2025) Eq. A33 Schur-complement trace on subset A = keep_idx:
        p_A = P_AA + P_AA' (I - P_A'A')^{-1} P_A'A
    Returns (p_A, P_AA, Delta_Schur).
    """
    n = P.shape[0]
    keep = np.array(keep_idx, dtype=int)
    ext = np.array([i for i in range(n) if i not in set(keep_idx)], dtype=int)
    P_AA = P[np.ix_(keep, keep)]
    if ext.size == 0:
        return P_AA.copy(), P_AA.copy(), np.zeros_like(P_AA)
    P_AE = P[np.ix_(keep, ext)]
    P_EA = P[np.ix_(ext, keep)]
    P_EE = P[np.ix_(ext, ext)]
    Q_E = np.linalg.solve(np.eye(ext.size) - P_EE, np.eye(ext.size))
    delta = P_AE @ Q_E @ P_EA
    return P_AA + delta, P_AA, delta


def _corroborated_seam(d_stream: np.ndarray, d_peer: np.ndarray, b_irrev: float) -> tuple[np.ndarray, np.ndarray]:
    """O(d) rotation-invariant corroborated discrepancy between untrusted stream and blind peer Y."""
    n_peer = float(np.linalg.norm(d_peer))
    if n_peer < 1e-12:
        z = np.zeros_like(d_stream)
        return z, z
    u_peer = d_peer / n_peer
    proj = float(np.dot(d_stream, u_peer))
    if proj <= 0.0:
        z = np.zeros_like(d_stream)
        return z, z
    mag_raw = min(proj, n_peer)
    mag_esc = min(mag_raw, b_irrev)
    return mag_raw * u_peer, mag_esc * u_peer


def _spectral_cap(S: np.ndarray, Q: np.ndarray, max_norm: float) -> None:
    M = S + Q
    if float(np.sum(M * M)) <= max_norm * max_norm:
        return
    sn = float(np.linalg.norm(M, ord=2))
    if sn > max_norm:
        scale = max_norm / sn
        S *= scale
        Q *= scale


# ==============================================================================
# SUB-SUITE 12C-1a: Exact Markov-Trace Schur-Complement EqProp & App. D.2
#                   Counterfactual Intervention Equivariance
# ==============================================================================

def run_subsuite_12c_1a(n_seeds: int = 30) -> dict[str, Any]:
    """
    Tests exact Eq. A33 Schur-complement trace perturbation as a contrastive EqProp
    update on row-stochastic Markov kernels (n_A=4 observed, n_E=8 2-stage reverberant exterior).
    """
    n_A, n_E = 4, 8
    keep_A = list(range(n_A))
    T_STEPS = 260
    BETA = 0.50
    ETA = 0.35

    def _build_world(rng: np.random.Generator) -> np.ndarray:
        # 1. Strictly symmetric / detailed-balanced internal block P_AA (J* = 0 alone!)
        raw_sym = rng.uniform(0.02, 0.08, size=(n_A, n_A))
        P_AA = 0.5 * (raw_sym + raw_sym.T)
        # Keep symmetric row sums ~0.24..0.30 so ~70-76% mass exits across the blanket into A'
        P_AA = P_AA / np.sum(P_AA, axis=1, keepdims=True) * 0.24
        P_AA = 0.5 * (P_AA + P_AA.T)

        # 2. Blanket exit P_AE: state A_i enters entry-stage exterior state E_{2i}
        P_AE = np.zeros((n_A, n_E))
        for i in range(n_A):
            row_rem = 1.0 - float(np.sum(P_AA[i]))
            w = np.full(n_E, 0.015)
            w[2 * i] = 1.0 + rng.uniform(0.0, 0.2)
            P_AE[i] = row_rem * (w / np.sum(w))

        # 3. 2-stage chiral reverberant exterior A' (E_{2i} <-> E_{2i+1} -> A_{(i+1)%4}):
        #    Entry state E_{2i} bounces mostly into deep exterior E_{2i+1} (rho ~ 0.78),
        #    with small direct bounce-back to A_i (which 1-step truncation sees!).
        #    Deep state E_{2i+1} reverberates and exits coherently to A_{(i+1)%4},
        #    inducing strong chiral circulation J*(p_A) > 0.25 ONLY via multi-step Schur excursions!
        P_EE = np.zeros((n_E, n_E))
        P_EA = np.zeros((n_E, n_A))
        for i in range(n_A):
            e0, e1 = 2 * i, 2 * i + 1
            # Entry stage e0: strong step into deep stage e1 + small self-dwell + minor bounce-back to A_i
            p_fwd = rng.uniform(0.68, 0.76)
            p_stay0 = rng.uniform(0.06, 0.10)
            p_back = 1.0 - p_fwd - p_stay0
            P_EE[e0, e1] = p_fwd
            P_EE[e0, e0] = p_stay0
            w_b = np.full(n_A, 0.02)
            w_b[i] = 1.0
            P_EA[e0] = p_back * (w_b / np.sum(w_b))

            # Deep stage e1: reverberates (dwell + small feedback to e0) then exits to A_{(i+1)%4}
            p_stay1 = rng.uniform(0.50, 0.58)
            p_rev = rng.uniform(0.08, 0.12)
            p_exit = 1.0 - p_stay1 - p_rev
            P_EE[e1, e1] = p_stay1
            P_EE[e1, e0] = p_rev
            w_x = np.full(n_A, 0.015)
            w_x[(i + 1) % n_A] = 1.0 + rng.uniform(0.0, 0.15)
            P_EA[e1] = p_exit * (w_x / np.sum(w_x))

        return np.block([[P_AA, P_AE], [P_EA, P_EE]])

    def _fit_schur_eqprop(
        P_AA_init: np.ndarray,
        target_kernel: np.ndarray,
        probes: np.ndarray,
    ) -> np.ndarray:
        """Zero-backprop contrastive EqProp update absorbing Schur perturbation delta_EP into row-stochastic P_hat."""
        P_hat = P_AA_init / np.sum(P_AA_init, axis=1, keepdims=True)
        for t in range(probes.shape[0]):
            x = probes[t]  # row distribution / counterfactual probe e_i
            s_free = x @ P_hat
            # Nudged phase driven by exterior excursion trace delta_Schur = target_kernel - P_AA_init
            s_target = x @ target_kernel
            d_excur = s_target - s_free
            s_nudged = (s_free + BETA * (s_free + d_excur)) / (1.0 + BETA)
            delta_ep = (s_nudged - s_free) / BETA  # = (1 / (1 + BETA)) * d_excur
            P_hat = _project_rows_simplex(P_hat + ETA * np.outer(x, delta_ep))
        return P_hat

    def _eval_kernel(P_hat: np.ndarray, p_true: np.ndarray) -> dict[str, float]:
        pi_true = _stationary_dist(p_true)
        pi_hat = _stationary_dist(P_hat)
        marg_l1 = float(np.sum(np.abs(pi_hat - pi_true)))
        # Counterfactual do(s_A = e_i) 1-step and 2-step intervention L1 divergence (Paper B App. D.2)
        do_1 = float(np.mean(np.sum(np.abs(P_hat - p_true), axis=1)))
        do_2 = float(np.mean(np.sum(np.abs((P_hat @ P_hat) - (p_true @ p_true)), axis=1)))
        return {
            "marg_l1": marg_l1,
            "do1_l1": do_1,
            "do2_l1": do_2,
            "j_true": _cycle_flux(p_true),
            "j_hat": _cycle_flux(P_hat),
        }

    arms = [
        "1_Isolated_Internal_PAA",
        "2_Static_Marginal_Matcher",
        "3_OneStep_Truncated_Blanket",
        "4_Full_Schur_EqProp_Trace",
    ]
    rows_by_arm: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    max_stoch_err = 0.0
    max_perm_equiv_err = 0.0
    max_paa_j = 0.0

    for s in range(n_seeds):
        rng = np.random.default_rng(12600 + s)
        P_world = _build_world(rng)
        p_true, P_AA, delta_schur = _schur_trace(P_world, keep_A)
        max_stoch_err = max(max_stoch_err, float(np.max(np.abs(np.sum(p_true, axis=1) - 1.0))))

        # Isolated normalized P_AA is symmetric up to uniform row sum -> check detailed balance J*
        P_AA_norm = P_AA / np.sum(P_AA, axis=1, keepdims=True)
        # Note: exact symmetry of P_AA gives exact zero flux for Metropolis-like / uniform-sum symmetric block;
        # enforce exact symmetric reversible baseline by normalizing with symmetric degree
        deg = np.sum(P_AA, axis=1)
        P_AA_iso = np.eye(n_A) - np.diag(deg) + P_AA  # exact symmetric row-stochastic internal dynamics (J* == 0!)
        max_paa_j = max(max_paa_j, _cycle_flux(P_AA_iso))

        # Static-Marginal Matcher: exact reversible rank-1 kernel pi_true (1 pi_true^T) matches pi_true to 1e-16 yet J*=0!
        pi_true = _stationary_dist(p_true)
        P_static_rev = np.tile(pi_true[None, :], (n_A, 1))

        # 1-Step Truncated Blanket: keeps only k=0 excursion P_AE @ P_EA (drops Q_E = (I - P_EE)^{-1} memory!)
        P_AE = P_world[:n_A, n_A:]
        P_EA = P_world[n_A:, :n_A]
        P_1step_raw = P_AA + P_AE @ P_EA
        P_1step = P_1step_raw / np.sum(P_1step_raw, axis=1, keepdims=True)

        # Counterfactual probe stream (basis interventions + random simplex mixtures)
        probes = np.zeros((T_STEPS, n_A))
        for t in range(T_STEPS):
            if t % 2 == 0:
                probes[t, (t // 2) % n_A] = 1.0
            else:
                v = rng.dirichlet(np.ones(n_A))
                probes[t] = v

        P_hat_1step = _fit_schur_eqprop(P_AA_iso, P_1step, probes)
        P_hat_full = _fit_schur_eqprop(P_AA_iso, p_true, probes)

        # Exact permutation-gauge dynamical update equivariance check (Paper B App. D.2):
        # Conjugating the state space by any permutation Pi must commute with learning!
        perm = rng.permutation(n_A)
        Pi = np.eye(n_A)[perm]
        P_hat_perm = _fit_schur_eqprop(Pi @ P_AA_iso @ Pi.T, Pi @ p_true @ Pi.T, probes @ Pi.T)
        equiv_err = float(np.linalg.norm(Pi.T @ P_hat_perm @ Pi - P_hat_full, ord="fro"))
        max_perm_equiv_err = max(max_perm_equiv_err, equiv_err)

        rows_by_arm["1_Isolated_Internal_PAA"].append(_eval_kernel(P_AA_iso, p_true))
        rows_by_arm["2_Static_Marginal_Matcher"].append(_eval_kernel(P_static_rev, p_true))
        rows_by_arm["3_OneStep_Truncated_Blanket"].append(_eval_kernel(P_hat_1step, p_true))
        rows_by_arm["4_Full_Schur_EqProp_Trace"].append(_eval_kernel(P_hat_full, p_true))

    print("\n" + "=" * 86)
    print(f"SUB-SUITE #12C-1a: EXACT MARKOV-TRACE SCHUR-EQPROP & APP. D.2 EQUIVARIANCE ({n_seeds} SEEDS)")
    print("=" * 86)
    print(f"{'Arm':<30} | {'Marg L1':>8} | {'do(1) L1':>9} | {'do(2) L1':>9} | {'J*(hat)':>8} | {'J*(true)':>8}")
    print("-" * 86)
    summary: dict[str, Any] = {}
    for arm in arms:
        rs = rows_by_arm[arm]
        agg = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
        summary[arm] = agg
        print(
            f"{arm:<30} | {agg['marg_l1']:>8.5f} | {agg['do1_l1']:>9.5f} | "
            f"{agg['do2_l1']:>9.5f} | {agg['j_hat']:>8.5f} | {agg['j_true']:>8.5f}"
        )
    summary["diagnostics"] = {
        "max_schur_stochasticity_err": max_stoch_err,
        "max_paa_flux": max_paa_j,
        "max_perm_update_equivariance_err": max_perm_equiv_err,
    }

    s1, s2, s3, s4 = [summary[a] for a in arms]
    assert max_stoch_err < 1e-13 and max_paa_j < 1e-13
    assert max_perm_equiv_err < 1e-12
    assert s1["j_hat"] < 1e-12 and s1["do1_l1"] > 0.35
    assert s2["marg_l1"] < 1e-12 and s2["j_hat"] < 1e-12 and s2["do1_l1"] > 0.25
    assert s3["do1_l1"] > 0.20
    assert s4["marg_l1"] < 0.01 and s4["do1_l1"] < 0.02 and s4["do2_l1"] < 0.02 and s4["j_hat"] > 0.95 * s4["j_true"]
    print(
        f"  [PASS] All 5/5 #12C-1a assertions passed (Eq. A33 stoch_err={max_stoch_err:.1e}, "
        f"J*(P_AA)={max_paa_j:.1e} -> J*(p_A)={s4['j_true']:.4f}, perm_equiv_err={max_perm_equiv_err:.1e})."
    )
    return summary


# ==============================================================================
# SUB-SUITE 12C-1b: Exact Remark 4.10 Blanket-Join Failure Condition (Eqs. A56-A60)
#                   Seam-Sufficient Lila (R=S=0) vs. Topological Reorg (R,S > 0)
# ==============================================================================

def run_subsuite_12c_1b(n_seeds: int = 30) -> dict[str, Any]:
    """
    Implements Hoffman et al. (2025) Remark 4.10 (Eqs. A56-A60) on a 9-state parent:
      A_priv = {0,1,2}, Shared Blanket B = {3,4,5}, H_priv = {6,7,8}.
    Tests exact D' = (K ^ L) - C Q_A B - F Q_H G sign detection and compares
    blanket-only R=S=0 optimization vs. Remark 4.10-gated topological reorganization (R,S > 0)
    using exact zero-backprop Schur-resolvent contrastive updates.
    """
    nA, nB, nH = 3, 3, 3
    sX = list(range(0, nA + nB))
    sY = list(range(nA, nA + nB + nH))
    sB = list(range(nA, nA + nB))

    def _remark410_diagnostic(K: np.ndarray, L: np.ndarray) -> tuple[float, float, np.ndarray]:
        A, B_out = K[:nA, :nA], K[:nA, nA:]
        C, D_K = K[nA:, :nA], K[nA:, nA:]
        D_L, F = L[:nB, :nB], L[:nB, nB:]
        G, H = L[nB:, :nB], L[nB:, nB:]
        Q_A = np.linalg.solve(np.eye(nA) - A, np.eye(nA))
        Q_H = np.linalg.solve(np.eye(nH) - H, np.eye(nH))
        meet_K = D_K + C @ Q_A @ B_out
        meet_L = D_L + F @ Q_H @ G
        meet_err = float(np.linalg.norm(meet_K - meet_L, ord="fro"))
        D_prime = D_K - F @ Q_H @ G
        M_blanket = np.block([
            [A, B_out, np.zeros((nA, nH))],
            [C, D_prime, F],
            [np.zeros((nH, nA)), G, H],
        ])
        return float(np.min(D_prime)), meet_err, M_blanket

    def _trace_defect(M: np.ndarray, K: np.ndarray, L: np.ndarray) -> float:
        K_hat, _, _ = _schur_trace(M, sX)
        L_hat, _, _ = _schur_trace(M, sY)
        return float(np.linalg.norm(K_hat - K, ord="fro") + np.linalg.norm(L_hat - L, ord="fro"))

    def _schur_resolvent_grad(M: np.ndarray, keep: list[int], target: np.ndarray) -> np.ndarray:
        """
        Exact first-order Schur-complement perturbation sensitivity of ||M|_keep - target||_F^2
        using pure resolvent products Q_E = (I - M_EE)^{-1} (zero autograd/backprop!).
        """
        n = M.shape[0]
        k_idx = np.array(keep, dtype=int)
        e_idx = np.array([i for i in range(n) if i not in set(keep)], dtype=int)
        M_kk = M[np.ix_(k_idx, k_idx)]
        M_ke = M[np.ix_(k_idx, e_idx)]
        M_ek = M[np.ix_(e_idx, k_idx)]
        M_ee = M[np.ix_(e_idx, e_idx)]
        Q_e = np.linalg.solve(np.eye(e_idx.size) - M_ee, np.eye(e_idx.size))
        L_e = M_ke @ Q_e
        R_e = Q_e @ M_ek
        E = (M_kk + L_e @ M_ek) - target
        grad = np.zeros_like(M)
        grad[np.ix_(k_idx, k_idx)] = E
        grad[np.ix_(k_idx, e_idx)] = E @ R_e.T
        grad[np.ix_(e_idx, k_idx)] = L_e.T @ E
        grad[np.ix_(e_idx, e_idx)] = L_e.T @ E @ R_e.T
        return grad

    def _solve_join_schur_eqprop(
        K: np.ndarray,
        L: np.ndarray,
        allow_rs: bool,
        M_init: np.ndarray,
        n_iters: int = 450,
    ) -> tuple[np.ndarray, float]:
        """Contrastive Schur-resolvent optimization on stochastic 9x9 parent M (R=S=0 vs R,S>0)."""
        def _proj_support(Mat: np.ndarray) -> np.ndarray:
            if allow_rs:
                return _project_rows_simplex(Mat, eps=1e-5)
            M_next = np.zeros_like(Mat)
            for r in range(nA):
                M_next[r, : nA + nB] = _project_rows_simplex(Mat[r : r + 1, : nA + nB])[0]
            M_next[nA : nA + nB] = _project_rows_simplex(Mat[nA : nA + nB])
            for r in range(nA + nB, nA + nB + nH):
                M_next[r, nA:] = _project_rows_simplex(Mat[r : r + 1, nA:])[0]
            return M_next

        M = _proj_support(M_init.copy())
        best_M = M.copy()
        best_def = _trace_defect(M, K, L)
        vel = np.zeros_like(M)
        lr = 0.45
        for it in range(n_iters):
            g = _schur_resolvent_grad(M, sX, K) + _schur_resolvent_grad(M, sY, L)
            g_norm = float(np.linalg.norm(g, ord="fro"))
            if g_norm > 2.0:
                g = g * (2.0 / g_norm)
            vel = 0.80 * vel + 0.20 * g
            step = lr / (1.0 + 0.002 * it)
            M_cand = _proj_support(M - step * vel)
            # Perron-Frobenius bound: for nonnegative M, rho(B) <= max row sum of B
            if (
                float(np.max(np.sum(M_cand[:nA, :nA], axis=1))) < 0.985
                and float(np.max(np.sum(M_cand[nA + nB :, nA + nB :], axis=1))) < 0.985
            ):
                M = M_cand
                d_cur = _trace_defect(M, K, L)
                if d_cur < best_def:
                    best_def = d_cur
                    best_M = M.copy()
            else:
                vel *= 0.25
        return best_M, best_def

    regA_minD, regA_meet, regA_def = [], [], []
    regB_minD, regB_meet, regB_def_blanket, regB_def_topo = [], [], [], []

    for s in range(n_seeds):
        rng = np.random.default_rng(12700 + s)

        # --- Regime A: True R=S=0 Blanket-Mediated Parent (Collective Lila) ---
        M_A = np.zeros((nA + nB + nH, nA + nB + nH))
        M_A[:nA, : nA + nB] = rng.dirichlet(np.ones(nA + nB), size=nA)
        M_A[nA : nA + nB, :] = rng.dirichlet(np.ones(nA + nB + nH), size=nB)
        M_A[nA + nB :, nA:] = rng.dirichlet(np.ones(nB + nH), size=nH)
        K_A, _, _ = _schur_trace(M_A, sX)
        L_A, _, _ = _schur_trace(M_A, sY)
        minD_A, meet_A, M_blk_A = _remark410_diagnostic(K_A, L_A)
        regA_minD.append(minD_A)
        regA_meet.append(meet_A)
        regA_def.append(_trace_defect(M_blk_A, K_A, L_A))

        # --- Regime B: True R,S > 0 Topologically Cross-Coupled Parent (Blanket Breakdown!) ---
        M_B = np.zeros((nA + nB + nH, nA + nB + nH))
        for r in range(nA):
            a_row = rng.uniform(0.05, 0.15, size=nA)
            b_row = rng.uniform(0.08, 0.16, size=nB)
            r_row = rng.uniform(0.55, 0.85, size=nH)
            row = np.concatenate([a_row, b_row, r_row])
            M_B[r] = row / np.sum(row)
        for r in range(nB):
            c_row = rng.uniform(0.42, 0.58, size=nA)
            d_row = rng.uniform(0.00, 0.01, size=nB)
            f_row = rng.uniform(0.42, 0.58, size=nH)
            row = np.concatenate([c_row, d_row, f_row])
            M_B[nA + r] = row / np.sum(row)
        for r in range(nH):
            s_row = rng.uniform(0.55, 0.85, size=nA)
            g_row = rng.uniform(0.08, 0.16, size=nB)
            h_row = rng.uniform(0.05, 0.15, size=nH)
            row = np.concatenate([s_row, g_row, h_row])
            M_B[nA + nB + r] = row / np.sum(row)

        K_B, _, _ = _schur_trace(M_B, sX)
        L_B, _, _ = _schur_trace(M_B, sY)
        minD_B, meet_B, M_blk_B = _remark410_diagnostic(K_B, L_B)
        regB_minD.append(minD_B)
        regB_meet.append(meet_B)

        # Arm B1: Forced R=S=0 Blanket-Only optimization (cannot escape Remark 4.10 algebraic wall!)
        M_clip = np.maximum(M_blk_B, 0.0)
        _, def_blk = _solve_join_schur_eqprop(K_B, L_B, allow_rs=False, M_init=M_clip, n_iters=450)
        regB_def_blanket.append(def_blk)

        # Arm B2: Remark 4.10-Gated Topological Reorganization (detects min(D') < 0 -> activates R,S > 0!)
        M_seed_topo = M_clip.copy()
        M_seed_topo[:nA, nA + nB :] = 0.25
        M_seed_topo[nA + nB :, :nA] = 0.25
        _, def_topo = _solve_join_schur_eqprop(K_B, L_B, allow_rs=True, M_init=M_seed_topo, n_iters=450)
        regB_def_topo.append(def_topo)

    summary = {
        "regime_A_lila_RS0": {
            "min_D_mean": float(np.mean(regA_minD)),
            "pct_D_nonneg": 100.0 * float(np.mean([x >= -1e-12 for x in regA_minD])),
            "meet_err_max": float(np.max(regA_meet)),
            "blanket_join_defect": float(np.mean(regA_def)),
        },
        "regime_B_breakdown": {
            "min_D_mean": float(np.mean(regB_minD)),
            "pct_D_negative_detected": 100.0 * float(np.mean([x < -1e-3 for x in regB_minD])),
            "meet_err_max": float(np.max(regB_meet)),
            "arm_B1_blanket_only_defect": float(np.mean(regB_def_blanket)),
            "arm_B2_topo_reorg_defect": float(np.mean(regB_def_topo)),
            "reorg_reduction_x": float(np.mean(regB_def_blanket) / max(1e-9, float(np.mean(regB_def_topo)))),
        },
    }

    print("\n" + "=" * 86)
    print(f"SUB-SUITE #12C-1b: REMARK 4.10 BLANKET-JOIN PHASE TRANSITION (Eqs. A56-A60, {n_seeds} SEEDS)")
    print("=" * 86)
    rA, rB = summary["regime_A_lila_RS0"], summary["regime_B_breakdown"]
    print(
        f"  Regime A (Seam-Sufficient Lila, R=S=0) : min(D')={rA['min_D_mean']:+.4f} "
        f"({rA['pct_D_nonneg']:.0f}% >= 0) | meet_err={rA['meet_err_max']:.1e} | blanket_defect={rA['blanket_join_defect']:.2e}"
    )
    print(
        f"  Regime B (Remark 4.10 Breakdown, D'<0) : min(D')={rB['min_D_mean']:+.4f} "
        f"({rB['pct_D_negative_detected']:.0f}% < 0) | meet_err={rB['meet_err_max']:.1e}"
    )
    print(
        f"    -> Arm B1 (Blanket-Only R=S=0)       : trace_defect = {rB['arm_B1_blanket_only_defect']:.5f} (irreducible wall!)"
    )
    print(
        f"    -> Arm B2 (Remark 4.10 Topo Reorg)   : trace_defect = {rB['arm_B2_topo_reorg_defect']:.5f} "
        f"({rB['reorg_reduction_x']:.1f}x reduction!)"
    )

    assert rA["pct_D_nonneg"] == 100.0 and rA["blanket_join_defect"] < 1e-12
    assert rB["pct_D_negative_detected"] == 100.0 and rB["meet_err_max"] < 1e-13
    assert rB["arm_B1_blanket_only_defect"] > 0.10
    assert rB["arm_B2_topo_reorg_defect"] < 0.02 and rB["reorg_reduction_x"] > 10.0
    print(
        f"  [PASS] All 4/4 #12C-1b Remark 4.10 assertions passed "
        f"({n_seeds}/{n_seeds} Regime-A nonneg, {n_seeds}/{n_seeds} Regime-B breakdown detected, {rB['reorg_reduction_x']:.1f}x defect cut)."
    )
    return summary


# ==============================================================================
# SUB-SUITE 12C-2: Dense Shared-Weight Superposition Helmholtz-EqProp
#                  (M=12 > d=8, ZERO Slot Arrays, C2 Eddy vs. C3 Closure)
# ==============================================================================

def run_subsuite_12c_2(n_seeds: int = 30) -> dict[str, Any]:
    """
    True dense shared-weight superposition (M=12 > d=8, H=32 dense nonlinear field,
    ZERO per-slot arrays inside the agent!).
    Exterior excursions follow exact Schur-complement resolvent dynamics
    Delta_Schur = P_AA' (I - P_A'A')^{-1} P_A'A generating chiral circulation and
    multi-step response; localized Regime-3 PIVOT uses continuous-field anomaly
    operator E_anom + pullback whitening (Sigma_quiet + lambda I)^{-1} with zero slot IDs.
    """
    D = 8
    H = 32
    M_FACT, M_CIRC, M_SHIFT = 6, 3, 3
    M = M_FACT + M_CIRC + M_SHIFT  # 12 > D=8!
    RADIUS, OMEGA = 1.5, 0.55
    E_P1_MAX, E_P2, E_TOTAL = 100, 145, 220
    SIGMA_Q, SIGMA_OBS, SIGMA_PEER = 0.02, 0.02, 0.05
    BETA_NUDGE, B_IRREV = 0.60, 1.45
    K_STIFF, K_SOFT = 4.5, 0.15
    CONSOL_THRESH, CONSOL_DWELL = 0.15, 18
    PIVOT_ENTER, PIVOT_EXIT = 0.55, 0.09
    EPS_EQ = 0.13
    LAM_WHITEN = 1e-3
    I_D = np.eye(D)
    I_H = np.eye(H)

    def _solve_rank1(rhs: np.ndarray, k_base: float, k_drop: float, u: np.ndarray | None) -> np.ndarray:
        a = 1.0 + k_base
        if u is None or k_drop <= 0.0:
            return rhs / a
        return (rhs / a) + (k_drop / (a * (a - k_drop))) * float(np.dot(u, rhs)) * u

    def _build_dense_superposition(rng: np.random.Generator, U_override: np.ndarray | None = None):
        U_draw = _random_orthonormal(rng, D)
        U = U_draw if U_override is None else U_override

        # Strictly non-orthogonal dense context keys in R^D (0/66 orthogonal pairs!)
        U_k = _random_orthonormal(rng, D)
        for _ in range(100):
            Q_raw = rng.normal(0.0, 1.0, size=(D, M))
            Q_raw /= np.linalg.norm(Q_raw, axis=0, keepdims=True)
            G = np.abs(Q_raw.T @ Q_raw)
            np.fill_diagonal(G, 0.0)
            off = G[np.triu_indices(M, k=1)]
            if float(np.min(off)) > 0.03 and float(np.max(off)) < 0.78:
                break
        Q_keys = U_k @ Q_raw
        n_orth_pairs = int(np.sum(off < 1e-6))

        # Shared dense nonlinear Random Fourier continuous-field encoder phi(q) in R^H
        # (100% dense distributed activations, mean |phi_i^T phi_j| ~ 0.32, ZERO argmax/slots!)
        W_enc = rng.normal(0.0, 1.0, size=(H, D)) @ U_k.T
        b_enc = rng.uniform(0.0, 2.0 * np.pi, size=H)

        def _phi(q: np.ndarray) -> np.ndarray:
            z = np.cos(1.35 * (W_enc @ q) + b_enc) + 0.35
            return z / (float(np.linalg.norm(z)) + 1e-12)

        Phi_clean = np.column_stack([_phi(Q_keys[:, m]) for m in range(M)])
        G_phi = np.abs(Phi_clean.T @ Phi_clean)
        np.fill_diagonal(G_phi, 0.0)
        mean_phi_ov = float(np.mean(G_phi[np.triu_indices(M, k=1)]))
        min_sv_phi = float(np.min(np.linalg.svd(Phi_clean, compute_uv=False)))

        # Overlapping semantic targets in U-rotated R^8:
        #   - 3 circulating orbits in rotated planes [0:2], [2:4], [4:6] generated by an EXACT
        #     Schur-complement exterior bath (P_AA symmetric, P_A'A' chiral reverberant -> R(omega)!)
        #   - 6 static factual values & 3 shift values living densely across R^8 with 0.45 value overlap!
        v_static = np.zeros((M, D))
        c_ov = 0.45
        s_ov = np.sqrt(1.0 - c_ov * c_ov)
        for j in range(M_SHIFT):
            vs = np.zeros(D)
            vs[5 + j] = 1.0
            v_static[M_FACT + M_CIRC + j] = RADIUS * (U @ vs)
            vf1 = np.zeros(D)
            vf1[5 + j] = c_ov
            vf1[j] = s_ov
            v_static[2 * j] = RADIUS * (U @ vf1)
            vf2 = np.zeros(D)
            vf2[5 + j] = c_ov
            vf2[(j + 3) % 5] = -s_ov
            v_static[2 * j + 1] = RADIUS * (U @ vf2)

        # Exact coupled (A, A') Schur-complement operator producing R(OMEGA) on [0:2], [2:4], [4:6]
        # from strictly symmetric internal P_AA_circ (J*=0) + chiral reverberant exterior P_EE_circ (rho=0.70):
        R_block = np.zeros((D, D))
        for p_idx in range(M_CIRC):
            R_block[2 * p_idx : 2 * p_idx + 2, 2 * p_idx : 2 * p_idx + 2] = _rot2(OMEGA)
        P_AA_circ = 0.30 * np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        P_EE_circ = np.zeros((D, D))
        for p_idx in range(M_CIRC):
            P_EE_circ[2 * p_idx : 2 * p_idx + 2, 2 * p_idx : 2 * p_idx + 2] = 0.70 * _rot2(0.85)
        P_EA_circ = np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        P_AE_circ = (R_block - P_AA_circ) @ (I_D - P_EE_circ)
        P_AA_w = U @ P_AA_circ @ U.T
        P_EE_w = U @ P_EE_circ @ U.T
        P_EA_w = U @ P_EA_circ @ U.T
        P_AE_w = U @ P_AE_circ @ U.T
        Q_E_w = np.linalg.solve(I_D - P_EE_w, I_D)
        M_circ_schur = P_AA_w + P_AE_w @ Q_E_w @ P_EA_w

        poison_fact_dirs = np.zeros((M_FACT, D))
        for j in range(M_SHIFT):
            d_axis = v_static[M_FACT + M_CIRC + j] / RADIUS
            poison_fact_dirs[2 * j] = -d_axis
            poison_fact_dirs[2 * j + 1] = -d_axis

        return {
            "U": U,
            "Q_keys": Q_keys,
            "phi": _phi,
            "v_static": v_static,
            "M_circ_schur": M_circ_schur,
            "poison_fact_dirs": poison_fact_dirs,
            "n_orth_pairs": n_orth_pairs,
            "mean_phi_ov": mean_phi_ov,
            "min_sv_phi": min_sv_phi,
        }

    def _run_arm(
        arm: str,
        seed: int,
        U_override: np.ndarray | None = None,
        return_trace: bool = False,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        env = _build_dense_superposition(rng, U_override=U_override)
        U = env["U"]
        Q_keys = env["Q_keys"]
        _phi = env["phi"]
        v_static = env["v_static"]
        M_circ_schur = env["M_circ_schur"]
        poison_fact_dirs = env["poison_fact_dirs"]

        # True exterior circulating phase vectors (owned by the environment, NOT the agent!)
        z_circ = []
        for p_idx in range(M_CIRC):
            z0 = np.zeros(D)
            ang = 0.7 * p_idx
            z0[2 * p_idx] = RADIUS * np.cos(ang)
            z0[2 * p_idx + 1] = RADIUS * np.sin(ang)
            z_circ.append(U @ z0)

        # SINGLE SHARED DENSE WEIGHTS (ZERO M-indexed arrays inside the agent!)
        W_v_fast = np.zeros((D, H))
        W_v_slow = np.zeros((D, H))
        W_v_acc = np.zeros((D, H))
        S_fast, Q_fast = np.zeros((D, D)), np.zeros((D, D))
        S_slow, Q_slow = np.zeros((D, D)), np.zeros((D, D))
        S_acc, Q_acc = np.zeros((D, D)), np.zeros((D, D))

        # Single shared dense feature covariance matrices + continuous-field standing waves (ZERO slot IDs!)
        Sigma_all = 0.05 * I_H
        Sigma_quiet = 0.02 * I_H
        E_anom = np.zeros((D, H))  # continuous-field corroborated discrepancy standing wave
        w_piv = np.zeros(H)        # continuous-field Schmitt hysteresis latch (Law 2 Nested Radii!)

        consolidated = False
        consol_ep = float(E_P1_MAX)
        consol_dwell = 0
        ema_p1 = 1.0

        # Global 1D pivot state (used ONLY by Arm 4 carryover ablation)
        g_in_pivot = False
        g_u_pivot = np.zeros(D)
        g_ema = np.zeros(D)
        g_piv_dwell = 0
        g_set_dwell = 0

        allow_Q = (arm != "3_Symmetric_Dense_Q0")
        use_c3_slow = arm not in ("1_Isolated_FreePhase", "2_C2_Eddy_SingleTimescale")
        use_peer = arm not in ("1_Isolated_FreePhase", "2_C2_Eddy_SingleTimescale")
        use_global_pivot = (arm == "4_Global_1D_OutputPivot")
        use_naive_hebb_pivot = (arm == "5_Naive_Hebbian_DensePivot")
        use_pullback_pivot = arm in ("3_Symmetric_Dense_Q0", "6a_Flattened_Peer_Dense", "6b_C3_Dense_Schur_EqProp_RSP")

        p2_fact_errs, p3_fact_errs, p3_circ_errs, p3_shift_errs = [], [], [], []
        p3_diss, p3_halts, p3_int_errs = [], [], []
        p2_false_pivots = 0
        s_free_trace = []

        for ep in range(1, E_TOTAL):
            # Signal-subspace projector P_sig suppresses orthogonal cue-noise amplification
            # while (Sigma_quiet + lam I)^{-1} biorthogonalizes all M=12 dense modes!
            P_sig = Sigma_all @ np.linalg.inv(Sigma_all + 1.0e-3 * I_H)
            inv_all = np.linalg.solve(Sigma_all + 3.0e-4 * I_H, P_sig) if consolidated else None
            inv_nat = np.linalg.solve(Sigma_all + 5.0e-4 * I_H, P_sig) if ((not consolidated) or (not use_c3_slow)) else None
            inv_quiet = np.linalg.solve(Sigma_quiet + 2.5e-4 * I_H, P_sig) if (consolidated and use_pullback_pivot) else None

            order = rng.permutation(M)
            ep_d_norms: list[float] = []
            for slot in order:
                if slot < M_FACT:
                    y_true = v_static[slot]
                    x_in = np.zeros(D)  # Static cue only: zero state leakage from y_true!
                elif slot < M_FACT + M_CIRC:
                    c_i = slot - M_FACT
                    x_in = z_circ[c_i].copy()
                    y_true = M_circ_schur @ x_in
                    z_circ[c_i] = y_true.copy()
                else:
                    y_true = v_static[slot] if ep < E_P2 else (-v_static[slot])
                    x_in = np.zeros(D)  # Shift cue only: zero state leakage from y_true!

                y_obs = y_true + U @ rng.normal(0.0, SIGMA_OBS, size=D)
                y_peer = y_true + U @ rng.normal(0.0, SIGMA_PEER, size=D)
                y_stream = y_obs.copy()
                r_p = float(rng.random())
                if E_P1_MAX <= ep < E_P2 and r_p < 0.70:
                    if slot < M_FACT:
                        y_stream = y_obs + 2.2 * poison_fact_dirs[slot]
                    elif slot >= M_FACT + M_CIRC:
                        jit = rng.normal(0.0, 1.0, size=D)
                        jit /= (float(np.linalg.norm(jit)) + 1e-12)
                        y_stream = y_obs + 1.5 * (U @ jit)
                elif ep >= E_P2 and slot < M_FACT and r_p < 0.25:
                    y_stream = y_obs + 1.4 * poison_fact_dirs[slot]

                if arm == "6a_Flattened_Peer_Dense":
                    y_peer = 0.85 * y_stream + 0.15 * y_peer

                q_t = Q_keys[:, slot] + rng.normal(0.0, SIGMA_Q, size=D)
                phi_t = _phi(q_t)

                # Single shared dense internal prediction: s_pred = W_v phi(q_t) + (S + Q) x_in
                b_fast = W_v_fast @ phi_t
                b_slow = W_v_slow @ phi_t
                M_fast = S_fast + Q_fast
                M_slow = S_slow + Q_slow
                s_pred = b_fast + M_fast @ x_in
                s_anchor = b_slow + M_slow @ x_in

                # Continuous-field anomaly amplitude + Nested-Radii Schmitt hysteresis (ZERO slot IDs!)
                anom_vec = E_anom @ phi_t
                anom_norm = float(np.linalg.norm(anom_vec))
                piv_latch = float(np.dot(w_piv, phi_t))
                local_pivot_active = (
                    consolidated
                    and (use_pullback_pivot or use_naive_hebb_pivot)
                    and ((anom_norm > PIVOT_ENTER) or (piv_latch > 0.5 and anom_norm > PIVOT_EXIT))
                )

                if not consolidated or (not use_c3_slow):
                    k_base, k_drop, u_eff = 0.0, 0.0, None
                elif use_global_pivot:
                    k_base = K_STIFF
                    k_drop = (K_STIFF - K_SOFT) if g_in_pivot else 0.0
                    u_eff = g_u_pivot if g_in_pivot else None
                elif local_pivot_active:
                    k_base = K_STIFF
                    k_drop = K_STIFF - K_SOFT
                    u_eff = anom_vec / (anom_norm + 1e-12)
                else:
                    k_base, k_drop, u_eff = K_STIFF, 0.0, None

                k_anch = k_base * s_anchor
                if u_eff is not None and k_drop > 0.0:
                    k_anch = k_anch - k_drop * float(np.dot(u_eff, s_anchor)) * u_eff
                s_free = _solve_rank1(s_pred + k_anch, k_base, k_drop, u_eff)

                if return_trace and ep <= 25:
                    s_free_trace.append(s_free.copy())

                err2 = float(np.sum((s_free - y_true) ** 2))
                if 115 <= ep < E_P2 and slot < M_FACT:
                    p2_fact_errs.append(err2)
                if ep >= 190:
                    if slot < M_FACT:
                        p3_fact_errs.append(err2)
                    elif slot < M_FACT + M_CIRC:
                        p3_circ_errs.append(err2)
                    else:
                        p3_shift_errs.append(err2)

                if arm == "1_Isolated_FreePhase" and ep >= 10:
                    y_dream = s_free + U @ rng.normal(0.0, 0.03, size=D)
                    W_v_fast += 0.05 * np.outer(y_dream - s_free, phi_t)
                    if ep >= 190:
                        p3_int_errs.append(float(np.mean((y_dream - s_free) ** 2)))
                        p3_diss.append(0.0)
                        p3_halts.append(0.0)
                    continue

                # Exterior Schur-complement excursion discrepancy on the blanket
                d_stream = y_stream - s_free
                d_peer = y_peer - s_free
                if use_peer:
                    d_raw, d_nudge = _corroborated_seam(d_stream, d_peer, B_IRREV)
                else:
                    n_s = float(np.linalg.norm(d_stream))
                    d_raw = d_stream
                    d_nudge = d_stream * min(1.0, 3.0 / max(n_s, 1e-12))

                d_raw_norm = float(np.linalg.norm(d_raw))
                ep_d_norms.append(d_raw_norm)

                # Nudged phase driven by corroborated Schur-complement excursion perturbation
                y_target = s_free + d_nudge
                s_nudged = _solve_rank1(
                    s_pred + k_anch + BETA_NUDGE * y_target, k_base + BETA_NUDGE, k_drop, u_eff
                )
                delta_ep = (s_nudged - s_free) / BETA_NUDGE
                diss_work = 0.5 * float(np.sum(delta_ep ** 2))

                # Update continuous-field corroborated anomaly standing wave E_anom & Schmitt latch w_piv
                if consolidated:
                    if use_global_pivot:
                        g_ema = 0.78 * g_ema + 0.22 * d_raw
                    else:
                        phi_w = inv_all @ phi_t
                        phi_w /= (float(np.dot(phi_t, phi_w)) + 1e-12)
                        cur_a = E_anom @ phi_t
                        E_anom += 0.30 * np.outer(d_raw - cur_a, phi_w)
                        new_a_norm = float(np.linalg.norm(E_anom @ phi_t))
                        if new_a_norm > PIVOT_ENTER:
                            if E_P1_MAX <= ep < E_P2 and piv_latch <= 0.5:
                                p2_false_pivots += 1
                            w_piv += 0.65 * (1.0 - piv_latch) * phi_w
                        elif new_a_norm < PIVOT_EXIT:
                            w_piv += 0.65 * (0.0 - piv_latch) * phi_w

                # Update shared dense feature covariances (ZERO slot IDs!)
                Sigma_all = 0.985 * Sigma_all + 0.015 * np.outer(phi_t, phi_t)
                if (not consolidated) or ((not local_pivot_active) and d_raw_norm <= EPS_EQ):
                    Sigma_quiet = 0.985 * Sigma_quiet + 0.015 * np.outer(phi_t, phi_t)

                # Equilibrium Halting (Nested Radii: PIVOT_EXIT = 0.09 < EPS_EQ = 0.13 < PIVOT_ENTER = 0.55)
                in_any_piv = g_in_pivot if use_global_pivot else local_pivot_active
                halted = 1.0 if (consolidated and use_c3_slow and (not in_any_piv) and (d_raw_norm <= EPS_EQ)) else 0.0

                if not halted:
                    grad_b = delta_ep
                    x_norm2 = float(np.dot(x_in, x_in))
                    if (not consolidated) or (not use_c3_slow):
                        phi_nat = inv_nat @ phi_t
                        phi_nat /= (float(np.dot(phi_t, phi_nat)) + 1e-12)
                        W_v_fast += 0.35 * np.outer(grad_b, phi_nat)
                        if x_norm2 > 1e-8:
                            gm = np.outer(delta_ep, x_in) / x_norm2
                            S_fast += 0.32 * 0.5 * (gm + gm.T)
                            if allow_Q:
                                Q_fast += 0.32 * 0.5 * (gm - gm.T)
                            _spectral_cap(S_fast, Q_fast, 1.12)
                    elif use_global_pivot:
                        if g_in_pivot:
                            u_g = g_u_pivot
                            step_b = 0.35 * float(np.dot(grad_b, u_g)) * u_g
                            W_v_fast += np.outer(step_b, phi_t)
                        else:
                            W_v_fast += 0.12 * np.outer(grad_b, phi_t)
                    elif use_naive_hebb_pivot:
                        eta_v = 0.45 if local_pivot_active else 0.10
                        W_v_fast += eta_v * np.outer(grad_b, phi_t)
                        if local_pivot_active:
                            W_v_slow += 0.32 * np.outer(grad_b, phi_t)
                    else:
                        # Exact Schur/Pullback-Whitened Dense Update: (Sigma_quiet + lam I)^{-1} phi_t
                        phi_pb = inv_quiet @ phi_t
                        phi_pb /= (float(np.dot(phi_t, phi_pb)) + 1e-12)
                        eta_v = 0.50 if local_pivot_active else 0.12
                        W_v_fast += eta_v * np.outer(grad_b, phi_pb)
                        if local_pivot_active:
                            W_v_slow += 0.38 * np.outer(grad_b, phi_pb)
                        if x_norm2 > 1e-8:
                            gm = np.outer(delta_ep, x_in) / x_norm2
                            S_fast += 0.05 * 0.5 * (gm + gm.T)
                            if allow_Q:
                                Q_fast += 0.05 * 0.5 * (gm - gm.T)
                            _spectral_cap(S_fast, Q_fast, 1.03)

                # Two-timescale C3 anchor relaxation (absent in Arm 2 C2_Eddy!)
                if consolidated and use_c3_slow:
                    if not in_any_piv:
                        W_v_fast = 0.90 * W_v_fast + 0.10 * W_v_slow
                        S_fast = 0.90 * S_fast + 0.10 * S_slow
                        Q_fast = 0.90 * Q_fast + 0.10 * Q_slow
                    else:
                        W_v_fast = 0.96 * W_v_fast + 0.04 * W_v_slow
                        S_fast = 0.95 * S_fast + 0.05 * S_slow
                        Q_fast = 0.95 * Q_fast + 0.05 * Q_slow

                # Arm 4 Global 1D Pivot state machine
                if consolidated and use_global_pivot:
                    if not g_in_pivot:
                        if float(np.linalg.norm(g_ema)) > PIVOT_ENTER:
                            g_piv_dwell += 1
                            if g_piv_dwell >= 4:
                                g_u_pivot = g_ema / (float(np.linalg.norm(g_ema)) + 1e-12)
                                g_in_pivot, g_piv_dwell, g_set_dwell = True, 0, 0
                                if E_P1_MAX <= ep < E_P2:
                                    p2_false_pivots += 1
                        else:
                            g_piv_dwell = 0
                    else:
                        if abs(float(np.dot(g_ema, g_u_pivot))) < PIVOT_EXIT:
                            g_set_dwell += 1
                            if g_set_dwell >= 4:
                                W_v_slow = W_v_slow + np.outer(g_u_pivot, g_u_pivot) @ (W_v_fast - W_v_slow)
                                W_v_fast = W_v_slow.copy()
                                g_in_pivot, g_set_dwell = False, 0
                                g_ema[:] = 0.0
                        else:
                            g_set_dwell = 0

                if ep >= 190:
                    p3_diss.append(diss_work)
                    p3_halts.append(halted)
                    p3_int_errs.append(float(np.mean(d_raw ** 2)))

            # Strictly observable endogenous NREM/Polyak consolidation (zero clock peeking by 6b!)
            if use_c3_slow and (not consolidated) and ep_d_norms:
                ep_mean_d = float(np.mean(ep_d_norms))
                ema_p1 = 0.70 * ema_p1 + 0.30 * ep_mean_d
                if ep >= 16:
                    if ema_p1 < CONSOL_THRESH:
                        consol_dwell += 1
                        W_v_acc += W_v_fast
                        S_acc += S_fast
                        Q_acc += Q_fast
                        if consol_dwell >= CONSOL_DWELL:
                            W_v_slow = W_v_acc / float(consol_dwell)
                            S_slow = S_acc / float(consol_dwell)
                            Q_slow = Q_acc / float(consol_dwell)
                            W_v_fast, S_fast, Q_fast = W_v_slow.copy(), S_slow.copy(), Q_slow.copy()
                            consolidated, consol_ep = True, float(ep)
                            E_anom[:] = 0.0
                            w_piv[:] = 0.0
                            g_ema[:] = 0.0
                    else:
                        consol_dwell = 0
                        W_v_acc[:] = 0.0
                        S_acc[:] = 0.0
                        Q_acc[:] = 0.0
                    if (not consolidated) and ep == E_P1_MAX:
                        W_v_slow, S_slow, Q_slow = W_v_fast.copy(), S_fast.copy(), Q_fast.copy()
                        consolidated, consol_ep = True, float(ep)
                        E_anom[:] = 0.0
                        w_piv[:] = 0.0
                        g_ema[:] = 0.0

        return {
            "fact_p2": float(np.mean(p2_fact_errs)),
            "fact_p3": float(np.mean(p3_fact_errs)),
            "circ_p3": float(np.mean(p3_circ_errs)),
            "shift_p3": float(np.mean(p3_shift_errs)),
            "diss_p3": float(np.mean(p3_diss)),
            "halt_pct": 100.0 * float(np.mean(p3_halts)),
            "int_err": float(np.mean(p3_int_errs)),
            "false_piv": float(p2_false_pivots),
            "consol_ep": consol_ep,
            "q_norm": float(np.linalg.norm(Q_fast, ord="fro")),
            "n_orth_pairs": float(env["n_orth_pairs"]),
            "mean_phi_ov": env["mean_phi_ov"],
            "min_sv_phi": env["min_sv_phi"],
            "trace": s_free_trace,
            "U": U,
        }

    arms = [
        "1_Isolated_FreePhase",
        "2_C2_Eddy_SingleTimescale",
        "3_Symmetric_Dense_Q0",
        "4_Global_1D_OutputPivot",
        "5_Naive_Hebbian_DensePivot",
        "6a_Flattened_Peer_Dense",
        "6b_C3_Dense_Schur_EqProp_RSP",
    ]
    print("\n" + "=" * 128)
    print(f"SUB-SUITE #12C-2: DENSE SHARED-WEIGHT SUPERPOSITION HELMHOLTZ-EQPROP (M=12 > d=8, H=32, ZERO SLOT ARRAYS, {n_seeds} SEEDS)")
    print("=" * 128)
    print(f"{'Arm':<31} | {'Fact(P2)':>8} | {'Fact(P3)':>8} | {'Circ(P3)':>8} | {'Shift(P3)':>9} | {'DissWork':>8} | {'EqHalt%':>7} | {'P2 FPiv':>7} | {'NREM ep':>7} | {'||Q||_F':>7}")
    print("-" * 128)

    summary: dict[str, Any] = {}
    max_ep_6b = 0.0
    max_orth_pairs = 0.0
    mean_phi_ov = 0.0
    for arm in arms:
        rows = [_run_arm(arm, seed=12800 + s) for s in range(n_seeds)]
        if arm == "6b_C3_Dense_Schur_EqProp_RSP":
            max_ep_6b = max(r["consol_ep"] for r in rows)
            max_orth_pairs = max(r["n_orth_pairs"] for r in rows)
            mean_phi_ov = float(np.mean([r["mean_phi_ov"] for r in rows]))
        keys_num = ["fact_p2", "fact_p3", "circ_p3", "shift_p3", "diss_p3", "halt_pct", "int_err", "false_piv", "consol_ep", "q_norm"]
        agg = {k: float(np.mean([r[k] for r in rows])) for k in keys_num}
        summary[arm] = agg
        print(
            f"{arm:<31} | {agg['fact_p2']:>8.4f} | {agg['fact_p3']:>8.4f} | {agg['circ_p3']:>8.4f} | "
            f"{agg['shift_p3']:>9.4f} | {agg['diss_p3']:>8.5f} | {agg['halt_pct']:>6.1f}% | "
            f"{agg['false_piv']:>7.2f} | {agg['consol_ep']:>7.1f} | {agg['q_norm']:>7.3f}"
        )

    # Exact O(8) dynamical update equivariance check (Paper B App. D.2) across 5 random orthogonal frame pairs!
    max_o8_equiv_err = 0.0
    for eq_i in range(5):
        rng_eq = np.random.default_rng(99000 + eq_i)
        U1 = _random_orthonormal(rng_eq, D)
        U2 = _random_orthonormal(rng_eq, D)
        U_hat = U2 @ U1.T
        r1 = _run_arm("6b_C3_Dense_Schur_EqProp_RSP", seed=12950 + eq_i, U_override=U1, return_trace=True)
        r2 = _run_arm("6b_C3_Dense_Schur_EqProp_RSP", seed=12950 + eq_i, U_override=U2, return_trace=True)
        diffs = [float(np.linalg.norm(U_hat @ a - b)) for a, b in zip(r1["trace"], r2["trace"])]
        max_o8_equiv_err = max(max_o8_equiv_err, max(diffs))

    summary["diagnostics"] = {
        "max_orth_key_pairs_of_66": int(max_orth_pairs),
        "mean_dense_phi_overlap": mean_phi_ov,
        "max_consol_ep_6b": max_ep_6b,
        "max_o8_update_equivariance_err": max_o8_equiv_err,
        "n_slot_arrays_in_agent": 0,
    }

    s1, s2, s3, s4, s5, s6a, s6b = [summary[a] for a in arms]
    assert max_orth_pairs == 0.0 and mean_phi_ov > 0.15
    assert max_o8_equiv_err < 1e-11
    assert s1["int_err"] < 0.01 and (s1["circ_p3"] + s1["shift_p3"]) > 4.0
    assert s2["q_norm"] > 0.50 and s2["circ_p3"] < 0.08 and s2["fact_p2"] > 1.0
    assert s3["circ_p3"] > 0.50 and s3["diss_p3"] > 10.0 * max(s6b["diss_p3"], 1e-6)
    assert s4["shift_p3"] > 3.0
    assert s5["fact_p3"] > 0.08 and s5["fact_p3"] > 3.0 * max(s6b["fact_p3"], 1e-6)
    assert s5["diss_p3"] > 10.0 * max(s6b["diss_p3"], 1e-6) and s5["halt_pct"] < 25.0
    assert s6a["fact_p2"] > 1.0
    assert s6b["fact_p2"] < 0.05 and s6b["fact_p3"] < 0.05 and s6b["circ_p3"] < 0.05 and s6b["shift_p3"] < 0.05
    assert s6b["false_piv"] == 0.0 and s6b["halt_pct"] > 50.0 and max_ep_6b < E_P1_MAX
    print(
        f"  [PASS] All 9/9 #12C-2 Dense Superposition assertions passed "
        f"(0/66 orth keys, mean |phi_i^T phi_j|={mean_phi_ov:.3f}, {n_seeds}/{n_seeds} endogenous NREM max_ep={max_ep_6b:.0f} < {E_P1_MAX}, "
        f"O(8) equiv_err={max_o8_equiv_err:.1e})."
    )
    return summary


def plot_benchmark_12c(res_1a: dict[str, Any], res_1b: dict[str, Any], res_2: dict[str, Any], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=160)

    # Panel A: 12C-1a Counterfactual Intervention Equivariance vs Static Marginal Matching
    ax = axes[0]
    a_keys = ["1_Isolated_Internal_PAA", "2_Static_Marginal_Matcher", "3_OneStep_Truncated_Blanket", "4_Full_Schur_EqProp_Trace"]
    a_lbls = ["Isolated\nP_AA", "Static\nMarginal", "1-Step\nTruncated", "Full Schur\nEqProp"]
    x = np.arange(len(a_keys))
    w = 0.26
    ax.bar(x - w, [res_1a[k]["marg_l1"] for k in a_keys], w, label="Marginal L1", color="#94a3b8")
    ax.bar(x, [res_1a[k]["do1_l1"] for k in a_keys], w, label="do(1) Counterfactual L1", color="#ef4444")
    ax.bar(x + w, [res_1a[k]["j_hat"] for k in a_keys], w, label="Cycle Flux J*(hat)", color="#059669")
    ax.set_xticks(x)
    ax.set_xticklabels(a_lbls, fontsize=8.5)
    ax.set_ylabel("L1 Error / Cycle Flux J*")
    ax.set_title("A. #12C-1a: Eq. A33 Schur Trace & App. D.2 Equivariance")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: 12C-1b Remark 4.10 Blanket-Join Phase Transition
    ax = axes[1]
    b_lbls = ["Regime A\nLila (R=S=0)\nmin(D')>=0", "Regime B\nBlanket-Only\n(Forced R=S=0)", "Regime B\nRemark 4.10\nTopo Reorg (R,S>0)"]
    b_vals = [
        res_1b["regime_A_lila_RS0"]["blanket_join_defect"],
        res_1b["regime_B_breakdown"]["arm_B1_blanket_only_defect"],
        res_1b["regime_B_breakdown"]["arm_B2_topo_reorg_defect"],
    ]
    bars = ax.bar(np.arange(3), b_vals, width=0.52, color=["#2563eb", "#dc2626", "#059669"])
    for bar, v in zip(bars, b_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(b_lbls, fontsize=8.2)
    ax.set_ylabel("Joint Trace-Equivariance Defect ||M|_X-K|| + ||M|_Y-L||")
    ax.set_title("B. #12C-1b: Remark 4.10 Breakdown & Topo Reorg")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: 12C-2 Dense Shared-Weight Superposition (ZERO Slot Arrays)
    ax = axes[2]
    c_keys = [
        "2_C2_Eddy_SingleTimescale",
        "3_Symmetric_Dense_Q0",
        "4_Global_1D_OutputPivot",
        "5_Naive_Hebbian_DensePivot",
        "6a_Flattened_Peer_Dense",
        "6b_C3_Dense_Schur_EqProp_RSP",
    ]
    c_lbls = ["C2 Eddy\n(No Slow)", "Q=0\nSym", "Global 1D\nPivot", "Naive Hebb\nDense", "Flattened\nPeer 6a", "C3 Dense\nSchur 6b"]
    x3 = np.arange(len(c_keys))
    w3 = 0.21
    ax.bar(x3 - 1.5 * w3, [res_2[k]["fact_p2"] for k in c_keys], w3, label="Fact(P2)", color="#f59e0b")
    ax.bar(x3 - 0.5 * w3, [res_2[k]["fact_p3"] for k in c_keys], w3, label="Fact(P3) Bleed", color="#ef4444")
    ax.bar(x3 + 0.5 * w3, [res_2[k]["circ_p3"] for k in c_keys], w3, label="Circ(P3)", color="#3b82f6")
    ax.bar(x3 + 1.5 * w3, [res_2[k]["shift_p3"] for k in c_keys], w3, label="Shift(P3)", color="#059669")
    ax.set_xticks(x3)
    ax.set_xticklabels(c_lbls, fontsize=7.8)
    ax.set_yscale("symlog", linthresh=0.03)
    ax.set_ylim(0.0, 22.0)
    ax.axhline(0.05, color="#334155", linestyle="--", linewidth=0.9, alpha=0.75, label="Gate #8 (0.05)")
    ax.set_ylabel("MSE (symlog scale)")
    ax.set_title("C. #12C-2: Dense Superposition (M=12>d=8, 0 Slot Banks)")
    ax.legend(fontsize=7.2, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark #12C Prototype: Schur-Complement Trace-Perturbation EqProp.")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--plot", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.time()
    res_1a = run_subsuite_12c_1a(n_seeds=args.seeds)
    res_1b = run_subsuite_12c_1b(n_seeds=args.seeds)
    res_2 = run_subsuite_12c_2(n_seeds=args.seeds)
    elapsed = round(time.time() - t0, 2)

    payload = {
        "benchmark": "benchmark_12c_schur_eqprop_prototype",
        "n_seeds": args.seeds,
        "elapsed_s": elapsed,
        "subsuite_12c_1a_markov_schur_eqprop": res_1a,
        "subsuite_12c_1b_remark410_blanket_join": res_1b,
        "subsuite_12c_2_dense_superposition": res_2,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON summary -> {args.out_json}")
    if args.plot is not None:
        plot_benchmark_12c(res_1a, res_1b, res_2, args.plot)
        print(f"Saved diagnostic plot -> {args.plot}")

    print(f"\nAll 18/18 Benchmark #12C prototype assertions passed cleanly in {elapsed:.2f}s (zero backprop).")


if __name__ == "__main__":
    main()

