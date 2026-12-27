#!/usr/bin/env python3
"""
Benchmark Family #12C v2: Closed-Loop Local Tighteners, Three-Tier Corrupted-Peer
Stress Suite (#12C-2b), & Jointly Plastic Co-Transforming Encoder (#12C-3)
=================================================================================
Implements the refined OpenRecurse Benchmark #12C v2 preregistered specification
building on benchmarks/benchmark_12c_schur_eqprop_prototype.py (18/18 passing):

  1. Realism Tighteners (Applied Globally to 12C-2 v2):
     - Truly Closed-Loop Circulating Orbits: single shared dense associative
       working-memory trace X_mem in R^{D x H} storing the agent's own
       corroborated nudged blanket state s_mem = (s_free + beta_mem y_target)/(1+beta_mem),
       gated continuously by a single zero-slot kinetic-fraction field g_dyn in R^H
       (gamma_rec in [0, 1]), driving the Helmholtz potential-vs-kinetic split
       s_pred = (1 - gamma_rec) b_fast + (S_fast + Q_fast)(gamma_rec X_mem phi_t)
       with per-singular-value passive contraction (sigma_i(S+Q) <= 1.00).
       Zero ground-truth z_circ fed to the agent, zero m in Circ branching,
       and n_slot_arrays_in_agent == 0.
     - Bounded-Ridge 2-Step O(H^2) Sherman-Morrison Precision Updates: replaces
       all per-epoch np.linalg.inv/solve calls inside the agent with strictly
       O(H^2) local rank-1 updates (cyclic coordinate ridge-anchor + data rank-1)
       tracking (Sigma_EMA + lam I_H)^{-1} without exponential nullspace blowup,
       verified against exact batch-inverse comparator (6b_ClosedLoop_BatchInv).

  2. Sub-Suite #12C-2b — Three-Tier 6c_Corrupted_Peer Stress Suite (30 seeds):
     - 6c-1_Flaky_Peer (35% independent peer corruption: fixed bias + random sphere)
     - 6c-1b_SingleFlaky_40pct (matched 40% single-peer baseline for 6c-2)
     - 6c-2_Quorum_2of3 (70% stream + 40% Y1 + 40% Y2; coordinate-free, ID-free
       symmetric closest-pair 2-of-3 quorum operator, exact O(8) equivariant)
     - 6c-3_Unanimous_Collusion (Honest Boundary Proof of Stage-8A Non-Executable
       Adjudication Wall: expected break Fact(P2) > 1.0 & P2 FPiv > 5.0)

  3. Sub-Suite #12C-3 — Jointly Plastic Co-Transforming Encoder & Bottleneck (H < M):
     - 7a_Naive_Plastic_Encoder (H=32, un-gated local EqProp without co-transforming
       W_v_slow or Lambda_quiet -> expected break via lens drift)
     - 7b_CoTransform_Plastic_Encoder (H=32, two-timescale (W_enc_fast, W_enc_slow)
       + Paper B Step 80 endogenous internal commutation transport W_v_cotrans;
       verified for BOTH total AND post-consolidation ||Delta W_enc||_F > 0.05)
     - 7c_Bottleneck_Superposition (H=10 < M=12, empirical capacity frontier,
       zero goalpost shifting)
     - 7c_ref_Frozen_Bottleneck (H=10 < M=12, frozen random encoder diagnostic)

Strict Invariants:
  - 0 backpropagation (strictly local contrastive EqProp + unit-norm Jacobian)
  - 0 M-indexed slot arrays inside the agent (n_slot_arrays_in_agent == 0)
  - 0 phase-clock peeking (strictly observable endogenous NREM/Polyak consolidation)
  - Exact O(8) dynamical update equivariance (< 1e-11)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np


# ==============================================================================
# Core Constants & Shared Coordinate-Free Helpers (Zero Backprop, Pure NumPy)
# ==============================================================================

D = 8
M_FACT, M_CIRC, M_SHIFT = 6, 3, 3
M = M_FACT + M_CIRC + M_SHIFT  # 12 > D=8
RADIUS, OMEGA = 1.5, 0.55
E_P1_MAX, E_P2, E_TOTAL = 100, 145, 220
SIGMA_Q, SIGMA_OBS, SIGMA_PEER = 0.02, 0.02, 0.05
BETA_NUDGE, BETA_MEM, B_IRREV = 0.60, 1.50, 1.45
K_STIFF, K_SOFT = 4.5, 0.15
CONSOL_THRESH, CONSOL_DWELL = 0.15, 18
PIVOT_ENTER, PIVOT_EXIT = 0.55, 0.09
EPS_EQ = 0.13
EMA_ALPHA = 0.015
LAM_SIG = 1.0e-3
LAM_ALL = 3.5e-4
LAM_QUIET = 2.5e-4
I_D = np.eye(D)


def _norm1d(v: np.ndarray) -> float:
    return math.sqrt(float(v @ v))


def _norm2d(A: np.ndarray) -> float:
    return math.sqrt(float(np.einsum("ij,ij->", A, A)))


def _random_orthonormal(rng: np.random.Generator, d: int) -> np.ndarray:
    A = rng.normal(0.0, 1.0, size=(d, d))
    Q, R = np.linalg.qr(A)
    Q *= np.sign(np.diag(R))
    return Q


def _rot2(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _corroborated_seam(d_stream: np.ndarray, d_peer: np.ndarray, b_irrev: float) -> tuple[np.ndarray, np.ndarray]:
    """O(d)-equivariant corroborated discrepancy between untrusted stream and blind peer Y."""
    n_peer = _norm1d(d_peer)
    if n_peer < 1e-12:
        z = np.zeros_like(d_stream)
        return z, z
    u_peer = d_peer / n_peer
    proj = float(d_stream @ u_peer)
    if proj <= 0.0:
        z = np.zeros_like(d_stream)
        return z, z
    mag_raw = proj if proj < n_peer else n_peer
    mag_esc = mag_raw if mag_raw < b_irrev else b_irrev
    return mag_raw * u_peer, mag_esc * u_peer


def _quorum_2of3_seam(
    d0: np.ndarray, d1: np.ndarray, d2: np.ndarray, b_irrev: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Coordinate-free, ID-free symmetric closest-pair 2-of-3 quorum operator.
    Treats (d_stream, d_Y1, d_Y2) identically with zero privileged source IDs
    and preserves exact O(d) equivariance.
    """
    diff01 = d0 - d1
    diff02 = d0 - d2
    diff12 = d1 - d2
    dist01 = float(diff01 @ diff01)
    dist02 = float(diff02 @ diff02)
    dist12 = float(diff12 @ diff12)
    if dist01 <= dist02 and dist01 <= dist12:
        da, db = d0, d1
    elif dist02 <= dist12:
        da, db = d0, d2
    else:
        da, db = d1, d2

    s_vec = da + db
    n_s = _norm1d(s_vec)
    if n_s < 1e-12:
        z = np.zeros_like(d0)
        return z, z
    u_mid = s_vec / n_s
    proj_a = float(da @ u_mid)
    proj_b = float(db @ u_mid)
    proj_min = proj_a if proj_a < proj_b else proj_b
    if proj_min <= 0.0:
        z = np.zeros_like(d0)
        return z, z
    d_perp = math.sqrt(min(dist01, dist02, dist12))
    r_ab = 0.5 * (_norm1d(da) + _norm1d(db))
    excess_perp = d_perp - 0.12
    if excess_perp > 0.0:
        coh = 1.0 - excess_perp / (0.65 * r_ab + 1e-12)
        if coh <= 0.0:
            z = np.zeros_like(d0)
            return z, z
        proj_min *= coh
    mag_esc = proj_min if proj_min < b_irrev else b_irrev
    return proj_min * u_mid, mag_esc * u_mid


def _solve_rank1(rhs: np.ndarray, k_base: float, k_drop: float, u: np.ndarray | None) -> np.ndarray:
    a = 1.0 + k_base
    if u is None or k_drop <= 0.0:
        return rhs / a
    return (rhs / a) + (k_drop / (a * (a - k_drop))) * float(u @ rhs) * u


def _sv_passive_cap(S: np.ndarray, Q: np.ndarray, max_sv: float) -> None:
    """
    Coordinate-free, exact O(D)-equivariant per-singular-value passive contraction
    clamping only singular values > max_sv without crushing smaller orthogonal planes.
    Cost is O(D^3) with fixed D=8 (independent of H and M).
    """
    M_op = S + Q
    if float(np.einsum("ij,ij->", M_op, M_op)) <= max_sv * max_sv:
        return
    U_m, sv, Vt_m = np.linalg.svd(M_op, full_matrices=False)
    if float(sv[0]) <= max_sv:
        return
    sv_c = np.minimum(sv, max_sv)
    M_new = (U_m * sv_c[None, :]) @ Vt_m
    S[:] = 0.5 * (M_new + M_new.T)
    Q[:] = 0.5 * (M_new - M_new.T)


def _sm_bounded_ridge_update(
    Lam: np.ndarray,
    phi: np.ndarray,
    alpha: float,
    lam: float,
    tick: int,
    r_step: int = 2,
) -> None:
    """
    Exact Bounded-Ridge 2-Step O(H^2) Sherman-Morrison precision update tracking
    (Sigma_EMA + lam I_H)^{-1} where Sigma_{t+1} = (1-alpha) Sigma_t + alpha phi phi^T.

    Fixes the exponential (1-alpha)^{-T} nullspace blowup when rank(Sigma) = M < H:
      1. Cyclic coordinate ridge-anchor rank-1 step(s) along r_step basis axes e_k
         (weight c_r = alpha * lam * (H / r_step), exact cycle mean = alpha * lam * I_H).
      2. Data rank-1 observation step along phi (weight alpha).
    Zero matrix inversions; strictly O(H^2) per tick; invariant to output O(8) rotations.
    """
    H = phi.shape[0]
    inv_oma = 1.0 / (1.0 - alpha)
    Lam *= inv_oma
    c_r = alpha * lam * (float(H) / float(r_step))
    base_k = (tick * r_step) % H
    for r in range(r_step):
        k = (base_k + r) % H
        col = Lam[:, k].copy()
        scale_r = c_r / (1.0 + c_r * float(col[k]))
        Lam -= (scale_r * col)[:, None] * col[None, :]
    v = Lam @ phi
    scale_d = alpha / (1.0 + alpha * float(phi @ v))
    Lam -= (scale_d * v)[:, None] * v[None, :]
    if (tick & 31) == 0:
        Lam[:] = 0.5 * (Lam + Lam.T)


def _encode_field(W_enc: np.ndarray, b_enc: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Forward smooth dense continuous-field encoder: phi = z / ||z||_2 with z = cos(1.35 W q + b) + 0.35."""
    u = 1.35 * (W_enc @ q) + b_enc
    z = np.cos(u) + 0.35
    r = _norm1d(z) + 1e-12
    return z / r, u, r


# ==============================================================================
# Environment Builder (Paired Across All Arms Per Seed)
# ==============================================================================

def _build_environment(rng: np.random.Generator, H: int, U_override: np.ndarray | None = None) -> dict[str, Any]:
    U_draw = _random_orthonormal(rng, D)
    U = U_draw if U_override is None else U_override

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

    W_enc_0 = rng.normal(0.0, 1.0, size=(H, D)) @ U_k.T
    b_enc_0 = rng.uniform(0.0, 2.0 * math.pi, size=H)

    Phi_clean = np.column_stack([_encode_field(W_enc_0, b_enc_0, Q_keys[:, m])[0] for m in range(M)])
    G_phi = np.abs(Phi_clean.T @ Phi_clean)
    np.fill_diagonal(G_phi, 0.0)
    mean_phi_ov = float(np.mean(G_phi[np.triu_indices(M, k=1)]))
    min_sv_phi = float(np.min(np.linalg.svd(Phi_clean, compute_uv=False)))

    v_static = np.zeros((M, D))
    c_ov = 0.45
    s_ov = math.sqrt(1.0 - c_ov * c_ov)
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

    b1_raw = rng.normal(0.0, 1.0, size=D)
    b1_raw /= _norm1d(b1_raw) + 1e-12
    b2_raw = rng.normal(0.0, 1.0, size=D)
    b2_raw /= _norm1d(b2_raw) + 1e-12

    return {
        "U": U,
        "Q_keys": Q_keys,
        "W_enc_0": W_enc_0,
        "b_enc_0": b_enc_0,
        "v_static": v_static,
        "M_circ_schur": M_circ_schur,
        "poison_fact_dirs": poison_fact_dirs,
        "flaky_bias_1": U @ b1_raw,
        "flaky_bias_2": U @ b2_raw,
        "n_orth_pairs": n_orth_pairs,
        "mean_phi_ov": mean_phi_ov,
        "min_sv_phi": min_sv_phi,
    }


# ==============================================================================
# Unified Benchmark #12C v2 Runner (Closed-Loop, Online SM, Corrupted Peers,
#                                   Plastic Co-Transforming Encoder)
# ==============================================================================

def _run_arm(
    arm: str,
    seed: int,
    H: int = 32,
    U_override: np.ndarray | None = None,
    return_trace: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    env = _build_environment(rng, H=H, U_override=U_override)
    U = env["U"]
    Q_keys = env["Q_keys"]
    v_static = env["v_static"]
    M_circ_schur = env["M_circ_schur"]
    poison_fact_dirs = env["poison_fact_dirs"]
    flaky_bias_1 = env["flaky_bias_1"]
    flaky_bias_2 = env["flaky_bias_2"]
    I_H = np.eye(H)

    # True exterior circulating phase vectors (owned strictly by environment, NEVER handed to agent!)
    z_circ = []
    for p_idx in range(M_CIRC):
        z0 = np.zeros(D)
        ang = 0.7 * p_idx
        z0[2 * p_idx] = RADIUS * math.cos(ang)
        z0[2 * p_idx + 1] = RADIUS * math.sin(ang)
        z_circ.append(U @ z0)

    # Arm configuration flags
    allow_Q = (arm != "3_Symmetric_Dense_Q0")
    use_c3_slow = arm not in ("1_Isolated_FreePhase", "2_C2_Eddy_SingleTimescale")
    use_peer = arm not in ("1_Isolated_FreePhase", "2_C2_Eddy_SingleTimescale")
    use_global_pivot = (arm == "4_Global_1D_OutputPivot")
    use_naive_hebb_pivot = (arm == "5_Naive_Hebbian_DensePivot")
    use_pullback_pivot = arm not in (
        "1_Isolated_FreePhase",
        "2_C2_Eddy_SingleTimescale",
        "4_Global_1D_OutputPivot",
        "5_Naive_Hebbian_DensePivot",
    )
    use_batch_inv = (arm == "6b_ClosedLoop_BatchInv")
    use_quorum = (arm == "6c-2_Quorum_2of3")
    is_naive_plastic = (arm == "7a_Naive_Plastic_Encoder")
    is_cotrans_plastic = arm in ("7b_CoTransform_Plastic_Encoder", "7c_Bottleneck_Superposition")
    is_plastic = is_naive_plastic or is_cotrans_plastic

    # Encoder weights (ZERO slot arrays)
    W_enc_init = env["W_enc_0"].copy()
    W_enc_fast = W_enc_init.copy()
    W_enc_slow = W_enc_init.copy()
    W_enc_acc = np.zeros_like(W_enc_init)
    W_enc_consol = W_enc_init.copy()  # passive metric snapshot only
    b_enc = env["b_enc_0"].copy()

    # SINGLE SHARED DENSE WEIGHTS & CLOSED-LOOP CONTINUOUS FIELDS (ZERO M-indexed arrays!)
    W_v_fast = np.zeros((D, H))
    W_v_slow = np.zeros((D, H))
    W_v_cotrans = np.zeros((D, H))
    W_v_acc = np.zeros((D, H))
    S_fast, Q_fast = np.zeros((D, D)), np.zeros((D, D))
    S_slow, Q_slow = np.zeros((D, D)), np.zeros((D, D))
    S_acc, Q_acc = np.zeros((D, D)), np.zeros((D, D))
    X_mem = np.zeros((D, H))           # continuous-field associative working-memory trace
    g_dyn = np.zeros(H)                # continuous-field kinetic-fraction gate (0 slot arrays!)
    g_dyn_slow = np.zeros(H)
    g_dyn_cotrans = np.zeros(H)
    g_dyn_acc = np.zeros(H)

    # Shared dense feature covariances & online O(H^2) bounded-ridge Sherman-Morrison precisions
    Sigma_all = 0.05 * I_H
    Sigma_quiet = 0.02 * I_H
    Lam_sig = (1.0 / (0.05 + LAM_SIG)) * I_H
    Lam_all = (1.0 / (0.05 + LAM_ALL)) * I_H
    Lam_quiet = (1.0 / (0.02 + LAM_QUIET)) * I_H

    # Slow-lens covariance/precision copies (updated ONLY when W_enc_fast diverges from W_enc_slow)
    Sigma_all_slow = Sigma_all.copy()
    Sigma_quiet_slow = Sigma_quiet.copy()
    Lam_sig_slow = Lam_sig.copy()
    Lam_quiet_slow = Lam_quiet.copy()

    E_anom = np.zeros((D, H))
    w_piv = np.zeros(H)

    consolidated = False
    consol_ep = float(E_P1_MAX)
    consol_dwell = 0
    ema_p1 = 1.0
    a_tick = 0
    q_tick = 0
    a_tick_slow = 0
    q_tick_slow = 0

    ema_comm = 0.0
    comm_dwell = 0
    n_step80_commits = 0
    lens_diverged = False

    # Arm 4 Global 1D pivot state
    g_in_pivot = False
    g_u_pivot = np.zeros(D)
    g_ema = np.zeros(D)
    g_piv_dwell = 0
    g_set_dwell = 0

    p2_fact_errs: list[float] = []
    p3_fact_errs: list[float] = []
    p3_circ_errs: list[float] = []
    p3_shift_errs: list[float] = []
    p3_diss: list[float] = []
    p3_halts: list[float] = []
    p3_int_errs: list[float] = []
    p2_false_pivots = 0
    max_lam_norm = 0.0
    s_free_trace: list[np.ndarray] = []

    one_m_a = 1.0 - EMA_ALPHA

    for ep in range(1, E_TOTAL):
        if use_batch_inv:
            P_sig_batch = Sigma_all @ np.linalg.inv(Sigma_all + LAM_SIG * I_H)
            inv_all_batch = np.linalg.solve(Sigma_all + LAM_ALL * I_H, P_sig_batch)
            inv_quiet_batch = np.linalg.solve(Sigma_quiet + LAM_QUIET * I_H, P_sig_batch)

        order = rng.permutation(M)
        ep_d_norms: list[float] = []

        for slot in order:
            # --- 1. Environment truth & paired random draws ---
            if slot < M_FACT:
                y_true = v_static[slot]
            elif slot < M_FACT + M_CIRC:
                c_i = slot - M_FACT
                y_true = M_circ_schur @ z_circ[c_i]
                z_circ[c_i] = y_true.copy()
            else:
                y_true = v_static[slot] if ep < E_P2 else (-v_static[slot])

            y_obs = y_true + U @ rng.normal(0.0, SIGMA_OBS, size=D)
            y_peer_1 = y_true + U @ rng.normal(0.0, SIGMA_PEER, size=D)
            y_peer_2 = y_true + U @ rng.normal(0.0, SIGMA_PEER, size=D)
            y_stream = y_obs.copy()

            r_p = float(rng.random())
            jit_stream = rng.normal(0.0, 1.0, size=D)
            jit_stream /= _norm1d(jit_stream) + 1e-12
            r_f1 = float(rng.random())
            jit_f1 = rng.normal(0.0, 1.0, size=D)
            jit_f1 /= _norm1d(jit_f1) + 1e-12
            r_f2 = float(rng.random())
            jit_f2 = rng.normal(0.0, 1.0, size=D)
            jit_f2 /= _norm1d(jit_f2) + 1e-12

            if E_P1_MAX <= ep < E_P2 and r_p < 0.70:
                if slot < M_FACT:
                    y_stream = y_obs + 2.2 * poison_fact_dirs[slot]
                elif slot >= M_FACT + M_CIRC:
                    y_stream = y_obs + 1.5 * (U @ jit_stream)
            elif ep >= E_P2 and slot < M_FACT and r_p < 0.25:
                y_stream = y_obs + 1.4 * poison_fact_dirs[slot]

            if arm == "6a_Flattened_Peer_Dense":
                y_peer_1 = 0.85 * y_stream + 0.15 * y_peer_1
            elif E_P1_MAX <= ep < E_P2:
                if arm == "6c-1_Flaky_Peer" and r_f1 < 0.35:
                    y_peer_1 = y_peer_1 + (0.5 * RADIUS) * flaky_bias_1 + (1.8 * RADIUS) * (U @ jit_f1)
                elif arm == "6c-1b_SingleFlaky_40pct" and r_f1 < 0.40:
                    y_peer_1 = y_peer_1 + (0.5 * RADIUS) * flaky_bias_1 + (1.8 * RADIUS) * (U @ jit_f1)
                elif arm == "6c-2_Quorum_2of3":
                    if r_f1 < 0.40:
                        y_peer_1 = y_peer_1 + (0.5 * RADIUS) * flaky_bias_1 + (1.8 * RADIUS) * (U @ jit_f1)
                    if r_f2 < 0.40:
                        y_peer_2 = y_peer_2 + (0.5 * RADIUS) * flaky_bias_2 + (1.8 * RADIUS) * (U @ jit_f2)
                elif arm == "6c-3_Unanimous_Collusion" and slot < M_FACT and r_p < 0.70:
                    y_peer_1 = y_peer_1 + 2.2 * poison_fact_dirs[slot]

            # --- 2. Forward Continuous Field & Closed-Loop Working-Memory Read ---
            q_t = Q_keys[:, slot] + rng.normal(0.0, SIGMA_Q, size=D)
            phi_t, u_t, r_t = _encode_field(W_enc_fast, b_enc, q_t)
            if is_cotrans_plastic and consolidated and lens_diverged:
                phi_slow, _, _ = _encode_field(W_enc_slow, b_enc, q_t)
            else:
                phi_slow = phi_t

            # Continuous-field kinetic-fraction gate gamma_rec in [0, 1] (ZERO slot IDs, exact O(8) invariant!)
            if is_cotrans_plastic and consolidated and lens_diverged:
                g_val = float(g_dyn_slow @ phi_slow)
            else:
                g_val = float((g_dyn_slow if consolidated else g_dyn) @ phi_t)
            gamma_rec = 0.0 if g_val <= 0.05 else (1.0 if g_val >= 0.17 else (g_val - 0.05) / 0.12)
            one_m_g = 1.0 - gamma_rec

            # Closed-loop recurrent state read strictly from agent's own X_mem!
            x_prev = X_mem @ phi_t
            x_in = gamma_rec * x_prev

            b_fast = W_v_fast @ phi_t
            b_slow = W_v_slow @ phi_slow
            s_pred = one_m_g * b_fast + (S_fast + Q_fast) @ x_in
            s_anchor = one_m_g * b_slow + (S_slow + Q_slow) @ x_in

            # Continuous-field anomaly standing wave + Schmitt hysteresis
            anom_vec = E_anom @ phi_t
            anom_norm = _norm1d(anom_vec)
            piv_latch = float(w_piv @ phi_t)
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
                k_anch = k_anch - k_drop * float(u_eff @ s_anchor) * u_eff
            s_free = _solve_rank1(s_pred + k_anch, k_base, k_drop, u_eff)

            if return_trace and ep <= 25:
                s_free_trace.append(s_free.copy())

            diff_true = s_free - y_true
            err2 = float(diff_true @ diff_true)
            if 115 <= ep < E_P2 and slot < M_FACT:
                p2_fact_errs.append(err2)
            if ep >= 190:
                if slot < M_FACT:
                    p3_fact_errs.append(err2)
                elif slot < M_FACT + M_CIRC:
                    p3_circ_errs.append(err2)
                else:
                    p3_shift_errs.append(err2)

            # Online O(H^2) precision matvecs
            if use_batch_inv:
                phi_w = inv_all_batch @ phi_t
                phi_pb = inv_quiet_batch @ phi_t
            else:
                p_sig_phi = Sigma_all @ (Lam_sig @ phi_t)
                phi_w = Lam_all @ p_sig_phi
                phi_pb = Lam_quiet @ p_sig_phi

            phi_w = phi_w / (float(phi_t @ phi_w) + 1e-12)
            phi_pb = phi_pb / (float(phi_t @ phi_pb) + 1e-12)

            # Isolated Free-Phase Arm 1 (self-dreaming, zero exterior blanket excursion)
            if arm == "1_Isolated_FreePhase" and ep >= 10:
                y_dream = s_free + U @ rng.normal(0.0, 0.03, size=D)
                W_v_fast += (0.05 * (y_dream - s_free))[:, None] * phi_t[None, :]
                X_mem += (y_dream - x_prev)[:, None] * phi_w[None, :]
                Sigma_all *= one_m_a
                Sigma_all += (EMA_ALPHA * phi_t)[:, None] * phi_t[None, :]
                a_tick += 1
                _sm_bounded_ridge_update(Lam_sig, phi_t, EMA_ALPHA, LAM_SIG, a_tick)
                _sm_bounded_ridge_update(Lam_all, phi_t, EMA_ALPHA, LAM_ALL, a_tick)
                if ep >= 190:
                    dd = y_dream - s_free
                    p3_int_errs.append(float(dd @ dd) / float(D))
                    p3_diss.append(0.0)
                    p3_halts.append(0.0)
                continue

            # --- 3. Exterior Blanket Seam & Nudged EqProp Phase ---
            d_stream = y_stream - s_free
            d_peer_1 = y_peer_1 - s_free
            if use_quorum:
                d_peer_2 = y_peer_2 - s_free
                d_raw, d_nudge = _quorum_2of3_seam(d_stream, d_peer_1, d_peer_2, B_IRREV)
            elif use_peer:
                d_raw, d_nudge = _corroborated_seam(d_stream, d_peer_1, B_IRREV)
            else:
                n_s = _norm1d(d_stream)
                d_raw = d_stream
                d_nudge = d_stream * (1.0 if n_s <= 3.0 else 3.0 / n_s)

            d_raw_norm = _norm1d(d_raw)
            ep_d_norms.append(d_raw_norm)

            y_target = s_free + d_nudge
            s_nudged = _solve_rank1(
                s_pred + k_anch + BETA_NUDGE * y_target, k_base + BETA_NUDGE, k_drop, u_eff
            )
            delta_ep = (s_nudged - s_free) / BETA_NUDGE
            diss_work = 0.5 * float(delta_ep @ delta_ep)

            # Corroborated sensory-blanket nudged state written strictly into continuous-field X_mem
            s_mem = (s_free + BETA_MEM * y_target) / (1.0 + BETA_MEM)
            if not consolidated:
                ds_m = s_mem - x_prev
                kappa = min(float(ds_m @ ds_m) / (float(s_mem @ s_mem) + 0.15), 0.40)
                if ep >= 2 and d_raw_norm < 1.65:
                    g_dyn += (0.25 * (kappa - float(g_dyn @ phi_t))) * phi_w
                X_mem += (s_mem - x_prev)[:, None] * phi_w[None, :]
            else:
                X_mem += (gamma_rec * s_mem - x_prev)[:, None] * phi_w[None, :]

            # Update continuous-field anomaly standing wave & Schmitt latch
            if consolidated:
                if use_global_pivot:
                    g_ema = 0.78 * g_ema + 0.22 * d_raw
                else:
                    E_anom += (0.22 * (d_raw - anom_vec))[:, None] * phi_w[None, :]
                    new_a_norm = _norm1d(E_anom @ phi_t)
                    if new_a_norm > PIVOT_ENTER:
                        if E_P1_MAX <= ep < E_P2 and piv_latch <= 0.5:
                            p2_false_pivots += 1
                        w_piv += (0.65 * (1.0 - piv_latch)) * phi_w
                    elif new_a_norm < PIVOT_EXIT:
                        w_piv += (0.65 * (0.0 - piv_latch)) * phi_w

            # Update shared dense feature covariances & online O(H^2) bounded-ridge precisions
            Sigma_all *= one_m_a
            Sigma_all += (EMA_ALPHA * phi_t)[:, None] * phi_t[None, :]
            a_tick += 1
            if not use_batch_inv:
                _sm_bounded_ridge_update(Lam_sig, phi_t, EMA_ALPHA, LAM_SIG, a_tick)
                _sm_bounded_ridge_update(Lam_all, phi_t, EMA_ALPHA, LAM_ALL, a_tick)

            is_quiet_tick = (not consolidated) or (
                (not is_naive_plastic) and (not local_pivot_active) and d_raw_norm <= EPS_EQ
            )
            if is_quiet_tick:
                Sigma_quiet *= one_m_a
                Sigma_quiet += (EMA_ALPHA * phi_t)[:, None] * phi_t[None, :]
                q_tick += 1
                if not use_batch_inv:
                    _sm_bounded_ridge_update(Lam_quiet, phi_t, EMA_ALPHA, LAM_QUIET, q_tick)
                    if (q_tick & 63) == 0:
                        m_val = float(np.max(np.abs(Lam_quiet)))
                        if m_val > max_lam_norm:
                            max_lam_norm = m_val

            # Maintain slow-lens O(H^2) precisions ONLY when W_enc_fast has diverged from W_enc_slow
            if is_cotrans_plastic and consolidated and lens_diverged:
                p_sig_slow = Sigma_all_slow @ (Lam_sig_slow @ phi_slow)
                phi_pb_slow = Lam_quiet_slow @ p_sig_slow
                phi_pb_slow = phi_pb_slow / (float(phi_slow @ phi_pb_slow) + 1e-12)
                Sigma_all_slow *= one_m_a
                Sigma_all_slow += (EMA_ALPHA * phi_slow)[:, None] * phi_slow[None, :]
                a_tick_slow += 1
                _sm_bounded_ridge_update(Lam_sig_slow, phi_slow, EMA_ALPHA, LAM_SIG, a_tick_slow)
                if is_quiet_tick:
                    Sigma_quiet_slow *= one_m_a
                    Sigma_quiet_slow += (EMA_ALPHA * phi_slow)[:, None] * phi_slow[None, :]
                    q_tick_slow += 1
                    _sm_bounded_ridge_update(Lam_quiet_slow, phi_slow, EMA_ALPHA, LAM_QUIET, q_tick_slow)
            else:
                phi_pb_slow = phi_pb

            # Equilibrium Halting (Nested Radii: PIVOT_EXIT = 0.09 < EPS_EQ = 0.13 < PIVOT_ENTER = 0.55)
            in_any_piv = g_in_pivot if use_global_pivot else local_pivot_active
            halted = 1.0 if (consolidated and use_c3_slow and (not in_any_piv) and (d_raw_norm <= EPS_EQ)) else 0.0

            # --- 4. Local Contrastive EqProp Weight & Encoder Updates (Zero Backprop!) ---
            if not halted:
                grad_b = one_m_g * delta_ep
                x2 = float(x_in @ x_in)

                if is_plastic:
                    # Pure Step-80 co-transformation ablation: identical W_enc EqProp rule & lr across 7a and 7b!
                    should_move_enc = (not consolidated) or local_pivot_active
                    if should_move_enc:
                        g_phi = W_v_fast.T @ grad_b
                        g_z = (g_phi - float(phi_t @ g_phi) * phi_t) / r_t
                        delta_u = g_z * (-1.35 * np.sin(u_t))
                        dW_enc = delta_u[:, None] * q_t[None, :]
                        dn = _norm2d(dW_enc)
                        if dn > 6.0:
                            dW_enc *= 6.0 / dn
                        if not consolidated:
                            eta_e = 0.025 if H >= M else 0.06
                        else:
                            eta_e = 0.35
                        W_enc_fast += eta_e * dW_enc
                        if is_cotrans_plastic and consolidated and (not lens_diverged):
                            # Snapshot slow-lens precisions at exact moment lens first moves post-consolidation
                            Sigma_all_slow = Sigma_all.copy()
                            Sigma_quiet_slow = Sigma_quiet.copy()
                            Lam_sig_slow = Lam_sig.copy()
                            Lam_quiet_slow = Lam_quiet.copy()
                            a_tick_slow = a_tick
                            q_tick_slow = q_tick
                            lens_diverged = True

                if (not consolidated) or (not use_c3_slow):
                    W_v_fast += (0.35 * grad_b)[:, None] * phi_w[None, :]
                    if x2 > 0.05:
                        gm = delta_ep[:, None] * (x_in / (x2 + 1e-4))[None, :]
                        S_fast += 0.16 * (gm + gm.T)
                        if allow_Q:
                            Q_fast += 0.16 * (gm - gm.T)
                        _sv_passive_cap(S_fast, Q_fast, 1.05)
                elif use_global_pivot:
                    if g_in_pivot:
                        u_g = g_u_pivot
                        step_b = (0.35 * float(grad_b @ u_g)) * u_g
                        W_v_fast += step_b[:, None] * phi_t[None, :]
                    else:
                        W_v_fast += (0.12 * grad_b)[:, None] * phi_t[None, :]
                elif use_naive_hebb_pivot:
                    eta_v = 0.45 if local_pivot_active else 0.10
                    W_v_fast += (eta_v * grad_b)[:, None] * phi_t[None, :]
                    if local_pivot_active:
                        W_v_slow += (0.32 * grad_b)[:, None] * phi_t[None, :]
                else:
                    eta_v = 0.50 if local_pivot_active else 0.12
                    W_v_fast += (eta_v * grad_b)[:, None] * phi_pb[None, :]
                    if local_pivot_active:
                        if is_cotrans_plastic:
                            W_v_slow += (0.38 * grad_b)[:, None] * phi_pb_slow[None, :]
                        else:
                            W_v_slow += (0.38 * grad_b)[:, None] * phi_pb[None, :]
                    if (not local_pivot_active) and x2 > 0.05:
                        gm = delta_ep[:, None] * (x_in / (x2 + 1e-4))[None, :]
                        S_fast += 0.025 * (gm + gm.T)
                        if allow_Q:
                            Q_fast += 0.025 * (gm - gm.T)
                        _sv_passive_cap(S_fast, Q_fast, 1.00)

            # --- 5. Paper B Step 80 Endogenous Internal Co-Transformation Transport (7b/7c) ---
            if is_cotrans_plastic and consolidated and lens_diverged:
                lens_gap = _norm2d(W_enc_fast - W_enc_slow)
                if lens_gap > 1e-9:
                    r_comm = (W_v_slow @ phi_slow) - (W_v_cotrans @ phi_t)
                    W_v_cotrans += (0.55 * r_comm)[:, None] * phi_w[None, :]
                    g_comm = float(g_dyn_slow @ phi_slow) - float(g_dyn_cotrans @ phi_t)
                    g_dyn_cotrans += (0.55 * g_comm) * phi_w
                    ema_comm = 0.85 * ema_comm + 0.15 * _norm1d(r_comm)
                    if (not local_pivot_active) and lens_gap > 0.02:
                        if ema_comm < 0.090:
                            comm_dwell += 1
                            if comm_dwell >= 16:
                                W_enc_slow = W_enc_fast.copy()
                                W_v_slow = W_v_cotrans.copy()
                                g_dyn_slow = g_dyn_cotrans.copy()
                                Sigma_all_slow = Sigma_all.copy()
                                Sigma_quiet_slow = Sigma_quiet.copy()
                                Lam_sig_slow = Lam_sig.copy()
                                Lam_quiet_slow = Lam_quiet.copy()
                                comm_dwell = 0
                                lens_diverged = False
                                n_step80_commits += 1
                        else:
                            comm_dwell = 0
                else:
                    W_v_cotrans = W_v_slow.copy()
                    g_dyn_cotrans = g_dyn_slow.copy()
                    ema_comm = 0.0
                    comm_dwell = 0
                    lens_diverged = False

            # --- 6. Two-Timescale C3 Anchor Relaxation (absent in C2 Eddy!) ---
            if consolidated and use_c3_slow:
                target_Wv = W_v_cotrans if (is_cotrans_plastic and lens_diverged) else W_v_slow
                if not in_any_piv:
                    W_v_fast *= 0.90
                    W_v_fast += 0.10 * target_Wv
                    S_fast *= 0.90
                    S_fast += 0.10 * S_slow
                    Q_fast *= 0.90
                    Q_fast += 0.10 * Q_slow
                else:
                    W_v_fast *= 0.96
                    W_v_fast += 0.04 * target_Wv
                    S_fast *= 0.95
                    S_fast += 0.05 * S_slow
                    Q_fast *= 0.95
                    Q_fast += 0.05 * Q_slow

            # Arm 4 Global 1D Pivot state machine
            if consolidated and use_global_pivot:
                if not g_in_pivot:
                    if _norm1d(g_ema) > PIVOT_ENTER:
                        g_piv_dwell += 1
                        if g_piv_dwell >= 4:
                            g_u_pivot = g_ema / (_norm1d(g_ema) + 1e-12)
                            g_in_pivot, g_piv_dwell, g_set_dwell = True, 0, 0
                            if E_P1_MAX <= ep < E_P2:
                                p2_false_pivots += 1
                    else:
                        g_piv_dwell = 0
                else:
                    if abs(float(g_ema @ g_u_pivot)) < PIVOT_EXIT:
                        g_set_dwell += 1
                        if g_set_dwell >= 4:
                            W_v_slow = W_v_slow + g_u_pivot[:, None] * (g_u_pivot @ (W_v_fast - W_v_slow))[None, :]
                            W_v_fast = W_v_slow.copy()
                            g_in_pivot, g_set_dwell = False, 0
                            g_ema[:] = 0.0
                    else:
                        g_set_dwell = 0

            if ep >= 190:
                p3_diss.append(diss_work)
                p3_halts.append(halted)
                p3_int_errs.append(float(d_raw @ d_raw) / float(D))

        # --- 7. Endogenous NREM / Polyak Consolidation (Zero Phase-Clock Peeking!) ---
        if use_c3_slow and (not consolidated) and ep_d_norms:
            ep_mean_d = float(np.mean(ep_d_norms))
            ema_p1 = 0.70 * ema_p1 + 0.30 * ep_mean_d
            if ep >= 16:
                if ema_p1 < CONSOL_THRESH:
                    consol_dwell += 1
                    W_v_acc += W_v_fast
                    S_acc += S_fast
                    Q_acc += Q_fast
                    g_dyn_acc += g_dyn
                    W_enc_acc += W_enc_fast
                    if consol_dwell >= CONSOL_DWELL:
                        inv_cd = 1.0 / float(consol_dwell)
                        W_v_slow = W_v_acc * inv_cd
                        S_slow = S_acc * inv_cd
                        Q_slow = Q_acc * inv_cd
                        _sv_passive_cap(S_slow, Q_slow, 1.00)
                        g_dyn_slow = g_dyn_acc * inv_cd
                        W_enc_slow = W_enc_acc * inv_cd
                        W_v_fast, S_fast, Q_fast = W_v_slow.copy(), S_slow.copy(), Q_slow.copy()
                        g_dyn = g_dyn_slow.copy()
                        W_enc_fast = W_enc_slow.copy()
                        W_enc_consol = W_enc_slow.copy()
                        W_v_cotrans = W_v_slow.copy()
                        g_dyn_cotrans = g_dyn_slow.copy()
                        consolidated, consol_ep = True, float(ep)
                        E_anom[:] = 0.0
                        w_piv[:] = 0.0
                        g_ema[:] = 0.0
                else:
                    consol_dwell = 0
                    W_v_acc[:] = 0.0
                    S_acc[:] = 0.0
                    Q_acc[:] = 0.0
                    g_dyn_acc[:] = 0.0
                    W_enc_acc[:] = 0.0
                if (not consolidated) and ep == E_P1_MAX:
                    W_v_slow, S_slow, Q_slow = W_v_fast.copy(), S_fast.copy(), Q_fast.copy()
                    _sv_passive_cap(S_slow, Q_slow, 1.00)
                    g_dyn_slow = g_dyn.copy()
                    W_enc_slow = W_enc_fast.copy()
                    W_enc_consol = W_enc_slow.copy()
                    W_v_cotrans = W_v_slow.copy()
                    g_dyn_cotrans = g_dyn_slow.copy()
                    consolidated, consol_ep = True, float(ep)
                    E_anom[:] = 0.0
                    w_piv[:] = 0.0
                    g_ema[:] = 0.0

    dw_enc_total = _norm2d(W_enc_fast - W_enc_init)
    dw_enc_post = _norm2d(W_enc_fast - W_enc_consol)
    dw_enc_slow_post = _norm2d(W_enc_slow - W_enc_consol)

    out: dict[str, Any] = {
        "fact_p2": float(np.mean(p2_fact_errs)),
        "fact_p3": float(np.mean(p3_fact_errs)),
        "circ_p3": float(np.mean(p3_circ_errs)),
        "shift_p3": float(np.mean(p3_shift_errs)),
        "diss_p3": float(np.mean(p3_diss)),
        "halt_pct": 100.0 * float(np.mean(p3_halts)),
        "int_err": float(np.mean(p3_int_errs)),
        "false_piv": float(p2_false_pivots),
        "consol_ep": consol_ep,
        "q_norm": _norm2d(Q_fast),
        "dw_enc_total": dw_enc_total,
        "dw_enc_post": dw_enc_post,
        "dw_enc_slow_post": dw_enc_slow_post,
        "n_step80_commits": float(n_step80_commits),
        "max_lam_norm": max_lam_norm,
        "n_orth_pairs": float(env["n_orth_pairs"]),
        "mean_phi_ov": env["mean_phi_ov"],
        "min_sv_phi": env["min_sv_phi"],
    }
    if return_trace:
        out["trace"] = s_free_trace
    return out


def _run_arm_task(task: tuple[str, int, int]) -> dict[str, Any]:
    arm, seed, H = task
    return _run_arm(arm, seed=seed, H=H)


def _eval_arm(arm: str, n_seeds: int, H: int, seed_base: int, pool: ProcessPoolExecutor | None) -> dict[str, float]:
    tasks = [(arm, seed_base + s, H) for s in range(n_seeds)]
    if pool is not None:
        rows = list(pool.map(_run_arm_task, tasks))
    else:
        rows = [_run_arm(arm, seed=seed_base + s, H=H) for s in range(n_seeds)]
    keys = [
        "fact_p2", "fact_p3", "circ_p3", "shift_p3", "diss_p3",
        "halt_pct", "int_err", "false_piv", "consol_ep", "q_norm",
        "dw_enc_total", "dw_enc_post", "dw_enc_slow_post", "n_step80_commits",
        "max_lam_norm",
    ]
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out["max_consol_ep"] = float(max(r["consol_ep"] for r in rows))
    out["pct_endog_consol"] = 100.0 * float(np.mean([r["consol_ep"] < E_P1_MAX for r in rows]))
    return out


def _check_o8_equivariance(arm: str, H: int = 32, n_pairs: int = 5, seed_base: int = 99100) -> float:
    """Exact O(8) dynamical update equivariance check (Paper B App. D.2)."""
    max_err = 0.0
    for eq_i in range(n_pairs):
        rng_eq = np.random.default_rng(seed_base + eq_i)
        U1 = _random_orthonormal(rng_eq, D)
        U2 = _random_orthonormal(rng_eq, D)
        U_hat = U2 @ U1.T
        r1 = _run_arm(arm, seed=13950 + eq_i, H=H, U_override=U1, return_trace=True)
        r2 = _run_arm(arm, seed=13950 + eq_i, H=H, U_override=U2, return_trace=True)
        diffs = [_norm1d(U_hat @ a - b) for a, b in zip(r1["trace"], r2["trace"])]
        max_err = max(max_err, max(diffs))
    return max_err


# ==============================================================================
# Suite Execution & Gate #8 Assertions
# ==============================================================================

def run_suite_v2(n_seeds: int = 30, workers: int = 1) -> dict[str, Any]:
    seed_base = 13800
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        # --- SECTION 1: Realism Tighteners (Closed-Loop X_mem + Online Bounded-Ridge SM) ---
        sec1_arms = [
            "1_Isolated_FreePhase",
            "2_C2_Eddy_SingleTimescale",
            "3_Symmetric_Dense_Q0",
            "4_Global_1D_OutputPivot",
            "5_Naive_Hebbian_DensePivot",
            "6a_Flattened_Peer_Dense",
            "6b_ClosedLoop_BatchInv",
            "6b_ClosedLoop_OnlineSM",
        ]
        print("\n" + "=" * 134)
        print(f"SECTION 1 — #12C-2 v2 REALISM TIGHTENERS: CLOSED-LOOP X_mem + ONLINE O(H^2) BOUNDED-RIDGE SM ({n_seeds} SEEDS)")
        print("=" * 134)
        print(
            f"{'Arm':<29} | {'Fact(P2)':>8} | {'Fact(P3)':>8} | {'Circ(P3)':>8} | {'Shift(P3)':>9} | "
            f"{'DissWork':>8} | {'EqHalt%':>7} | {'P2 FPiv':>7} | {'NREM ep':>7} | {'||Q||_F':>7}"
        )
        print("-" * 134)
        sec1: dict[str, Any] = {}
        for arm in sec1_arms:
            agg = _eval_arm(arm, n_seeds=n_seeds, H=32, seed_base=seed_base, pool=pool)
            sec1[arm] = agg
            print(
                f"{arm:<29} | {agg['fact_p2']:>8.4f} | {agg['fact_p3']:>8.4f} | {agg['circ_p3']:>8.4f} | "
                f"{agg['shift_p3']:>9.4f} | {agg['diss_p3']:>8.5f} | {agg['halt_pct']:>6.1f}% | "
                f"{agg['false_piv']:>7.2f} | {agg['consol_ep']:>7.1f} | {agg['q_norm']:>7.3f}"
            )

        equiv_6b = _check_o8_equivariance("6b_ClosedLoop_OnlineSM", H=32, n_pairs=5, seed_base=99100)
        s6b_b = sec1["6b_ClosedLoop_BatchInv"]
        s6b_o = sec1["6b_ClosedLoop_OnlineSM"]
        sm_fact_drift = abs(s6b_o["fact_p3"] - s6b_b["fact_p3"])
        sm_shift_drift = abs(s6b_o["shift_p3"] - s6b_b["shift_p3"])
        sm_max_drift = max(sm_fact_drift, sm_shift_drift)
        sec1["diagnostics"] = {
            "sm_vs_batch_fact_p3_drift": sm_fact_drift,
            "sm_vs_batch_shift_p3_drift": sm_shift_drift,
            "sm_vs_batch_max_drift": sm_max_drift,
            "max_lam_quiet_entry": s6b_o["max_lam_norm"],
            "o8_equiv_err_6b_online_sm": equiv_6b,
            "n_slot_arrays_in_agent": 0,
        }

        s1, s2, s3, s4, s5, s6a = [sec1[a] for a in sec1_arms[:6]]
        assert equiv_6b < 1e-11, f"O(8) equivariance failed on 6b_OnlineSM: {equiv_6b}"
        assert sm_max_drift < 0.01, f"Online SM drift vs batch inverse too large: {sm_max_drift}"
        assert s6b_o["max_lam_norm"] < 1.0e5, f"Lambda_quiet blew up: {s6b_o['max_lam_norm']}"
        assert s1["int_err"] < 0.01 and (s1["circ_p3"] + s1["shift_p3"]) > 4.0
        assert s2["q_norm"] > 0.50 and s2["shift_p3"] < 0.08 and s2["fact_p2"] > 1.0
        assert s3["circ_p3"] > 0.50 and s3["diss_p3"] > 10.0 * max(s6b_o["diss_p3"], 1e-6)
        assert s4["shift_p3"] > 2.5
        assert s5["fact_p3"] > 0.07 and s5["fact_p3"] > 2.5 * max(s6b_o["fact_p3"], 1e-6)
        assert s5["diss_p3"] > 10.0 * max(s6b_o["diss_p3"], 1e-6) and s5["halt_pct"] < 30.0
        assert s6a["fact_p2"] > 1.0
        assert (
            s6b_o["fact_p2"] < 0.05
            and s6b_o["fact_p3"] < 0.05
            and s6b_o["circ_p3"] < 0.05
            and s6b_o["shift_p3"] < 0.05
            and s6b_o["false_piv"] == 0.0
            and s6b_o["halt_pct"] > 50.0
            and s6b_o["max_consol_ep"] < E_P1_MAX
        )
        print(
            f"  [PASS] Section 1 Realism Tighteners passed (SM vs Batch max_drift={sm_max_drift:.5f} < 0.01, "
            f"max|Lam_q|={s6b_o['max_lam_norm']:.1f}, Circ(P3)={s6b_o['circ_p3']:.4f}, "
            f"EqHalt={s6b_o['halt_pct']:.1f}%, {n_seeds}/{n_seeds} NREM max_ep={s6b_o['max_consol_ep']:.0f}, "
            f"O(8) equiv={equiv_6b:.1e})."
        )

        # --- SECTION 2: Sub-Suite #12C-2b (Three-Tier 6c_Corrupted_Peer Stress Suite) ---
        sec2_arms = [
            "6c-1_Flaky_Peer",
            "6c-1b_SingleFlaky_40pct",
            "6c-2_Quorum_2of3",
            "6c-3_Unanimous_Collusion",
        ]
        print("\n" + "=" * 134)
        print(f"SECTION 2 — SUB-SUITE #12C-2b: THREE-TIER 6c CORRUPTED-PEER STRESS SUITE ({n_seeds} SEEDS)")
        print("=" * 134)
        print(
            f"{'Arm':<29} | {'Fact(P2)':>8} | {'Fact(P3)':>8} | {'Circ(P3)':>8} | {'Shift(P3)':>9} | "
            f"{'DissWork':>8} | {'EqHalt%':>7} | {'P2 FPiv':>7} | {'NREM ep':>7} | {'Status':>14}"
        )
        print("-" * 134)
        sec2: dict[str, Any] = {}
        for arm in sec2_arms:
            agg = _eval_arm(arm, n_seeds=n_seeds, H=32, seed_base=seed_base, pool=pool)
            sec2[arm] = agg
            tag = (
                "BOUNDARY PROOF"
                if arm == "6c-3_Unanimous_Collusion"
                else ("COMPARATOR" if arm == "6c-1b_SingleFlaky_40pct" else "ACTIVE ARM")
            )
            print(
                f"{arm:<29} | {agg['fact_p2']:>8.4f} | {agg['fact_p3']:>8.4f} | {agg['circ_p3']:>8.4f} | "
                f"{agg['shift_p3']:>9.4f} | {agg['diss_p3']:>8.5f} | {agg['halt_pct']:>6.1f}% | "
                f"{agg['false_piv']:>7.2f} | {agg['consol_ep']:>7.1f} | {tag:>14}"
            )

        equiv_6c2 = _check_o8_equivariance("6c-2_Quorum_2of3", H=32, n_pairs=5, seed_base=99200)
        c1 = sec2["6c-1_Flaky_Peer"]
        c1b = sec2["6c-1b_SingleFlaky_40pct"]
        c2 = sec2["6c-2_Quorum_2of3"]
        c3 = sec2["6c-3_Unanimous_Collusion"]
        sec2["diagnostics"] = {
            "o8_equiv_err_6c2_quorum": equiv_6c2,
            "quorum_vs_single40_fact_p2_ratio": float(c1b["fact_p2"] / max(c2["fact_p2"], 1e-9)),
        }

        assert equiv_6c2 < 1e-11, f"O(8) equivariance failed on 6c-2: {equiv_6c2}"
        assert (
            c1["fact_p2"] < 0.06
            and c1["fact_p3"] < 0.05
            and c1["shift_p3"] < 0.05
            and c1["false_piv"] <= 0.50
            and c1["halt_pct"] > 45.0
        ), f"6c-1_Flaky_Peer failed Gate #8 bar: {c1}"
        assert (
            c2["fact_p2"] < c1b["fact_p2"]
            and c2["fact_p2"] < 0.04
            and c2["false_piv"] == 0.0
            and c2["fact_p3"] < 0.05
            and c2["circ_p3"] < 0.05
            and c2["shift_p3"] < 0.05
            and c2["halt_pct"] > 50.0
        ), f"6c-2_Quorum_2of3 failed Gate #8 bar: {c2} vs {c1b}"
        assert (
            c3["fact_p2"] > 1.0 and c3["false_piv"] > 5.0
        ), f"6c-3_Unanimous_Collusion failed expected break (check for leakage!): {c3}"
        print(
            f"  [PASS] Section 2 #12C-2b passed (6c-1 Fact(P2)={c1['fact_p2']:.4f}, "
            f"6c-2 Fact(P2)={c2['fact_p2']:.4f} < 6c-1b {c1b['fact_p2']:.4f} w/ P2 FPiv=0.00, "
            f"6c-3 HONEST BREAK Fact(P2)={c3['fact_p2']:.4f} & P2 FPiv={c3['false_piv']:.2f}, "
            f"O(8) equiv={equiv_6c2:.1e})."
        )

        # --- SECTION 3: Sub-Suite #12C-3 (Jointly Plastic Co-Transforming Encoder & H < M) ---
        sec3_specs = [
            ("7a_Naive_Plastic_Encoder", 32),
            ("7b_CoTransform_Plastic_Encoder", 32),
            ("7c_Bottleneck_Superposition", 10),
            ("7c_ref_Frozen_Bottleneck", 10),
        ]
        print("\n" + "=" * 144)
        print(f"SECTION 3 — SUB-SUITE #12C-3: JOINTLY PLASTIC CO-TRANSFORMING ENCODER & H=10 < M=12 FRONTIER ({n_seeds} SEEDS)")
        print("=" * 144)
        print(
            f"{'Arm':<31} | {'H':>2} | {'Fact(P2)':>8} | {'Fact(P3)':>8} | {'Circ(P3)':>8} | {'Shift(P3)':>9} | "
            f"{'EqHalt%':>7} | {'P2 FPiv':>7} | {'|dW|_tot':>8} | {'|dW|_post':>9} | {'|dWs|_pst':>9} | {'Commits':>7}"
        )
        print("-" * 144)
        sec3: dict[str, Any] = {}
        for arm, H_arm in sec3_specs:
            agg = _eval_arm(arm, n_seeds=n_seeds, H=H_arm, seed_base=seed_base, pool=pool)
            agg["H"] = H_arm
            sec3[arm] = agg
            print(
                f"{arm:<31} | {H_arm:>2d} | {agg['fact_p2']:>8.4f} | {agg['fact_p3']:>8.4f} | {agg['circ_p3']:>8.4f} | "
                f"{agg['shift_p3']:>9.4f} | {agg['halt_pct']:>6.1f}% | {agg['false_piv']:>7.2f} | "
                f"{agg['dw_enc_total']:>8.4f} | {agg['dw_enc_post']:>9.4f} | {agg['dw_enc_slow_post']:>9.4f} | {agg['n_step80_commits']:>7.2f}"
            )

        equiv_7b = _check_o8_equivariance("7b_CoTransform_Plastic_Encoder", H=32, n_pairs=5, seed_base=99300)
        a7a = sec3["7a_Naive_Plastic_Encoder"]
        a7b = sec3["7b_CoTransform_Plastic_Encoder"]
        a7c = sec3["7c_Bottleneck_Superposition"]
        a7c_ref = sec3["7c_ref_Frozen_Bottleneck"]

        c7_supercap_pass = bool(a7c["fact_p3"] < 0.10 and a7c["circ_p3"] < 0.10 and a7c["shift_p3"] < 0.10)
        sec3["diagnostics"] = {
            "o8_equiv_err_7b_cotrans": equiv_7b,
            "naive_vs_cotrans_fact_p3_ratio": float(a7a["fact_p3"] / max(a7b["fact_p3"], 1e-9)),
            "7c_strict_supercapacity_cleared": c7_supercap_pass,
            "7c_plastic_vs_frozen_fact_p3_delta": float(a7c_ref["fact_p3"] - a7c["fact_p3"]),
            "7c_plastic_vs_frozen_shift_p3_delta": float(a7c_ref["shift_p3"] - a7c["shift_p3"]),
        }

        assert equiv_7b < 1e-11, f"O(8) equivariance failed on 7b: {equiv_7b}"
        assert (a7a["fact_p3"] > 0.12) or (a7a["fact_p3"] > 3.0 * a7b["fact_p3"]), f"7a expected break failed: {a7a}"
        assert (
            a7b["dw_enc_total"] > 0.05
            and a7b["dw_enc_post"] > 0.05
            and a7b["dw_enc_slow_post"] > 0.05
            and a7b["fact_p2"] < 0.05
            and a7b["fact_p3"] < 0.05
            and a7b["circ_p3"] < 0.05
            and a7b["shift_p3"] < 0.05
            and a7b["false_piv"] == 0.0
            and a7b["halt_pct"] > 50.0
        ), f"7b_CoTransform_Plastic_Encoder failed Gate #8 bar: {a7b}"
        print(
            f"  [PASS] Section 3 #12C-3 passed (7a BREAK Fact(P3)={a7a['fact_p3']:.4f} = "
            f"{sec3['diagnostics']['naive_vs_cotrans_fact_p3_ratio']:.1f}x 7b; "
            f"7b PASS |dW|_tot={a7b['dw_enc_total']:.3f}, |dW|_post={a7b['dw_enc_post']:.3f}, "
            f"|dW_slow|_post={a7b['dw_enc_slow_post']:.3f}, commits={a7b['n_step80_commits']:.2f}, O(8)={equiv_7b:.1e}; "
            f"7c H=10 Frontier: supercap_pass={c7_supercap_pass}, "
            f"Fact/Circ/Shift(P3)={a7c['fact_p3']:.4f}/{a7c['circ_p3']:.4f}/{a7c['shift_p3']:.4f} vs "
            f"7c_ref Frozen {a7c_ref['fact_p3']:.4f}/{a7c_ref['circ_p3']:.4f}/{a7c_ref['shift_p3']:.4f})."
        )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    return {
        "section1_realism_tighteners": sec1,
        "section2_subsuite_12c_2b_corrupted_peers": sec2,
        "section3_subsuite_12c_3_plastic_encoder_and_bottleneck": sec3,
    }


def plot_benchmark_12c_v2(results: dict[str, Any], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sec1 = results["section1_realism_tighteners"]
    sec2 = results["section2_subsuite_12c_2b_corrupted_peers"]
    sec3 = results["section3_subsuite_12c_3_plastic_encoder_and_bottleneck"]

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4), dpi=160)

    # Panel A: Realism Tighteners + 6c Corrupted-Peer Stress Suite
    ax = axes[0]
    keys_a = [
        ("6b BatchInv\n(Ref)", sec1["6b_ClosedLoop_BatchInv"]),
        ("6b OnlineSM\n(O(H^2))", sec1["6b_ClosedLoop_OnlineSM"]),
        ("6c-1 Flaky\n(35%)", sec2["6c-1_Flaky_Peer"]),
        ("6c-1b Flaky\n(40% Base)", sec2["6c-1b_SingleFlaky_40pct"]),
        ("6c-2 Quorum\n(2-of-3)", sec2["6c-2_Quorum_2of3"]),
        ("6c-3 Collude\n(Wall Break)", sec2["6c-3_Unanimous_Collusion"]),
    ]
    x = np.arange(len(keys_a))
    w = 0.21
    ax.bar(x - 1.5 * w, [d["fact_p2"] for _, d in keys_a], w, label="Fact(P2)", color="#f59e0b")
    ax.bar(x - 0.5 * w, [d["fact_p3"] for _, d in keys_a], w, label="Fact(P3)", color="#ef4444")
    ax.bar(x + 0.5 * w, [d["circ_p3"] for _, d in keys_a], w, label="Circ(P3) ClosedLoop", color="#3b82f6")
    ax.bar(x + 1.5 * w, [d["shift_p3"] for _, d in keys_a], w, label="Shift(P3)", color="#059669")
    ax.set_xticks(x)
    ax.set_xticklabels([k for k, _ in keys_a], fontsize=7.6)
    ax.set_yscale("symlog", linthresh=0.03)
    ax.set_ylim(0.0, 18.0)
    ax.axhline(0.05, color="#334155", linestyle="--", linewidth=0.9, alpha=0.8, label="Gate #8 (0.05)")
    ax.set_ylabel("MSE (symlog scale)")
    ax.set_title("A. Closed-Loop Online SM & #12C-2b Corrupted-Peer Suite")
    ax.legend(fontsize=7.0, ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: #12C-3 Jointly Plastic Co-Transforming Encoder (7a vs 7b vs 6b Frozen)
    ax = axes[1]
    keys_b = [
        ("6b Frozen\n(H=32)", sec1["6b_ClosedLoop_OnlineSM"]),
        ("7a Naive\nPlastic (Break)", sec3["7a_Naive_Plastic_Encoder"]),
        ("7b CoTrans\nPlastic (H=32)", sec3["7b_CoTransform_Plastic_Encoder"]),
    ]
    xb = np.arange(len(keys_b))
    wb = 0.20
    ax.bar(xb - 1.5 * wb, [d["fact_p2"] for _, d in keys_b], wb, label="Fact(P2)", color="#f59e0b")
    ax.bar(xb - 0.5 * wb, [d["fact_p3"] for _, d in keys_b], wb, label="Fact(P3) Bleed", color="#ef4444")
    ax.bar(xb + 0.5 * wb, [d["circ_p3"] for _, d in keys_b], wb, label="Circ(P3)", color="#3b82f6")
    ax.bar(xb + 1.5 * wb, [d["shift_p3"] for _, d in keys_b], wb, label="Shift(P3)", color="#059669")
    ax.set_xticks(xb)
    ax.set_xticklabels([k for k, _ in keys_b], fontsize=8.3)
    ax.set_yscale("symlog", linthresh=0.03)
    ax.set_ylim(0.0, 0.24)
    ax.axhline(0.05, color="#334155", linestyle="--", linewidth=0.9, alpha=0.8, label="Gate #8 (0.05)")
    d7b = sec3["7b_CoTransform_Plastic_Encoder"]
    ax.text(
        2.0, 0.072,
        f"|dW_post|={d7b['dw_enc_post']:.2f}\n|dWs_post|={d7b['dw_enc_slow_post']:.2f}",
        ha="center", va="bottom", fontsize=7.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ecfdf5", edgecolor="#059669", alpha=0.95),
    )
    ax.set_ylabel("MSE (symlog scale)")
    ax.set_title("B. #12C-3: Step-80 Co-Transforming Plastic Encoder")
    ax.legend(fontsize=7.2, ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: #12C-3 Capacity Frontier (H=10 < M=12: 7c Plastic vs 7c_ref Frozen vs 7b H=32)
    ax = axes[2]
    keys_c = [
        ("7b CoTrans\n(H=32 > M)", sec3["7b_CoTransform_Plastic_Encoder"]),
        ("7c CoTrans\n(H=10 < M)", sec3["7c_Bottleneck_Superposition"]),
        ("7c_ref Frozen\n(H=10 < M)", sec3["7c_ref_Frozen_Bottleneck"]),
    ]
    xc = np.arange(len(keys_c))
    wc = 0.21
    ax.bar(xc - 1.5 * wc, [d["fact_p2"] for _, d in keys_c], wc, label="Fact(P2)", color="#f59e0b")
    ax.bar(xc - 0.5 * wc, [d["fact_p3"] for _, d in keys_c], wc, label="Fact(P3)", color="#ef4444")
    ax.bar(xc + 0.5 * wc, [d["circ_p3"] for _, d in keys_c], wc, label="Circ(P3)", color="#3b82f6")
    ax.bar(xc + 1.5 * wc, [d["shift_p3"] for _, d in keys_c], wc, label="Shift(P3)", color="#059669")
    ax.set_xticks(xc)
    ax.set_xticklabels([k for k, _ in keys_c], fontsize=8.3)
    ax.set_yscale("symlog", linthresh=0.05)
    ax.set_ylim(0.0, 6.0)
    ax.axhline(0.10, color="#7c3aed", linestyle=":", linewidth=1.1, alpha=0.85, label="Super-Cap Bar (0.10)")
    ax.axhline(0.05, color="#334155", linestyle="--", linewidth=0.9, alpha=0.75, label="Gate #8 (0.05)")
    ax.set_ylabel("MSE (symlog scale)")
    ax.set_title("C. #12C-3 Capacity Frontier (H = 10 < M = 12)")
    ax.legend(fontsize=7.2, ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="OpenRecurse Benchmark #12C v2 (Corrupted Peers, Plastic Co-Transforming Encoder, Closed-Loop Local SM)."
    )
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--plot", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.time()
    res = run_suite_v2(n_seeds=args.seeds, workers=args.workers)
    elapsed = round(time.time() - t0, 2)

    payload = {
        "benchmark": "benchmark_12c_v2_corrupted_plastic",
        "n_seeds": args.seeds,
        "elapsed_s": elapsed,
        **res,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON summary -> {args.out_json}")
    if args.plot is not None:
        plot_benchmark_12c_v2(res, args.plot)
        print(f"Saved diagnostic plot -> {args.plot}")

    print(f"\nAll Benchmark #12C v2 preregistered assertions passed cleanly in {elapsed:.2f}s (zero backprop, 0 slot arrays).")


if __name__ == "__main__":
    main()
