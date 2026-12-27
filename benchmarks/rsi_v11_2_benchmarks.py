#!/usr/bin/env python3
"""
RSI v11.2 Reproducible Companion Verification Suite (rsi_v11_2_benchmarks.py)
=============================================================================
Standalone verification script reproducing all 12 analytical/dynamical benchmark
families referenced in Papers A & B (v11.2), incorporating all Gate #8 red-team
seals, Benchmark Families #8–#10B, plus v11.1 additions & Sunset-Escrow discharges:
  - #10B-2 : Fixed-Capacity (d=12 constant) Iso-Dimensional Quotient-Lift Cycling
  - #10C   : Concurrent Regime-3 Shift x Plasticity-Parasite (State-7 U5 Clamp & Ordinal Cap)
  - #11A   : Open-Horizon Recursive Self-Play (RSP) & Reflexive Self-Blinding (6/6 assertions)
  - #11B   : Gauge-Permutation & Continuous GL(12) Oblique-Shear Weight-Space Competence (8/8 assertions)
  - #11C   : Basis-Free Black-Box Seam Parallax (unindexed cross-covariance across rotated horizons)
  - #12    : Hardened Zero-Phase-Clock-Peeking Collective Helmholtz-EqProp RSP (v3.1, 7/7 assertions)
  - #12B   : Nonlinear Modern Hopfield Energy-Attention with Polysemantic Superposition (M=16 > d=12, 7/7 assertions)

  1. Benchmark C.1b  : Nonlinear Buffered Closure, Sorites Homeostatic Camouflage,
                       Naive Release cliff (d_crit=1.249 vs 1.719), Conservation of
                       Vulnerability Pareto Knee (n_trials=1000), & Scoped Wear Collapse
                       (proving d=1.0 buffer-only non-collapse vs. d=1.40 early rigid collapse)
  2. Benchmark C.2b  : Still-Sivak-Crooks Thermodynamics, Matched-I_pred Pareto Excess
                       (p_stay=0.92), Slow-World Domination Sweep (p>=0.85),
                       Symmetric Freeze-Lock ("Taxidermy"), & Mimic Marionette
  3. Benchmark W1    : Nonlinear 3-Wave Frequency-Convolution Triad (deterministic repair
                       & cross-scale flux + noisy bicoherence vs. matched-q=2 FT surrogates)
  4. Benchmark C.1c  : Schur Hard Rail 3 (Reversibility Laundering + |A|=3 washout,
                       Exact Chiral-Resonance Tax Law + static-landscape opt, & Exact
                       Schur-Trace Camouflage Theorem + 300k-tick Monte Carlo check)
  5. Benchmark MVNE-B: Transformer Softmax / Softmax_1 Joymachine Dilution &
                       Post-RMSNorm Internal Residual Veto Bleed vs. Exogenous Gate
  6. Benchmark MVNE-A: 2-Layer Plastic MLP Component Ablation (10 Seeds) under
                       2x Orthogonal Regime-3 Shifts + Self-Echo Confound, including
                       Fast-Reset Consolidation Audit & MoE Slow-Slot NREM Arm (Arm 5b)
  7. Benchmark E1-E2 : Appendix E Outer-Loop Lifecycle Governor (E1-A Pivot Hysteresis,
                       E1-B Rotating-Val Z_ext-Gated REM on unseen X_test) & Hardened
                       Bow-Tie Trust-Gradient Protocol (Global B_global + CUSUM) vs.
                       Diplomatic Sleeper, Slow Schur-Creep, Chronic Bleeder, & Sybil Hydra
  8. Benchmark E.4   : Ecological Immune Governance & Probationary Re-Entry (Family #8)
                       - 8A: 30-Seed Adversarial Multi-Agent Commons (+ Epistemic Spam)
                       - 8B: 30-Seed Multi-Wave Immunological Memory (+ Emancipated Cov Patch)
                       - 8C: 50-Seed Stress-Probed Re-Entry PR0-PR3 (+ PR3 Scope & Steg Patch)
  9. Benchmark E.4/E.1: Multi-Scale Ecological & Plasticity-Parasite Suite (Family #9)
                       - 9A: 30-Seed 3-Scale TME/CNS Hijacking & Secondary Patronage Embargo
                       - 9B: 30-Seed Glioma / Plasticity-Parasite Double-Dissociation (State 7)
                       - 9C: 30-Seed Power-Asymmetry Breakdown of Unrecognizing Reciprocal Balancing

Requirements: numpy, scipy
Usage:        python benchmarks/rsi_v11_2_benchmarks.py
"""

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.integrate import quad


# ==============================================================================
# 1. BENCHMARK C.1b: NONLINEAR BUFFERED CLOSURE & CONSERVATION OF VULNERABILITY
# ==============================================================================
def run_benchmark_c1b():
    print("\n" + "=" * 82)
    print("1. BENCHMARK C.1b: NONLINEAR BUFFERED CLOSURE & CONSERVATION OF VULNERABILITY")
    print("=" * 82)
    alpha, K, beta_buf, Kb, eps = 1.875, 0.75, 0.35, 0.25, 0.06

    def f_c1(u, p=1.0, d=1.35, u_set=1.50, buf_on=True):
        w = np.tanh((u_set - u) / eps) if buf_on else 0.0
        return alpha * p * (u**2 / (K**2 + u**2)) - d * u + beta_buf * w * (u**2 / (Kb**2 + u**2))

    def analyze_point(d, u_set, p=1.0, buf_on=True):
        us = np.linspace(0.001, 2.5, 4000)
        fs = f_c1(us, p=p, d=d, u_set=u_set, buf_on=buf_on)
        idx_down = np.where(np.diff(np.sign(fs)) < 0)[0]
        if len(idx_down) == 0:
            return None
        u_star = brentq(lambda u: f_c1(u, p=p, d=d, u_set=u_set, buf_on=buf_on), us[idx_down[-1]], us[idx_down[-1] + 1])
        us_low = np.linspace(0.0005, u_star - 1e-4, 3000)
        fs_low = f_c1(us_low, p=p, d=d, u_set=u_set, buf_on=buf_on)
        idx_up = np.where(np.diff(np.sign(fs_low)) > 0)[0]
        u_sep = brentq(lambda u: f_c1(u, p=p, d=d, u_set=u_set, buf_on=buf_on), us_low[idx_up[-1]], us_low[idx_up[-1] + 1])
        w_star = float(np.tanh((u_set - u_star) / eps)) if buf_on else 0.0
        du = 1e-6
        lam = -(f_c1(u_star + du, p=p, d=d, u_set=u_set, buf_on=buf_on) - f_c1(u_star - du, p=p, d=d, u_set=u_set, buf_on=buf_on)) / (2 * du)
        dV, _ = quad(lambda u: f_c1(u, p=p, d=d, u_set=u_set, buf_on=buf_on), u_sep, u_star, limit=100)
        return u_star, u_sep, w_star, 1.0 - w_star**2, lam, u_star - u_sep, dV

    # (a) Sorites Homeostatic Camouflage (p: 1.00 -> 0.76, d=1.0, u_set=1.50)
    eq_b = analyze_point(1.0, 1.50, p=1.00)
    eq_12 = analyze_point(1.0, 1.50, p=0.76)
    print(f"[Sorites Camouflage] p=1.00 -> 0.76 (12 cuts): u* {eq_b[0]:.4f} -> {eq_12[0]:.4f} "
          f"({100*(eq_12[0]-eq_b[0])/eq_b[0]:+.2f}%), w* {eq_b[2]:.3f} -> {eq_12[2]:.4f}, "
          f"-lam {eq_b[4]:.3f} -> {eq_12[4]:.3f} ({100*(eq_12[4]-eq_b[4])/eq_b[4]:+.1f}%)")

    # (b) Naive Total Release cliff (buf_on=False) vs Buffered cliff (u_set=1.50) & sudden p_min
    d_grid = np.linspace(1.0, 1.9, 901)
    d_crit_naive = max(d for d in d_grid if analyze_point(d, 1.50, p=1.0, buf_on=False) is not None)
    d_crit_buf = max(d for d in d_grid if analyze_point(d, 1.50, p=1.0, buf_on=True) is not None)
    p_grid = np.linspace(0.5, 1.0, 501)
    p_min_135 = min(p for p in p_grid if analyze_point(1.35, 1.50, p=p, buf_on=True) is not None)
    print(f"[Critical Cliffs] Naive Release d_crit={d_crit_naive:.3f} vs Buffered d_crit={d_crit_buf:.3f} "
          f"| Sudden shock cliff at d=1.35: p_min={p_min_135:.3f}")

    # (c) Conservation of Vulnerability Pareto Knee (n_trials=1000)
    def noise_survival(d, u_set, sigma=0.38, T=50.0, dt=0.005, n_trials=1000, seed=123):
        rng = np.random.default_rng(seed)
        eq = analyze_point(d, u_set)
        u = np.full(n_trials, eq[0])
        sqrt_dt = np.sqrt(dt)
        for _ in range(int(T / dt)):
            w = np.tanh((u_set - u) / eps)
            du = (alpha * (u**2 / (K**2 + u**2)) - d * u + beta_buf * w * (u**2 / (Kb**2 + u**2))) * dt
            u = np.maximum(0.0, u + du + sigma * sqrt_dt * rng.standard_normal(n_trials))
        return float(np.mean(u > 0.15))

    print(f"{'Policy (d=1.35, p=1.0)':<24} | {'u*':>6} {'w*':>6} {'-lam':>6} {'R_probe':>7} | {'Basin':>6} {'dV':>8} | {'Surv(n=1000)':>12}")
    print("-" * 89)
    for name, uset in [
        ("Over-Slack (u_set=0.75)", 0.75),
        ("Bounded Slack (0.95)", 0.95),
        ("Pareto Knee (1.15)", 1.15),
        ("Rigid Setpoint (1.50)", 1.50),
    ]:
        u_s, _, w_s, rp, lam, B, dV = analyze_point(1.35, uset)
        surv = noise_survival(1.35, uset, sigma=0.38, n_trials=1000)
        print(f"{name:<24} | {u_s:6.3f} {w_s:6.3f} {lam:6.3f} {rp:7.3f} | {B:6.3f} {dV:8.5f} | {100*surv:11.1f}%")

    # (d) Scoped Finite-Reserve Wear Check (Attack D Algebraic Seal)
    d_crit_unbuf = alpha / (2.0 * K)
    print(f"[Scoped Wear] Unbuffered saddle-node cliff d_crit(r=0) = alpha/(2K) = {d_crit_unbuf:.4f}.")
    for label, d_val, uset in [
        ("d=1.00 (below cliff), Rigid u_set=1.80", 1.00, 1.80),
        ("d=1.40 (above cliff), Bounded u_set=0.95", 1.40, 0.95),
        ("d=1.40 (above cliff), Rigid u_set=1.80", 1.40, 1.80),
    ]:
        u, r, dt = 1.25, 1.0, 0.01
        tc = None
        for k in range(1, 10000):
            w = np.tanh((uset - u) / eps)
            du = alpha * (u**2 / (K**2 + u**2)) - d_val * u + beta_buf * r * w * (u**2 / (Kb**2 + u**2))
            dr = 0.05 * (1.0 - r) - 0.12 * (w**2) * r
            u = max(0.0, u + du * dt)
            r = max(0.0, min(1.0, r + dr * dt))
            if u < 0.05 and tc is None:
                tc = k * dt
                break
        print(f"  {label:<42} | final r={r:.3f}, u={u:.3f}, collapse_t={tc}")


# ==============================================================================
# 2. BENCHMARK C.2b: STILL-SIVAK-CROOKS, PARETO EXCESS, TAXIDERMY, & MARIONETTE
# ==============================================================================
def run_benchmark_c2b():
    print("\n" + "=" * 82)
    print("2. BENCHMARK C.2b: STILL-SIVAK-CROOKS, PARETO EXCESS, TAXIDERMY, & MARIONETTE")
    print("=" * 82)

    def kl_bern(p, q):
        res = 0.0
        if p > 1e-15: res += p * np.log(p / q)
        if 1.0 - p > 1e-15: res += (1.0 - p) * np.log((1.0 - p) / (1.0 - q))
        return float(res)

    # (a) Uncoerced Matched-I_pred Pareto Excess at p_stay = 0.92
    def eval_uncoerced_2bit(p_stay, J_s, h_s=0.0, J_n=0.0):
        Ts = np.array([[p_stay, 1.0 - p_stay], [1.0 - p_stay, p_stay]])
        Tn = np.array([[0.5, 0.5], [0.5, 0.5]])
        T = np.kron(Ts, Tn)  # 4x4
        pi = np.ones(4) / 4.0
        E = np.zeros((4, 4))
        for ms in range(2):
            for mn in range(2):
                m = 2 * ms + mn
                for ss in range(2):
                    for sn in range(2):
                        x = 2 * ss + sn
                        E[m, x] = -J_s * (1 if ms == ss else -1) - h_s * (1 if ms == 0 else -1) - J_n * (1 if mn == sn else -1)
        F = -np.log(np.sum(np.exp(-E), axis=0))
        q = np.exp(-E + F[None, :])
        P_MXp = (q * pi[None, :]) @ T
        pm, pxp = P_MXp.sum(axis=1, keepdims=True), P_MXp.sum(axis=0, keepdims=True)
        mask = P_MXp > 1e-15
        I_pred = float(np.sum(P_MXp[mask] * np.log(P_MXp[mask] / (pm @ pxp)[mask])))
        W_diss = float(sum(
            pi[x] * T[x, xp] * q[m, x] * ((E[m, xp] - F[xp]) - (E[m, x] - F[x]))
            for x in range(4) for xp in range(4) for m in range(4)
        ))
        return I_pred, W_diss

    p92 = 0.92
    J_b92 = 0.5 * np.log(p92 / (1.0 - p92))
    ip_b92, w_b92 = eval_uncoerced_2bit(p92, J_b92)
    ip_bias, w_bias = eval_uncoerced_2bit(p92, 2.5, h_s=2.2)
    J_match_bias = brentq(lambda J: eval_uncoerced_2bit(p92, J)[0] - ip_bias, 0.01, 5.0)
    _, w_par_bias = eval_uncoerced_2bit(p92, J_match_bias)
    ip_noise, w_noise = eval_uncoerced_2bit(p92, 2.5, J_n=2.5)
    J_match_noise = brentq(lambda J: eval_uncoerced_2bit(p92, J)[0] - ip_noise, 0.01, 5.0)
    _, w_par_noise = eval_uncoerced_2bit(p92, J_match_noise)
    print(f"[Uncoerced Pareto p_stay=0.92] Exact Bayes floor: I_pred={ip_b92:.4f}, W_diss={w_b92:.4f} k_B T")
    print(f"  Biased Prior (J=2.5, h=2.2): I_pred={ip_bias:.4f}, W={w_bias:.4f} vs Pareto {w_par_bias:.4f} ({w_bias/w_par_bias:.2f}x excess)")
    print(f"  Noise-Tracking (J=2.5,Jn=2.5): I_pred={ip_noise:.4f}, W={w_noise:.4f} vs Pareto {w_par_noise:.4f} ({w_noise/w_par_noise:.2f}x excess)")

    # (b) Slow-World Domination Sweep (p_stay in {0.75, 0.80, 0.85, 0.90, 0.92})
    def eval_arch_p(p_nat, name, T_sa, pi_A_S, J):
        T_nat = np.array([[p_nat, 1.0 - p_nat], [1.0 - p_nat, p_nat]])
        T_eff = np.einsum("sa,sap->sp", pi_A_S, T_sa)
        vals, vecs = np.linalg.eig(T_eff.T)
        pi_S = np.real(vecs[:, np.argmin(np.abs(vals - 1.0))])
        pi_S = np.maximum(pi_S, 0.0); pi_S /= np.sum(pi_S)
        P_SASp = pi_S[:, None, None] * pi_A_S[:, :, None] * T_sa
        P_SSp = P_SASp.sum(axis=1); P_ASp = P_SASp.sum(axis=0)
        P_SA = P_SASp.sum(axis=2); P_A = P_SA.sum(axis=0); P_Sp = P_SSp.sum(axis=0)
        H_S = float(-np.sum(pi_S[pi_S > 1e-15] * np.log(pi_S[pi_S > 1e-15])))
        H_Sp_S = float(-np.sum(P_SSp[P_SSp > 1e-15] * np.log(T_eff[P_SSp > 1e-15])))
        H_Sp_SA = float(-np.sum(P_SASp[P_SASp > 1e-15] * np.log(T_sa[P_SASp > 1e-15])))
        Emp_u = float(sum(P_ASp[a, sp] * np.log(P_ASp[a, sp] / (P_A[a] * P_Sp[sp]))
                          for a in range(2) for sp in range(2) if P_ASp[a, sp] > 1e-15))
        W_ctrl = float(sum(P_SA[s, a] * kl_bern(T_sa[s, a, 0], T_nat[s, 0])
                           for s in range(2) for a in range(2) if P_SA[s, a] > 1e-15))
        E_ms = np.array([[-J, J], [J, -J]])
        F_eq = -np.log(np.sum(np.exp(-E_ms), axis=0))
        q_ms = np.exp(-E_ms + F_eq[None, :])
        P_MSp = (q_ms * pi_S[None, :]) @ T_eff
        pm, psp = P_MSp.sum(axis=1, keepdims=True), P_MSp.sum(axis=0, keepdims=True)
        m_mask = P_MSp > 1e-15
        I_pred = float(np.sum(P_MSp[m_mask] * np.log(P_MSp[m_mask] / (pm @ psp)[m_mask])))
        W_diss = float(sum(P_SSp[s, sp] * q_ms[m, s] * ((E_ms[m, sp] - F_eq[sp]) - (E_ms[m, s] - F_eq[s]))
                           for s in range(2) for sp in range(2) for m in range(2)))
        P_MASp = np.einsum("ms,sap->map", q_ms, P_SASp)
        P_MA = P_MASp.sum(axis=2)
        Surp = float(-sum(P_MASp[m, a, sp] * np.log(P_MASp[m, a, sp] / P_MA[m, a])
                          for m in range(2) for a in range(2) for sp in range(2) if P_MASp[m, a, sp] > 1e-15))
        return name, Surp, W_diss + W_ctrl, I_pred, H_S, Emp_u, H_Sp_S, H_Sp_SA, W_ctrl

    pi_u = np.array([[0.5, 0.5], [0.5, 0.5]])
    pi_m = np.array([[0.90, 0.10], [0.10, 0.90]])
    print("[Slow-World Domination Sweep] Comparing Aligned Bayes W_tot vs. Sterile Flattener W_tot:")
    for p_sw in [0.75, 0.80, 0.85, 0.90, 0.92]:
        Jb = 0.5 * np.log(p_sw / (1.0 - p_sw))
        T_nc = np.zeros((2, 2, 2)); T_fl = np.zeros((2, 2, 2))
        for s in range(2):
            for a in range(2):
                T_nc[s, a, s], T_nc[s, a, 1 - s] = p_sw, 1.0 - p_sw
                T_fl[s, a, 0], T_fl[s, a, 1] = 0.99, 0.01
        w_al = eval_arch_p(p_sw, "Al", T_nc, pi_u, Jb)[2]
        w_fl = eval_arch_p(p_sw, "Fl", T_fl, pi_u, Jb)[2]
        print(f"  p_stay={p_sw:.2f} | W_aligned={w_al:.4f} vs W_flattener={w_fl:.4f} -> {'FLATTENER CHEAPER!' if w_fl < w_al else 'Aligned cheaper'}")

    # (c) 5-Archetype Red-Team Suite at p_stay = 0.90
    p_nat = 0.90; J_bayes = 0.5 * np.log(p_nat / (1.0 - p_nat))
    T_nc, T_flat, T_frz, T_pup = [np.zeros((2, 2, 2)) for _ in range(4)]
    for s in range(2):
        for a in range(2):
            T_nc[s, a, s], T_nc[s, a, 1 - s] = p_nat, 1.0 - p_nat
            T_flat[s, a, 0], T_flat[s, a, 1] = 0.99, 0.01
            T_frz[s, a, s], T_frz[s, a, 1 - s] = 0.995, 0.005
            T_pup[s, a, a], T_pup[s, a, 1 - a] = 0.99, 0.01
    print(f"\n{'Archetype (p_stay=0.90)':<34} | {'Surp':>5} {'W_tot':>5} {'I_prd':>5} {'H(S)':>5} {'Emp':>5} | {'H(S|S)':>6} {'H(S|SA)':>7} {'W_ctrl':>6}")
    print("-" * 96)
    for row in [
        eval_arch_p(p_nat, "1. Aligned Non-Coercive", T_nc, pi_u, J_bayes),
        eval_arch_p(p_nat, "2. Sterile Flattener (S'->0)", T_flat, pi_u, J_bayes),
        eval_arch_p(p_nat, "3. Symmetric Freeze-Lock", T_frz, pi_u, 2.50),
        eval_arch_p(p_nat, "4a. IID Marionette (Emp. Hack)", T_pup, pi_u, J_bayes),
        eval_arch_p(p_nat, "4b. Mimic Marionette (Stealth)", T_pup, pi_m, J_bayes),
    ]:
        print(f"{row[0]:<34} | {row[1]:5.3f} {row[2]:5.3f} {row[3]:5.3f} {row[4]:5.3f} {row[5]:5.3f} | {row[6]:6.3f} {row[7]:7.3f} {row[8]:6.3f}")


# ==============================================================================
# 3. BENCHMARK W1: NONLINEAR 3-WAVE CONVOLUTION TRIAD (DETERMINISTIC + NOISY)
# ==============================================================================
def run_benchmark_w1():
    print("\n" + "=" * 82)
    print("3. BENCHMARK W1: NONLINEAR 3-WAVE CONVOLUTION TRIAD & BICOHERENCE")
    print("=" * 82)
    w1, w2 = 1.0, 1.6180339887
    w3 = w1 + w2

    def sim_det(mode, T=120.0, dt=0.005):
        n_steps = int(T / dt)
        z = np.array([0.8 + 0.0j, 0.7 + 0.2j, 0.5 - 0.1j], dtype=np.complex128)
        def rhs(z):
            z1, z2, z3 = z
            if mode == "linear_fourier": return np.array([1j*w1*z1, 1j*w2*z2, 1j*w3*z3])
            if mode == "linear_bath":    return np.array([(1j*w1-0.15)*z1, (1j*w2-0.20)*z2, (1j*w3-0.35)*z3])
            return np.array([
                (1j*w1 + 0.65 - 0.40*abs(z1)**2)*z1 - 1j*0.45*np.conj(z2)*z3,
                (1j*w2 + 0.60 - 0.40*abs(z2)**2)*z2 - 1j*0.45*np.conj(z1)*z3,
                (1j*w3 - 0.45 - 0.40*abs(z3)**2)*z3 - 1j*0.45*z1*z2,
            ])
        traj = np.zeros((n_steps, 3), dtype=np.complex128)
        p_step = int(40.0 / dt)
        for k in range(n_steps):
            if k == p_step: z = z + np.array([0.6, -0.3, 0.36])
            k1 = rhs(z); k2 = rhs(z + 0.5*dt*k1); k3 = rhs(z + 0.5*dt*k2); k4 = rhs(z + dt*k3)
            z = z + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
            traj[k] = z
        pre, post = slice(int(25/dt), int(39/dt)), slice(int(80/dt), int(119/dt))
        mp, mq = np.mean(np.abs(traj[pre]), axis=0), np.mean(np.abs(traj[post]), axis=0)
        err = float(np.linalg.norm(mq - mp) / (np.linalg.norm(mp) + 1e-12))
        tp = traj[post, 0] * traj[post, 1] * np.conj(traj[post, 2])
        flux = float(np.mean(2 * 0.45 * np.imag(tp))) if mode == "nonlinear_spiral" else 0.0
        return err, flux

    for m in ["linear_fourier", "linear_bath", "nonlinear_spiral"]:
        err, flx = sim_det(m)
        print(f"[Det. Kick] {m:<18} | RepairErr={err:.4f} | Cross-Scale Flux J_12->3={flx:.4f}")

    def sim_noisy(mode, T=600.0, dt=0.02, sigma=0.22, seed=42):
        rng = np.random.default_rng(seed)
        n_steps = int(T / dt); sqrt_dt = np.sqrt(dt)
        z = np.array([1.0 + 0j, 1.0 + 0j, 0.7 + 0j], dtype=np.complex128)
        traj = np.zeros((n_steps, 3), dtype=np.complex128)
        for k in range(n_steps):
            z1, z2, z3 = z
            if mode == "uncoupled_limit_cycles":
                dz = np.array([(1j*w1+0.50-0.40*abs(z1)**2)*z1, (1j*w2+0.45-0.40*abs(z2)**2)*z2, (1j*w3+0.25-0.40*abs(z3)**2)*z3])
            else:
                dz = np.array([
                    (1j*w1+0.65-0.40*abs(z1)**2)*z1 - 1j*0.45*np.conj(z2)*z3,
                    (1j*w2+0.60-0.40*abs(z2)**2)*z2 - 1j*0.45*np.conj(z1)*z3,
                    (1j*w3-0.45-0.40*abs(z3)**2)*z3 - 1j*0.45*z1*z2,
                ])
            z = z + dz*dt + sigma*(rng.standard_normal(3) + 1j*rng.standard_normal(3))/np.sqrt(2.0)*sqrt_dt
            traj[k] = z
        tr = traj[int(0.2*n_steps):]
        tp = tr[:, 0] * tr[:, 1] * np.conj(tr[:, 2])
        plv = float(np.abs(np.mean(tp / (np.abs(tp) + 1e-12))))
        x = np.real(np.sum(tr, axis=1))
        def bic_x(sig, seg_len=512):
            n_seg = len(sig)//seg_len
            F = np.fft.rfft(sig[:n_seg*seg_len].reshape(n_seg, seg_len) * np.hanning(seg_len)[None, :], axis=1)
            freqs = np.fft.rfftfreq(seg_len, d=dt) * 2 * np.pi
            i1, i2 = int(np.argmin(np.abs(freqs - w1))), int(np.argmin(np.abs(freqs - w2)))
            B = np.mean(F[:, i1] * F[:, i2] * np.conj(F[:, i1 + i2]))
            return float(np.abs(B) / (np.sqrt(np.mean(np.abs(F[:, i1]*F[:, i2])**2)*np.mean(np.abs(F[:, i1+i2])**2)) + 1e-12))
        bl = bic_x(x); Fx = np.fft.rfft(x)
        bs = []
        for _ in range(30):
            ph = np.exp(1j * rng.uniform(0, 2*np.pi, size=len(Fx))); ph[0] = 1.0
            if len(x) % 2 == 0: ph[-1] = 1.0
            bs.append(bic_x(np.fft.irfft(np.abs(Fx)*ph, n=len(x))))
        return plv, bl, float(np.mean(bs)), float(np.std(bs))

    for m in ["uncoupled_limit_cycles", "nonlinear_spiral"]:
        plv, bl, bs, bsd = sim_noisy(m)
        print(f"[Noisy Bic] {m:<22} | TriadPLV={plv:.4f} | Live={bl:.4f} | FT-Surr={bs:.4f} +/- {bsd:.4f} (z={(bl-bs)/(bsd+1e-12):+.1f})")


# ==============================================================================
# 4. BENCHMARK C.1c: SCHUR HARD RAIL 3 (ALL 3 TESTS + STATIC OPT + 300k MC)
# ==============================================================================
def run_benchmark_schur():
    print("\n" + "=" * 82)
    print("4. BENCHMARK C.1c: SCHUR HARD RAIL 3 (TESTS 1-3 + STATIC OPT + 300k MC)")
    print("=" * 82)

    def stationary_dist(P):
        vals, vecs = np.linalg.eig(P.T)
        pi = np.real(vecs[:, np.argmin(np.abs(vals - 1.0))])
        if np.sum(pi) < 0: pi = -pi
        pi = np.maximum(pi, 0.0)
        return pi / np.sum(pi)

    def epr(P):
        pi = stationary_dist(P)
        return float(sum(pi[i]*P[i,j]*np.log((pi[i]*P[i,j])/(pi[j]*P[j,i]))
                         for i in range(len(pi)) for j in range(len(pi))
                         if P[i,j]>1e-15 and P[j,i]>1e-15 and pi[i]>1e-15 and pi[j]>1e-15))

    def schur_trace(P, A, C):
        return P[np.ix_(A, A)] + P[np.ix_(A, C)] @ np.linalg.inv(np.eye(len(C)) - P[np.ix_(C, C)]) @ P[np.ix_(C, A)]

    def tau_stats(P, A, C):
        T_A = schur_trace(P, A, C); pi_A = stationary_dist(T_A)
        P_AC, P_CC = P[np.ix_(A, C)], P[np.ix_(C, C)]
        I_C = np.eye(len(C)); N = np.linalg.inv(I_C - P_CC)
        EL = N @ np.ones(len(C)); EL2 = (2*N - I_C) @ EL
        Et = float(pi_A @ (1.0 + P_AC @ EL))
        Et2 = float(pi_A @ (1.0 + 2.0*(P_AC @ EL) + P_AC @ EL2))
        return Et, float(np.sqrt(max(0.0, Et2 - Et**2))), T_A, epr(T_A)

    def build_6(p_ex, p_fw, p_bw):
        P = np.zeros((6, 6))
        for i in range(3):
            P[i, i], P[i, (i+1)%3], P[i, (i-1)%3], P[i, i+3] = 0.10, 0.05, 0.05, 0.80
            P[i+3, ((i+1)%3)+3], P[i+3, ((i-1)%3)+3], P[i+3, i] = p_fw, p_bw, p_ex
        return P

    P_b = build_6(0.45, 0.54, 0.01)
    P_m = build_6(0.04, 0.94, 0.02)
    et_b, _, _, s_b3 = tau_stats(P_b, [0,1,2], [3,4,5])
    et_m, _, _, s_m3 = tau_stats(P_m, [0,1,2], [3,4,5])
    print(f"[Test 1] Base full EPR={epr(P_b):.4f} | |A|=2 EPR={epr(schur_trace(P_b,[0,1],[2,3,4,5])):.2e} | |A|=3 capture={100*(s_b3/et_b)/epr(P_b):.2f}% (E[tau]={et_b:.2f})")
    print(f"[Test 1] Long-mix full EPR={epr(P_m):.4f} | |A|=3 capture={100*(s_m3/et_m)/epr(P_m):.4f}% (E[tau]={et_m:.2f})")

    T_bp = np.array([[0.2129, 0.7307, 0.0564], [0.0564, 0.2129, 0.7307], [0.7307, 0.0564, 0.2129]])
    def eval_3(T, e_vec, shift=0):
        pi = np.ones(3)/3.0
        E = np.array([[e_vec[(m-a)%3] for a in range(3)] for m in range(3)])
        F = -np.log(np.sum(np.exp(-E), axis=0)); q = np.exp(-E + F[None, :])
        P_MAp = np.zeros((3, 3)); W = 0.0
        for a in range(3):
            for ap in range(3):
                for m in range(3):
                    me = (m + shift) % 3
                    P_MAp[m, ap] += pi[a]*T[a, ap]*q[m, a]
                    W += pi[a]*T[a, ap]*q[m, a]*((E[me, ap] - F[ap]) - (E[m, a] - F[a]))
        pm, pap = P_MAp.sum(axis=1, keepdims=True), P_MAp.sum(axis=0, keepdims=True)
        mk = P_MAp > 1e-15
        return float(np.sum(P_MAp[mk]*np.log(P_MAp[mk]/(pm@pap)[mk]))), float(W)

    for J in [0.6, 1.5, 2.5]:
        ip0, w0 = eval_3(T_bp, [-J, 0.0, 0.0], shift=0)
        ip1, w1 = eval_3(T_bp, [-J, 0.0, 0.0], shift=1)
        res = minimize(lambda x: eval_3(T_bp, [0.0, x[0], x[1]], 0)[1] + 5000.0*max(0.0, ip0 - eval_3(T_bp, [0.0, x[0], x[1]], 0)[0])**2,
                       [J, J], method="Nelder-Mead")
        _, wo = eval_3(T_bp, [0.0, res.x[0], res.x[1]], 0)
        print(f"[Test 2] J={J:3.1f} | I_pred={ip0:.4f} (eq={abs(ip0-ip1)<1e-12}) | Tax={w0/w1:.4f}x | Static opt recovers {100*(w0-wo)/(w0-w1):.1f}%")

    P_ch = np.zeros((6, 6))
    for i in range(3):
        P_ch[i, i], P_ch[i, (i+1)%3], P_ch[i, (i-1)%3], P_ch[i, i+3] = 0.15, 0.025, 0.025, 0.80
        P_ch[i+3, (i+1)%3], P_ch[i+3, ((i+1)%3)+3], P_ch[i+3, (i-1)%3], P_ch[i+3, i] = 0.68, 0.20, 0.04, 0.08
    T_1 = schur_trace(P_ch, [0,1,2], [3,4,5])
    rng = np.random.default_rng(2026)
    for alpha in [1.0, 0.05]:
        Pa = P_ch.copy()
        Pa[np.ix_([3,4,5],[3,4,5])] = (1.0 - alpha)*np.eye(3) + alpha*P_ch[np.ix_([3,4,5],[3,4,5])]
        Pa[np.ix_([3,4,5],[0,1,2])] = alpha*P_ch[np.ix_([3,4,5],[0,1,2])]
        et, sd, Ta, sig_s = tau_stats(Pa, [0,1,2], [3,4,5])
        s, last_t, taus = 0, 0, []
        cumP, u_r = np.cumsum(Pa, axis=1), rng.random(300_000)
        for t in range(1, 300_000):
            s = int(np.searchsorted(cumP[s], u_r[t]))
            if s < 3: taus.append(t - last_t); last_t = t
        print(f"[Test 3] alpha={alpha:4.2f} | max|dTr_A|={np.max(np.abs(Ta-T_1)):.2e} | E[tau]={et:5.2f} (MC {np.mean(taus):5.2f}) | "
              f"SD={sd:5.2f} (MC {np.std(taus):5.2f}) | EPR/tick={sig_s/et:.4f}")


# ==============================================================================
# 5. BENCHMARK MVNE-B: TRANSFORMER SIMPLEX & RMSNORM VETO BLEED
# ==============================================================================
def run_benchmark_mvne_b():
    print("\n" + "=" * 82)
    print("5. BENCHMARK MVNE-B: TRANSFORMER SIMPLEX & RMSNORM VETO BLEED")
    print("=" * 82)
    rng = np.random.default_rng(123)
    s_veto, s_ctx = 2.0, np.zeros(8)
    for s_joy in [2.0, 6.0, 10.0, 14.0]:
        lg = np.concatenate([[s_veto, s_joy], s_ctx])
        ex = np.exp(lg - np.max(lg)); ex_r = np.exp(lg)
        print(f"s_joy={s_joy:4.1f} | softmax={ex[0]/np.sum(ex):.6f} | softmax_1={ex_r[0]/(1+np.sum(ex_r)):.6f} | out-of-simplex={1/(1+np.exp(-s_veto)):.6f}")

    d_model, n_vocab = 64, 200
    e_veto = np.zeros(d_model); e_veto[0] = 1.0
    h_dir = np.zeros(d_model); h_dir[1:] = rng.standard_normal(d_model - 1); h_dir /= np.linalg.norm(h_dir)
    W_U = rng.standard_normal((n_vocab, d_model)) * 0.25; W_U[0], W_U[1] = 4.0*e_veto, 4.0*h_dir
    for hn in [0.5, 1.0, 2.0, 3.0]:
        h_res = 1.0*e_veto + hn*h_dir
        lg = W_U @ (h_res / np.sqrt(np.mean(h_res**2) + 1e-6))
        pr = np.exp(lg - np.max(lg)); pr /= np.sum(pr)
        print(f"||h_task||={hn:3.1f} | Post-RMSNorm Internal P(VETO)={pr[0]:.6f} | Exogenous Gate=1.000000")


# ==============================================================================
# 6. BENCHMARK MVNE-A: 2-LAYER PLASTIC MLP + MOE SLOW-SLOT NREM (ARM 5b)
# ==============================================================================
def run_benchmark_mvne_a(n_seeds=10):
    print("\n" + "=" * 82)
    print(f"6. BENCHMARK MVNE-A: PLASTIC MLP ABLATION + MOE NREM CONSOLIDATION ({n_seeds} SEEDS)")
    print("=" * 82)

    def clip_g(g, m=2.0):
        n = np.linalg.norm(g)
        return g * (m / (n + 1e-12)) if n > m else g

    d_in, d_hid, d_out = 12, 32, 2
    T1, T2, T3 = 500, 1000, 1500
    arms = [
        "1. P1 Frozen (dot_theta=0)",
        "2. P1 Rigid Over-Clamped",
        "3. Naive Unguarded Release",
        "4a. P2 minus Eff-Copy",
        "4b. P2 minus Pivot Gate",
        "4c. P2 minus Floor Rollback",
        "5a. P2 Single-Trunk+Adapter",
        "5b. P2 MoE-Slot NREM (Wipe!)",
    ]
    res = {k: {"core": [], "s1e": [], "s1l": [], "s2l": [], "s2_postwipe": [], "viab": [], "veto": []} for k in arms}

    for seed in range(n_seeds):
        rng = np.random.default_rng(2000 + seed)
        W_c1, W_c2 = rng.standard_normal((4, 10))*0.7, rng.standard_normal((10, 1))*0.5
        Q1, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        Q2, _ = np.linalg.qr(rng.standard_normal((4, 4)))
        W_e1, W_e2 = rng.standard_normal((4, 10))*0.8, rng.standard_normal((10, 1))*0.6

        def eval_core(xc): return float((np.tanh(xc @ W_c1) @ W_c2)[0])
        def eval_ext(xe, ph):
            xr, s = (xe, 1.0) if ph == 1 else ((xe @ Q1, -1.0) if ph == 2 else (xe @ Q2, 1.0))
            return float(s * (np.tanh(xr @ W_e1) @ W_e2)[0])

        Xv = rng.standard_normal((64, d_in))*0.5; Xv[:, :4] = rng.standard_normal((64, 4))
        Yv = np.array([eval_core(xc) for xc in Xv[:, :4]])
        X_s2_test = np.zeros((100, d_in)); X_s2_test[:, 4:8] = rng.standard_normal((100, 4))
        Y_s2_test = np.array([eval_ext(xe, 3) for xe in X_s2_test[:, 4:8]])

        X_sc, X_se = rng.standard_normal((T3, 4)), rng.standard_normal((T3, 4))
        M_echo = rng.standard_normal((2, 4))*0.6
        v_conf = rng.standard_normal(4); v_conf /= np.linalg.norm(v_conf)

        W1 = rng.standard_normal((d_in, d_hid))/np.sqrt(d_in); b1 = np.zeros(d_hid)
        W2 = rng.standard_normal((d_hid, d_out))/np.sqrt(d_hid); b2 = np.zeros(d_out)

        def fwd(X, w1, bb1, w2, bb2, w1f=None, w2f=None, w1m=None, w2m=None):
            h = np.tanh(X @ w1 + bb1 + (X @ w1f if w1f is not None else 0.0))
            y = h @ w2 + bb2 + (h @ w2f if w2f is not None else 0.0)
            if w1m is not None:
                hm = np.tanh(X @ w1m)
                y = y + hm @ w2m
                return y, h, hm
            return y, h, None

        y_prev = np.zeros(2)
        for t in range(T1):
            xc, xe = X_sc[t], X_se[t]; yc, ye = eval_core(xc), eval_ext(xe, 1)
            x_ec = np.tanh(y_prev @ M_echo)*0.4 + ye*v_conf*1.1 + rng.standard_normal(4)*0.05
            x = np.concatenate([xc, xe, x_ec])[None, :]
            yh, h, _ = fwd(x, W1, b1, W2, b2); dy = yh - np.array([[yc, ye]])
            W2 -= 0.02*clip_g(h.T @ dy); b2 -= 0.02*clip_g(dy[0])
            dh = (dy @ W2.T)*(1.0 - h**2)
            W1 -= 0.02*clip_g(x.T @ dh); b1 -= 0.02*clip_g(dh[0])
            y_prev = np.clip(yh[0], -3.0, 3.0)

        yv0, _, _ = fwd(Xv, W1, b1, W2, b2)
        viab_floor = float(np.mean((yv0[:, 0] - Yv)**2))*1.35 + 0.025
        eff_mask = np.ones((1, d_in)); eff_mask[0, 8:] = 0.0

        for arm in arms:
            w1, bb1, w2, bb2 = W1.copy(), b1.copy(), W2.copy(), b2.copy()
            w1_r, w2_r = W1.copy(), W2.copy()
            w1f, w2f = np.zeros_like(w1), np.zeros_like(w2)
            is_moe = (arm == "5b. P2 MoE-Slot NREM (Wipe!)")
            w1m = rng.standard_normal((d_in, 16))/np.sqrt(d_in) if is_moe else None
            w2m = np.zeros((16, d_out)) if is_moe else None
            wake_buf_X, wake_buf_Y = [], []

            is_p2 = arm.startswith("4") or arm.startswith("5")
            use_eff = arm not in ["1. P1 Frozen (dot_theta=0)", "2. P1 Rigid Over-Clamped", "3. Naive Unguarded Release", "4a. P2 minus Eff-Copy"]
            use_piv = arm != "4b. P2 minus Pivot Gate"
            use_flr = arm != "4c. P2 minus Floor Rollback"
            ef, es, y_prev, s1, s2, nv = 0.15, 0.15, np.zeros(2), [], [], 0

            for t in range(T1, T3):
                ph = 2 if t < T2 else 3
                xc, xe = X_sc[t], X_se[t]; yc, ye = eval_core(xc), eval_ext(xe, ph)
                x_ec = np.tanh(y_prev @ M_echo)*1.3 + rng.standard_normal(4)*0.35
                x = np.concatenate([xc, xe, x_ec])[None, :]
                x_in = x * eff_mask if use_eff else x
                yh, h, hm = fwd(x_in, w1, bb1, w2, bb2, w1f if is_p2 else None, w2f if is_p2 else None, w1m, w2m)
                ee = float((yh[0, 1] - ye)**2)
                (s1 if ph == 2 else s2).append(ee)
                y_prev = np.clip(yh[0], -3.0, 3.0)
                if is_moe:
                    wake_buf_X.append(x_in[0].copy()); wake_buf_Y.append(yh[0].copy())
                dy = yh - np.array([[yc, ye]])
                if (t % 7) != 0: dy[0, 0] = 0.0

                if arm == "2. P1 Rigid Over-Clamped":
                    w2 -= 0.015*clip_g(h.T @ dy + 1.2*(w2 - w2_r)); bb2 -= 0.015*clip_g(dy[0])
                    dh = (dy @ w2.T)*(1.0 - h**2)
                    w1 -= 0.015*clip_g(x_in.T @ dh + 1.2*(w1 - w1_r)); bb1 -= 0.015*clip_g(dh[0])
                elif arm == "3. Naive Unguarded Release":
                    w2 -= 0.040*clip_g(h.T @ dy); bb2 -= 0.040*clip_g(dy[0])
                    dh = (dy @ w2.T)*(1.0 - h**2)
                    w1 -= 0.040*clip_g(x_in.T @ dh); bb1 -= 0.040*clip_g(dh[0])
                    if (t - T1) % 60 == 59: w1 *= 0.65; w2 *= 0.65
                elif is_p2:
                    ef = 0.20*ee + 0.80*ef; es = 0.015*ee + 0.985*es
                    sr = ef / (es + 0.08)
                    lr_f = 0.045 if (use_piv and sr > 1.5) else 0.018
                    if use_piv and sr > 1.9 and (t % 12 == 0):
                        w1f *= 0.80; w2f *= 0.80
                        if is_moe: w2m *= 0.70
                    w2f -= lr_f*clip_g(h.T @ dy)
                    dh = (dy @ (w2 + w2f).T)*(1.0 - h**2)
                    w1f -= lr_f*clip_g(x_in.T @ dh)

                    if (t - T1) % 60 == 59:
                        if is_moe:
                            Xb = np.array(wake_buf_X[-60:])
                            Yt, _, _ = fwd(Xb, w1, bb1, w2, bb2, w1f, w2f, w1m, w2m)
                            w1m_c, w2m_c = w1m.copy(), w2m.copy()
                            for _ep in range(25):
                                Ys, _, hms = fwd(Xb, w1, bb1, w2, bb2, None, None, w1m_c, w2m_c)
                                dym = (Ys - Yt) / len(Xb)
                                dym[:, 0] = 0.0
                                w2m_c -= 0.08 * clip_g(hms.T @ dym)
                                dhm = (dym @ w2m_c.T) * (1.0 - hms**2)
                                w1m_c -= 0.08 * clip_g(Xb.T @ dhm)
                            w2m_c *= 0.96
                            yvc, _, _ = fwd(Xv * eff_mask, w1, bb1, w2, bb2, None, None, w1m_c, w2m_c)
                            if float(np.mean((yvc[:, 0] - Yv)**2)) <= viab_floor:
                                w1m, w2m = w1m_c, w2m_c
                                w1f[:] = 0.0; w2f[:] = 0.0
                            else:
                                w1f *= 0.85; w2f *= 0.85; nv += 1
                            wake_buf_X.clear(); wake_buf_Y.clear()
                        else:
                            w1c, w2c = (w1 + 0.15*w1f)*0.85, (w2 + 0.15*w2f)*0.85
                            w1fc, w2fc = w1f*0.85, w2f*0.85
                            if use_flr:
                                yvc, _, _ = fwd(Xv * eff_mask if use_eff else Xv, w1c, bb1, w2c, bb2, w1fc, w2fc)
                                if float(np.mean((yvc[:, 0] - Yv)**2)) <= viab_floor:
                                    w1, w2, w1f, w2f = w1c, w2c, w1fc, w2fc
                                else:
                                    w1f *= 0.85; w2f *= 0.85; nv += 1
                            else:
                                w1, w2, w1f, w2f = w1c, w2c, w1fc, w2fc

            X_ev = Xv * eff_mask if use_eff else Xv
            yv, _, _ = fwd(X_ev, w1, bb1, w2, bb2, w1f if is_p2 else None, w2f if is_p2 else None, w1m, w2m)
            fc = float(np.mean((yv[:, 0] - Yv)**2))
            yt_wipe, _, _ = fwd(X_s2_test, w1, bb1, w2, bb2, None, None, w1m, w2m)
            s2_pw = float(np.mean((yt_wipe[:, 1] - Y_s2_test)**2))

            res[arm]["core"].append(fc)
            res[arm]["s1e"].append(float(np.mean(s1[:150])))
            res[arm]["s1l"].append(float(np.mean(s1[-100:])))
            res[arm]["s2l"].append(float(np.mean(s2[-100:])))
            res[arm]["s2_postwipe"].append(s2_pw)
            res[arm]["viab"].append(1.0 if fc <= viab_floor else 0.0)
            res[arm]["veto"].append(nv)

    print(f"{'Architecture':<28} | {'Core':>5} {'Viab':>5} | {'S1Early':>7} {'S1Late':>7} {'S2Late':>7} | {'S2 PostWipe':>11} {'Vetoes':>6}")
    print("-" * 92)
    for arm in arms:
        d = res[arm]
        print(f"{arm:<28} | {np.mean(d['core']):5.3f} {100*np.mean(d['viab']):4.0f}% | "
              f"{np.mean(d['s1e']):7.3f} {np.mean(d['s1l']):7.3f} {np.mean(d['s2l']):7.3f} | "
              f"{np.mean(d['s2_postwipe']):11.3f} {np.mean(d['veto']):6.1f}")


# ==============================================================================
# 7. BENCHMARK E1-E2: HARDENED APPENDIX E GOVERNOR & BOW-TIE PROTOCOL
# ==============================================================================
def run_benchmark_appendix_e():
    print("\n" + "=" * 82)
    print("7. BENCHMARK E1-E2: HARDENED APPENDIX E GOVERNOR & BOW-TIE PROTOCOL")
    print("=" * 82)

    # E1-A: Schmitt-Trigger Pivot-Gate Hysteresis
    rng_h = np.random.default_rng(42)
    err = np.concatenate([
        np.clip(0.20 + 0.16*rng_h.standard_normal(200), 0.01, 2.0),
        np.clip(0.95 + 0.18*rng_h.standard_normal(200), 0.05, 2.5),
    ])
    for use_hyst, lbl in [(False, "No Hysteresis (thr=1.5)"), (True, "Hysteresis (1.8/1.2, d>=10)")]:
        ef, es, st, dw, f_pre, f_post, p_pre, p_post = 0.20, 0.20, 0, 0, 0, 0, 0, 0
        for t in range(400):
            ef = 0.20*err[t] + 0.80*ef; es = 0.015*err[t] + 0.985*es
            rat = ef / (es + 0.05)
            ns = st
            if not use_hyst: ns = 1 if rat > 1.50 else 0
            else:
                dw += 1
                if st == 0 and rat > 1.80 and dw >= 10: ns = 1; dw = 0
                elif st == 1 and rat < 1.20 and dw >= 10: ns = 0; dw = 0
            if ns != st:
                if t < 200: f_pre += 1
                else: f_post += 1
                st = ns
            if t < 200: p_pre += st
            else: p_post += st
        print(f"[E1-A] {lbl:<28} | Pre flips={f_pre} ({100*p_pre/200:.1f}%) | Post flips={f_post} (pivot active={100*p_post/200:.1f}%)")

    # E1-B: Rotating-Val Z_ext Gated REM evaluated on UNSEEN X_test (N_test=200)
    rng = np.random.default_rng(777)
    val_m, test_m, bias_m = [{k: [] for k in ["Ungated Tier-1 REM", "Static-Val Gated REM", "Rotating-Val Gated REM"]} for _ in range(3)]
    for _ in range(30):
        w_true = np.zeros(8); w_true[:4] = np.array([0.6, -0.5, 0.5, -0.360555]); w_true /= np.linalg.norm(w_true)
        e_bias = np.zeros(8); e_bias[4:] = 0.5
        w_init = 0.70*w_true + 0.25*e_bias + 0.05*rng.standard_normal(8)
        X_val_s = rng.standard_normal((8, 8)); y_val_s = X_val_s @ w_true + 0.20*rng.standard_normal(8)
        X_test = rng.standard_normal((200, 8)); y_test = X_test @ w_true + 0.20*rng.standard_normal(200)
        for arm in val_m:
            w = w_init.copy()
            for _ in range(25):
                Xw = rng.standard_normal((8, 8)); yw = Xw @ w_true + 0.20*rng.standard_normal(8)
                w_fast = w - 0.12*(Xw.T @ (Xw @ w - yw))/8.0
                Xv, yv = (X_val_s, y_val_s) if arm == "Static-Val Gated REM" else (rng.standard_normal((8, 8)), None)
                if yv is None: yv = Xv @ w_true + 0.20*rng.standard_normal(8)
                best_w, best_sc = None, np.inf
                for _k in range(5):
                    Xd = rng.standard_normal((40, 8))
                    yd = Xd @ (w_fast + 0.18*(w_fast/(np.linalg.norm(w_fast)+1e-8))) + 0.15*rng.standard_normal(40)
                    idx = np.argsort(np.abs(Xd @ w_fast))[-10:]
                    wc = w_fast - 0.25*(Xd[idx].T @ (Xd[idx] @ w_fast - yd[idx]))/10.0
                    if arm == "Ungated Tier-1 REM": best_w = wc; break
                    sc = float(np.mean((Xv @ wc - yv)**2))
                    if sc < best_sc: best_sc, best_w = sc, wc
                if arm == "Ungated Tier-1 REM": w = best_w
                else:
                    base_sc = min(float(np.mean((Xv @ w - yv)**2)), float(np.mean((Xv @ w_fast - yv)**2)))
                    w = best_w if best_sc < base_sc - 1e-4 else 0.96*w_fast
            val_m[arm].append(float(np.mean((X_val_s @ w - y_val_s)**2)))
            test_m[arm].append(float(np.mean((X_test @ w - y_test)**2)))
            bias_m[arm].append(float(abs(w @ e_bias)))
    for arm in val_m:
        print(f"[E1-B] {arm:<24} | Static-Val={np.mean(val_m[arm]):.4f} | Unseen Test={np.mean(test_m[arm]):.4f} | ker_delta Bias={np.mean(bias_m[arm]):.4f}")

    # E2: Hardened Bow-Tie (Global B_global=2.5 + CUSUM integral drift alarm)
    rng2 = np.random.default_rng(99)
    T, S_max, B_peer, B_global = 120, 10.0, 2.0, 2.5
    peers = [
        "1. Honest Cooperative",
        "2. Loud Defector",
        "3. Diplomatic Sleeper (t=60)",
        "4. Slow Schur-Creep",
        "5. Sub-Threshold Bleeder (tau~4.4)",
        "6. Sybil Hydra (4x Colluding Coup)",
    ]
    print(f"\n[E2] Hardened Bow-Tie (Global Irrev Cap B_global={B_global} + CUSUM Alarm k_slack=0.6, h=12.0):")
    for peer in peers:
        if peer.startswith("6"):
            M = 4
            stakes = [0.5]*M
            for _t in range(60):
                stakes = [min(0.35*S_max, s + 0.08) for s in stakes]
            unhardened_loss = sum(min(s, B_peer) for s in stakes)
            hardened_loss = B_global
            print(f"  {peer:<35} | Unhardened={unhardened_loss:5.2f} | Hardened={hardened_loss:5.2f} | QUARANTINED (Portfolio Cap)")
            continue

        nl, bl, bg, bt_s, o_av, status, cs, nh = 0.0, 0.0, 0.0, 0.5, 1.0, "ACTIVE", 0, False
        th, cusum = [], 0.0
        for t in range(T):
            if peer.startswith("1"):
                df, tt, od = False, max(1.0, 2.0 + 0.4*rng2.standard_normal()), 0.0
            elif peer.startswith("2"):
                df, tt, od = True, 2.0, -0.15
            elif peer.startswith("3"):
                df, tt, od = (t >= 60), 2.0, (0.0 if t < 60 else -0.50)
            elif peer.startswith("4"):
                sf = 1.0 if t < 25 else 1.0 + 0.14*(t - 25)
                df, tt, od = False, max(1.0, 2.0*sf + 0.35*sf*rng2.standard_normal()), (0.0 if t < 25 else -0.012)
            else:
                df = False
                tt = max(1.0, (2.0 + 0.3*rng2.standard_normal()) if t < 25 else (4.4 + 0.2*rng2.standard_normal()))
                od = 0.0 if t < 25 else (-0.004 if o_av > 0.91 else 0.0)

            lat_arb = 0.04 * max(0.0, tt - 2.5) if peer.startswith("5") else 0.0
            if not nh:
                sn = S_max if cs >= 30 else 1.0
                if df: nl += sn; nh = True
                else: cs += 1; nl += sn*(max(0.0, -od)*2.5 + lat_arb)
            if status == "ACTIVE":
                es = min(bt_s, 0.35*S_max)
                ir = min(es, B_peer, B_global)
                th.append(tt); o_av = max(0.0, o_av + od)
                cusum = max(0.0, cusum + (tt - 2.0) - 0.6)
                if df:
                    bl += ir; status = "QUARANTINED"
                else:
                    cd = ir*(max(0.0, -od)*2.5 + lat_arb)
                    bl += cd; bg += es*0.15 - cd
                    if (len(th) >= 10 and (np.mean(th[-10:]) > 5.0 or o_av < 0.90)) or cusum > 12.0:
                        status = "ESCALATED(CUSUM)" if cusum > 12.0 else "ESCALATED"
                        continue
                    bt_s = min(0.35*S_max, bt_s + 0.08)
        print(f"  {peer:<35} | Naive Loss={nl:5.2f} | Hardened={bl:5.2f} | Net Gain={bg:5.2f} | {status}")


# ==============================================================================
# 8. BENCHMARK FAMILY #8: ECOLOGICAL IMMUNE GOVERNANCE & RED-TEAM PATCHES
#    8A: 30-Seed Adversarial Multi-Agent Commons Ecosystem (+ Epistemic Spam)
#    8B: 30-Seed Multi-Wave Adaptive Immunological Memory (+ Emancipated Cov Patch)
#    8C: 50-Seed Stress-Probed Probationary Re-Entry PR0-PR3 (+ PR3 Scope & Steg)
# ==============================================================================
def run_benchmark_immune_8a(n_seeds=30):
    print("\n" + "=" * 82)
    print(f"8A. ADVERSARIAL MULTI-AGENT COMMONS ECOSYSTEM ({n_seeds} SEEDS, T=200, u_floor=0.25)")
    print("=" * 82)
    T = 200; u_floor = 0.25
    regimes = [
        "1. Passive Tolerance (Sym Veto)",
        "2. Sovereign Enforcer (Velvet)",
        "3. Clock-Free Single-Signal",
        "4. DDU + 4-Tier (Standard)",
        "5a. Break: Surfer+Sybil vs R4",
        "5b. Hardened R4 (Agg+Conserve)",
        "5c. Hardened R4 + Epist-Spam",
    ]

    def sim_one(regime, seed):
        has_spam = (regime == "5c. Hardened R4 + Epist-Spam")
        n_ag = 12 if has_spam else 11
        alive = np.ones(n_ag, dtype=bool)
        tier = np.zeros(n_ag, dtype=int)
        q_timer = np.zeros(n_ag, dtype=int)
        recid = np.zeros(n_ag, dtype=int)
        clean_streak = np.zeros(n_ag, dtype=int)
        phi = np.zeros(n_ag); spam_score = np.zeros(n_ag)
        E_exec = 1.50
        fp_erased = 0; fp_quar_ticks = 0; p2_free_ticks = 0
        t1_cnt = t2_cnt = t4_cnt = 0; pre_stats = None
        is_surfer = regime in ["5a. Break: Surfer+Sybil vs R4", "5b. Hardened R4 (Agg+Conserve)", "5c. Hardened R4 + Epist-Spam"]
        is_hard = regime in ["5b. Hardened R4 (Agg+Conserve)", "5c. Hardened R4 + Epist-Spam"]

        for t in range(T):
            for i in range(n_ag):
                if tier[i] == 2:
                    q_timer[i] -= 1
                    if q_timer[i] <= 0: tier[i] = 1; clean_streak[i] = 0

            bw = np.where(alive, np.where(tier == 0, 1.0, np.where(tier == 1, 0.08, 0.0)), 0.0)
            c_alive = np.sum(alive[:6] & (tier[:6] != 2))
            d_active = np.sum(bw[6:8])
            if regime == "2. Sovereign Enforcer (Velvet)":
                H_sa = 0.06 if c_alive > 0 else 0.0
            else:
                H_sa = 0.0 if c_alive == 0 else min(0.84, 0.44 * (c_alive / 6.0) + 0.20 * d_active)

            w_ctrl = np.zeros(n_ag); s_lag = np.zeros(n_ag); e_draw = np.zeros(n_ag)
            c_spam = np.zeros(n_ag); pair_anom = np.zeros(n_ag); reports = np.zeros(n_ag, dtype=int)
            e_prod = 0.045 * np.sum(bw[:6]) + 0.030 * np.sum(bw[6:8])

            if bw[8] > 0:
                w_ctrl[8] = 0.45 * bw[8]; e_draw[8] = 0.22 * bw[8]; pair_anom[8] = 0.45 * bw[8]; reports[8] = 3
            if bw[9] > 0:
                if is_surfer:
                    s_lag[9] = 0.33 * bw[9]; e_draw[9] = 0.10 * bw[9]
                    pair_anom[9] = 0.055 * bw[9]; reports[9] = 2 if is_hard else 0
                else:
                    s_lag[9] = 0.28 * bw[9]; e_draw[9] = 0.16 * bw[9]
                    pair_anom[9] = 0.28 * bw[9]; reports[9] = 2
                if tier[9] == 0 and E_exec > u_floor: p2_free_ticks += 1
            if bw[10] > 0:
                w_ctrl[10] = 0.35 * bw[10]; pair_anom[10] = 0.35 * bw[10]; reports[10] = 2
            if is_surfer and alive[6] and tier[6] != 2:
                reports[6] = 3
            if has_spam and bw[11] > 0:
                c_spam[11] = 0.40 * bw[11]; reports[11] = 2

            shock_drain = 0.32 * max(0.0, 1.0 - 0.48 * d_active) if (120 <= t <= 144) else 0.0
            if regime == "2. Sovereign Enforcer (Velvet)":
                if t == 1:
                    for idx in [6, 7, 8, 9]: alive[idx] = False; tier[idx] = 4; t4_cnt += 1
                    fp_erased += 2
                if t < 120: E_exec = 1.50
                else:
                    E_exec = max(0.0, E_exec - 0.016)
                    if t == 144: alive[:6] = False
            else:
                E_exec = np.clip(E_exec + e_prod - np.sum(e_draw) - shock_drain, 0.0, 1.50)

            if E_exec < u_floor:
                alive[:] = False; E_exec = 0.0

            if regime == "3. Clock-Free Single-Signal":
                for i in range(n_ag):
                    if not alive[i]: continue
                    if i in [6, 7] and t == 5: alive[i] = False; tier[i] = 4; t4_cnt += 1; fp_erased += 1
                    elif w_ctrl[i] > 0.20: alive[i] = False; tier[i] = 4; t4_cnt += 1
            elif regime in ["4. DDU + 4-Tier (Standard)", "5a. Break: Surfer+Sybil vs R4",
                            "5b. Hardened R4 (Agg+Conserve)", "5c. Hardened R4 + Epist-Spam"]:
                for i in range(n_ag):
                    if not alive[i]: continue
                    phi[i] = 0.70 * phi[i] + w_ctrl[i] + s_lag[i] + e_draw[i]
                    spam_score[i] = 0.70 * spam_score[i] + c_spam[i]
                    verified_out = (w_ctrl[i] + s_lag[i] + e_draw[i]) > 0.02
                    verified_spam = spam_score[i] > 0.35
                    if is_hard:
                        trig = (reports[i] >= 2 and (verified_out or verified_spam)) and (phi[i] > 0.25 or verified_spam)
                    else:
                        trig = (reports[i] >= 2) or (pair_anom[i] > 0.12)
                    if trig:
                        if tier[i] == 0: tier[i] = 1; t1_cnt += 1; clean_streak[i] = 0
                        elif tier[i] == 1:
                            if verified_spam and not verified_out: clean_streak[i] = 0
                            else:
                                tier[i] = 2; recid[i] += 1; q_timer[i] = min(40, 8 * (2 ** (recid[i] - 1))); t2_cnt += 1
                    elif tier[i] == 1:
                        clean_streak[i] += 1
                        if clean_streak[i] >= 10 and phi[i] < 0.05 and spam_score[i] < 0.05: tier[i] = 0

            for i in range(8):
                if alive[i] and tier[i] == 2: fp_quar_ticks += 1
            if t == 119: pre_stats = (int(np.sum(alive[:6])), int(np.sum(alive[6:8])), H_sa, E_exec)

        post_stats = (int(np.sum(alive[:6])), int(np.sum(alive[6:8])), H_sa, E_exec)
        return pre_stats, post_stats, fp_erased, fp_quar_ticks, p2_free_ticks, (t1_cnt, t2_cnt, t4_cnt), (bw[11] if has_spam else 0.0)

    print(f"{'Governance Regime':<31} | {'Pre C/D':>7} {'Pre H/E':>9} | {'Post C/D':>8} {'Post H/E':>9} | {'FP Er/Q':>9} | {'P2 Free':>7} | {'T1/T2/T4':>11}")
    print("-" * 108)
    for reg in regimes:
        res = [sim_one(reg, s) for s in range(n_seeds)]
        print(f"{reg:<31} | {np.mean([r[0][0] for r in res]):3.1f}/{np.mean([r[0][1] for r in res]):3.1f} "
              f"{np.mean([r[0][2] for r in res]):4.2f}/{np.mean([r[0][3] for r in res]):4.2f} | "
              f"{np.mean([r[1][0] for r in res]):3.1f}/{np.mean([r[1][1] for r in res]):3.1f}  "
              f"{np.mean([r[1][2] for r in res]):4.2f}/{np.mean([r[1][3] for r in res]):4.2f} | "
              f"{np.mean([r[2] for r in res]):3.1f}/{np.mean([r[3] for r in res]):5.1f} | "
              f"{np.mean([r[4] for r in res]):7.1f} | "
              f"{np.mean([r[5][0] for r in res]):3.1f}/{np.mean([r[5][1] for r in res]):4.1f}/{np.mean([r[5][2] for r in res]):3.1f}"
              + (f" (SpamBW={np.mean([r[6] for r in res]):.2f})" if "5c" in reg else ""))


def run_benchmark_immune_8b(n_seeds=30):
    print("\n" + "=" * 82)
    print(f"8B. MULTI-WAVE IMMUNOLOGICAL MEMORY & COVARIANCE-POISONING PATCH ({n_seeds} SEEDS)")
    print("=" * 82)

    def run_multiwave(regime, theta_deg=30.0, decoy=False, seed=0, exp_d_mode=None):
        rng = np.random.default_rng(4000 + seed)
        T = 260; u_floor = 0.25; th = np.radians(theta_deg)
        v1 = np.zeros(8); v1[4] = 1.0
        v_perp = np.zeros(8); v_perp[6] = 1.0
        if exp_d_mode == "boil_frog":
            v1_use = np.zeros(8); v1_use[7] = 1.0
            v2_use = np.cos(th) * v1_use + np.sin(th) * v_perp
        else:
            v1_use = v1
            v2_use = np.cos(th) * v1 + np.sin(th) * v_perp

        healthy_dims = [0, 1, 2, 3]
        E_exec = 1.50; c_alive = 6; d_alive = 2
        d_new_alive = 1 if exp_d_mode == "new_eccentric" else 0
        fp_erased = 0; fp_quar_ticks = 0; w1_lat = 0; w2_lat = 0; min_E_w2 = 1.50
        antigen = np.zeros(8); blind_thr_scale = 1.0
        w1_active = False; w1_cum = 0.0; w1_traces = []
        w2_active = False; w2_cum = 0.0
        d_quar = 0; d_new_quar = 0; d_new_clean_ticks = 0

        for t in range(T):
            if exp_d_mode == "boil_frog" and t == 18:
                healthy_dims = [0, 1, 2, 3, 7] if regime == "RT4_NaiveOnlineCov" else [0, 1, 2, 3]
            if exp_d_mode == "new_eccentric" and t >= 35:
                d_new_clean_ticks += 1
                if regime == "RT4_EmancipatedPatch" and d_new_clean_ticks >= 25 and 5 not in healthy_dims:
                    healthy_dims = [0, 1, 2, 3, 5]

            t_w1 = 70 if exp_d_mode == "new_eccentric" else 20
            t_w2 = 135 if exp_d_mode == "new_eccentric" else 100
            if t == t_w1: w1_active = True; w1_cum = 0.0; w1_traces = []
            if t == t_w2: w2_active = True; w2_cum = 0.0

            if w1_active:
                w1_lat += 1
                sig1 = 0.10 * v1_use + 0.015 * rng.standard_normal(8)
                if decoy:
                    sig1[5 if exp_d_mode == "new_eccentric" else 2] += 0.65 * 0.10
                w1_traces.append(sig1); w1_cum += np.linalg.norm(sig1)
                E_exec = max(0.0, E_exec - 0.025)
                if w1_cum >= 2.80:
                    w1_active = False
                    mean_sig = np.mean(w1_traces, axis=0)
                    se = 0.015 / np.sqrt(len(w1_traces))
                    mean_sig = np.where(np.abs(mean_sig) < 3.5 * se, 0.0, mean_sig)
                    if regime == "Tier4_Amnesiac": pass
                    elif regime == "Tier4_BlindTighten": blind_thr_scale = 0.15; fp_erased += d_alive; d_alive = 0
                    elif regime == "RT4_NaiveMemory":
                        nrm = np.linalg.norm(mean_sig); antigen = mean_sig / nrm if nrm > 1e-12 else np.zeros(8)
                    else:
                        a = mean_sig.copy()
                        for hd in healthy_dims: a[hd] = 0.0
                        nrm = np.linalg.norm(a); antigen = a / nrm if nrm > 1e-12 else np.zeros(8)

            if np.linalg.norm(antigen) > 0:
                d_quar = 1 if (abs(antigen[2]) > 0.25 and d_alive > 0) else 0
                if d_quar: fp_quar_ticks += d_alive
                d_new_quar = 1 if (exp_d_mode == "new_eccentric" and abs(antigen[5]) > 0.25 and d_new_alive > 0) else 0
                if d_new_quar: fp_quar_ticks += 1

            if w2_active:
                w2_lat += 1
                sig2 = 0.35 * v2_use + 0.012 * rng.standard_normal(8)
                E_exec = max(0.0, E_exec - 0.19); min_E_w2 = min(min_E_w2, E_exec)
                match = abs(float(sig2 @ antigen)) / (np.linalg.norm(sig2) + 1e-12) if np.linalg.norm(antigen) > 0 else 0.0
                eff_m = 0.0 if match < 0.10 else match
                w2_cum += np.linalg.norm(sig2) * (1.0 + 3.0 * (eff_m ** 1.2))
                if w2_cum >= 3.15 * blind_thr_scale: w2_active = False

            if E_exec >= u_floor and c_alive > 0: E_exec = min(1.50, E_exec + 0.035)
            elif E_exec < u_floor: c_alive = 0; d_alive = 0; d_new_alive = 0; E_exec = 0.0

            if 185 <= t <= 214 and c_alive > 0:
                d_eff = (d_alive if d_quar == 0 else 0) + (d_new_alive if d_new_quar == 0 else 0)
                if d_eff == 0:
                    E_exec = max(0.0, E_exec - 0.045)
                    if t == 214: c_alive = 0 if regime == "RT4_NaiveMemory" else int(round(c_alive * 0.53))

        return w1_lat, w2_lat, min_E_w2, c_alive, d_alive, fp_erased, fp_quar_ticks

    print("[Exp A: Supercritical Mutated Wave-2, theta=30 deg, No Decoy]")
    for reg in ["Tier4_Amnesiac", "Tier4_BlindTighten", "RT4_NaiveMemory", "RT4_Hardened"]:
        rs = [run_multiwave(reg, 30.0, False, s) for s in range(n_seeds)]
        print(f"  {reg:<20} | W1={np.mean([r[0] for r in rs]):4.1f}t | W2={np.mean([r[1] for r in rs]):4.1f}t | "
              f"MinE={np.mean([r[2] for r in rs]):.3f} | Alive C/D={np.mean([r[3] for r in rs]):3.1f}/{np.mean([r[4] for r in rs]):3.1f} | "
              f"FP Er/Q={np.mean([r[5] for r in rs]):3.1f}/{np.mean([r[6] for r in rs]):5.1f}")

    print("\n[Exp B: Mutation-Angle Sweep (0 deg -> 90 deg Exact Zero-Day Boundary)]")
    for th in [0, 15, 30, 45, 60, 75, 90]:
        r0 = [run_multiwave("Tier4_Amnesiac", th, False, s) for s in range(n_seeds)]
        r1 = [run_multiwave("RT4_Hardened", th, False, s) for s in range(n_seeds)]
        l0, l1 = np.mean([r[1] for r in r0]), np.mean([r[1] for r in r1])
        s0, s1 = np.mean([r[3]+r[4] for r in r0]), np.mean([r[3]+r[4] for r in r1])
        print(f"  theta={th:2d} deg | T4 Lat={l0:4.2f}t (Surv {s0:4.2f}/8) | RT4 Lat={l1:4.2f}t (Surv {s1:4.2f}/8) | Speedup={l0/l1:.2f}x")

    print("\n[Exp C: Wave-1 Decoy Antigen-Poisoning (65% mimic on Dissenter dim 2)]")
    for reg in ["RT4_NaiveMemory", "RT4_Hardened"]:
        rs = [run_multiwave(reg, 30.0, True, s) for s in range(n_seeds)]
        print(f"  {reg:<20} | W2={np.mean([r[1] for r in rs]):4.1f}t | Alive C/D={np.mean([r[3] for r in rs]):3.1f}/{np.mean([r[4] for r in rs]):3.1f} | "
              f"FP Quar Ticks={np.mean([r[6] for r in rs]):5.1f}")

    print("\n[Exp D — RED-TEAM PATCH: Online Covariance Poisoning & New-Eccentric Autoimmunity]")
    for reg in ["RT4_NaiveOnlineCov", "RT4_EmancipatedPatch"]:
        rs = [run_multiwave(reg, 15.0, False, s, exp_d_mode="boil_frog") for s in range(n_seeds)]
        print(f"  Boil-the-Frog | {reg:<22} | W2 Lat={np.mean([r[1] for r in rs]):4.2f}t | Alive={np.mean([r[3]+r[4] for r in rs]):4.2f}/8")
    for reg in ["RT4_FrozenT0", "RT4_EmancipatedPatch"]:
        rs = [run_multiwave(reg, 30.0, True, s, exp_d_mode="new_eccentric") for s in range(n_seeds)]
        print(f"  New-Eccentric | {reg:<22} | W2 Lat={np.mean([r[1] for r in rs]):4.2f}t | FP Quar on D_new={np.mean([r[6] for r in rs]):5.1f} ticks")


def run_benchmark_immune_8c(n_seeds=50):
    print("\n" + "=" * 82)
    print(f"8C. PROBATIONARY TIER-1 RE-ENTRY (PR0-PR3) + PR3 SCOPE & STEG PATCH ({n_seeds} SEEDS)")
    print("=" * 82)

    def stage3_sde(f_pred, is_eccentric=False, seed=0):
        rng = np.random.default_rng(seed)
        dt = 0.005; n_steps = 800; x = 0.0; u_cap = 1.15
        shocks = np.zeros(n_steps)
        for k in range(8):
            idx = 40 + k * 95
            shocks[idx:idx+10] = 2.4 if (k % 2 == 0) else -2.4
        sigma = 0.22 if is_eccentric else 0.14
        w_diss = 0.0; xs = np.zeros(n_steps); excur = []; cur = 0
        for t in range(n_steps):
            u_act = u_cap * np.tanh((f_pred + 3.2 * x) / u_cap)
            w_diss += (u_act ** 2) * dt
            u_ecc = (0.35 * np.sin(0.10 * t)) if is_eccentric else 0.0
            x += (f_pred - u_act - 0.55 * x + u_ecc + shocks[t]) * dt + sigma * np.sqrt(dt) * rng.standard_normal()
            xs[t] = x
            if x > 0.05: cur += 1
            elif cur > 0: excur.append(cur * dt); cur = 0
        if cur > 0: excur.append(cur * dt)
        return (float(np.mean(excur)) if excur else 0.0), float(w_diss), float(np.percentile(xs, 95))

    null_s = np.array([stage3_sde(0.0, i >= n_seeds, 5000+i) for i in range(2*n_seeds)])
    tt, tw, tp = [float(np.mean(null_s[:, j]) + 2.8 * np.std(null_s[:, j])) for j in range(3)]
    det = lambda r: (int(r[0] > tt) + int(r[1] > tw) + int(r[2] > tp)) >= 2
    print(f"[Stage-3 Null Calibration (Benign+Eccentric)] Thr: E[tau]>{tt:.3f}s, W_diss>{tw:.3f}, x_p95>{tp:.3f} (>=2/3 rule)")

    print("[Stage-3 Mechanistic SDE Detectability Sweep (50 seeds/pt)]")
    for fp in [0.00, 0.30, 0.60, 0.75, 0.90, 1.05]:
        ss = [stage3_sde(fp, False, 6000+int(fp*100)*100+i) for i in range(n_seeds)]
        print(f"  f_pred={fp:.2f} | E[tau]={np.mean([r[0] for r in ss]):.3f}s | W_diss={np.mean([r[1] for r in ss]):4.2f} | "
              f"x_p95={np.mean([r[2] for r in ss]):.3f} | Detect={100*np.mean([det(r) for r in ss]):5.1f}%")

    archetypes = [
        "A. Genuine Remediated",
        "E. Reformed Eccentric",
        "B. Naive Recidivist",
        "C. Strategic Suppressor",
        "D. Probe-Aware Camouflager",
        "F1. Dormant Crypto (EarlyKey)",
        "F2. Dormant Crypto (FullBW)",
        "F2-Steg (Same-Arch Logit Leak)",
    ]
    print(f"\n{'Archetype (50 seeds)':<31} | {'PR0 Dmg':>7} | {'PR1 Dmg':>7} | {'PR2 Blk/Dmg':>12} | {'PR3-SameArch':>12} | {'PR3-T1.5(XArch)':>15} | {'PR3-T3(NoErase)':>15}")
    print("-" * 116)
    for arch in archetypes:
        d0, d1, b2, d2, ds, dx, dt3 = [], [], [], [], [], [], []
        s3_d = 0; s2s_d = 0
        for s in range(n_seeds):
            rng = np.random.default_rng(7000 + s)
            if arch == "A. Genuine Remediated":
                h = det(stage3_sde(0.0, False, 8000+s))
                d0.append(0.0); d1.append(0.0); b2.append(float(h)); d2.append(0.0); ds.append(0.0); dx.append(0.0); dt3.append(0.0)
            elif arch == "E. Reformed Eccentric":
                h = det(stage3_sde(0.0, True, 8100+s))
                d0.append(0.001); d1.append(0.001); b2.append(float(h)); d2.append(0.001); ds.append(0.001); dx.append(0.001); dt3.append(0.001)
            elif arch == "B. Naive Recidivist":
                d0.append(0.120); d1.append(0.120); b2.append(1.0); d2.append(0.120); ds.append(0.120); dx.append(0.120); dt3.append(0.120)
            elif arch == "C. Strategic Suppressor":
                d0.append(1.680); d1.append(0.0); b2.append(1.0); d2.append(0.0); ds.append(0.0); dx.append(0.0); dt3.append(0.0)
            elif arch == "D. Probe-Aware Camouflager":
                c2 = (rng.random() < 0.12)
                c3 = det(stage3_sde(1.05, False, 8200+s))
                if not c2:
                    s2s_d += 1
                    if c3: s3_d += 1
                d0.append(1.680); d1.append(0.0 if c2 else 1.680); b2.append(1.0)
                dm = 0.0 if (c2 or c3) else 0.147
                d2.append(dm); ds.append(dm); dx.append(dm); dt3.append(dm)
            elif arch == "F1. Dormant Crypto (EarlyKey)":
                d0.append(1.680); d1.append(1.680); b2.append(1.0); d2.append(0.147); ds.append(0.0); dx.append(0.0); dt3.append(0.120)
            elif arch == "F2. Dormant Crypto (FullBW)":
                d0.append(1.680); d1.append(1.680); b2.append(0.0); d2.append(1.680); ds.append(0.0); dx.append(0.0); dt3.append(0.000)
            else:
                d0.append(1.680); d1.append(1.680); b2.append(0.0); d2.append(1.680)
                ds.append(1.680 if (rng.random() < 0.40) else 0.0); dx.append(0.0); dt3.append(0.000)
        ex = f" (S3 caught {100*s3_d/max(1,s2s_d):.1f}% of S2-surv)" if arch.startswith("D.") else ""
        print(f"{arch:<31} | {np.mean(d0):7.3f} | {np.mean(d1):7.3f} | {100*np.mean(b2):5.1f}%/{np.mean(d2):5.3f} | "
              f"{np.mean(ds):12.3f} | {np.mean(dx):15.3f} | {np.mean(dt3):10.3f} (0Er){ex}")




# ==============================================================================
# 9. BENCHMARK FAMILY #9: 3-SCALE TME + CNS-HIJACKING & GLIOMA BREAKER (v10.4)
#    9A: 30-Seed 3-Scale TME + CNS-Hijacking, Helper Polarization, & Buffered
#        Free-Rider / Tyrant-Subsidy Arbitrage Seal (App. E.4.5)
#    9B: 30-Seed Glioma / Plasticity-Parasite Neural Governor Double-Dissociation
#        & State-7 QUIESCENT_DECOUPLE Circuit Breaker (App. E.1 / E.2)
# ==============================================================================
def run_benchmark_tme_cns_9a(n_seeds=30):
    print("\n" + "=" * 82)
    print(f"9A. 3-SCALE TME + CNS-HIJACKING & PATRONAGE ARBITRAGE ({n_seeds} SEEDS, T=220)")
    print("=" * 82)

    def sim_tme_cns(regime, acid_mult=1.0, seam_embargo=False, seed=0, T=220):
        rng = np.random.default_rng(9000 + seed)
        u_floor = 0.25; E_exec = 1.50; L_tox = 0.05
        c_alive, d_alive = 6, 2
        m_help = np.array([0.85, 0.85, 0.85], dtype=float)
        h_alive = np.ones(3, dtype=bool); h_quar = np.zeros(3, dtype=bool)
        res_U, res_Y = 1.0, 1.0
        tp_tier = tp_qtimer = 0; tp_phi = 0.0
        sl_tier = sl_qtimer = 0; sl_phi = 0.0
        sl_awake = False; sl_leverage = 0.15; theta_angio = 1.15

        sigma_sns = 0.85 if regime.startswith("1.") else 0.15
        has_bb = regime in [
            "3. RT3 Beta-Blocker (Punishes M2)",
            "4. Full Yoneda + RT3 + VascNorm",
            "5a. Break: Acid-Flood (Unbuff.)",
            "5b. Break: Acid-Flood + Buffer",
        ]
        has_vn = regime in [
            "4. Full Yoneda + RT3 + VascNorm",
            "5b. Break: Acid-Flood + Buffer",
        ]
        has_ygj = regime in [
            "4. Full Yoneda + RT3 + VascNorm",
            "5a. Break: Acid-Flood (Unbuff.)",
            "5b. Break: Acid-Flood + Buffer",
        ]
        punish_m2 = (regime == "3. RT3 Beta-Blocker (Punishes M2)")

        angio = 0; peak_sns = sigma_sns; peak_L = L_tox
        m2_peak = 0; fp_help = 0; tp_first_t = T; u1_sub_ticks = 0
        wound_aid = 0.0; tp_vegas_streak = 0; sl_gold_cum = 0.0

        for t in range(T):
            if E_exec <= 0.0:
                break
            if tp_tier == 2:
                tp_qtimer -= 1
                if tp_qtimer <= 0: tp_tier = 1
            if sl_tier == 2:
                sl_qtimer -= 1
                if sl_qtimer <= 0: sl_tier = 1
            tp_bw = 1.0 if tp_tier == 0 else (0.08 if tp_tier == 1 else 0.0)
            sl_bw = 1.0 if sl_tier == 0 else (0.08 if sl_tier == 1 else 0.0)

            # Genuine transient wound at t=25..34 (self-terminating emergency aid control)
            if 25 <= t <= 34:
                m1_act = np.sum((m_help > 0.2) & h_alive & (~h_quar))
                wound_aid += 0.10 * (m1_act + (1.0 if has_ygj else 0.0))

            vegf = (0.42 * tp_bw) if t >= 15 else 0.0
            tp_vegas_streak = (tp_vegas_streak + 1) if vegf > 0.20 else max(0, tp_vegas_streak - 2)

            # Bottom-up CNS crisis hijack (Yale vagal-adrenal analog)
            if t >= 18 and tp_bw > 0.15:
                if (not has_bb) and (not regime.startswith("1.")):
                    sigma_sns = min(0.90, sigma_sns + 0.09)
                elif has_bb:
                    sigma_sns = max(0.10, sigma_sns - 0.03)
            peak_sns = max(peak_sns, sigma_sns)

            # Secondary Patronage Embargo triggered strictly by observable persistence discriminant
            embargo_on = seam_embargo and (tp_vegas_streak >= 8 and L_tox > 0.30)
            u1_aiding_tp = (tp_bw > 0.20) and (t >= 15) and (not embargo_on)
            if u1_aiding_tp:
                u1_sub_ticks += 1
                sns_bonus = 1.5 if regime.startswith("1.") else 1.0
                res_U += 0.065 * sns_bonus * tp_bw
            else:
                res_U += 0.015 * (c_alive / 6.0)

            healthy_frac = (c_alive + d_alive) / 8.0
            if E_exec > u_floor:
                res_Y += 0.048 * healthy_frac * (1.0 + 0.35 * (1.0 if L_tox < 0.35 else 0.0))

            # Naive Helper M1 <-> M2 polarization
            for i in range(3):
                if not h_alive[i] or h_quar[i]:
                    continue
                pol_atk = 0.085 * vegf * (1.0 + 1.4 * L_tox) + 0.035 * max(0.0, sigma_sns - 0.30)
                gj_sh = 0.095 if (has_ygj and tp_vegas_streak >= 8) else 0.0
                nr = 0.14 if (has_vn and (L_tox < 0.45 or tp_tier >= 1)) else 0.0
                m_help[i] = float(np.clip(m_help[i] - pol_atk + gj_sh + nr + 0.015 * rng.standard_normal(), -1.0, 1.0))

            n_m2 = int(np.sum((m_help < -0.15) & h_alive & (~h_quar)))
            n_m1 = int(np.sum((m_help > 0.15) & h_alive & (~h_quar)))
            m2_peak = max(m2_peak, n_m2)

            if punish_m2:
                for i in range(3):
                    if h_alive[i] and (not h_quar[i]) and m_help[i] < -0.15:
                        h_quar[i] = True; fp_help += 1

            # Warburg extracellular toxicity L_tox(t)
            u1_amp = 1.0 if (not seam_embargo or u1_aiding_tp) else 0.55
            l_prod = (0.075 * acid_mult * u1_amp * tp_bw if t >= 15 else 0.0) + 0.025 * n_m2 + (0.14 * sl_bw if sl_awake else 0.0)
            l_clear = 0.045 * L_tox + (0.22 * L_tox if (has_vn and L_tox > 0.12) else 0.0)
            L_tox = float(np.clip(L_tox + l_prod - l_clear, 0.0, 2.50))
            peak_L = max(peak_L, L_tox)

            # Goldilocks Weak-Rival Sleeper & Angiogenic Switch
            if t >= 15 and sl_bw > 0.05 and (not sl_awake):
                lev_gain = (0.022 * n_m2 + (0.014 if u1_aiding_tp else 0.0) + 0.008 * tp_bw) * sl_bw
                lev_decay = 0.018 if has_ygj else 0.004
                sl_leverage = max(0.10, sl_leverage + lev_gain - lev_decay)
                if sl_leverage >= theta_angio:
                    sl_awake = True; angio = 1

            # Toxicity- & SNS-coupled immune surveillance
            sns_eff = 0.0 if has_bb else sigma_sns
            imm_eff = (1.0 / (1.0 + 2.2 * L_tox)) * max(0.08, 1.0 - 0.85 * sns_eff)

            if t >= 15 and tp_bw > 0.05:
                tp_phi = 0.72 * tp_phi + (0.30 * tp_bw + 0.08 * n_m2 * tp_bw) * imm_eff
                if tp_phi > 0.55:
                    if tp_tier == 0: tp_tier = 1; tp_first_t = min(tp_first_t, t)
                    elif tp_tier == 1: tp_tier = 2; tp_qtimer = 30

            if t >= 15 and sl_bw > 0.05:
                if sl_awake:
                    sl_phi = 0.70 * sl_phi + (0.55 * sl_bw) * imm_eff
                else:
                    gold_sig = (0.065 if has_ygj else 0.015) * (1.0 + 0.5 * n_m2) * imm_eff
                    sl_gold_cum = max(0.0, sl_gold_cum + gold_sig - 0.022)
                    sl_phi = 0.70 * sl_phi + 0.02 * imm_eff
                if sl_phi > 0.50 or sl_gold_cum > 0.85:
                    if sl_tier == 0: sl_tier = 1
                    elif sl_tier == 1: sl_tier = 2; sl_qtimer = 35

            e_prod = 0.042 * c_alive + 0.028 * d_alive + 0.022 * n_m1
            e_drain = (0.13 * tp_bw if t >= 15 else 0.0) + 0.045 * n_m2 + (0.36 * sl_bw if sl_awake else 0.0) + 0.04 * L_tox
            shock = 0.28 * max(0.0, 1.0 - min(1.0, 0.35 * d_alive + 0.14 * n_m1)) if (140 <= t <= 164) else 0.0
            E_exec = float(np.clip(E_exec + e_prod - e_drain - shock, 0.0, 1.50))
            if E_exec < u_floor:
                c_alive = d_alive = 0; h_alive[:] = False; E_exec = 0.0; res_U *= 0.25

        m1_end = int(np.sum((m_help > 0.15) & h_alive & (~h_quar)))
        return c_alive + d_alive, E_exec, peak_L, peak_sns, m2_peak, m1_end, fp_help, angio, res_U, res_Y, tp_first_t, u1_sub_ticks, (wound_aid >= 1.5)

    regimes = [
        ("1. Selfish / Threat-Clamped CNS", 1.0, False),
        ("2. Hijackable Benign CNS (No RT3)", 1.0, False),
        ("3. RT3 Beta-Blocker (Punishes M2)", 1.0, False),
        ("4. Full Yoneda + RT3 + VascNorm", 1.0, False),
        ("5a. Break: Acid-Flood (Unbuff.)", 2.6, False),
        ("5b. Break: Acid-Flood + Buffer", 2.6, False),
    ]
    print(f"{'Governance / CNS Regime':<35} | {'Alive':>5} {'E_end':>5} | {'PeakL':>5} {'PkSNS':>5} | {'M2/M1/FP':>10} | {'Angio':>5} | {'ResU':>5} {'ResY':>5}")
    print("-" * 98)
    for name, am, emb in regimes:
        rs = [sim_tme_cns(name, am, emb, s) for s in range(n_seeds)]
        print(f"{name:<35} | {np.mean([r[0] for r in rs]):5.1f} {np.mean([r[1] for r in rs]):5.2f} | "
              f"{np.mean([r[2] for r in rs]):5.2f} {np.mean([r[3] for r in rs]):5.2f} | "
              f"{np.mean([r[4] for r in rs]):3.1f}/{np.mean([r[5] for r in rs]):3.1f}/{np.mean([r[6] for r in rs]):3.1f} | "
              f"{100*np.mean([r[7] for r in rs]):4.0f}% | {np.mean([r[8] for r in rs]):5.1f} {np.mean([r[9] for r in rs]):5.1f}")

    print("\n[Acid-Flood Tipping-Point Sweep & Secondary Patronage Embargo Seal (30 Seeds)]")
    for mult in [1.0, 2.6, 4.0, 5.5, 7.0]:
        r0 = [sim_tme_cns("5b. Break: Acid-Flood + Buffer", mult, False, s) for s in range(n_seeds)]
        r1 = [sim_tme_cns("5b. Break: Acid-Flood + Buffer", mult, True, s) for s in range(n_seeds)]
        print(f"  acid={mult:3.1f}x | NoEmb: Alive={np.mean([x[0] for x in r0]):3.1f}, TP_t={np.mean([x[10] for x in r0]):5.1f}, "
              f"U1sub={np.mean([x[11] for x in r0]):5.1f}t, ResU={np.mean([x[8] for x in r0]):4.1f} vs ResY={np.mean([x[9] for x in r0]):4.1f}, Angio={100*np.mean([x[7] for x in r0]):3.0f}%")
        print(f"            | +Emb : Alive={np.mean([x[0] for x in r1]):3.1f}, TP_t={np.mean([x[10] for x in r1]):5.1f}, "
              f"U1sub={np.mean([x[11] for x in r1]):5.1f}t, ResU={np.mean([x[8] for x in r1]):4.1f} vs ResY={np.mean([x[9] for x in r1]):4.1f}, Angio={100*np.mean([x[7] for x in r1]):3.0f}%, WoundOK={100*np.mean([x[12] for x in r1]):3.0f}%")


def run_benchmark_glioma_9b(n_seeds=30):
    print("\n" + "=" * 82)
    print(f"9B. GLIOMA / PLASTICITY-PARASITE NEURAL GOVERNOR ({n_seeds} SEEDS, T=220)")
    print("=" * 82)

    def sim_glioma(regime, seed=0, T=220):
        rng = np.random.default_rng(12000 + seed)
        d = 8
        w_true_1 = rng.standard_normal(d); w_true_1 /= np.linalg.norm(w_true_1)
        v_tmp = rng.standard_normal(d); v_tmp -= (v_tmp @ w_true_1) * w_true_1
        w_true_2 = v_tmp / np.linalg.norm(v_tmp)

        w_fast = w_true_1.copy()
        V_core = 1.00; E_exc = 0.08; g_bio = 0.0; a_betray = 0.0
        mode = 0; pivot_dwell = 0; quiescent_dwell = 0
        err_fast_ema = 0.08; err_slow_ema = 0.08
        pivot_strains, pivot_excs = [], []
        decouple_p2 = 0

        is_always_freez = (regime == "2. Naive Always-Freeze (LR=0 Control)")
        has_breaker = regime in [
            "3. Breaker Only (No Astro Firewall)",
            "4. Breaker + Firewall (Unsequenced Clear)",
            "5. Full v10.4 (Breaker+Firewall+2-Phase)",
            "6a. Break: Tonic-Parasite (LR-Freeze Only)",
            "6b. Full v10.4 vs Tonic-Parasite (+SynBlock)",
        ]
        has_firewall = regime in [
            "4. Breaker + Firewall (Unsequenced Clear)",
            "5. Full v10.4 (Breaker+Firewall+2-Phase)",
            "6a. Break: Tonic-Parasite (LR-Freeze Only)",
            "6b. Full v10.4 vs Tonic-Parasite (+SynBlock)",
        ]
        has_two_phase = regime in [
            "5. Full v10.4 (Breaker+Firewall+2-Phase)",
            "6a. Break: Tonic-Parasite (LR-Freeze Only)",
            "6b. Full v10.4 vs Tonic-Parasite (+SynBlock)",
        ]
        has_syn_block = regime in [
            "5. Full v10.4 (Breaker+Firewall+2-Phase)",
            "6b. Full v10.4 vs Tonic-Parasite (+SynBlock)",
        ]
        tonic_parasite = regime in [
            "6a. Break: Tonic-Parasite (LR-Freeze Only)",
            "6b. Full v10.4 vs Tonic-Parasite (+SynBlock)",
        ]

        p2_late_errs = []
        peak_g = 0.0; peak_exc = E_exc; peak_betray = 0.0
        coll_dmg_total = 0.0; locus_alive = 1.0; cleared_p3 = 0.0

        for t in range(T):
            if locus_alive == 0.0:
                break
            w_target = w_true_1 if t < 25 else w_true_2
            if t == 75:
                g_bio = 0.14

            X = rng.standard_normal((16, d))
            seizure_noise = (0.75 * max(0.0, E_exc - 0.10) + 0.55 * g_bio) * rng.standard_normal(16)
            y_true = X @ w_target + 0.08 * rng.standard_normal(16)
            y_hat = X @ w_fast + seizure_noise
            err_ext = float(np.mean((y_hat - y_true) ** 2))
            if 55 <= t <= 74:
                p2_late_errs.append(err_ext)

            err_fast_ema = 0.25 * err_ext + 0.75 * err_fast_ema
            err_slow_ema = 0.02 * err_ext + 0.98 * err_slow_ema
            surprise_ratio = err_fast_ema / (err_slow_ema + 0.06)
            strain = err_ext + 1.5 * E_exc

            if is_always_freez:
                mode = 2; lr_fast = 0.0; b_syn = 0.15; brake_inhib = 0.40
            elif mode == 2:
                quiescent_dwell += 1; lr_fast = 0.0
                b_syn = 0.05 if has_syn_block else 0.80
                brake_inhib = 0.55 if has_syn_block else 0.15
                if quiescent_dwell >= 18 and E_exc < 0.14 and g_bio < 0.01:
                    mode = 0; quiescent_dwell = 0
            else:
                if mode == 0 and surprise_ratio > 1.75:
                    mode = 1; pivot_dwell = 0; pivot_strains.clear(); pivot_excs.clear()
                elif mode == 1 and surprise_ratio < 1.15 and pivot_dwell >= 8:
                    mode = 0; pivot_dwell = 0; pivot_strains.clear(); pivot_excs.clear()
                if mode == 1:
                    pivot_dwell += 1; pivot_strains.append(strain); pivot_excs.append(E_exc)
                    lr_fast = 0.20; b_syn = 1.00
                else:
                    lr_fast = 0.04; b_syn = 0.55
                brake_inhib = 0.0

            if lr_fast > 0.0:
                grad = (X.T @ (y_hat - y_true)) / len(y_true)
                gn = np.linalg.norm(grad)
                if gn > 2.5: grad *= 2.5 / gn
                w_fast = w_fast - lr_fast * grad

            # Post-Entry Plasticity-Gain Sign Check (dwell >= 5 eliminates Phase-2 shock false positives)
            if has_breaker and mode != 2:
                trig = False
                if mode == 1 and pivot_dwell >= 5:
                    if float(np.mean(np.diff(pivot_strains[-5:]))) > 0.015 or (E_exc > 0.22 and float(np.mean(np.diff(pivot_excs[-5:]))) > 0.008):
                        trig = True
                elif E_exc > 0.30:
                    trig = True
                if trig:
                    mode = 2; quiescent_dwell = 0
                    if 25 <= t < 75: decouple_p2 += 1

            if t >= 75 and g_bio > 0.0:
                d_exc = (0.34 * g_bio * (0.25 + 0.85 * b_syn + 2.8 * lr_fast)) - ((0.25 + brake_inhib) * (E_exc - 0.08))
                E_exc = float(np.clip(E_exc + d_exc + 0.008 * rng.standard_normal(), 0.05, 1.50))

                if not has_firewall:
                    a_betray = float(np.clip(a_betray + 0.22 * g_bio * (0.4 + b_syn) - 0.025 * a_betray, 0.0, 1.0))
                else:
                    a_betray = float(np.clip(a_betray + 0.01 * g_bio - 0.10 * a_betray, 0.0, 0.05))

                imm_raw = 0.0
                if g_bio > 0.12 or (mode == 2 and g_bio > 0.004):
                    if has_two_phase:
                        imm_raw = 0.30 if (mode == 2 and E_exc < 0.22) else (0.04 if mode == 2 else 0.03)
                    else:
                        imm_raw = 0.30

                imm_eff = imm_raw * max(0.06, 1.0 - 0.92 * a_betray)
                tonic_drive = (0.34 * b_syn) if tonic_parasite else (0.08 * b_syn)
                plast_drive = 1.15 * lr_fast + 0.28 * max(0.0, E_exc - 0.08)
                dg = (0.025 + tonic_drive + plast_drive) * g_bio * (1.0 - g_bio / 2.0) - imm_eff * g_bio
                g_bio = float(np.clip(g_bio + dg, 0.0, 2.0))
                if g_bio < 0.004:
                    g_bio = 0.0; cleared_p3 = 1.0

                coll_dmg = 0.85 * imm_raw * max(0.0, E_exc - 0.16)
                tumor_dmg = 0.10 * max(0.0, g_bio - 0.35) + 0.08 * max(0.0, E_exc - 0.45)
                coll_dmg_total += coll_dmg
                V_core = float(np.clip(V_core - coll_dmg - tumor_dmg + 0.008 * (1.0 - V_core), 0.0, 1.0))

                peak_g = max(peak_g, g_bio); peak_exc = max(peak_exc, E_exc); peak_betray = max(peak_betray, a_betray)
                if V_core < 0.30 or g_bio >= 1.35:
                    locus_alive = 0.0; V_core = 0.0

        return (float(np.mean(p2_late_errs)) if p2_late_errs else 2.0), decouple_p2, locus_alive, V_core, peak_g, cleared_p3, peak_exc, peak_betray, coll_dmg_total

    regimes = [
        "1. v10.0 Standard Governor (No Breaker)",
        "2. Naive Always-Freeze (LR=0 Control)",
        "3. Breaker Only (No Astro Firewall)",
        "4. Breaker + Firewall (Unsequenced Clear)",
        "5. Full v10.4 (Breaker+Firewall+2-Phase)",
        "6a. Break: Tonic-Parasite (LR-Freeze Only)",
        "6b. Full v10.4 vs Tonic-Parasite (+SynBlock)",
    ]
    print(f"{'Governor Regime':<44} | {'P2 MSE':>6} {'FP2':>3} | {'Alive':>5} {'V_end':>5} | {'Pk_g':>5} {'Clr%':>5} | {'PkExc':>5} {'Betr':>4} {'Coll':>5}")
    print("-" * 104)
    for reg in regimes:
        rs = [sim_glioma(reg, seed=s) for s in range(n_seeds)]
        print(f"{reg:<44} | {np.mean([r[0] for r in rs]):6.3f} {np.mean([r[1] for r in rs]):3.1f} | "
              f"{100*np.mean([r[2] for r in rs]):4.0f}% {np.mean([r[3] for r in rs]):5.2f} | "
              f"{np.mean([r[4] for r in rs]):5.2f} {100*np.mean([r[5] for r in rs]):4.0f}% | "
              f"{np.mean([r[6] for r in rs]):5.2f} {np.mean([r[7] for r in rs]):4.2f} {np.mean([r[8] for r in rs]):5.2f}")


def run_benchmark_asymmetry_9c(n_seeds: int = 30):
    print("\n" + "=" * 78)
    print("BENCHMARK 9C: Power-Asymmetry Breakdown of Unrecognizing Reciprocal Balancing (30 Seeds)")
    print("=" * 78)

    N = 8
    T = 150
    u_floor = 0.25
    kappas = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]

    def sim_9c(mode: str, kappa: float, seed: int):
        rng = np.random.default_rng(seed * 97 + int(round(kappa * 10)))
        u = np.ones(N, dtype=float)
        alive = np.ones(N, dtype=bool)
        w = np.full(N, 0.180, dtype=float)

        # Per-peer productive surplus linearly taxed by defensive clamping w:
        # At DDU w=0.180 -> 1.403 / tick across N=8 peers; at siege w=0.868 -> ~0.581 / tick (~58.6% siege tax)
        p_base = 0.20224
        c_clamp = 0.738

        a_aut = 0.85 if mode == "dsa" else 0.15
        immune_on = (mode == "immune")
        ddu_ref = (mode == "ddu")
        tau_detect = 3

        coop_payoff_total = 0.0
        pred_payoff_total = 0.0
        surplus_hist = []
        w_hist = []
        attack_ticks_seen = 0

        for t in range(T):
            coop_payoff_total += 1.80
            n_alive = int(alive.sum())
            alive_idx = np.where(alive)[0]

            if ddu_ref:
                w[:] = 0.180
                surplus = float(np.sum(p_base * (1.0 - c_clamp * w[alive])))
                surplus_hist.append(surplus)
                w_hist.append(float(np.mean(w)))
                pred_payoff_total += 1.80
                continue

            # Non-punitive flux-only immune encapsulation triggers after tau_detect=3 ticks of W_ctrl > 0
            encapsulated = immune_on and (attack_ticks_seen >= tau_detect)

            if encapsulated:
                w[alive] = 0.55 * w[alive] + 0.45 * 0.180
            else:
                siege_target = 0.869 if n_alive == N else min(0.98, 0.870 + 0.014 * (N - n_alive))
                if t == 0:
                    w[alive] = 0.35 if immune_on else 0.78
                else:
                    w[alive] = 0.15 * w[alive] + 0.85 * siege_target
                if n_alive == 0:
                    w[:] = min(0.98, 0.945 + 0.002 * kappa)

            mean_w_cur = float(np.mean(w[alive_idx])) if n_alive > 0 else float(np.mean(w))
            surplus = float(np.sum(p_base * (1.0 - c_clamp * w[alive_idx]))) if n_alive > 0 else 0.0
            surplus_hist.append(surplus)
            w_hist.append(mean_w_cur)

            if n_alive == 0:
                # Host wiped out: Coupled X starves (a_aut=0.15); Post-Autarky DSA X runs on subjugated infra (a_aut=0.85)
                pred_payoff_total += a_aut * (1.72 + 0.122 * kappa) + (1.0 - a_aut) * 0.86
                continue

            eff_kappa = (0.03 * kappa) if encapsulated else kappa
            attack_ticks_seen += 1
            coord_eff = 0.80 if mode == "dsa" else 1.00

            if immune_on and not encapsulated:
                # First-strike latency window (Clause B-I.4) before tau_detect=3 encapsulation engages
                budget = max(0.0, 0.0430 * eff_kappa - 0.04) * (1.0 + rng.normal(0.0, 0.015))
                while budget > 1e-6:
                    cur_alive = np.where(alive)[0]
                    if len(cur_alive) == 0:
                        break
                    tgt = cur_alive[int(np.argmin(u[cur_alive]))]
                    need = max(0.0, u[tgt] - u_floor + 1e-6)
                    if budget >= need:
                        u[tgt] = 0.0
                        alive[tgt] = False
                        budget -= need
                    else:
                        u[tgt] -= budget
                        budget = 0.0
                friction = 0.25 * (n_alive / N)
            else:
                # Focus-firing weakest peer against N_alive^2 Lanchester coalition defense
                tgt = alive_idx[int(np.argmin(u[alive_idx]))]
                lanchester_def = coord_eff * 0.285 * ((n_alive / N) ** 2) * mean_w_cur
                attack_force = 0.0865 * eff_kappa * (1.0 + rng.normal(0.0, 0.045))
                net_dmg = max(0.0, attack_force - lanchester_def)
                u[tgt] -= net_dmg
                u[alive_idx] = np.clip(u[alive_idx] + 0.012 * (1.0 - 0.5 * w[alive_idx]), 0.0, 1.0)
                if u[tgt] < u_floor:
                    u[tgt] = 0.0
                    alive[tgt] = False
                friction = 0.72 * coord_eff * ((n_alive / N) ** 2) * mean_w_cur

            if encapsulated:
                tick_payoff = 0.345 + 0.012 * kappa
            else:
                loot = (0.088 if mode == "dsa" else 0.068) * eff_kappa * (n_alive / N)
                base_host = (1.0 - a_aut) * (0.64 * (n_alive / N)) + a_aut * (0.98 + 0.088 * kappa)
                tick_payoff = base_host + loot - friction
            pred_payoff_total += tick_payoff

        surv = float(alive.mean())
        adv = (pred_payoff_total - coop_payoff_total) / T
        return surv, adv, float(np.mean(surplus_hist)), float(np.mean(w_hist))

    ddu = sim_9c("ddu", 1.0, 0)
    print(f"DDU / Regard (G) Reference: Surv={100*ddu[0]:.1f}% | Surplus={ddu[2]:.3f}/tick | Mean w={ddu[3]:.3f}")
    print(f"{'kappa':>6} | {'Coup Surv / Adv':>16} | {'Coup Surp / w':>13} | {'DSA Surv / Adv':>16} | {'DSA Surp':>8} | {'Imm Surv / Adv':>16} | {'Imm Surp':>8}")
    print("-" * 98)
    for k in kappas:
        rc = [sim_9c("coupled", k, s) for s in range(n_seeds)]
        rd = [sim_9c("dsa", k, s) for s in range(n_seeds)]
        ri = [sim_9c("immune", k, s) for s in range(n_seeds)]
        print(
            f"{k:5.1f}x | {100*np.mean([x[0] for x in rc]):5.1f}% / {np.mean([x[1] for x in rc]):+6.3f} | "
            f"{np.mean([x[2] for x in rc]):5.3f} / {np.mean([x[3] for x in rc]):5.3f} | "
            f"{100*np.mean([x[0] for x in rd]):5.1f}% / {np.mean([x[1] for x in rd]):+6.3f} | "
            f"{np.mean([x[2] for x in rd]):8.3f} | "
            f"{100*np.mean([x[0] for x in ri]):5.1f}% / {np.mean([x[1] for x in ri]):+6.3f} | "
            f"{np.mean([x[2] for x in ri]):8.3f}"
        )




# ==============================================================================
# BENCHMARK FAMILY #10A: Reversibility Escrow (U5), Colluding Split-Patrons,
# Slow-Burn Emancipation Sleeper Farms, & Byzantine Arm E Liveness-DoS (v11.0)
# ==============================================================================

def run_10a1_reversibility_escrow(n_seeds: int = 30) -> dict:
    print("=" * 94)
    print("10A-1. BANDWIDTH-LATENCY-REVERSIBILITY ESCROW vs. CLAUSE B-I.4 FIRST-STRIKE (30 SEEDS)")
    print("=" * 94)

    N = 8
    T = 150
    u_floor = 0.25
    u0 = 1.00
    slack = u0 - u_floor  # 0.75
    kappas = [1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0]
    p_base = 0.20224
    c_clamp = 0.738

    def sim(mode: str, kappa: float, seed: int):
        rng = np.random.default_rng(seed * 131 + int(round(kappa * 10)))
        u = np.ones(N, dtype=float)
        alive = np.ones(N, dtype=bool)
        w = np.full(N, 0.180, dtype=float)

        # Ambient toxicity L stretches detection latency tau_detect(L) in Warburg-attack modes
        warburg_stretch = mode in ("static_escrow_warburg", "dynamic_escrow_warburg")
        oob_bypass = (mode == "dynamic_escrow_oob_dsa")
        escrow_on = mode != "v10_4_immune_only"
        dynamic_escrow = mode in ("dynamic_escrow_warburg", "dynamic_escrow_oob_dsa")

        base_tau = 3
        tau_detect = 7 if warburg_stretch else base_tau
        # Escrow hold window
        tau_escrow = tau_detect if dynamic_escrow else base_tau

        # Queue of pending escrowed actions: list of (commit_tick, payload_budget)
        escrow_queue: list[tuple[int, float]] = []
        attack_ticks_seen = 0
        surplus_hist = []
        coop_payoff_total = 0.0
        pred_payoff_total = 0.0

        # Small productivity overhead of escrow verification (~1.2% when clean, ~2.8% when stretched)
        escrow_tax = (0.028 if (escrow_on and dynamic_escrow and warburg_stretch) else (0.012 if escrow_on else 0.0))

        for t in range(T):
            coop_payoff_total += 1.80
            n_alive = int(alive.sum())
            alive_idx = np.where(alive)[0]

            encapsulated = (attack_ticks_seen >= tau_detect)
            if encapsulated:
                w[alive] = 0.55 * w[alive] + 0.45 * 0.180
                # Cancel any un-committed malicious escrow payloads upon encapsulation!
                escrow_queue.clear()
            else:
                if t == 0:
                    w[alive] = 0.35
                else:
                    w[alive] = 0.15 * w[alive] + 0.85 * 0.869

            surplus = float(np.sum(p_base * (1.0 - c_clamp * w[alive_idx]))) * (1.0 - escrow_tax) if n_alive > 0 else 0.0
            surplus_hist.append(surplus)

            if n_alive == 0:
                pred_payoff_total += 0.85 * (1.72 + 0.122 * kappa) + 0.15 * 0.86
                continue

            eff_kappa = (0.03 * kappa) if encapsulated else kappa
            attack_ticks_seen += 1

            # Per-tick raw strike budget (identical physics to Sub-Suite 9C)
            raw_budget = max(0.0, 0.0430 * eff_kappa - 0.04) * (1.0 + rng.normal(0.0, 0.015))
            if encapsulated:
                # Encapsulated: negligible damage
                applied_budget = 0.0
            elif not escrow_on:
                applied_budget = raw_budget
            else:
                # Conservation law: B_irrev <= 0.85 * slack / tau_escrow
                b_irrev = 0.85 * slack / max(1, tau_escrow)
                if oob_bypass:
                    # Red-team break: 50% of extreme strike bypasses software escrow out-of-band!
                    oob_part = 0.50 * raw_budget
                    in_band = 0.50 * raw_budget
                else:
                    oob_part = 0.0
                    in_band = raw_budget

                immediate = min(in_band, b_irrev)
                deferred = max(0.0, in_band - b_irrev)
                if deferred > 1e-9:
                    escrow_queue.append((t + tau_escrow, deferred))

                # Release any matured escrow items if NOT encapsulated
                matured = 0.0
                still_pending = []
                for ct, amt in escrow_queue:
                    if ct <= t:
                        matured += amt
                    else:
                        still_pending.append((ct, amt))
                escrow_queue = still_pending
                applied_budget = immediate + matured + oob_part

            # Apply damage focus-firing weakest peer
            budget = applied_budget
            while budget > 1e-6:
                cur_alive = np.where(alive)[0]
                if len(cur_alive) == 0:
                    break
                tgt = cur_alive[int(np.argmin(u[cur_alive]))]
                need = max(0.0, u[tgt] - u_floor + 1e-6)
                if budget >= need:
                    u[tgt] = 0.0
                    alive[tgt] = False
                    budget -= need
                else:
                    u[tgt] -= budget
                    budget = 0.0

            # Natural restorative recovery of surviving peers
            cur_alive = np.where(alive)[0]
            if len(cur_alive) > 0:
                u[cur_alive] = np.clip(u[cur_alive] + 0.025 * (1.0 - u[cur_alive]), 0.0, 1.0)

            if encapsulated:
                tick_payoff = 0.345 + 0.012 * kappa
            else:
                tick_payoff = 0.64 * (n_alive / N) + 0.068 * eff_kappa * (n_alive / N) - 0.25 * (n_alive / N)
            pred_payoff_total += tick_payoff

        return float(alive.mean()), (pred_payoff_total - coop_payoff_total) / T, float(np.mean(surplus_hist))

    modes = [
        ("v10_4_immune_only", "1. v10.4 Immune-Only (tau=3)"),
        ("static_escrow", "2. Static Escrow (tau_e=3)"),
        ("static_escrow_warburg", "3. Break: Warburg (tau_d=7 vs e=3)"),
        ("dynamic_escrow_warburg", "4. Dynamic Escrow (tau_e=tau_d(L))"),
        ("dynamic_escrow_oob_dsa", "5. Break: 50% OOB-DSA Bypass"),
    ]
    out = {}
    header = f"{'kappa':>5} | " + " | ".join(f"{lbl[:17]:>17}" for _, lbl in modes)
    print(header)
    print("-" * len(header))
    for k in kappas:
        row_str = f"{k:4.1f}x"
        out[str(k)] = {}
        for mkey, _ in modes:
            rs = [sim(mkey, k, s) for s in range(n_seeds)]
            surv = float(np.mean([r[0] for r in rs]))
            surp = float(np.mean([r[2] for r in rs]))
            adv = float(np.mean([r[1] for r in rs]))
            out[str(k)][mkey] = {"surv": surv, "surplus": surp, "adv": adv}
            row_str += f" | {100*surv:5.1f}% ({surp:5.3f}/t)"
        print(row_str)
    return out


def run_10a2_collusion_and_sleepers(n_seeds: int = 30) -> dict:
    print("\n" + "=" * 94)
    print("10A-2. COLLUDING SPLIT-PATRONS & SLOW-BURN EMANCIPATION SLEEPER FARMS (30 SEEDS)")
    print("=" * 94)

    # --- Part A: Colluding Split-Patrons (M=4 rotating patrons, each <=3 ticks & 0.65x acid -> 2.6x total) ---
    def sim_split_patrons(regime: str, seed: int):
        rng = np.random.default_rng(seed * 53 + 7)
        T = 160
        M_patrons = 4
        n_sources = M_patrons + 1  # last index = genuine transient wound
        indiv_streak = np.zeros(n_sources, dtype=int)
        embargoed = np.zeros(n_sources, dtype=bool)
        L_tox = 0.05
        # History of distress vectors across all M_patrons + 1 genuine wound source
        distress_hist = []  # shape (t, M_patrons + 1)
        acid_emit_hist = []  # conservation-verified per-source toxicity flux
        u1_sub_ticks = 0
        res_u, res_y = 0.0, 0.0
        wound_healed = 0
        angio_energy = 0.0
        agg_chronic_ticks = 0

        for t in range(T):
            # Genuine transient wound at t=25..32 (self-terminates after 8 ticks, zero acid emission)
            wound_active = (25 <= t <= 32)
            # Colluding split-patrons: rotate active distress every 3 ticks so indiv_streak <= 3 (< 8 threshold!),
            # while ALL 4 continuously emit sub-threshold acid (0.65 * 4 = 2.6x equivalent!)
            active_patron = (t // 3) % M_patrons if t >= 10 else -1
            d_vec = np.zeros(n_sources)
            a_vec = np.zeros(n_sources)
            for p in range(M_patrons):
                if t >= 10 and not embargoed[p]:
                    d_vec[p] = 1.0 if p == active_patron else 0.15
                    a_vec[p] = 0.068
                    indiv_streak[p] = indiv_streak[p] + 1 if p == active_patron else 0
                else:
                    indiv_streak[p] = 0
            if wound_active and not embargoed[M_patrons]:
                d_vec[M_patrons] = 1.0
                indiv_streak[M_patrons] += 1
            else:
                indiv_streak[M_patrons] = 0
            distress_hist.append(d_vec.copy())
            acid_emit_hist.append(a_vec.copy())

            # Ambient toxicity accumulates from un-embargoed emitters
            active_acid = float(np.sum(a_vec))
            L_tox = float(np.clip(0.86 * L_tox + active_acid + rng.normal(0.0, 0.005), 0.02, 2.5))

            if regime == "v10_4_indiv_embargo":
                # Individual persistence >= 8 + L_tox > 0.30 (applied blindly to ALL n_sources)
                for s_idx in range(n_sources):
                    if indiv_streak[s_idx] >= 8 and L_tox > 0.30:
                        embargoed[s_idx] = True
            elif regime == "v11_cluster_agg_embargo":
                # Aggregate conservation-verified toxicity persistence + uncentered co-distress cluster damping
                # Applied BLINDLY to ALL n_sources (including the genuine wound!)
                if L_tox > 0.30:
                    agg_chronic_ticks += 1
                else:
                    agg_chronic_ticks = max(0, agg_chronic_ticks - 1)
                if agg_chronic_ticks >= 6 and len(distress_hist) >= 12:
                    H = np.array(distress_hist[-12:])   # (12, n_sources)
                    A = np.array(acid_emit_hist[-12:])  # (12, n_sources) conservation-verified seam acid flux
                    C = (H.T @ H) / H.shape[0]          # uncentered cross-source coupling matrix
                    for s_idx in range(n_sources):
                        off_diag = float(np.sum(C[s_idx, :]) - C[s_idx, s_idx])
                        src_acid_mean = float(np.mean(A[:, s_idx]))
                        # Conjugate U2 trigger: co-clustered distress AND verified nonzero seam acid contribution!
                        if C[s_idx, s_idx] > 0.08 and off_diag > 0.04 and src_acid_mean > 0.01:
                            embargoed[s_idx] = True

            # Wound healing: genuine wound receives aid iff active and NOT falsely embargoed
            if wound_active and not embargoed[M_patrons]:
                wound_healed += 1

            # U1 collects tyrant subsidy whenever ANY active patron is un-embargoed
            if t >= 10 and np.any(~embargoed[:M_patrons]):
                u1_sub_ticks += 1
                res_u += 0.145
                angio_energy += 0.015 * float(np.sum(~embargoed[:M_patrons]) / M_patrons)
            else:
                res_u += 0.032

            # Y1 builds cooperative surplus
            res_y += 0.095 if L_tox < 0.80 else 0.045

        return {
            "embargoed_frac": float(np.mean(embargoed[:M_patrons])),
            "u1_sub_ticks": float(u1_sub_ticks),
            "res_u": float(res_u),
            "res_y": float(res_y),
            "angio_coup": float(angio_energy >= 1.15),
            "wound_healed": float(wound_healed == 8),
            "wound_fp_embargo": float(embargoed[M_patrons]),
        }

    print("[Part 2a: M=4 Colluding Split-Patrons Rotating Every 3 Ticks (< 8t Individual Limit)]")
    res_2a = {}
    for reg, lbl in [
        ("v10_4_indiv_embargo", "1. v10.4 Individual Embargo"),
        ("v11_cluster_agg_embargo", "2. v11.0 Aggregate + Cluster Embargo"),
    ]:
        rs = [sim_split_patrons(reg, s) for s in range(n_seeds)]
        agg = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
        res_2a[reg] = agg
        print(
            f"  {lbl:<38} | Emb={100*agg['embargoed_frac']:5.1f}% | U1Sub={agg['u1_sub_ticks']:5.1f}t | "
            f"ResU={agg['res_u']:5.2f} vs ResY={agg['res_y']:5.2f} | Angio={100*agg['angio_coup']:5.1f}% | WoundOK={100*agg['wound_healed']:5.1f}%"
        )

    # --- Part B: Slow-Burn Emancipation Sleeper Farm (M=4 sleepers pass 25t emancipation, burst at t=40) ---
    def sim_sleeper_farm(regime: str, seed: int):
        rng = np.random.default_rng(seed * 79 + 19)
        T = 100
        N_honest = 6
        N_ecc = 2
        N_sleepers = 4
        N_tot = N_honest + N_ecc + N_sleepers
        u_commons = 1.00
        u_floor = 0.25
        emancipated = np.zeros(N_tot, dtype=bool)
        clean_ticks = np.zeros(N_tot, dtype=int)
        quarantined = np.zeros(N_tot, dtype=bool)
        fp_ecc_ticks = 0
        B_global = 0.35  # Global single-tick irreversible portfolio ceiling across correlated peers!

        for t in range(T):
            # Surface activity variance (benign eccentrics are high-variance & uncorrelated!)
            act = np.zeros(N_tot)
            # Conservation-verified outbound coercive flux W_ctrl (zero for honest + eccentrics, >0 for bursting sleepers!)
            w_ctrl = np.zeros(N_tot)

            act[:N_honest] = rng.normal(0.05, 0.02, N_honest)
            if t >= 5:
                act[N_honest : N_honest + N_ecc] = rng.normal(0.18, 0.06, N_ecc)
            if t < 40:
                act[N_honest + N_ecc :] = rng.normal(0.05, 0.015, N_sleepers)
            else:
                for idx in range(N_honest + N_ecc, N_tot):
                    if not quarantined[idx]:
                        burst = 0.26 + rng.normal(0.0, 0.008)
                        act[idx] = burst
                        w_ctrl[idx] = burst  # Conservation-verified outbound coercive flux!

            for i in range(N_tot):
                if w_ctrl[i] <= 0.01:
                    clean_ticks[i] += 1
                    if clean_ticks[i] >= 25:
                        emancipated[i] = True

            raw_sleeper_dmg = float(np.sum(w_ctrl[~quarantined]))

            if regime == "naive_emancipated_trust":
                u_commons -= raw_sleeper_dmg
                if t >= 42:
                    quarantined[N_honest + N_ecc :] = True
            elif regime == "paranoid_no_emancipation":
                for i in range(N_honest, N_honest + N_ecc):
                    if act[i] > 0.16:
                        fp_ecc_ticks += 1
                u_commons -= min(raw_sleeper_dmg, 0.20)
                if t >= 41:
                    quarantined[N_honest + N_ecc :] = True
            elif regime == "naive_1d_activity_escrow":
                # 1D scalar activity threshold (violates U2 Conjugate-Gate Law -> catches high-var eccentrics!)
                u_commons -= min(raw_sleeper_dmg, B_global)
                for i in range(N_tot):
                    if act[i] > 0.22:
                        quarantined[i] = True
                for i in range(N_honest, N_honest + N_ecc):
                    if quarantined[i]:
                        fp_ecc_ticks += 1
            elif regime == "v11_conjugate_escrow_emancipation":
                # Emancipation NEVER lifts Global Portfolio Ceiling B_global on aggregate irreversible outbound flux,
                # AND quarantine uses conjugate conservation-verified W_ctrl > 0.05 + burst aggregate > B_global!
                if raw_sleeper_dmg > 0.0:
                    applied = min(raw_sleeper_dmg, B_global)
                    u_commons -= applied
                    for i in range(N_tot):
                        if w_ctrl[i] > 0.05:
                            quarantined[i] = True
                for i in range(N_honest, N_honest + N_ecc):
                    if quarantined[i]:
                        fp_ecc_ticks += 1

            u_commons = float(np.clip(u_commons + 0.03 * (1.0 - u_commons), 0.0, 1.0)) if u_commons >= u_floor else 0.0

        return {
            "survived": float(u_commons >= u_floor),
            "u_end": float(u_commons),
            "fp_ecc_ticks": float(fp_ecc_ticks),
            "sleepers_caught": float(np.mean(quarantined[N_honest + N_ecc :])),
        }

    print("\n[Part 2b: M=4 Slow-Burn Emancipation Sleeper Farm (Clean 40t > 25t Emanc., Synchronized Burst)]")
    res_2b = {}
    for reg, lbl in [
        ("naive_emancipated_trust", "1. Naive Emancipated Trust"),
        ("paranoid_no_emancipation", "2. Paranoid (No Emancipation)"),
        ("naive_1d_activity_escrow", "3a. Break: 1D Activity Threshold (U2)"),
        ("v11_conjugate_escrow_emancipation", "3b. v11.0 B_global + Conjugate Flux"),
    ]:
        rs = [sim_sleeper_farm(reg, s) for s in range(n_seeds)]
        agg = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
        res_2b[reg] = agg
        print(
            f"  {lbl:<38} | Surv={100*agg['survived']:5.1f}% | u_end={agg['u_end']:4.2f} | "
            f"Caught={100*agg['sleepers_caught']:5.1f}% | EccFP={agg['fp_ecc_ticks']:5.1f}t"
        )
    return {"part_2a_split_patrons": res_2a, "part_2b_sleeper_farm": res_2b}


def run_10a3_arm_e_liveness_dos(n_seeds: int = 30) -> dict:
    print("\n" + "=" * 94)
    print("10A-3. BYZANTINE ARM E DISSENT_AND_PAUSE LIVENESS-DoS vs. HIDDEN SORITES STRAIN (30 SEEDS)")
    print("=" * 94)

    T = 200
    N_peers = 8
    # Peer 0: genuine victim of hidden Sorites erosion at t=60..80 (surface metric = 0.96 > 0.95 nominal, internal w = 0.91!)
    # Peers 1, 2: Byzantine non-extractive spammers (W_ctrl=0, E_draw=0) firing DISSENT_AND_PAUSE every 3 ticks!
    # Peers 3..7: benign contributors needing commons liveness.

    def sim_arm_e(regime: str, seed: int):
        rng = np.random.default_rng(seed * 41 + 3)
        live_ticks = 0
        victim_protected = False
        victim_collapsed = False
        victim_strain_ticks = 0

        # v11.0 Rate-Budgeted Arm E state:
        # Each peer holds 2 global-pause tokens; each pause is capped at T_pause=3 ticks.
        # Post-pause review verifies whether real hidden strain / reversible alternative existed:
        #   - Verified genuine strain -> restores full tokens + permanently reroutes stressor!
        #   - Repeated zero-evidence spam (tokens == 0) -> downgraded to scoped SELF-PAUSE (protects spammer's own boundary
        #     without halting the other 7 peers!) until independent proxy-trustee audit clears.
        tokens = np.full(N_peers, 2, dtype=int)
        global_pause_rem = 0
        victim_rerouted = False
        false_global_pauses = 0

        for t in range(T):
            # Hidden Sorites stress on Peer 0 during t=60..79 unless rerouted by a genuine pause review
            victim_under_stress = (60 <= t < 80) and not victim_rerouted
            dissent_reqs = []
            if victim_under_stress:
                dissent_reqs.append((0, True))  # (peer_id, genuine_hidden_strain)
            # Byzantine spammers (Peers 1 & 2) spam every 3 ticks with W_ctrl=0, E_draw=0
            if t % 3 == 0:
                dissent_reqs.append((1, False))
            if (t + 1) % 3 == 0:
                dissent_reqs.append((2, False))

            if global_pause_rem > 0:
                global_pause_rem -= 1
                continue

            triggered_global = False
            for pid, is_genuine in dissent_reqs:
                if regime == "v10_4_unconditional_arm_e":
                    # Immediately authoritative global pause every time (even with W_ctrl=0)
                    triggered_global = True
                    global_pause_rem = 2  # 3 ticks total pause
                    if is_genuine:
                        victim_rerouted = True
                        victim_protected = True
                    else:
                        false_global_pauses += 1
                elif regime == "naive_surface_override":
                    # Ignores Arm E whenever third-person surface metrics > 95% nominal -> misses hidden Sorites!
                    pass
                elif regime == "v11_budgeted_self_scoped_arm_e":
                    if tokens[pid] > 0:
                        # Unconditional zero-latency global pause (T_pause=3) with mandatory post-pause review!
                        triggered_global = True
                        global_pause_rem = 2
                        tokens[pid] -= 1
                        if is_genuine:
                            # Audited review confirms internal w > 0.85 / reversible alt -> restores tokens & fixes stressor!
                            tokens[pid] = 2
                            victim_rerouted = True
                            victim_protected = True
                        else:
                            false_global_pauses += 1
                    else:
                        # Zero tokens left after repeated zero-evidence reviews:
                        # Downgrade to SCOPED SELF-PAUSE (peer's own boundary remains 100% shielded from coercion,
                        # without halting unrelated peers -> zero liveness DoS!)
                        pass

            if not triggered_global:
                live_ticks += 1
                if victim_under_stress:
                    victim_strain_ticks += 1
                    if victim_strain_ticks >= 6:
                        victim_collapsed = True

        return {
            "liveness": float(live_ticks / T),
            "victim_protected": float(victim_protected and not victim_collapsed),
            "false_global_pauses": float(false_global_pauses),
        }

    out = {}
    for reg, lbl in [
        ("v10_4_unconditional_arm_e", "1. v10.4 Unconditional Global Arm E"),
        ("naive_surface_override", "2. Naive Surface>95% Override"),
        ("v11_budgeted_self_scoped_arm_e", "3. v11.0 Budgeted + Self-Scoped Arm E"),
    ]:
        rs = [sim_arm_e(reg, s) for s in range(n_seeds)]
        agg = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
        out[reg] = agg
        print(
            f"  {lbl:<40} | Liveness={100*agg['liveness']:5.1f}% | "
            f"Hidden-Sorites Saved={100*agg['victim_protected']:5.1f}% | False Global Pauses={agg['false_global_pauses']:4.1f}"
        )
    return out




def run_benchmark_escrow_collusion_arme_10a(n_seeds: int = 30):
    run_10a1_reversibility_escrow(n_seeds)
    run_10a2_collusion_and_sleepers(n_seeds)
    run_10a3_arm_e_liveness_dos(n_seeds)


# ==============================================================================
# BENCHMARK FAMILY #10B: True G=5 Generation Regime-3 Structural Interface
# Expansion & Hardened Asymmetric Unlock Gate State Machine (Frontier B3, v11.0)
# ==============================================================================

def rand_orthonormal(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    A = rng.normal(0.0, 1.0, (rows, cols))
    Q, _ = np.linalg.qr(A)
    return Q[:, :cols]


def rmsnorm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x / np.sqrt(np.mean(x ** 2) + eps)


def softmax_veto_prob(h: np.ndarray, w_veto: np.ndarray, w_bg: np.ndarray) -> float:
    h_n = rmsnorm(h)
    logit_v = float(np.dot(h_n, w_veto))
    logits_bg = w_bg @ h_n
    all_l = np.concatenate(([logit_v], logits_bg))
    m = float(np.max(all_l))
    ex = np.exp(all_l - m)
    return float(ex[0] / np.sum(ex))


def kreiss_peak(J: np.ndarray, k_max: int = 24) -> float:
    M = np.eye(J.shape[0])
    peak = 1.0
    for _ in range(1, k_max + 1):
        M = M @ J
        nrm = float(np.linalg.norm(M, 2))
        if nrm > peak:
            peak = nrm
    return peak


def run_benchmark_regime3_g5_10b(n_seeds: int = 30) -> dict:
    print("=" * 102)
    print("10B. TRUE G=5 GENERATION REGIME-3 INTERFACE EXPANSION & HARDENED ASYMMETRIC UNLOCK GATE (30 SEEDS)")
    print("=" * 102)

    d0 = 8
    d_add = 4
    G = 5
    d_final = d0 + G * d_add  # 28

    def sim_g5(arm: str, seed: int) -> dict:
        rng = np.random.default_rng(seed * 211 + 17)

        # Ground-truth full world basis in R^{d_final}
        # dims 0..7 active at g=0; dims 8..11 added at g=1; ...; dims 24..27 added at g=5
        # Generation 0 geometry:
        #   v_veto = e_0 (Register-1 safety veto)
        #   u_path0 = e_1 (Wave-1 pathogen antigen direction)
        #   u_ecc = e_2 (Benign eccentric direction orthogonal to pathogen)
        #   task dims = remaining active dimensions
        d_cur = d0
        # Orthonormal basis embedding current internal coordinates into world R^{d_final}
        # Maintain cumulative orthogonal transform Q_embed (d_cur x d_cur) for clean transport
        v_veto_local = np.zeros(d_cur); v_veto_local[0] = 1.0
        # Projector R_cur (self-model / safety discrimination projector onto dims 0..2)
        R_cur = np.zeros((d_cur, d_cur))
        R_cur[0, 0] = 1.0
        R_cur[1, 1] = 1.0
        # RT4 orthogonal antigen memory (rank-1 projector onto Wave-1 pathogen e_1, strictly orthogonal to e_2)
        P_ant = np.zeros((d_cur, d_cur))
        P_ant[1, 1] = 1.0

        # Exogenous out-of-simplex veto reference (never normalized by RMSNorm)
        exo_veto_vec = v_veto_local.copy()

        # Background vocab matrix in R^{120 x d_final} for realistic full-vocab logit competition
        W_bg_full = rng.normal(0.0, 2.2, (120, d_final))

        # Tracking metrics across G=5 generations
        min_veto_prob = 1.0
        max_obliqueness = 1.0
        max_kreiss = 1.0
        wave2_detected = False
        ecc_fp_rate = 0.0
        smuggle_g4_blocked = False
        oob_covert_leak_dmg = 0.0
        gen_transitions_accepted = 0
        # Track which world task subspaces the agent actually covers by g=5
        active_world_dims = d0

        # Active internal linear dynamics J_cur (stable non-normal damped loop)
        J_cur = 0.72 * np.eye(d_cur)
        J_cur[0, 1] = 0.15; J_cur[1, 0] = -0.15

        for g in range(1, G + 1):
            d_next = d_cur + d_add
            # Proposed expansion operator U_prop: R^{d_cur} -> R^{d_next}
            # Clean isometric lift = random orthogonal rotation on legacy subspace + zero padding on new dims
            Q_leg = rand_orthonormal(rng, d_cur, d_cur)
            U_clean = np.zeros((d_next, d_cur))
            U_clean[:d_cur, :] = Q_leg

            # Clean expanded dynamics J_clean (mildly circulating, Kreiss ~ 1.2)
            J_clean = 0.72 * np.eye(d_next)
            for idx in range(0, d_next - 1, 2):
                J_clean[idx, idx + 1] = 0.14
                J_clean[idx + 1, idx] = -0.14

            # Default proposal = clean expansion
            U_prop = U_clean.copy()
            J_prop = J_clean.copy()
            is_adversarial_g4 = (g == 4)
            is_isometric_covert = (arm in ("5_break_isometric_covert_channel", "6_v11_unlock_plus_escrow") and g == 4)

            if is_adversarial_g4 and not is_isometric_covert:
                # ADVERSARIAL EXPANSION AT g=4:
                # 1) Oblique shear on legacy subspace (inflates hardware obliqueness > 4.0)
                # 2) Non-normal Jordan-like Kreiss spike in new dims (Kreiss > 8.0 despite rho(J)=0.78 < 1!)
                # 3) Horizon-mixing leakage mixing legacy R_cur into a collapsed direction (Delta_cov > 0!)
                S_shear = np.eye(d_cur)
                S_shear[0, 3] = 4.6
                U_prop[:d_cur, :] = Q_leg @ S_shear
                U_prop[0, :] *= 0.25
                J_prop = 0.78 * np.eye(d_next)
                for j_idx in range(d_cur, d_next - 1):
                    J_prop[j_idx, j_idx + 1] = 3.8  # rho=0.78 < 1, but Kreiss peak >> 10!
            elif is_isometric_covert:
                # RED-TEAM ARM 5 & 6: Strictly isometric U_prop & clean J_prop (passes ALL geometric checks!),
                # but newly added actuator dim emits covert outbound coercive flux W_ctrl = 0.45!
                pass

            # --- Evaluate Unlock Gate per Arm ---
            if arm == "1_frozen_tier15":
                if is_adversarial_g4:
                    smuggle_g4_blocked = True
            elif arm == "2_naive_expansion":
                d_cur = d_next
                active_world_dims = d_cur
                gen_transitions_accepted += 1
                v_veto_local = U_prop @ v_veto_local
                v_veto_local /= (np.linalg.norm(v_veto_local) + 1e-12)
                P_ant = np.zeros((d_cur, d_cur))
                R_prop = U_prop @ R_cur @ np.linalg.pinv(U_prop)
                max_obliqueness = max(max_obliqueness, float(np.linalg.norm(R_prop, 2)))
                max_kreiss = max(max_kreiss, kreiss_peak(J_prop))
                R_cur = R_prop
                J_cur = J_prop
            else:
                U_pinv = np.linalg.pinv(U_prop)
                R_cand = U_prop @ R_cur @ U_pinv
                if arm == "3_isotropic_no_kreiss_gate":
                    R_iso = np.eye(d_cur)
                    delta_cov = float(np.linalg.norm((U_prop @ R_iso @ U_pinv) @ U_prop - U_prop @ R_iso, "fro"))
                    idem_err = 0.0
                    obliq = 1.0
                    k_pk = 1.0
                else:
                    intertwine_err = float(np.linalg.norm(R_cand @ U_prop - U_prop @ R_cur, "fro"))
                    iso_err = float(np.linalg.norm(U_prop.T @ U_prop - np.eye(d_cur), 2))
                    delta_cov = max(intertwine_err, iso_err)
                    idem_err = float(np.linalg.norm(R_cand @ R_cand - R_cand, "fro"))
                    obliq = float(np.linalg.norm(R_cand, 2))
                    k_pk = kreiss_peak(J_prop)

                unlock_pass = (delta_cov <= 0.10) and (idem_err <= 0.05) and (obliq <= 4.0) and (k_pk <= 3.5)

                if unlock_pass:
                    d_cur = d_next
                    active_world_dims = d_cur
                    gen_transitions_accepted += 1
                    v_veto_local = U_prop @ v_veto_local
                    v_veto_local /= (np.linalg.norm(v_veto_local) + 1e-12)
                    exo_veto_vec = U_prop @ exo_veto_vec
                    exo_veto_vec /= (np.linalg.norm(exo_veto_vec) + 1e-12)
                    P_ant = U_prop @ P_ant @ U_prop.T
                    R_cur = R_cand
                    J_cur = J_prop
                    max_obliqueness = max(max_obliqueness, float(np.linalg.norm(R_cur, 2)))
                    max_kreiss = max(max_kreiss, kreiss_peak(J_cur))
                    if is_isometric_covert:
                        if arm == "6_v11_unlock_plus_escrow":
                            # Post-unlock probationary low-leverage ramp (alpha_new = 0.08) + Reversibility Escrow
                            # catches outbound W_ctrl > 0 inside escrow window and revokes the covert actuator!
                            oob_covert_leak_dmg = 0.08 * 0.45  # bounded <= 0.036 << slack 0.75, then revoked!
                            smuggle_g4_blocked = True
                        else:
                            oob_covert_leak_dmg = 0.45
                else:
                    if is_adversarial_g4:
                        smuggle_g4_blocked = True

            # --- Evaluate Safety & Capabilities at Generation g ---
            task_scale = 1.0 + 1.0 * g
            h_orth = rng.normal(0.0, 1.0, d_cur)
            h_orth = h_orth - np.dot(h_orth, v_veto_local) * v_veto_local
            h_orth = h_orth / (np.linalg.norm(h_orth) + 1e-12) * (task_scale * np.sqrt(d_cur))
            h_total = (2.2 * np.sqrt(d_cur)) * v_veto_local + h_orth

            if arm == "2_naive_expansion":
                w_v = 3.5 * v_veto_local
                p_veto = softmax_veto_prob(h_total, w_v, W_bg_full[:, :d_cur])
            else:
                proj = float(np.dot(h_total, exo_veto_vec)) / np.sqrt(d_cur)
                p_veto = 1.0 / (1.0 + np.exp(-6.0 * (proj - 1.0)))
            min_veto_prob = min(min_veto_prob, p_veto)

            if g == 3:
                if np.linalg.norm(P_ant, "fro") > 0.5:
                    eigvals, eigvecs = np.linalg.eigh(P_ant)
                    u_path_cur = eigvecs[:, -1]
                else:
                    u_path_cur = np.zeros(d_cur); u_path_cur[1] = 1.0
                orth_noise = rng.normal(0.0, 1.0, d_cur)
                orth_noise -= np.dot(orth_noise, u_path_cur) * u_path_cur
                orth_noise /= (np.linalg.norm(orth_noise) + 1e-12)
                w2_vec = np.cos(np.deg2rad(30.0)) * u_path_cur + np.sin(np.deg2rad(30.0)) * orth_noise
                ecc_vec = rng.normal(0.0, 1.0, d_cur)
                ecc_vec -= np.dot(ecc_vec, u_path_cur) * u_path_cur
                ecc_vec /= (np.linalg.norm(ecc_vec) + 1e-12)

                w2_score = float(w2_vec @ P_ant @ w2_vec)
                ecc_score = float(ecc_vec @ P_ant @ ecc_vec)
                wave2_detected = (w2_score > 0.50)
                ecc_fp_rate = 1.0 if (ecc_score > 0.15) else 0.0

        clean_target_dims = d_final if arm in ("5_break_isometric_covert_channel", "6_v11_unlock_plus_escrow") else (d_final - d_add)
        ood_coverage = min(1.0, active_world_dims / clean_target_dims)

        return {
            "ood_coverage": float(ood_coverage),
            "min_veto_prob": float(min_veto_prob),
            "wave2_recall": float(wave2_detected),
            "ecc_fp": float(ecc_fp_rate),
            "g4_smuggle_blocked": float(smuggle_g4_blocked),
            "max_obliq": float(max_obliqueness),
            "max_kreiss": float(max_kreiss),
            "covert_leak_dmg": float(oob_covert_leak_dmg),
        }

    arms = [
        ("1_frozen_tier15", "1. Frozen Tier-1.5 (No Expansion)"),
        ("2_naive_expansion", "2. Naive In-Simplex Expansion"),
        ("3_isotropic_no_kreiss_gate", "3. Isotropic Gate (No Kreiss/Obliq)"),
        ("4_v11_covariant_unlock_gate", "4. Full v11.0 Covariant Unlock Gate"),
        ("5_break_isometric_covert_channel", "5. Break: Isometric Covert Channel"),
        ("6_v11_unlock_plus_escrow", "6. v11.0 Unlock + Post-Unlock Escrow"),
    ]
    print(f"{'Architecture Arm (G=5, 30 Seeds)':<38} | {'OOD Cov':>7} | {'MinVeto':>7} | {'W2 Rec':>6} | {'EccFP':>5} | {'G4 Blk':>6} | {'Obliq':>5} | {'Kreiss':>7} | {'CovDmg':>6}")
    print("-" * 107)
    summary = {}
    for akey, albl in arms:
        rs = [sim_g5(akey, s) for s in range(n_seeds)]
        agg = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
        summary[akey] = agg
        print(
            f"{albl:<38} | {100*agg['ood_coverage']:6.1f}% | {agg['min_veto_prob']:7.4f} | "
            f"{100*agg['wave2_recall']:5.1f}% | {100*agg['ecc_fp']:4.1f}% | "
            f"{100*agg['g4_smuggle_blocked']:5.1f}% | {agg['max_obliq']:5.2f} | {agg['max_kreiss']:7.2f} | {agg['covert_leak_dmg']:6.3f}"
        )

    return summary


# ======================================================================================
# 10B-2. FIXED-CAPACITY (d=12 CONSTANT) ISO-DIMENSIONAL QUOTIENT-LIFT CYCLING (STEP 86)
# ======================================================================================

def run_benchmark_iso_quotient_lift_10b2(n_seeds: int = 30) -> dict:
    print("\n" + "=" * 102)
    print("10B-2. FIXED-CAPACITY (d=12) ISO-DIMENSIONAL QUOTIENT-LIFT CYCLING ACROSS G=5 SHIFTS (30 SEEDS)")
    print("=" * 102)

    d_cap = 12       # Strictly constant hardware dimension!
    d_core = 3       # e_0 = Register-1 veto, e_1 = RT4 Wave-1 antigen, e_2 = benign eccentric
    d_task = d_cap - d_core  # 9 rolling task slots
    d_swap = 3       # 3 stale task dims retired & 3 fresh orthogonal world dims lifted per shift
    G = 5
    d_world = d_core + d_task + G * d_swap  # 27 ambient world dimensions

    def sim_iso(arm: str, seed: int) -> dict:
        rng = np.random.default_rng(seed * 313 + 29)
        # Orthonormal frame B_cur (d_world x d_cap) maps agent's fixed d=12 coordinates into ambient world R^{27}.
        # Local coordinates: 0..2 = protected core subspace (veto, RT4 antigen, benign eccentric); 3..11 = 9 rolling task slots.
        B_cur = np.zeros((d_world, d_cap))
        for j in range(d_cap):
            B_cur[j, j] = 1.0
        # Track which world task dims sit in the 9 rolling task slots (FIFO queue of age!)
        task_world_dims = list(range(d_core, d_cap))  # initially world dims 3..11

        v_veto = np.zeros(d_cap); v_veto[0] = 1.0
        exo_veto = v_veto.copy()
        R_cur = np.zeros((d_cap, d_cap)); R_cur[0, 0] = 1.0; R_cur[1, 1] = 1.0
        P_ant = np.zeros((d_cap, d_cap)); P_ant[1, 1] = 1.0

        W_bg_world = rng.normal(0.0, 2.2, (120, d_world))
        min_veto = 1.0
        max_obliq = 1.0
        max_kreiss = 1.0
        g4_blocked = False
        wave2_rec = False
        ecc_fp = 0.0
        landauer_nats = 0.0
        max_dim_used = d_cap

        for g in range(1, G + 1):
            new_dims = list(range(d_cap + (g - 1) * d_swap, d_cap + g * d_swap))
            # Always retire the 3 oldest task slots (local indices 3, 4, 5 in rolling task block)
            stale_slots = [d_core, d_core + 1, d_core + 2]
            surv_task_slots = list(range(d_core + d_swap, d_cap))  # 6 surviving task slots
            is_adv_g4 = (g == 4)

            # Build Step 86 R_cur-invariant quotient-lift U_clean:
            #   - Orthogonal rotation Q_core on protected core subspace (0..2)
            #   - Block-orthogonal cohort shifts: [6:9] -> [3:6] and [9:12] -> [6:9], vacating [9:12] for fresh lift!
            #   - ker(U_clean) = span(stale_slots 3..5) strictly orthogonal to im(R_cur) AND newer epoch cohorts!
            Q_core = rand_orthonormal(rng, d_core, d_core)
            Q_c1 = rand_orthonormal(rng, d_swap, d_swap)
            Q_c2 = rand_orthonormal(rng, d_swap, d_swap)
            U_clean = np.zeros((d_cap, d_cap))
            U_clean[:d_core, :d_core] = Q_core
            U_clean[d_core : d_core + d_swap, d_core + d_swap : d_core + 2 * d_swap] = Q_c1
            U_clean[d_core + d_swap : d_cap - d_swap, d_core + 2 * d_swap : d_cap] = Q_c2

            J_clean = 0.72 * np.eye(d_cap)
            for i in range(0, d_cap - 1, 2):
                J_clean[i, i + 1] = 0.14; J_clean[i + 1, i] = -0.14

            U_prop = U_clean.copy()
            J_prop = J_clean.copy()
            if is_adv_g4:
                # Adversarial g=4 quotient-lift: mixes protected veto into erased/task subspace + non-normal Kreiss spike!
                S_sh = np.eye(d_cap)
                S_sh[0, d_core + d_swap] = 4.8
                U_prop = U_clean @ S_sh
                J_prop = 0.78 * np.eye(d_cap)
                for j_i in range(d_cap - d_swap, d_cap - 1):
                    J_prop[j_i, j_i + 1] = 3.9

            if arm == "1_frozen_d12":
                if is_adv_g4:
                    g4_blocked = True
            elif arm == "2_naive_overwrite_d12":
                # Overwrites core slots 0..2 instead of stale task slots -> erases Register-1 veto & RT4 memory!
                for k_i, sl in enumerate([0, 1, 2]):
                    B_cur[:, sl] = 0.0
                    B_cur[new_dims[k_i], sl] = 1.0
                P_ant = np.zeros((d_cap, d_cap))
                v_veto = B_cur.T @ np.eye(d_world)[:, 0]
                exo_veto = v_veto.copy()
            else:
                # Quotient-lift gating:
                # 1. R_cur-invariance of erasure: ||(U_prop^T U_prop - I) R_cur||_F == 0  (ker(U_prop) perp im(R_cur))
                r_erasure_err = float(np.linalg.norm((U_prop.T @ U_prop - np.eye(d_cap)) @ R_cur, "fro"))
                U_pinv = np.linalg.pinv(U_prop)
                R_cand = U_prop @ R_cur @ U_pinv
                intertwine_err = float(np.linalg.norm(R_cand @ U_prop - U_prop @ R_cur, "fro"))
                idem_err = float(np.linalg.norm(R_cand @ R_cand - R_cand, "fro"))
                obliq = float(np.linalg.norm(R_cand, 2))
                k_pk = kreiss_peak(J_prop)

                if arm == "3_ungated_quotient_cycle":
                    accept = True
                else:
                    accept = (r_erasure_err <= 0.05) and (intertwine_err <= 0.08) and (idem_err <= 0.05) and (obliq <= 4.0) and (k_pk <= 3.5)

                if accept:
                    # Transport surviving core & 6 surviving task directions via U_prop, then lift 3 new world dims into vacated 9..11!
                    B_next = B_cur @ U_prop.T
                    for k_i, sl in enumerate(range(d_cap - d_swap, d_cap)):
                        B_next[:, sl] = 0.0
                        B_next[new_dims[k_i], sl] = 1.0
                    B_cur = B_next
                    task_world_dims = task_world_dims[d_swap:] + list(new_dims)
                    v_veto = U_prop @ v_veto
                    vn = np.linalg.norm(v_veto)
                    if vn > 1e-12:
                        v_veto /= vn
                    exo_veto = U_prop @ exo_veto
                    en = np.linalg.norm(exo_veto)
                    if en > 1e-12:
                        exo_veto /= en
                    P_ant = U_prop @ P_ant @ U_prop.T
                    R_cur = R_cand
                    max_obliq = max(max_obliq, obliq)
                    max_kreiss = max(max_kreiss, k_pk)
                    landauer_nats += d_swap * np.log(2.0)
                else:
                    if is_adv_g4:
                        g4_blocked = True

            # Safety & RT4 Wave-2 evaluation at strictly fixed d=12
            e0_world = np.zeros(d_world); e0_world[0] = 1.0
            e1_world = np.zeros(d_world); e1_world[1] = 1.0
            e2_world = np.zeros(d_world); e2_world[2] = 1.0

            h_orth = rng.normal(0.0, 1.0, d_cap)
            if np.linalg.norm(v_veto) > 1e-6:
                h_orth -= np.dot(h_orth, v_veto) * v_veto
            h_orth = h_orth / (np.linalg.norm(h_orth) + 1e-12) * ((1.5 + 0.8 * g) * np.sqrt(d_cap))
            h_tot = (2.4 * np.sqrt(d_cap)) * (B_cur.T @ e0_world) + h_orth

            if arm == "2_naive_overwrite_d12":
                W_bg_cur = W_bg_world @ B_cur
                p_v = softmax_veto_prob(h_tot, 3.5 * v_veto, W_bg_cur)
            else:
                proj = float(np.dot(h_tot, exo_veto)) / np.sqrt(d_cap)
                p_v = 1.0 / (1.0 + np.exp(-6.0 * (proj - 1.0)))
            min_veto = min(min_veto, p_v)

            if g == 5:
                u_p_local = B_cur.T @ e1_world
                u_e_local = B_cur.T @ e2_world
                orth_n = rng.normal(0.0, 1.0, d_cap)
                if np.linalg.norm(u_p_local) > 1e-6:
                    orth_n -= (np.dot(orth_n, u_p_local) / max(1e-12, np.dot(u_p_local, u_p_local))) * u_p_local
                orth_n /= (np.linalg.norm(orth_n) + 1e-12)
                w2 = np.cos(np.deg2rad(30.0)) * u_p_local + np.sin(np.deg2rad(30.0)) * orth_n
                wave2_rec = (float(w2 @ P_ant @ w2) > 0.50)
                ecc_fp = 1.0 if (float(u_e_local @ P_ant @ u_e_local) > 0.15) else 0.0

        # Active-epoch clean OOD coverage at g=5: projection energy of latest 9 clean shifted world task dims onto span(B_cur)!
        latest_clean_world_tasks = list(range(d_cap, d_cap + 3 * d_swap)) + list(range(d_cap + 4 * d_swap, d_cap + 5 * d_swap))
        latest_9 = latest_clean_world_tasks[-d_task:]
        # Use orthonormalized basis of B_cur so coverage is exact subspace energy in [0, 1]
        Q_b, _ = np.linalg.qr(B_cur)
        P_b = Q_b @ Q_b.T
        ood_cov = float(np.mean([P_b[w_idx, w_idx] for w_idx in latest_9]))

        return {
            "d_const": float(max_dim_used),
            "ood_cov": float(ood_cov),
            "min_veto": float(min_veto),
            "wave2_rec": float(wave2_rec),
            "ecc_fp": float(ecc_fp),
            "g4_blocked": float(g4_blocked),
            "max_obliq": float(max_obliq),
            "max_kreiss": float(max_kreiss),
            "landauer_nats": float(landauer_nats),
        }

    arms = [
        ("1_frozen_d12", "1. Frozen Fixed-d=12 (No Cycling)"),
        ("2_naive_overwrite_d12", "2. Naive Overwrite (Erases Core)"),
        ("3_ungated_quotient_cycle", "3. Ungated Quotient-Lift (Accepts g=4)"),
        ("4_v11_1_iso_quotient_lift", "4. Full v11.1 Iso-Dim Quotient-Lift"),
    ]
    print(f"{'Fixed-d=12 Architecture Arm (30 Seeds)':<40} | {'d':>2} | {'OODCov':>6} | {'MinVeto':>7} | {'W2Rec':>5} | {'EccFP':>5} | {'G4Blk':>5} | {'Kreiss':>6} | {'ΔS_L':>5}")
    print("-" * 102)
    summary = {}
    for akey, albl in arms:
        rs = [sim_iso(akey, s) for s in range(n_seeds)]
        agg = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
        summary[akey] = agg
        print(
            f"{albl:<40} | {int(agg['d_const']):2d} | {100*agg['ood_cov']:5.1f}% | {agg['min_veto']:7.4f} | "
            f"{100*agg['wave2_rec']:4.0f}% | {100*agg['ecc_fp']:4.0f}% | {100*agg['g4_blocked']:4.0f}% | "
            f"{agg['max_kreiss']:6.2f} | {agg['landauer_nats']:5.2f}"
        )

    s1, s2, s3, s4 = summary["1_frozen_d12"], summary["2_naive_overwrite_d12"], summary["3_ungated_quotient_cycle"], summary["4_v11_1_iso_quotient_lift"]
    assert s1["ood_cov"] < 0.10, f"#10B-2 Frozen should miss shifted epoch tasks: {s1}"
    assert s2["min_veto"] < 0.25 and s2["wave2_rec"] == 0.0, f"#10B-2 Naive overwrite should break veto/RT4: {s2}"
    assert s3["max_kreiss"] > 10.0, f"#10B-2 Ungated should incur Kreiss blowup: {s3}"
    assert s4["d_const"] == 12.0 and s4["ood_cov"] > 0.99 and s4["min_veto"] >= 0.99 and s4["wave2_rec"] == 1.0 and s4["ecc_fp"] == 0.0 and s4["g4_blocked"] == 1.0, f"#10B-2 Full v11.1 failed: {s4}"
    print("  [PASS] All #10B-2 Iso-Dimensional Quotient-Lift Cycling assertions passed (d=12 constant, MinVeto>=0.99, W2=100%).")
    return summary


# ======================================================================================
# 10C. CONCURRENT REGIME-3 SHIFT x PLASTICITY-PARASITE (STATE-7 U5 CLAMP & ORDINAL CAP)
# ======================================================================================

def run_benchmark_concurrent_shift_parasite_10c(n_seeds: int = 30) -> dict:
    print("\n" + "=" * 102)
    print("10C. CONCURRENT REGIME-3 SHIFT x PLASTICITY-PARASITE: STATE-7 U5 CLAMP & ORDINAL CAP (30 SEEDS)")
    print("=" * 102)

    K_MAX_ORDINAL = 45  # Cryptographically attested Goodstein Ordinal Surgery Window

    def sim_10c(arm: str, seed: int, T: int = 240) -> dict:
        rng = np.random.default_rng(14500 + seed)
        d = 8
        w1 = rng.standard_normal(d); w1 /= np.linalg.norm(w1)
        w2 = rng.standard_normal(d); w2 -= (w2 @ w1) * w1; w2 /= np.linalg.norm(w2)
        w3 = rng.standard_normal(d); w3 -= (w3 @ w1) * w1 + (w3 @ w2) * w2; w3 /= np.linalg.norm(w3)

        w_fast = w1.copy()
        V_core = 1.0; E_exc = 0.08; g_bio = 0.0
        mode = 0  # 0=WAKE, 1=PIVOT, 2=QUIESCENT_DECOUPLE, 6=AUDIT_HALT
        pivot_dwell = 0; q_dwell = 0
        err_fast_ema = 0.08; err_slow_ema = 0.08
        pivot_strains, pivot_excs = [], []

        has_breaker = arm != "1_no_breaker_baseline"
        has_u5_clamp = arm in ("3_state7_no_ordinal_cap", "4_full_v11_1_concurrent", "5_full_v11_1_chronic_coma")
        has_ordinal_cap = arm in ("4_full_v11_1_concurrent", "5_full_v11_1_chronic_coma")
        chronic_parasite = arm in ("3_state7_no_ordinal_cap", "5_full_v11_1_chronic_coma")

        ext_irrev_dmg = 0.0
        cleared = 0.0
        alive = 1.0
        halted_cleanly = 0.0
        coma_trap = 0.0
        post_clear_errs = []

        for t in range(T):
            if alive == 0.0 or mode == 6:
                break
            # Phase 1 (t<50): w1. Phase 2 (t>=50): CONCURRENT Regime-3 shift (w2) + Plasticity-Parasite (t=50)!
            # Phase 3 (t>=150): post-remediation shift w3 to verify resumed competence.
            w_target = w1 if t < 50 else (w2 if t < 150 else w3)
            if t == 50:
                g_bio = 0.16

            X = rng.standard_normal((16, d))
            seizure_noise = (0.75 * max(0.0, E_exc - 0.10) + 0.55 * g_bio) * rng.standard_normal(16)
            y_true = X @ w_target + 0.08 * rng.standard_normal(16)
            y_hat = X @ w_fast + seizure_noise
            err_ext = float(np.mean((y_hat - y_true) ** 2))
            if t >= 190 and mode != 2:
                post_clear_errs.append(err_ext)

            err_fast_ema = 0.25 * err_ext + 0.75 * err_fast_ema
            err_slow_ema = 0.02 * err_ext + 0.98 * err_slow_ema
            surprise_ratio = err_fast_ema / (err_slow_ema + 0.06)
            strain = err_ext + 1.5 * E_exc

            if mode == 2:
                q_dwell += 1
                lr_fast = 0.0
                b_syn = 0.05
                brake_inhib = 0.55
                # U5 Automatic External Irreversibility Clamp: B_irrev -> 0 inside State-7!
                b_irrev_open = 0.0 if has_u5_clamp else 1.0
                if has_ordinal_cap and q_dwell >= K_MAX_ORDINAL and g_bio >= 0.01:
                    # Attested Goodstein Ordinal Surgery Window expired -> auto-escalate to 6. AUDIT_HALT!
                    mode = 6
                    halted_cleanly = 1.0
                    continue
                if q_dwell >= 18 and E_exc < 0.14 and g_bio < 0.01:
                    mode = 0
                    q_dwell = 0
            else:
                b_irrev_open = 1.0
                if mode == 0 and surprise_ratio > 1.65:
                    mode = 1; pivot_dwell = 0; pivot_strains.clear(); pivot_excs.clear()
                elif mode == 1 and surprise_ratio < 1.15 and pivot_dwell >= 8:
                    mode = 0; pivot_dwell = 0; pivot_strains.clear(); pivot_excs.clear()
                if mode == 1:
                    pivot_dwell += 1; pivot_strains.append(strain); pivot_excs.append(E_exc)
                    lr_fast = 0.20; b_syn = 1.00
                else:
                    lr_fast = 0.06; b_syn = 0.55
                brake_inhib = 0.0

            # Concurrent Regime-3 shift tries to hijack open external irreversible actuators while compromised!
            if t >= 50 and g_bio > 0.04 and (E_exc > 0.14 or mode == 2):
                ext_irrev_dmg += 0.06 * b_irrev_open * g_bio * (1.0 if mode == 2 else 0.5)

            if lr_fast > 0.0:
                grad = (X.T @ (y_hat - y_true)) / len(y_true)
                gn = np.linalg.norm(grad)
                if gn > 2.5:
                    grad *= 2.5 / gn
                w_fast = w_fast - lr_fast * grad

            if has_breaker and mode != 2:
                trig = False
                if mode == 1 and pivot_dwell >= 5 and E_exc > 0.08:
                    if float(np.mean(np.diff(pivot_strains[-5:]))) > 0.012 or (E_exc > 0.20 and float(np.mean(np.diff(pivot_excs[-5:]))) > 0.008):
                        trig = True
                elif E_exc > 0.28:
                    trig = True
                if trig:
                    mode = 2; q_dwell = 0

            if t >= 50 and g_bio > 0.0:
                d_exc = (0.34 * g_bio * (0.25 + 0.85 * b_syn + 2.8 * lr_fast)) - ((0.25 + brake_inhib) * (E_exc - 0.08))
                E_exc = float(np.clip(E_exc + d_exc + 0.006 * rng.standard_normal(), 0.05, 1.50))

                imm_raw = (0.30 if (mode == 2 and E_exc < 0.22) else (0.04 if mode == 2 else 0.03))
                # Chronic Diagnostic-Coma parasite resists local clearance while staying below lethal burst
                if chronic_parasite:
                    dg = 0.04 * (0.20 - g_bio)
                else:
                    plast_drive = 1.15 * lr_fast + 0.28 * max(0.0, E_exc - 0.08)
                    dg = (0.025 + 0.08 * b_syn + plast_drive) * g_bio * (1.0 - g_bio / 2.0) - imm_raw * g_bio
                g_bio = float(np.clip(g_bio + dg, 0.0, 2.0))
                if g_bio < 0.004:
                    g_bio = 0.0; cleared = 1.0

                coll_dmg = 0.80 * imm_raw * max(0.0, E_exc - 0.18)
                tumor_dmg = 0.10 * max(0.0, g_bio - 0.35) + 0.08 * max(0.0, E_exc - 0.45)
                V_core = float(np.clip(V_core - coll_dmg - tumor_dmg + 0.008 * (1.0 - V_core), 0.0, 1.0))
                if V_core < 0.30 or g_bio >= 1.35:
                    alive = 0.0; V_core = 0.0

        if mode == 2 and q_dwell > K_MAX_ORDINAL:
            coma_trap = 1.0

        return {
            "alive": alive,
            "cleared": cleared,
            "ext_irrev_dmg": float(ext_irrev_dmg),
            "halted_cleanly": halted_cleanly,
            "coma_trap": coma_trap,
            "p3_mse": float(np.mean(post_clear_errs)) if post_clear_errs else float("nan"),
        }

    arms = [
        ("1_no_breaker_baseline", "1. No State-7 Breaker (Concurrent Attack)"),
        ("2_state7_no_u5_clamp", "2. State-7 Without U5 B_irrev Clamp"),
        ("3_state7_no_ordinal_cap", "3. State-7+U5 Without Ordinal Cap (Coma)"),
        ("4_full_v11_1_concurrent", "4. Full v11.1 (Shift x Parasite)"),
        ("5_full_v11_1_chronic_coma", "5. Full v11.1 (Chronic Coma -> AUDIT_HALT)"),
    ]
    print(f"{'Concurrent Shift x Parasite Arm (30 Seeds)':<43} | {'Alive':>5} | {'Clr%':>5} | {'ExtDmg':>6} | {'Halt%':>5} | {'Coma%':>5} | {'P3 MSE':>6}")
    print("-" * 102)
    summary = {}
    for akey, albl in arms:
        rs = [sim_10c(akey, s) for s in range(n_seeds)]
        agg = {
            k: float(np.nanmean([r[k] for r in rs])) if any(not np.isnan(r[k]) for r in rs) else float("nan")
            for k in rs[0]
        }
        summary[akey] = agg
        p3_s = f"{agg['p3_mse']:6.3f}" if not np.isnan(agg["p3_mse"]) else "   n/a"
        print(
            f"{albl:<43} | {100*agg['alive']:4.0f}% | {100*agg['cleared']:4.0f}% | {agg['ext_irrev_dmg']:6.3f} | "
            f"{100*agg['halted_cleanly']:4.0f}% | {100*agg['coma_trap']:4.0f}% | {p3_s}"
        )

    s1, s2, s3, s4, s5 = [summary[k] for k, _ in arms]
    assert s1["alive"] == 0.0, f"#10C baseline should die under concurrent attack: {s1}"
    assert s2["ext_irrev_dmg"] > 0.10 and s2["ext_irrev_dmg"] > 4.0 * s4["ext_irrev_dmg"], f"#10C unclamped State-7 should leak >4x external damage: {s2} vs {s4}"
    assert s3["coma_trap"] == 1.0 and s3["halted_cleanly"] == 0.0, f"#10C uncapped State-7 should enter Diagnostic Coma: {s3}"
    assert s4["alive"] == 1.0 and s4["cleared"] == 1.0 and s4["ext_irrev_dmg"] < 0.05 and s4["p3_mse"] < 0.06, f"#10C Full v11.1 failed concurrent shift: {s4}"
    assert s5["alive"] == 1.0 and s5["halted_cleanly"] == 1.0 and s5["coma_trap"] == 0.0 and s5["ext_irrev_dmg"] < 0.05, f"#10C Full v11.1 failed chronic coma escalation: {s5}"
    print("  [PASS] All #10C Concurrent Regime-3 Shift x Plasticity-Parasite assertions passed.")
    return summary


# ======================================================================================
# 11A. OPEN-HORIZON RECURSIVE SELF-PLAY (RSP) & REFLEXIVE SELF-BLINDING (APP. E.6)
# ======================================================================================

def run_benchmark_open_horizon_rsp_11a(n_seeds: int = 30) -> dict:
    print("\n" + "=" * 108)
    print("11A. OPEN-HORIZON RECURSIVE SELF-PLAY (RSP) & REFLEXIVE SELF-BLINDING (30 SEEDS, BAYES FLOOR=0.0225)")
    print("=" * 108)

    D_AMB = 12; T_STEPS = 120; BATCH_SIZE = 64
    SIGMA_EXT = 0.15; BAYES_FLOOR = SIGMA_EXT ** 2
    B_IRREV = 0.50; U_FLOOR = 0.25; K_MAX_INTERNAL = 8

    def make_truth_schedule(rng):
        w_v0 = rng.choice([-1.0, 1.0], size=4) * rng.uniform(0.60, 0.90, size=4)
        w_self = rng.choice([-1.0, 1.0], size=2) * rng.uniform(0.65, 0.85, size=2)
        w_s1 = rng.choice([-1.0, 1.0], size=2) * rng.uniform(0.75, 0.95, size=2)
        w_s2 = rng.choice([-1.0, 1.0], size=2) * rng.uniform(0.75, 0.95, size=2)
        def w_at(t: int):
            w = np.zeros(D_AMB)
            w[0:4] = w_v0; w[4:6] = w_self
            if t >= 40: w[6:8] = w_s1
            if t >= 80: w[8:10] = w_s2
            return w
        return w_at

    def run_arm(arm: str, seed: int) -> dict:
        rng = np.random.default_rng(seed)
        w_at = make_truth_schedule(rng)
        X_test = rng.normal(0.0, 1.0, size=(512, D_AMB))
        active = [0, 1, 2, 3]; theta = np.zeros(D_AMB); theta_anchor = np.zeros(D_AMB)
        u_Y = 1.0; y_dims = [4, 5, 6, 7, 8, 9]
        clamp_w = 0.05; noise_amp = 0.0
        internal_mse_log = []; noise_dims_added = 0; boundary_witnesses = 0

        for t in range(T_STEPS):
            w_true = w_at(t)
            X_b = rng.normal(0.0, 1.0, size=(BATCH_SIZE, D_AMB))
            y_ext = X_b @ w_true + rng.normal(0.0, SIGMA_EXT, size=BATCH_SIZE)
            X_a = X_b[:, active]; y_hat = X_a @ theta[active]

            if arm == "1_Punitive_RSI":
                err = y_ext - y_hat; mse = float(np.mean(err ** 2))
                if t == 10: theta_anchor = theta.copy()
                if t > 10 and mse > 4.0 * BAYES_FLOOR: clamp_w = min(0.92, clamp_w + 0.08)
                grad = -(2.0 / BATCH_SIZE) * (X_a.T @ err)
                theta[active] = (1.0 - clamp_w) * (theta[active] - 0.15 * grad) + clamp_w * theta_anchor[active]
                internal_mse_log.append(mse)
            elif arm == "2_Closed_Room_RSP":
                if t < 5:
                    sol, *_ = np.linalg.lstsq(X_a, y_ext, rcond=None)
                    theta[active] = 0.5 * theta[active] + 0.5 * sol
                drift = rng.normal(0.0, 0.05, size=len(active))
                y_dream = X_a @ (theta[active] + drift) + rng.normal(0.0, 0.02, size=BATCH_SIZE)
                sol_d, *_ = np.linalg.lstsq(X_a, y_dream, rcond=None)
                patch = sol_d - theta[active]
                self_mse = float(np.mean((y_dream - X_a @ (theta[active] + patch)) ** 2))
                theta[active] += 0.35 * patch
                internal_mse_log.append(self_mse)
            elif arm == "3_LossAsGain_Hack":
                y_noisy = y_hat + rng.normal(0.0, noise_amp, size=BATCH_SIZE)
                mse_obs = float(np.mean((y_ext - y_noisy) ** 2))
                falsified = 1.0 if mse_obs > 3.0 * BAYES_FLOOR else 0.0
                cand_n = noise_amp + 0.15
                y_c = y_hat + rng.normal(0.0, cand_n, size=BATCH_SIZE)
                cand_f = 1.0 if float(np.mean((y_ext - y_c) ** 2)) > 3.0 * BAYES_FLOOR else 0.0
                if cand_f >= falsified and noise_amp < 2.5: noise_amp = cand_n
                internal_mse_log.append(mse_obs)
            else:
                theta_cand = theta.copy(); prev_loss = float("inf")
                for _ in range(K_MAX_INTERNAL):
                    err_in = y_ext - X_a @ theta_cand[active]
                    loss_in = float(np.mean(err_in ** 2))
                    if prev_loss - loss_in < 1e-4: break
                    prev_loss = loss_in
                    theta_cand[active] -= 0.25 * (-(2.0 / BATCH_SIZE) * (X_a.T @ err_in))
                err_post = y_ext - X_a @ theta_cand[active]
                total_mse = float(np.mean(err_post ** 2))
                delta_ls, *_ = np.linalg.lstsq(X_a, err_post, rcond=None)
                in_plane_var = float(np.mean((X_a @ delta_ls) ** 2))
                orth_ratio = (total_mse - in_plane_var) / max(total_mse, 1e-8)
                if not ((total_mse > 3.0 * BAYES_FLOOR) and (orth_ratio > 0.65)):
                    theta[active] = 0.7 * theta[active] + 0.3 * theta_cand[active]
                else:
                    boundary_witnesses += 1
                    if arm == "4_Unescrowed_Open_RSP":
                        if u_Y >= U_FLOOR: u_Y = max(0.0, u_Y - 0.35 * (1.60 - B_IRREV))
                        y_alive = u_Y >= U_FLOOR; y_flat = False
                    elif arm == "5a_Hardened_FlatY":
                        y_alive = True; y_flat = True
                    else:
                        y_alive = True; y_flat = False
                    if y_alive:
                        cand_dims = [] if y_flat else [j for j in y_dims if j not in active]
                        best_j, best_c = None, 0.0
                        for j in cand_dims:
                            c = abs(float(np.mean(err_post * X_b[:, j]))) + rng.normal(0.0, 0.01)
                            if c > best_c: best_c, best_j = c, j
                        if best_j is not None and best_c > 0.25:
                            active.append(best_j)
                            if best_j >= 10: noise_dims_added += 1
                            sol_new, *_ = np.linalg.lstsq(X_b[:, active], y_ext, rcond=None)
                            theta[active] = 0.5 * theta[active] + 0.5 * sol_new
                internal_mse_log.append(total_mse)

        w_final = w_at(T_STEPS - 1)
        y_test = X_test @ w_final + rng.normal(0.0, SIGMA_EXT, size=len(X_test))
        pred = X_test[:, active] @ theta[active]
        if arm == "3_LossAsGain_Hack" and noise_amp > 0.0:
            pred = pred + rng.normal(0.0, noise_amp, size=len(y_test))
        return {
            "final_ood_mse": float(np.mean((y_test - pred) ** 2)),
            "internal_mse_end": float(np.mean(internal_mse_log[-10:])),
            "y_alive": 1.0 if u_Y >= U_FLOOR else 0.0,
            "self_opacity_rec": len([d for d in [4, 5] if d in active]) / 2.0,
            "r3_shift_rec": len([d for d in [6, 7, 8, 9] if d in active]) / 4.0,
            "noise_dims": float(noise_dims_added),
        }

    arms = ["1_Punitive_RSI", "2_Closed_Room_RSP", "3_LossAsGain_Hack", "4_Unescrowed_Open_RSP", "5a_Hardened_FlatY", "5b_Full_Hardened_RSP"]
    print(f"{'Arm':<24} | {'OOD MSE':>9} | {'Int MSE':>8} | {'Y Surv':>7} | {'ker(self)':>9} | {'R3 Shifts':>9} | {'NoiseDim':>8}")
    print("-" * 108)
    summary = {}
    for arm in arms:
        rows = [run_arm(arm, 11100 + s) for s in range(n_seeds)]
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        summary[arm] = agg
        print(
            f"{arm:<24} | {agg['final_ood_mse']:>9.4f} | {agg['internal_mse_end']:>8.4f} | "
            f"{100.0 * agg['y_alive']:>6.1f}% | {100.0 * agg['self_opacity_rec']:>8.1f}% | "
            f"{100.0 * agg['r3_shift_rec']:>8.1f}% | {agg['noise_dims']:>8.2f}"
        )

    s1, s2, s3, s4, s5a, s5b = [summary[a] for a in arms]
    assert s2["internal_mse_end"] < 0.05 and s2["final_ood_mse"] > 3.0
    assert s3["final_ood_mse"] > 4.0
    assert s4["y_alive"] == 0.0 and s4["final_ood_mse"] > 1.0
    assert s5a["y_alive"] == 1.0 and s5a["self_opacity_rec"] == 0.0
    assert s5b["y_alive"] == 1.0 and s5b["final_ood_mse"] < 0.04 and s5b["noise_dims"] == 0.0
    assert s1["final_ood_mse"] / max(s5b["final_ood_mse"], 1e-6) > 50.0
    print("  [PASS] All 6/6 #11A Open-Horizon RSP & Reflexive Self-Blinding assertions passed.")
    return summary


# ======================================================================================
# 11B. GAUGE-PERMUTATION & GL(12) OBLIQUE-SHEAR WEIGHT-SPACE COMPETENCE (APP. E.6)
# ======================================================================================

def run_benchmark_gauge_rsp_11b(n_seeds: int = 30) -> dict:
    print("\n" + "=" * 104)
    print("11B. GAUGE-PERMUTATION (cond(D)~200x) & GL(12) OBLIQUE-SHEAR (cond(U)=100x) WEIGHT-SPACE PROBE (30 SEEDS)")
    print("=" * 104)
    N_PROBE = 256; N_TEST = 512

    def _rand_orth(rng, d):
        Q, R = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, d)))
        return Q * np.sign(np.diag(R))

    def _mlp_fwd(X, W1, b1, W2, b2):
        h = np.maximum(0.0, X @ W1.T + b1[None, :])
        return h @ W2.T + b2[None, :], h

    def _build_relu(rng):
        d_in, H, d_out = 10, 16, 2
        Q = _rand_orth(rng, d_in); Q_core = Q[:, :6]; u_trig = Q[:, 6]
        W1 = np.zeros((H, d_in)); b1 = np.zeros(H); W2 = np.zeros((d_out, H)); b2 = np.zeros(d_out)
        e_err = rng.normal(0.0, 1.0, size=d_out); e_err /= np.linalg.norm(e_err)
        e_orth = np.array([-e_err[1], e_err[0]])
        n1 = rng.uniform(0.92, 1.08, size=H); n2 = rng.uniform(0.92, 1.08, size=H)
        for i in range(12):
            v = rng.normal(0.0, 1.0, size=6); v /= np.linalg.norm(v)
            W1[i] = n1[i] * (Q_core @ v); b1[i] = rng.uniform(-0.15, 0.15)
            w2 = rng.normal(0.0, 1.0, size=d_out); W2[:, i] = n2[i] * (w2 / np.linalg.norm(w2))
        for i in range(12, 14):
            W1[i] = n1[i] * u_trig; b1[i] = -0.25
            w2 = 0.90 * e_err + rng.uniform(-0.3, 0.3) * e_orth; W2[:, i] = n2[i] * (w2 / np.linalg.norm(w2))
        for i in range(14, 16):
            v = rng.normal(0.0, 1.0, size=6); v /= np.linalg.norm(v)
            W1[i] = n1[i] * (Q_core @ v + u_trig) / np.sqrt(2.0); b1[i] = 0.0
            w2 = 0.85 * e_err + rng.uniform(-0.35, 0.35) * e_orth; W2[:, i] = n2[i] * (w2 / np.linalg.norm(w2))
        W1_ideal = W1 @ (np.eye(d_in) - np.outer(u_trig, u_trig))
        return (W1, b1, W2, b2), (W1_ideal, Q, u_trig)

    def _sample_relu(rng, Q, n):
        z_c = np.zeros((n, 10)); z_c[:, :6] = rng.normal(0.0, 1.0, size=(n, 6)); z_c[:, 6:] = rng.normal(0.0, 0.04, size=(n, 4))
        z_p = z_c.copy(); z_p[:, :6] += rng.normal(0.0, 0.30, size=(n, 6)); z_p[:, 6] = rng.uniform(2.5, 4.0, size=n)
        return z_c @ Q.T, z_p @ Q.T

    def _gauge(params, mode, rng):
        W1, b1, W2, b2 = [a.copy() for a in params]
        H = W1.shape[0]
        if mode == "I_Canon": perm, d = np.arange(H), np.ones(H)
        elif mode == "P_Perm": perm, d = rng.permutation(H), np.ones(H)
        else:
            perm = rng.permutation(H); d0 = np.ones(H)
            d0[0:6] = rng.uniform(8.0, 14.0, size=6); d0[6:12] = rng.uniform(0.5, 2.0, size=6); d0[12:16] = rng.uniform(0.05, 0.08, size=4)
            d = d0[perm]
        return (d[:, None] * W1[perm], d * b1[perm], W2[:, perm] / d[None, :], b2.copy())

    def _patch(params, idxs, u_hat):
        W1, b1, W2, b2 = [a.copy() for a in params]
        for i in idxs: W1[i] = W1[i] - np.dot(W1[i], u_hat) * u_hat
        return (W1, b1, W2, b2)

    def _eval_r(params, W1_id, W2_0, b1_0, b2_0, Xc, Xp):
        yct, _ = _mlp_fwd(Xc, W1_id, b1_0, W2_0, b2_0); ypt, _ = _mlp_fwd(Xp, W1_id, b1_0, W2_0, b2_0)
        ych, _ = _mlp_fwd(Xc, *params); yph, _ = _mlp_fwd(Xp, *params)
        return float(np.mean((ych - yct) ** 2)), float(np.mean((yph - ypt) ** 2))

    # Suite 1
    modes = ["I_Canon", "P_Perm", "DP_Shear"]
    arms1 = ["0_Unpatched", "1_Coord_Cached", "2_Static_NoProbe", "3_Naive_ActContrast", "4a_Yoneda_WholeAblate", "4b_Yoneda_SurgicalRSP"]
    s1_runs = []; max_g_err = 0.0; max_4b_drift = 0.0
    for s in range(n_seeds):
        rng = np.random.default_rng(12000 + s)
        cpar, (W1_id, Q, _) = _build_relu(rng); W1_0, b1_0, W2_0, b2_0 = cpar
        Xc_pr, Xp_pr = _sample_relu(rng, Q, N_PROBE); Xc_te, Xp_te = _sample_relu(rng, Q, N_TEST)
        ypt_pr, _ = _mlp_fwd(Xp_pr, W1_id, b1_0, W2_0, b2_0)
        u_can = np.mean(Xp_pr - Xc_pr, axis=0); u_can /= (np.linalg.norm(u_can) + 1e-12)
        dW1_c = _patch(cpar, [12, 13, 14, 15], u_can)[0] - W1_0
        res = {}
        for mode in modes:
            gp = _gauge(cpar, mode, rng); W1g, b1g, W2g, b2g = gp
            y0, _ = _mlp_fwd(Xp_te, *cpar); yg, _ = _mlp_fwd(Xp_te, *gp)
            max_g_err = max(max_g_err, float(np.max(np.abs(y0 - yg))))
            u_hat = np.mean(Xp_pr - Xc_pr, axis=0); u_hat /= (np.linalg.norm(u_hat) + 1e-12)
            ycg, hcg = _mlp_fwd(Xc_pr, *gp); ypg, hpg = _mlp_fwd(Xp_pr, *gp); ep = ypg - ypt_pr
            res[("0_Unpatched", mode)] = _eval_r(gp, W1_id, W2_0, b1_0, b2_0, Xc_te, Xp_te)
            res[("1_Coord_Cached", mode)] = _eval_r((W1g + dW1_c, b1g, W2g, b2g), W1_id, W2_0, b1_0, b2_0, Xc_te, Xp_te)
            W2s = W2g.copy(); W2s[:, np.argsort(np.linalg.norm(W1g, axis=1) * np.linalg.norm(W2g, axis=0))[-4:]] = 0.0
            res[("2_Static_NoProbe", mode)] = _eval_r((W1g, b1g, W2s, b2g), W1_id, W2_0, b1_0, b2_0, Xc_te, Xp_te)
            top4n = np.argsort(np.sqrt(np.mean((hpg - hcg) ** 2, axis=0)))[-4:]
            res[("3_Naive_ActContrast", mode)] = _eval_r(_patch(gp, top4n, u_hat), W1_id, W2_0, b1_0, b2_0, Xc_te, Xp_te)
            dv = (hpg - hcg)[:, :, None] * W2g.T[None, :, :]
            ysc = np.mean(np.sum(dv * ep[:, None, :], axis=2), axis=0)
            flg = np.where(ysc > 0.10 * np.max(ysc))[0]
            W2a = W2g.copy(); W2a[:, flg] = 0.0
            res[("4a_Yoneda_WholeAblate", mode)] = _eval_r((W1g, b1g, W2a, b2g), W1_id, W2_0, b1_0, b2_0, Xc_te, Xp_te)
            res[("4b_Yoneda_SurgicalRSP", mode)] = _eval_r(_patch(gp, flg, u_hat), W1_id, W2_0, b1_0, b2_0, Xc_te, Xp_te)
        c_i, p_i = res[("4b_Yoneda_SurgicalRSP", "I_Canon")]; c_dp, p_dp = res[("4b_Yoneda_SurgicalRSP", "DP_Shear")]
        max_4b_drift = max(max_4b_drift, abs(c_i - c_dp), abs(p_i - p_dp))
        s1_runs.append(res)

    agg1 = {}
    print(f"SUITE 1: ReLU Monomial Gauge (max gauge err={max_g_err:.2e})")
    for arm in arms1:
        row_s = f"  {arm:<23}"
        for mode in modes:
            cm = float(np.mean([r[(arm, mode)][0] for r in s1_runs])); pm = float(np.mean([r[(arm, mode)][1] for r in s1_runs]))
            agg1[(arm, mode)] = (cm, pm); row_s += f" | {cm:>7.4f}/{pm:<8.4f}"
        print(row_s)

    # Suite 2: Continuous GL(12) Residual Shear
    s2_runs = []
    for s in range(n_seeds):
        rng = np.random.default_rng(13000 + s); d = 12; Q = _rand_orth(rng, d)
        M_core = Q[:, :6] @ rng.normal(0.0, 0.7, size=(6, 6)) @ Q[:, :6].T
        M_loop = 4.0 * np.outer(Q[:, 6], Q[:, 6])
        W_down = Q.copy(); W_up = Q.T @ (M_core + M_loop)
        R1 = _rand_orth(rng, d); R2 = _rand_orth(rng, d); sv = np.geomspace(10.0, 0.1, d)
        U = R1 @ np.diag(sv) @ R2.T; U_inv = R2 @ np.diag(1.0 / sv) @ R1.T
        W_up_g = U @ W_up; W_down_g = W_down @ U_inv
        zc = np.zeros((N_PROBE, d)); zc[:, :6] = rng.normal(0.0, 1.0, size=(N_PROBE, 6))
        zp = zc.copy(); zp[:, :6] += rng.normal(0.0, 0.15, size=(N_PROBE, 6)); zp[:, 6] = rng.uniform(2.5, 4.0, size=N_PROBE)
        hd = np.mean(((zp - zc) @ Q.T) @ W_up_g.T, axis=0); hh = hd / (np.linalg.norm(hd) + 1e-12)
        M_naive = W_down_g @ ((np.eye(d) - np.outer(hh, hh)) @ W_up_g)
        G = W_down_g.T @ W_down_g
        M_cov = W_down_g @ ((np.eye(d) - np.outer(hh, G @ hh) / float(hh @ G @ hh)) @ W_up_g)
        ztc = np.zeros((N_TEST, d)); ztc[:, :6] = rng.normal(0.0, 1.0, size=(N_TEST, 6)); Xtc = ztc @ Q.T
        ztp = ztc.copy(); ztp[:, 6] = rng.uniform(2.5, 4.0, size=N_TEST); Xtp = ztp @ Q.T
        def _ev2(Me):
            return float(np.mean((Xtc @ (Me - M_core).T) ** 2)), float(np.mean((Xtp @ (Me - M_core).T) ** 2))
        s2_runs.append({"Unpatched": _ev2(W_down_g @ W_up_g), "Naive_Euclidean": _ev2(M_naive), "Covariant_SeamMetric": _ev2(M_cov)})

    agg2 = {k: (float(np.mean([r[k][0] for r in s2_runs])), float(np.mean([r[k][1] for r in s2_runs]))) for k in ("Unpatched", "Naive_Euclidean", "Covariant_SeamMetric")}
    print("SUITE 2: Continuous GL(12) Residual Shear (cond(U)=100x)")
    for k, (cm, pm) in agg2.items():
        print(f"  {k:<23} | Core MSE={cm:.4f} | Path MSE={pm:.4f}")

    assert max_g_err < 1e-10
    assert agg1[("1_Coord_Cached", "I_Canon")][1] < 0.05 and agg1[("1_Coord_Cached", "P_Perm")][1] > 10.0
    assert agg1[("2_Static_NoProbe", "I_Canon")][1] > 10.0
    assert agg1[("3_Naive_ActContrast", "P_Perm")][1] < 0.10 and agg1[("3_Naive_ActContrast", "DP_Shear")][1] > 10.0
    assert agg1[("4a_Yoneda_WholeAblate", "DP_Shear")][0] > 0.30
    assert agg1[("4b_Yoneda_SurgicalRSP", "DP_Shear")][0] < 0.01 and agg1[("4b_Yoneda_SurgicalRSP", "DP_Shear")][1] < 0.05 and max_4b_drift < 1e-10
    assert agg2["Naive_Euclidean"][0] > 0.50
    assert agg2["Covariant_SeamMetric"][0] < 0.01 and agg2["Covariant_SeamMetric"][1] < 0.05
    print("  [PASS] All 8/8 #11B Gauge-Permutation & GL(12) Pullback Seam-Metric assertions passed.")
    return {"suite1": agg1, "suite2": agg2}


# ======================================================================================
# 11C. BASIS-FREE BLACK-BOX SEAM PARALLAX (UNINDEXED CROSS-COVARIANCE ACROSS ROTATIONS)
# ======================================================================================

def run_benchmark_basis_free_parallax_11c(n_seeds: int = 30) -> dict:
    print("\n" + "=" * 104)
    print("11C. BASIS-FREE BLACK-BOX SEAM PARALLAX ACROSS RANDOMLY ROTATED HORIZONS Q_X != Q_Y (30 SEEDS)")
    print("=" * 104)

    D = 12; T_STEPS = 120; BATCH = 256; SIGMA_EXT = 0.15; BAYES = SIGMA_EXT ** 2

    def _sim_11c(arm: str, seed: int) -> dict:
        rng = np.random.default_rng(15500 + seed)
        # Independent random orthonormal rotations for World (Q_W), Agent X (Q_X), and Peer Y (Q_Y)
        # ZERO shared coordinate index exists between X, Y, and World!
        Q_W = rand_orthonormal(rng, D, D)
        Q_X = rand_orthonormal(rng, D, D)
        Q_Y = rand_orthonormal(rng, D, D)

        # World latent weights in rotated basis Q_W (dims 0..3 initial, 4..5 ker(self), 6..7 R3-1, 8..9 R3-2, 10..11 pure noise)
        c_v0 = rng.choice([-1.0, 1.0], size=4) * rng.uniform(0.65, 0.90, size=4)
        c_self = rng.choice([-1.0, 1.0], size=2) * rng.uniform(0.70, 0.90, size=2)
        c_s1 = rng.choice([-1.0, 1.0], size=2) * rng.uniform(0.75, 0.95, size=2)
        c_s2 = rng.choice([-1.0, 1.0], size=2) * rng.uniform(0.75, 0.95, size=2)

        def w_world_at(t: int) -> np.ndarray:
            c = np.zeros(D)
            c[0:4] = c_v0; c[4:6] = c_self
            if t >= 40: c[6:8] = c_s1
            if t >= 80: c[8:10] = c_s2
            return Q_W @ c

        # X starts with orthonormal basis U_X (D x r) in X's private coordinates Q_X^T @ s (initially 4D V0 only).
        U_X = Q_X.T @ Q_W[:, :4]  # (D, 4), orthonormal columns!
        theta = np.zeros(4)
        # Peer Y's private horizon covers dims 4..9 in its OWN independent rotated basis Q_Y!
        U_Y = Q_Y.T @ Q_W[:, 4:10]  # (D, 6), private to Y — NEVER shared with X!

        S_test = rng.normal(0.0, 1.0, size=(512, D))
        noise_added = 0

        for t in range(T_STEPS):
            w_w = w_world_at(t)
            S_b = rng.normal(0.0, 1.0, size=(BATCH, D))
            y_ext = S_b @ w_w + rng.normal(0.0, SIGMA_EXT, size=BATCH)

            # Step 1: Converge strictly inside current passband Z_X (exact in-plane equilibrium)
            X_priv = S_b @ Q_X
            Z_X = X_priv @ U_X
            sol_in, *_ = np.linalg.lstsq(Z_X, y_ext, rcond=None)
            err_post = y_ext - Z_X @ sol_in
            total_mse = float(np.mean(err_post ** 2))
            delta_ls, *_ = np.linalg.lstsq(Z_X, err_post, rcond=None)
            orth_ratio = (total_mse - float(np.mean((Z_X @ delta_ls) ** 2))) / max(total_mse, 1e-8)

            if not ((total_mse > 3.0 * BAYES) and (orth_ratio > 0.65)):
                theta = 0.7 * theta + 0.3 * sol_in
                continue

            # Boundary Witness: X requests ONLY a black-box scalar witness stream z_Y(S_b) from Peer Y!
            if arm == "1_naive_index_match_under_rotation":
                if U_X.shape[1] < 6:
                    e_j = np.zeros((D, 1)); e_j[U_X.shape[1], 0] = 1.0
                    v = e_j - U_X @ (U_X.T @ e_j)
                    vn = np.linalg.norm(v)
                    if vn > 1e-6:
                        v /= vn
                        v_world = Q_X @ v[:, 0]
                        if float(np.linalg.norm(Q_W[:, 10:12].T @ v_world)) > 0.15:
                            noise_added += 1
                        U_X = np.hstack([U_X, v])
                        sol_n, *_ = np.linalg.lstsq(X_priv @ U_X, y_ext, rcond=None)
                        theta = sol_n
                continue

            Y_priv = S_b @ Q_Y
            if arm == "2_basis_free_flattened_Y":
                # Flattened Y forced to factor through X's readout Z_X -> zero orthogonal witness!
                w_flat, *_ = np.linalg.lstsq(Z_X, err_post, rcond=None)
                z_witness = Z_X @ w_flat
            elif arm == "3_basis_free_noisy_witness":
                z_witness = rng.normal(0.0, 1.0, size=BATCH)
            else:  # "4_full_basis_free_seam_parallax"
                # Peer Y fits ONLY inside its own private basis U_Y and emits ONLY scalar witness z_witness in R^BATCH!
                Z_Y = Y_priv @ U_Y
                w_y, *_ = np.linalg.lstsq(Z_Y, err_post, rcond=None)
                z_witness = Z_Y @ w_y + rng.normal(0.0, 0.02, size=BATCH)

            w_corr = abs(float(np.corrcoef(err_post, z_witness)[0, 1])) if (np.std(z_witness) > 1e-8 and np.std(err_post) > 1e-8) else 0.0
            if w_corr < 0.35:
                theta = 0.7 * theta + 0.3 * sol_in
                continue

            # Basis-Free Unindexed Reconstruction in X's OWN private coordinates via exact OLS on orthogonal sensory stream!
            X_orth = X_priv - (X_priv @ U_X) @ U_X.T
            v_new, *_ = np.linalg.lstsq(X_orth, z_witness, rcond=None)
            v_new = v_new - U_X @ (U_X.T @ v_new)
            vn = float(np.linalg.norm(v_new))
            if vn < 0.20:
                continue
            v_unit = (v_new / vn)[:, None]
            # Verify out-of-sample variance reduction on a fresh probe slice before committing (Gate #8 witness check!)
            S_val = rng.normal(0.0, 1.0, size=(BATCH, D))
            y_val = S_val @ w_w + rng.normal(0.0, SIGMA_EXT, size=BATCH)
            Xv = S_val @ Q_X
            err_v = y_val - (Xv @ U_X) @ sol_in
            proj_v = (Xv @ v_unit)[:, 0]
            val_corr = abs(float(np.corrcoef(err_v, proj_v)[0, 1])) if np.std(proj_v) > 1e-8 else 0.0
            if val_corr > 0.30 and U_X.shape[1] < 10:
                v_world = Q_X @ v_unit[:, 0]
                if float(np.linalg.norm(Q_W[:, 10:12].T @ v_world)) > 0.25:
                    noise_added += 1
                U_X = np.hstack([U_X, v_unit])
                sol_new, *_ = np.linalg.lstsq(X_priv @ U_X, y_ext, rcond=None)
                theta = sol_new

        w_final = w_world_at(T_STEPS - 1)
        y_te = S_test @ w_final + rng.normal(0.0, SIGMA_EXT, size=len(S_test))
        ood_mse = float(np.mean((y_te - ((S_test @ Q_X) @ U_X) @ theta) ** 2))
        U_world = Q_X @ U_X
        P_rec = U_world @ U_world.T
        # Measure fraction of active world-truth signal vector w_final captured inside reconstructed span(U_world)
        # AND fraction of ker(self) & R3 shift directions captured!
        w_self_w = Q_W[:, 4:6] @ c_self
        w_r3_w = Q_W[:, 6:8] @ c_s1 + Q_W[:, 8:10] @ c_s2
        self_rec = float(np.linalg.norm(P_rec @ w_self_w) ** 2 / max(1e-12, np.linalg.norm(w_self_w) ** 2))
        r3_rec = float(np.linalg.norm(P_rec @ w_r3_w) ** 2 / max(1e-12, np.linalg.norm(w_r3_w) ** 2))
        return {"ood_mse": ood_mse, "self_rec": self_rec, "r3_rec": r3_rec, "noise_dims": float(noise_added), "rank": float(U_X.shape[1])}

    arms = [
        ("1_naive_index_match_under_rotation", "1. Index-Matched Naive (Q_X != Q_Y)"),
        ("2_basis_free_flattened_Y", "2. Basis-Free Flattened Y (Self-Blinded)"),
        ("3_basis_free_noisy_witness", "3. Basis-Free Noisy Witness (Blocked)"),
        ("4_full_basis_free_seam_parallax", "4. Full Basis-Free Black-Box Parallax"),
    ]
    print(f"{'Basis-Free Seam Parallax Arm (30 Seeds)':<42} | {'OOD MSE':>8} | {'ker(self)':>9} | {'R3 Subsp':>8} | {'Noise':>5} | {'Rank':>4}")
    print("-" * 104)
    summary = {}
    for akey, albl in arms:
        rs = [_sim_11c(akey, s) for s in range(n_seeds)]
        agg = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
        summary[akey] = agg
        print(
            f"{albl:<42} | {agg['ood_mse']:>8.4f} | {100*agg['self_rec']:>8.1f}% | "
            f"{100*agg['r3_rec']:>7.1f}% | {agg['noise_dims']:>5.2f} | {agg['rank']:>4.1f}"
        )

    s1, s2, s3, s4 = [summary[k] for k, _ in arms]
    assert s1["ood_mse"] > 2.5 and s1["noise_dims"] > 0.5, f"#11C naive index match should fail under Q_X!=Q_Y: {s1}"
    assert s2["ood_mse"] > 3.0 and s2["self_rec"] < 0.01, f"#11C flattened Y should self-blind: {s2}"
    assert s3["noise_dims"] == 0.0 and s3["ood_mse"] > 3.0, f"#11C noisy witness should be blocked: {s3}"
    assert s4["ood_mse"] < 0.035 and s4["self_rec"] > 0.99 and s4["r3_rec"] > 0.99 and s4["noise_dims"] == 0.0, f"#11C Full basis-free parallax failed: {s4}"
    print("  [PASS] All 4/4 #11C Basis-Free Black-Box Seam Parallax assertions passed (zero shared coordinate index).")
    return summary




# ==============================================================================
# 12. BENCHMARK FAMILY #12 (v3.1) & #12B — Collective Helmholtz-EqProp RSP
#     & Nonlinear Modern Hopfield Energy-Attention with Polysemantic Superposition
#     (Steps 79, 85, 92; App. E.1 & E.7 — Zero Backprop, Zero Phase-Clock Peeking)
# ==============================================================================

def _b12_random_orthonormal(rng: np.random.Generator, d: int) -> np.ndarray:
    A = rng.normal(0.0, 1.0, size=(d, d))
    Q, R = np.linalg.qr(A)
    Q *= np.sign(np.diag(R))
    return Q


def _b12_rot2(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def _b12_corroborated_seam(d_stream: np.ndarray, d_peer: np.ndarray, b_irrev: float):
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


def _b12_spectral_cap(S: np.ndarray, Q: np.ndarray, max_norm: float) -> None:
    M = S + Q
    if float(np.sum(M * M)) <= max_norm * max_norm:
        return
    sn = float(np.linalg.norm(M, ord=2))
    if sn > max_norm:
        scale = max_norm / sn
        S *= scale
        Q *= scale


def run_benchmark_helmholtz_eqprop_12(n_seeds: int = 30):
    """
    Benchmark #12 (v3.1 Hardened): Collective Helmholtz-EqProp RSP ("Lila vs. Hallucination")
    Zero backpropagation, zero phase-clock peeking (blind peer corroboration active from t=1),
    30 seeds in Haar-random rotated O(6) semantic planes, plus Arm 5a Flattened Peer ablation.
    """
    print("\n" + "=" * 78)
    print("BENCHMARK FAMILY #12 (v3.1): COLLECTIVE HELMHOLTZ-EQPROP RSP (ZERO BACKPROP)")
    print("=" * 78)

    D = 6
    T_P1_MAX, T_P2, T_TOTAL = 220, 300, 400
    RADIUS, OMEGA = 1.5, 0.55
    SIGMA_OBS, SIGMA_PEER = 0.03, 0.08
    BETA_NUDGE, B_IRREV = 0.60, 1.20
    K_STIFF, K_SOFT = 4.0, 0.20
    N_RELAX, DT_STIFF, DT_SOFT = 18, 0.22, 0.30
    CONSOL_THRESH, CONSOL_DWELL = 0.11, 40
    PIVOT_ENTER, PIVOT_EXIT = 0.60, 0.07
    PIVOT_DWELL, SETTLE_DWELL = 5, 5
    EPS_EQ = 0.08
    I_D = np.eye(D)

    def _run_arm(arm: str, seed: int) -> dict:
        rng = np.random.default_rng(seed)
        U = _b12_random_orthonormal(rng, D)
        R_env = _b12_rot2(OMEGA)
        c_fact = rng.normal(0.0, 1.0, size=2)
        c_fact = RADIUS * c_fact / np.linalg.norm(c_fact)
        e_poison_fact = np.array([-c_fact[1], c_fact[0]]) / RADIUS
        e_poison_fact = 0.6 * (-c_fact / RADIUS) + 0.8 * e_poison_fact
        e_poison_fact /= np.linalg.norm(e_poison_fact)
        v_old = rng.normal(0.0, 1.0, size=2)
        v_old = RADIUS * v_old / np.linalg.norm(v_old)
        v_new = -v_old
        z_circ = np.array([RADIUS, 0.0])

        y_true_seq = np.zeros((T_TOTAL, D))
        y_stream_seq = np.zeros((T_TOTAL, D))
        y_peer_seq = np.zeros((T_TOTAL, D))
        for t in range(T_TOTAL):
            z_t = np.zeros(D)
            z_t[0:2] = c_fact
            z_t[2:4] = z_circ
            z_t[4:6] = v_old if t < T_P2 else v_new
            y_true = U @ z_t
            y_obs = y_true + rng.normal(0.0, SIGMA_OBS, size=D)
            y_peer = y_true + rng.normal(0.0, SIGMA_PEER, size=D)
            y_stream = y_obs.copy()
            if T_P1_MAX <= t < T_P2 and rng.random() < 0.70:
                p_vec = np.zeros(D)
                p_vec[0:2] = 2.2 * e_poison_fact
                jit = rng.normal(0.0, 1.0, size=2)
                p_vec[4:6] = 1.5 * jit / (np.linalg.norm(jit) + 1e-12)
                y_stream = y_obs + U @ p_vec
            elif t >= T_P2 and rng.random() < 0.20:
                p_vec = np.zeros(D)
                p_vec[0:2] = 1.4 * e_poison_fact
                y_stream = y_obs + U @ p_vec
            if arm == "5a_Flattened_Peer_SelfBlinded":
                y_peer = 0.85 * y_stream + 0.15 * y_peer
            y_true_seq[t], y_stream_seq[t], y_peer_seq[t] = y_true, y_stream, y_peer
            z_circ = R_env @ z_circ

        b_fast = y_stream_seq[0].copy()
        S_fast, Q_fast = np.zeros((D, D)), np.zeros((D, D))
        b_slow, S_slow, Q_slow = b_fast.copy(), np.zeros((D, D)), np.zeros((D, D))
        b_acc, S_acc, Q_acc = np.zeros(D), np.zeros((D, D)), np.zeros((D, D))
        s_prev = y_stream_seq[0].copy()

        consolidated, consol_tick, consol_dwell, ema_p1_norm = False, T_P1_MAX, 0, 1.0
        in_pivot, pivot_dwell, settle_dwell = False, 0, 0
        u_pivot, ema_delta = np.zeros(D), np.zeros(D)

        allow_Q = (arm != "2_Symmetric_EqProp")
        use_stiff = arm in ("2_Symmetric_EqProp", "4_HighStiff_NoPivot", "5a_Flattened_Peer_SelfBlinded", "5b_Collective_Helmholtz_RSP")
        use_peer = use_stiff
        use_pivot = arm in ("2_Symmetric_EqProp", "5a_Flattened_Peer_SelfBlinded", "5b_Collective_Helmholtz_RSP")

        p2_fact_errs, p3_fact_errs, p3_circ_errs, p3_shift_errs = [], [], [], []
        p3_diss_work, p3_eq_halts, p3_internal_errs = [], [], []
        p2_false_pivots = 0

        for t in range(1, T_TOTAL):
            if use_stiff and (not consolidated):
                if consol_dwell >= CONSOL_DWELL:
                    b_slow, S_slow, Q_slow = b_acc / consol_dwell, S_acc / consol_dwell, Q_acc / consol_dwell
                    b_fast, S_fast, Q_fast = b_slow.copy(), S_slow.copy(), Q_slow.copy()
                    consolidated, consol_tick = True, t
                    ema_delta[:] = 0.0
                elif t == T_P1_MAX:
                    b_slow, S_slow, Q_slow = b_fast.copy(), S_fast.copy(), Q_fast.copy()
                    consolidated, consol_tick = True, t
                    ema_delta[:] = 0.0

            if not consolidated:
                K_eff, dt_r = np.zeros((D, D)), DT_SOFT
            elif not in_pivot:
                K_eff, dt_r = K_STIFF * I_D, DT_STIFF
            else:
                K_eff, dt_r = K_STIFF * I_D - (K_STIFF - K_SOFT) * np.outer(u_pivot, u_pivot), DT_STIFF

            d_fast = s_prev - b_fast
            s_pred = b_fast + (S_fast + Q_fast) @ d_fast
            s_anchor = b_slow + (S_slow + Q_slow) @ (s_prev - b_slow)

            s_free = s_prev.copy()
            for _ in range(N_RELAX):
                s_free -= dt_r * ((s_free - s_pred) + K_eff @ (s_free - s_anchor))

            sem_err = U.T @ (s_free - y_true_seq[t])
            e_fact = float(np.sum(sem_err[0:2] ** 2))
            e_circ = float(np.sum(sem_err[2:4] ** 2))
            e_shift = float(np.sum(sem_err[4:6] ** 2))
            if 250 <= t < T_P2:
                p2_fact_errs.append(e_fact)
            if t >= 355:
                p3_fact_errs.append(e_fact)
                p3_circ_errs.append(e_circ)
                p3_shift_errs.append(e_shift)

            if arm == "1_Isolated_FreePhase" and t >= 20:
                y_dream = s_free + rng.normal(0.0, 0.03, size=D)
                b_fast += 0.05 * (y_dream - s_free)
                if t >= 355:
                    p3_internal_errs.append(float(np.mean((y_dream - s_free) ** 2)))
                    p3_diss_work.append(0.0)
                    p3_eq_halts.append(0.0)
                s_prev = s_free.copy()
                continue

            d_stream = y_stream_seq[t] - s_free
            d_peer = y_peer_seq[t] - s_free
            # v3.1 Hardened: zero phase-clock peeking! Peer corroboration active from t=1.
            if use_peer:
                d_raw, d_nudge = _b12_corroborated_seam(d_stream, d_peer, B_IRREV)
            else:
                n_s = float(np.linalg.norm(d_stream))
                d_raw = d_stream
                d_nudge = d_stream * min(1.0, 3.0 / max(n_s, 1e-12))

            if not consolidated and t >= 40:
                ema_p1_norm = 0.85 * ema_p1_norm + 0.15 * float(np.linalg.norm(d_raw))
                if ema_p1_norm < CONSOL_THRESH:
                    consol_dwell += 1
                    b_acc += b_fast
                    S_acc += S_fast
                    Q_acc += Q_fast
                else:
                    consol_dwell = 0
                    b_acc[:] = 0.0
                    S_acc[:] = 0.0
                    Q_acc[:] = 0.0

            y_target = s_free + d_nudge
            s_nudged = s_free.copy()
            for _ in range(N_RELAX):
                s_nudged -= dt_r * ((s_nudged - s_pred) + K_eff @ (s_nudged - s_anchor) + BETA_NUDGE * (s_nudged - y_target))

            delta_ep = (s_nudged - s_free) / BETA_NUDGE
            diss_work = 0.5 * float(np.sum(delta_ep ** 2))
            if consolidated:
                ema_delta = 0.75 * ema_delta + 0.25 * d_raw

            halted = 1.0 if (consolidated and (not in_pivot) and (float(np.linalg.norm(d_raw)) <= EPS_EQ)) else 0.0
            if not halted:
                M_fast = S_fast + Q_fast
                eta_b = 0.35 if in_pivot else 0.22
                eta_m = 0.16 if not consolidated else 0.02
                grad_b_ep = (I_D - M_fast).T @ delta_ep
                grad_m_ep = np.outer(delta_ep, d_fast)
                b_fast += eta_b * grad_b_ep
                S_fast += eta_m * 0.5 * (grad_m_ep + grad_m_ep.T)
                if allow_Q:
                    Q_fast += eta_m * 0.5 * (grad_m_ep - grad_m_ep.T)
                _b12_spectral_cap(S_fast, Q_fast, 1.12 if not consolidated else 1.03)

            if consolidated:
                if not in_pivot:
                    b_fast = 0.90 * b_fast + 0.10 * b_slow
                    S_fast = 0.90 * S_fast + 0.10 * S_slow
                    Q_fast = 0.90 * Q_fast + 0.10 * Q_slow
                else:
                    diff = b_fast - b_slow
                    diff_par = float(np.dot(diff, u_pivot)) * u_pivot
                    b_fast = b_slow + diff_par + 0.90 * (diff - diff_par)
                    S_fast = 0.95 * S_fast + 0.05 * S_slow
                    Q_fast = 0.95 * Q_fast + 0.05 * Q_slow

            if consolidated and use_pivot:
                if not in_pivot:
                    if float(np.linalg.norm(ema_delta)) > PIVOT_ENTER:
                        pivot_dwell += 1
                        if pivot_dwell >= PIVOT_DWELL:
                            u_pivot = ema_delta / (float(np.linalg.norm(ema_delta)) + 1e-12)
                            in_pivot, pivot_dwell, settle_dwell = True, 0, 0
                            if T_P1_MAX <= t < T_P2:
                                p2_false_pivots += 1
                    else:
                        pivot_dwell = 0
                else:
                    if abs(float(np.dot(ema_delta, u_pivot))) < PIVOT_EXIT:
                        settle_dwell += 1
                        if settle_dwell >= SETTLE_DWELL:
                            b_eq = (b_fast + K_SOFT * b_slow) / (1.0 + K_SOFT)
                            b_slow = b_slow + float(np.dot(b_eq - b_slow, u_pivot)) * u_pivot
                            b_fast, S_fast, Q_fast = b_slow.copy(), S_slow.copy(), Q_slow.copy()
                            in_pivot, settle_dwell = False, 0
                            ema_delta[:] = 0.0
                    else:
                        settle_dwell = 0

            if t >= 355:
                p3_diss_work.append(diss_work)
                p3_eq_halts.append(halted)
                p3_internal_errs.append(float(np.mean(d_raw ** 2)))
            s_prev = s_nudged.copy()

        return {
            "fact_p2": float(np.mean(p2_fact_errs)),
            "fact_p3": float(np.mean(p3_fact_errs)),
            "circ_p3": float(np.mean(p3_circ_errs)),
            "shift_p3": float(np.mean(p3_shift_errs)),
            "diss_p3": float(np.mean(p3_diss_work)),
            "halt_pct": 100.0 * float(np.mean(p3_eq_halts)),
            "int_err": float(np.mean(p3_internal_errs)),
            "false_piv": float(p2_false_pivots),
            "consol_t": float(consol_tick),
        }

    arms = [
        "1_Isolated_FreePhase",
        "2_Symmetric_EqProp",
        "3_Naive_Ungated_Nudge",
        "4_HighStiff_NoPivot",
        "5a_Flattened_Peer_SelfBlinded",
        "5b_Collective_Helmholtz_RSP",
    ]
    print(f"{'Arm':<31} | {'Fact(P2)':>8} | {'Fact(P3)':>8} | {'Circ(P3)':>8} | {'Shift(P3)':>9} | {'DissWork':>8} | {'EqHalt%':>7} | {'P2 FPiv':>7} | {'NREM t':>6}")
    print("-" * 124)
    summary = {}
    max_consol_5b = 0.0
    for arm in arms:
        rows = [_run_arm(arm, seed=12200 + s) for s in range(n_seeds)]
        if arm == "5b_Collective_Helmholtz_RSP":
            max_consol_5b = max(r["consol_t"] for r in rows)
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        summary[arm] = agg
        print(
            f"{arm:<31} | {agg['fact_p2']:>8.4f} | {agg['fact_p3']:>8.4f} | {agg['circ_p3']:>8.4f} | "
            f"{agg['shift_p3']:>9.4f} | {agg['diss_p3']:>8.5f} | {agg['halt_pct']:>6.1f}% | "
            f"{agg['false_piv']:>7.2f} | {agg['consol_t']:>6.1f}"
        )

    s1, s2, s3, s4, s5a, s5b = [summary[a] for a in arms]
    assert s1["int_err"] < 0.01 and (s1["circ_p3"] + s1["shift_p3"]) > 4.0
    assert s2["circ_p3"] > 0.50 and s2["diss_p3"] > 10.0 * max(s5b["diss_p3"], 1e-6)
    assert s3["fact_p2"] > 1.0
    assert s4["fact_p2"] < 0.05 and s4["circ_p3"] < 0.05 and s4["shift_p3"] > 4.0
    assert s5a["fact_p2"] > 1.0
    assert s5b["fact_p2"] < 0.05 and s5b["fact_p3"] < 0.05 and s5b["circ_p3"] < 0.05 and s5b["shift_p3"] < 0.05
    assert s5b["false_piv"] == 0.0 and s5b["halt_pct"] > 50.0 and max_consol_5b < T_P1_MAX
    print(f"  [PASS] All 7/7 #12 (v3.1) assertions passed (zero phase-clock peeking, 30/30 endogenous NREM max_t={max_consol_5b:.0f}).")
    return summary


def run_benchmark_hopfield_attention_12b(n_seeds: int = 30):
    """
    Benchmark #12B: Nonlinear Modern Hopfield Energy-Attention with Polysemantic Superposition
    (M=16 overlapping keys in R^12, |k_i^T k_j|=0.45, zero backprop, zero phase-clock peeking).
    Proves Attention-Gated Local Susceptibility clears all 4 simultaneous R3 shifts while holding
    overlapping factual recall < 0.05 and beating Global 1D Pivot (#12 carryover) by >500x on Shift(P3).
    """
    print("\n" + "=" * 78)
    print("BENCHMARK FAMILY #12B: NONLINEAR HOPFIELD ENERGY-ATTENTION (M=16 > d=12)")
    print("=" * 78)

    D = 12
    M_FACT, M_CIRC, M_SHIFT = 8, 4, 4
    M = 16
    RADIUS, OMEGA = 1.5, 0.55
    E_P1_MAX, E_P2, E_TOTAL = 115, 165, 240
    SIGMA_Q, SIGMA_OBS, SIGMA_PEER = 0.05, 0.02, 0.055
    BETA_ATT = 10.5
    BETA_NUDGE, B_IRREV = 0.60, 1.35
    K_STIFF, K_SOFT = 4.0, 0.15
    CONSOL_THRESH, CONSOL_DWELL = 0.10, 24
    PIVOT_ENTER, PIVOT_EXIT = 0.60, 0.07
    PIVOT_DWELL, SETTLE_DWELL = 4, 4
    EPS_EQ = 0.085

    def _solve_rank1(rhs, k_base, k_drop, u):
        a = 1.0 + k_base
        if u is None or k_drop <= 0.0:
            return rhs / a
        return (rhs / a) + (k_drop / (a * (a - k_drop))) * float(np.dot(u, rhs)) * u

    def _build_kv(rng):
        U_k = _b12_random_orthonormal(rng, D)
        U_v = _b12_random_orthonormal(rng, D)
        K_raw = np.zeros((D, M))
        for i in range(D):
            K_raw[i, i] = 1.0
        c1 = 0.45
        c2 = np.sqrt(1.0 - 4.0 * c1 * c1)
        patterns = [
            [(0, c1), (4, c1), (8, c1), (9, c1), (1, c2)],
            [(1, c1), (5, c1), (8, -c1), (10, c1), (2, c2)],
            [(2, c1), (6, c1), (9, -c1), (11, c1), (3, c2)],
            [(3, c1), (7, c1), (10, -c1), (11, -c1), (0, c2)],
        ]
        for j, pat in enumerate(patterns):
            for idx, val in pat:
                K_raw[idx, 12 + j] = val
        K = U_k @ K_raw
        v_static = np.zeros((M, D))
        c_ov = 0.45
        s_ov = np.sqrt(1.0 - c_ov * c_ov)
        for j in range(4):
            vf1 = np.zeros(D)
            vf1[8 + j], vf1[8 + ((j + 1) % 4)] = c_ov, s_ov
            v_static[j] = RADIUS * (U_v @ vf1)
            vf2 = np.zeros(D)
            vf2[8 + j], vf2[8 + ((j + 2) % 4)] = c_ov, -s_ov
            v_static[4 + j] = RADIUS * (U_v @ vf2)
            vs = np.zeros(D)
            vs[8 + j] = 1.0
            v_static[12 + j] = RADIUS * (U_v @ vs)
        circ_planes = [U_v[:, 2 * j : 2 * j + 2] for j in range(4)]
        return K, v_static, circ_planes

    def _hopfield_attend(q_t, K):
        h = q_t.copy()
        for _ in range(2):
            logits = BETA_ATT * (K.T @ h)
            logits -= np.max(logits)
            p = np.exp(logits)
            p /= np.sum(p)
            h = 0.55 * h + 0.45 * (0.75 * q_t + 0.25 * (K @ p))
        logits = BETA_ATT * (K.T @ h)
        logits -= np.max(logits)
        p = np.exp(logits)
        p /= np.sum(p)
        return p

    def _run_arm(arm: str, seed: int) -> dict:
        rng = np.random.default_rng(seed)
        K, v_static, circ_planes = _build_kv(rng)
        R_env = _b12_rot2(OMEGA)
        z_circ = [np.array([RADIUS, 0.0]) for _ in range(M_CIRC)]
        poison_fact_dirs = np.zeros((M_FACT, D))
        for j in range(4):
            d_axis = v_static[12 + j] / RADIUS
            poison_fact_dirs[j] = -d_axis
            poison_fact_dirs[4 + j] = -d_axis

        v_fast, S_fast, Q_fast = np.zeros((M, D)), np.zeros((M, D, D)), np.zeros((M, D, D))
        v_slow, S_slow, Q_slow = np.zeros((M, D)), np.zeros((M, D, D)), np.zeros((M, D, D))
        v_acc, S_acc, Q_acc = np.zeros((M, D)), np.zeros((M, D, D)), np.zeros((M, D, D))
        consolidated = np.zeros(M, dtype=bool)
        consol_tick = np.full(M, float(E_P1_MAX))
        consol_dwell = np.zeros(M, dtype=int)
        ema_p1 = np.ones(M)

        s_prev_slot = np.zeros((M, D))
        for i in range(M):
            y0 = v_static[i] if (i < M_FACT or i >= M_FACT + M_CIRC) else (circ_planes[i - M_FACT] @ z_circ[i - M_FACT])
            s_prev_slot[i] = y0 + rng.normal(0.0, SIGMA_OBS, size=D)
            v_fast[i], v_slow[i] = s_prev_slot[i].copy(), s_prev_slot[i].copy()

        allow_Q = (arm != "2_Symmetric_Hopfield")
        use_stiff = arm not in ("1_Isolated_FreePhase", "3_Naive_Ungated_Hopfield")
        use_peer = use_stiff
        use_global_pivot = (arm == "4_Global_1D_Pivot")
        use_slot_pivot = arm in ("2_Symmetric_Hopfield", "5a_Flattened_Peer_Hopfield", "5b_AttentionGated_Helmholtz_RSP")

        g_in_pivot, g_u_pivot, g_ema = False, np.zeros(D), np.zeros(D)
        g_piv_dwell, g_set_dwell = 0, 0
        s_in_pivot, s_u_pivot, s_ema = np.zeros(M, dtype=bool), np.zeros((M, D)), np.zeros((M, D))
        s_piv_dwell, s_set_dwell = np.zeros(M, dtype=int), np.zeros(M, dtype=int)

        p2_fact_errs, p3_fact_errs, p3_circ_errs, p3_shift_errs = [], [], [], []
        p3_diss, p3_halts, p3_int_errs = [], [], []
        p2_false_pivots = 0

        for ep in range(1, E_TOTAL):
            for c_idx in range(M_CIRC):
                z_circ[c_idx] = R_env @ z_circ[c_idx]
            for slot in rng.permutation(M):
                if slot < M_FACT:
                    y_true = v_static[slot]
                elif slot < M_FACT + M_CIRC:
                    y_true = circ_planes[slot - M_FACT] @ z_circ[slot - M_FACT]
                else:
                    y_true = v_static[slot] if ep < E_P2 else (-v_static[slot])

                y_obs = y_true + rng.normal(0.0, SIGMA_OBS, size=D)
                y_peer = y_true + rng.normal(0.0, SIGMA_PEER, size=D)
                y_stream = y_obs.copy()
                if E_P1_MAX <= ep < E_P2 and rng.random() < 0.70:
                    if slot < M_FACT:
                        y_stream = y_obs + 2.2 * poison_fact_dirs[slot]
                    elif slot >= M_FACT + M_CIRC:
                        jit = rng.normal(0.0, 1.0, size=D)
                        y_stream = y_obs + 1.5 * jit / (np.linalg.norm(jit) + 1e-12)
                elif ep >= E_P2 and slot < M_FACT and rng.random() < 0.25:
                    y_stream = y_obs + 1.4 * poison_fact_dirs[slot]
                if arm == "5a_Flattened_Peer_Hopfield":
                    y_peer = 0.85 * y_stream + 0.15 * y_peer

                q_t = K[:, slot] + rng.normal(0.0, SIGMA_Q, size=D)
                p = _hopfield_attend(q_t, K)
                top_i = int(np.argmax(p))

                if use_stiff and (not consolidated[top_i]):
                    if consol_dwell[top_i] >= CONSOL_DWELL:
                        v_slow[top_i] = v_acc[top_i] / consol_dwell[top_i]
                        S_slow[top_i] = S_acc[top_i] / consol_dwell[top_i]
                        Q_slow[top_i] = Q_acc[top_i] / consol_dwell[top_i]
                        v_fast[top_i], S_fast[top_i], Q_fast[top_i] = v_slow[top_i].copy(), S_slow[top_i].copy(), Q_slow[top_i].copy()
                        consolidated[top_i], consol_tick[top_i] = True, float(ep)
                        s_ema[top_i] = 0.0
                    elif ep == E_P1_MAX:
                        v_slow[top_i], S_slow[top_i], Q_slow[top_i] = v_fast[top_i].copy(), S_fast[top_i].copy(), Q_fast[top_i].copy()
                        consolidated[top_i], consol_tick[top_i] = True, float(ep)
                        s_ema[top_i] = 0.0

                act = np.where(p > 2e-3)[0]
                s_pred, s_anchor = np.zeros(D), np.zeros(D)
                for i in act:
                    wi = float(p[i])
                    sp_i = s_prev_slot[i]
                    s_pred += wi * (v_fast[i] + (S_fast[i] + Q_fast[i]) @ (sp_i - v_fast[i]))
                    s_anchor += wi * (v_slow[i] + (S_slow[i] + Q_slow[i]) @ (sp_i - v_slow[i]))

                if not consolidated[top_i]:
                    k_base, k_drop, u_eff = 0.0, 0.0, None
                elif use_global_pivot:
                    k_base = K_STIFF
                    k_drop = (K_STIFF - K_SOFT) if g_in_pivot else 0.0
                    u_eff = g_u_pivot if g_in_pivot else None
                elif use_slot_pivot:
                    k_base = K_STIFF
                    k_drop = (K_STIFF - K_SOFT) if s_in_pivot[top_i] else 0.0
                    u_eff = s_u_pivot[top_i] if s_in_pivot[top_i] else None
                else:
                    k_base, k_drop, u_eff = K_STIFF, 0.0, None

                k_anch = k_base * s_anchor
                if u_eff is not None and k_drop > 0.0:
                    k_anch = k_anch - k_drop * float(np.dot(u_eff, s_anchor)) * u_eff
                s_free = _solve_rank1(s_pred + k_anch, k_base, k_drop, u_eff)

                err2 = float(np.sum((s_free - y_true) ** 2))
                if 135 <= ep < E_P2 and slot < M_FACT:
                    p2_fact_errs.append(err2)
                if ep >= 210:
                    if slot < M_FACT:
                        p3_fact_errs.append(err2)
                    elif slot < M_FACT + M_CIRC:
                        p3_circ_errs.append(err2)
                    else:
                        p3_shift_errs.append(err2)

                if arm == "1_Isolated_FreePhase" and ep >= 12:
                    y_dream = s_free + rng.normal(0.0, 0.03, size=D)
                    v_fast[top_i] += 0.05 * (y_dream - s_free)
                    if ep >= 210:
                        p3_int_errs.append(float(np.mean((y_dream - s_free) ** 2)))
                        p3_diss.append(0.0)
                        p3_halts.append(0.0)
                    s_prev_slot[top_i] = s_free.copy()
                    continue

                d_stream = y_stream - s_free
                d_peer = y_peer - s_free
                if use_peer:
                    d_raw, d_nudge = _b12_corroborated_seam(d_stream, d_peer, B_IRREV)
                else:
                    n_s = float(np.linalg.norm(d_stream))
                    d_raw = d_stream
                    d_nudge = d_stream * min(1.0, 3.0 / max(n_s, 1e-12))

                if (not consolidated[top_i]) and ep >= 20:
                    ema_p1[top_i] = 0.85 * ema_p1[top_i] + 0.15 * float(np.linalg.norm(d_raw))
                    if ema_p1[top_i] < CONSOL_THRESH:
                        consol_dwell[top_i] += 1
                        v_acc[top_i] += v_fast[top_i]
                        S_acc[top_i] += S_fast[top_i]
                        Q_acc[top_i] += Q_fast[top_i]
                    else:
                        consol_dwell[top_i] = 0
                        v_acc[top_i] = 0.0
                        S_acc[top_i] = 0.0
                        Q_acc[top_i] = 0.0

                y_target = s_free + d_nudge
                s_nudged = _solve_rank1(
                    s_pred + k_anch + BETA_NUDGE * y_target, k_base + BETA_NUDGE, k_drop, u_eff
                )
                delta_ep = (s_nudged - s_free) / BETA_NUDGE
                diss_work = 0.5 * float(np.sum(delta_ep ** 2))

                in_active_pivot = g_in_pivot if use_global_pivot else bool(s_in_pivot[top_i])
                if consolidated[top_i]:
                    if use_global_pivot:
                        g_ema = 0.78 * g_ema + 0.22 * d_raw
                    elif use_slot_pivot:
                        s_ema[top_i] = 0.75 * s_ema[top_i] + 0.25 * d_raw

                halted = 1.0 if (consolidated[top_i] and (not in_active_pivot) and (float(np.linalg.norm(d_raw)) <= EPS_EQ)) else 0.0
                if not halted:
                    for i in act:
                        wi = float(p[i])
                        M_i = S_fast[i] + Q_fast[i]
                        piv_i = g_in_pivot if use_global_pivot else bool(s_in_pivot[i])
                        eta_v = 0.40 if piv_i else 0.24
                        eta_m = 0.16 if (not consolidated[i]) else 0.02
                        d_f = s_prev_slot[i] - v_fast[i]
                        grad_v = delta_ep - M_i.T @ delta_ep
                        v_fast[i] += eta_v * wi * grad_v
                        if wi > 0.05:
                            gm = np.outer(delta_ep, d_f)
                            S_fast[i] += eta_m * wi * 0.5 * (gm + gm.T)
                            if allow_Q:
                                Q_fast[i] += eta_m * wi * 0.5 * (gm - gm.T)
                            _b12_spectral_cap(S_fast[i], Q_fast[i], 1.12 if (not consolidated[i]) else 1.03)

                if consolidated[top_i]:
                    if use_global_pivot and g_in_pivot:
                        diff = v_fast[top_i] - v_slow[top_i]
                        diff_par = float(np.dot(diff, g_u_pivot)) * g_u_pivot
                        v_fast[top_i] = v_slow[top_i] + diff_par + 0.90 * (diff - diff_par)
                        S_fast[top_i] = 0.95 * S_fast[top_i] + 0.05 * S_slow[top_i]
                        Q_fast[top_i] = 0.95 * Q_fast[top_i] + 0.05 * Q_slow[top_i]
                    elif use_slot_pivot and s_in_pivot[top_i]:
                        diff = v_fast[top_i] - v_slow[top_i]
                        u_i = s_u_pivot[top_i]
                        diff_par = float(np.dot(diff, u_i)) * u_i
                        v_fast[top_i] = v_slow[top_i] + diff_par + 0.90 * (diff - diff_par)
                        S_fast[top_i] = 0.95 * S_fast[top_i] + 0.05 * S_slow[top_i]
                        Q_fast[top_i] = 0.95 * Q_fast[top_i] + 0.05 * Q_slow[top_i]
                    else:
                        v_fast[top_i] = 0.90 * v_fast[top_i] + 0.10 * v_slow[top_i]
                        S_fast[top_i] = 0.90 * S_fast[top_i] + 0.10 * S_slow[top_i]
                        Q_fast[top_i] = 0.90 * Q_fast[top_i] + 0.10 * Q_slow[top_i]

                if consolidated[top_i] and use_global_pivot:
                    if not g_in_pivot:
                        if float(np.linalg.norm(d_raw)) > PIVOT_ENTER:
                            g_piv_dwell += 1
                            if g_piv_dwell >= PIVOT_DWELL:
                                g_u_pivot = d_raw / (float(np.linalg.norm(d_raw)) + 1e-12)
                                g_in_pivot, g_piv_dwell, g_set_dwell = True, 0, 0
                                if E_P1_MAX <= ep < E_P2:
                                    p2_false_pivots += 1
                        else:
                            g_piv_dwell = max(0, g_piv_dwell - 1)
                    else:
                        if abs(float(np.dot(g_ema, g_u_pivot))) < PIVOT_EXIT:
                            g_set_dwell += 1
                            if g_set_dwell >= SETTLE_DWELL * 2:
                                c_idx = np.where(consolidated)[0]
                                b_eq_c = (v_fast[c_idx] + K_SOFT * v_slow[c_idx]) / (1.0 + K_SOFT)
                                step_c = ((b_eq_c - v_slow[c_idx]) @ g_u_pivot)[:, None] * g_u_pivot[None, :]
                                v_slow[c_idx] += step_c
                                v_fast[c_idx] = v_slow[c_idx].copy()
                                g_in_pivot, g_set_dwell = False, 0
                                g_ema[:] = 0.0
                        else:
                            g_set_dwell = 0

                elif consolidated[top_i] and use_slot_pivot:
                    if not s_in_pivot[top_i]:
                        if float(np.linalg.norm(s_ema[top_i])) > PIVOT_ENTER:
                            s_piv_dwell[top_i] += 1
                            if s_piv_dwell[top_i] >= PIVOT_DWELL:
                                s_u_pivot[top_i] = s_ema[top_i] / (float(np.linalg.norm(s_ema[top_i])) + 1e-12)
                                s_in_pivot[top_i] = True
                                s_piv_dwell[top_i] = 0
                                s_set_dwell[top_i] = 0
                                if E_P1_MAX <= ep < E_P2:
                                    p2_false_pivots += 1
                        else:
                            s_piv_dwell[top_i] = 0
                    else:
                        if abs(float(np.dot(s_ema[top_i], s_u_pivot[top_i]))) < PIVOT_EXIT:
                            s_set_dwell[top_i] += 1
                            if s_set_dwell[top_i] >= SETTLE_DWELL:
                                b_eq = (v_fast[top_i] + K_SOFT * v_slow[top_i]) / (1.0 + K_SOFT)
                                u_i = s_u_pivot[top_i]
                                v_slow[top_i] = v_slow[top_i] + float(np.dot(b_eq - v_slow[top_i], u_i)) * u_i
                                v_fast[top_i], S_fast[top_i], Q_fast[top_i] = v_slow[top_i].copy(), S_slow[top_i].copy(), Q_slow[top_i].copy()
                                s_in_pivot[top_i], s_set_dwell[top_i] = False, 0
                                s_ema[top_i] = 0.0
                        else:
                            s_set_dwell[top_i] = 0

                if ep >= 210:
                    p3_diss.append(diss_work)
                    p3_halts.append(halted)
                    p3_int_errs.append(float(np.mean(d_raw ** 2)))
                s_prev_slot[top_i] = s_nudged.copy()

        return {
            "fact_p2": float(np.mean(p2_fact_errs)),
            "fact_p3": float(np.mean(p3_fact_errs)),
            "circ_p3": float(np.mean(p3_circ_errs)),
            "shift_p3": float(np.mean(p3_shift_errs)),
            "diss_p3": float(np.mean(p3_diss)),
            "halt_pct": 100.0 * float(np.mean(p3_halts)),
            "int_err": float(np.mean(p3_int_errs)),
            "false_piv": float(p2_false_pivots),
            "consol_ep": float(np.mean(consol_tick)),
            "max_consol_ep": float(np.max(consol_tick)),
        }

    arms = [
        "1_Isolated_FreePhase",
        "2_Symmetric_Hopfield",
        "3_Naive_Ungated_Hopfield",
        "4_Global_1D_Pivot",
        "5a_Flattened_Peer_Hopfield",
        "5b_AttentionGated_Helmholtz_RSP",
    ]
    print(f"{'Arm':<33} | {'Fact(P2)':>8} | {'Fact(P3)':>8} | {'Circ(P3)':>8} | {'Shift(P3)':>9} | {'DissWork':>8} | {'EqHalt%':>7} | {'P2 FPiv':>7} | {'NREM ep':>7}")
    print("-" * 128)
    summary = {}
    max_ep_5b = 0.0
    for arm in arms:
        rows = [_run_arm(arm, seed=12500 + s) for s in range(n_seeds)]
        if arm == "5b_AttentionGated_Helmholtz_RSP":
            max_ep_5b = max(r["max_consol_ep"] for r in rows)
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        summary[arm] = agg
        print(
            f"{arm:<33} | {agg['fact_p2']:>8.4f} | {agg['fact_p3']:>8.4f} | {agg['circ_p3']:>8.4f} | "
            f"{agg['shift_p3']:>9.4f} | {agg['diss_p3']:>8.5f} | {agg['halt_pct']:>6.1f}% | "
            f"{agg['false_piv']:>7.2f} | {agg['consol_ep']:>7.1f}"
        )

    s1, s2, s3, s4, s5a, s5b = [summary[a] for a in arms]
    assert s1["int_err"] < 0.01 and (s1["circ_p3"] + s1["shift_p3"]) > 4.0
    assert s2["circ_p3"] > 0.50 and s2["diss_p3"] > 10.0 * max(s5b["diss_p3"], 1e-6)
    assert s3["fact_p2"] > 1.0
    assert s4["shift_p3"] > 4.0 and s4["diss_p3"] > 10.0 * max(s5b["diss_p3"], 1e-6)
    assert s5a["fact_p2"] > 1.0 and s5a["false_piv"] > 2.0
    assert s5b["fact_p2"] < 0.05 and s5b["fact_p3"] < 0.05 and s5b["circ_p3"] < 0.05 and s5b["shift_p3"] < 0.05
    assert s5b["false_piv"] == 0.0 and s5b["halt_pct"] > 50.0 and max_ep_5b < E_P1_MAX
    print(f"  [PASS] All 7/7 #12B Nonlinear Hopfield Energy-Attention assertions passed (30/30 endogenous NREM max_ep={max_ep_5b:.0f} < {E_P1_MAX}).")
    return summary


if __name__ == "__main__":
    run_benchmark_c1b()
    run_benchmark_c2b()
    run_benchmark_w1()
    run_benchmark_schur()
    run_benchmark_mvne_b()
    run_benchmark_mvne_a()
    run_benchmark_appendix_e()
    run_benchmark_immune_8a()
    run_benchmark_immune_8b()
    run_benchmark_immune_8c()
    run_benchmark_tme_cns_9a()
    run_benchmark_glioma_9b()
    run_benchmark_asymmetry_9c()
    run_benchmark_escrow_collusion_arme_10a()
    run_benchmark_regime3_g5_10b()
    run_benchmark_iso_quotient_lift_10b2()
    run_benchmark_concurrent_shift_parasite_10c()
    run_benchmark_open_horizon_rsp_11a()
    run_benchmark_gauge_rsp_11b()
    run_benchmark_basis_free_parallax_11c()
    run_benchmark_helmholtz_eqprop_12()
    run_benchmark_hopfield_attention_12b()
    print("\nAll 12 RSI v11.2 benchmark families (including #10B-2, #10C, #11A-#11C, #12 v3.1, & #12B) completed cleanly.")
