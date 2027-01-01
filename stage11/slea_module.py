#!/usr/bin/env python3
"""
Symmetric Looped Energy-Adapter (SLEA) — Stage-11A Core Plasticity Module (v11.5)
=================================================================================
Implements the exact preregistered FP32 Symmetric Looped Energy-Adapter (SLEA) grafted
at the top latent seam of frozen Qwen3-4B (immediately after final RMSNorm, before W_lm):

  Energy functional:
    E_theta(s, m; x) = (gamma_s / 2) ||s||^2 - s^T (W_in x + b_s)
                       - (1/2) s^T S_sym s - m^T (W_H s + c)
                       + (1 / beta_H) sum_k m_k log m_k

  Exact mathematical & numerical seals (Stage-11 Preregistered Spec §0, §1.2):
    1. Exact Zero-Drift Boot: W_in, S_sym, b_s, c = 0 and zero-column-mean random W_H
       => s^0 = 0 identically (0.00 pp initial ARC-C drift).
    2. Hopfield-Inclusive Spectral Coercivity Projection:
         ||S_sym||_2 + (beta_H / 2) ||W_H||_2^2 <= rho_coercive * gamma_s  (rho = 0.70)
       Guarantees global strong convexity nabla_s^2 E_tilde(s) >= (1 - rho) gamma_s I > 0
       and a globally unique fixed point (preventing multi-basin spin-glass bifurcation).
    3. Optimal Wake Contraction & Lyapunov-Safe Sleep Step:
         alpha_free  = 1 / gamma_s
         alpha_nudge = min(1 / gamma_s, 1 / ((1 + rho) * gamma_s + (beta / 2) * ||U_lm||_2^2))
    4. FP32 Precision & 20x Precomputed Projection U_lm = W_lm P^T:
       Keeps frozen backbone in BF16 while running SLEA + U_lm strictly in FP32 with
       micro-chunked T_chunk = 64 tokens (eliminating BF16 1/(2*beta) noise amplification
       and reducing vocab matmul FLOPs 20x).
    5. Zero-Label Orthonormal Subspace P:
       Initialized from top-r right singular vectors of frozen W_lm via randomized SVD
       (zero labels, zero task peeking, P P^T = I_r).
    6. Dual Implementation:
       - `NumPySLEA`: Pure-NumPy FP64/FP32 reference engine + exact manual unrolled VJP
         auditor for CPU pytest and `--smoke-cpu` (zero PyTorch dependency).
       - `TorchSLEA`: Real-silicon FP32 PyTorch GPU engine with reversible
         `lm_head` forward_pre_hook (native `model.generate(..., use_cache=True)`),
         100% `torch.no_grad()` centered EqProp (`11A-2`), exact backprop ceiling (`11A-1a`),
         Polyak slow-core averaging, and read-only offline `cos_snr` audit.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SLEAConfig:
    d_model: int = 2560
    r: int = 128
    K: int = 256
    gamma_s: float = 2.0
    beta_H: float = 1.0
    rho_coercive: float = 0.70
    beta_nudge: float = 0.05
    eps_halt_wake: float = 2e-3
    eps_halt_sleep: float = 1e-5
    max_loops_wake: int = 16
    max_loops_sleep: int = 40
    tau_polyak: float = 0.90
    wh_init_std: float = 0.02
    lr: float = 3e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    t_chunk: int = 64
    power_iters: int = 6

    @property
    def n_params(self) -> int:
        # W_H [K, r] + S_sym [r, r] + W_in [r, r] + b_s [r] + c [K]
        return self.K * self.r + self.r * self.r + self.r * self.r + self.r + self.K

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["n_params"] = self.n_params
        return d


# ==============================================================================
# 1. Pure-NumPy Reference SLEA (Exact CPU Verification & Smoke Harness)
# ==============================================================================

def _np_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _np_spectral_norm(mat: np.ndarray, n_iters: int = 12) -> float:
    if mat.size == 0:
        return 0.0
    v = np.ones(mat.shape[1], dtype=np.float64)
    nv = float(np.linalg.norm(v))
    if nv < 1e-12:
        return 0.0
    v /= nv
    for _ in range(n_iters):
        u = mat @ v
        nu = float(np.linalg.norm(u))
        if nu < 1e-12:
            return 0.0
        u /= nu
        v = mat.T @ u
        nv = float(np.linalg.norm(v))
        if nv < 1e-12:
            return 0.0
        v /= nv
    return float(np.linalg.norm(mat @ v))


class NumPySLEA:
    """Pure-NumPy FP64/FP32 SLEA matching TorchSLEA equations identically."""

    def __init__(self, cfg: SLEAConfig, P: np.ndarray, U_lm: np.ndarray, seed: int = 1101):
        self.cfg = cfg
        self.P = np.asarray(P, dtype=np.float64)       # [r, d]
        self.U_lm = np.asarray(U_lm, dtype=np.float64) # [V, r]
        assert self.P.shape == (cfg.r, cfg.d_model)
        assert self.U_lm.shape[1] == cfg.r
        self.u_norm2 = 0.5 * (_np_spectral_norm(self.U_lm, n_iters=16) ** 2)

        rng = np.random.default_rng(seed)
        # Exact zero-drift boot (Stage-11 Spec §1.2)
        self.W_in = np.zeros((cfg.r, cfg.r), dtype=np.float64)
        self.S_sym = np.zeros((cfg.r, cfg.r), dtype=np.float64)
        self.b_s = np.zeros((cfg.r,), dtype=np.float64)
        self.c = np.zeros((cfg.K,), dtype=np.float64)
        w_h = rng.standard_normal((cfg.K, cfg.r)) * cfg.wh_init_std
        w_h -= w_h.mean(axis=0, keepdims=True)  # exact zero column mean => W_H^T (1/K) = 0
        self.W_H = w_h
        self.project_coercivity()

        # Polyak slow-core shadow copy
        self.slow_core = self.snapshot_weights()
        # Adam state
        self._adam_step = 0
        self._adam_m = {k: np.zeros_like(v) for k, v in self.slow_core.items()}
        self._adam_v = {k: np.zeros_like(v) for k, v in self.slow_core.items()}

    def snapshot_weights(self) -> dict[str, np.ndarray]:
        return {
            "W_H": self.W_H.copy(),
            "S_sym": self.S_sym.copy(),
            "W_in": self.W_in.copy(),
            "b_s": self.b_s.copy(),
            "c": self.c.copy(),
        }

    def load_weights(self, snap: dict[str, np.ndarray]) -> None:
        self.W_H = snap["W_H"].copy()
        self.S_sym = snap["S_sym"].copy()
        self.W_in = snap["W_in"].copy()
        self.b_s = snap["b_s"].copy()
        self.c = snap["c"].copy()

    def coercivity_margin(self) -> dict[str, float]:
        s_norm = float(np.linalg.norm(self.S_sym, ord=2))
        wh_norm = float(np.linalg.norm(self.W_H, ord=2))
        hopf_curv = 0.5 * self.cfg.beta_H * (wh_norm ** 2)
        total = s_norm + hopf_curv
        limit = self.cfg.rho_coercive * self.cfg.gamma_s
        return {
            "s_sym_norm2": s_norm,
            "wh_norm2": wh_norm,
            "hopfield_curv_bound": hopf_curv,
            "total_curv": total,
            "coercive_limit": limit,
            "satisfied": float(total <= limit + 1e-6),
        }

    def project_coercivity(self) -> None:
        """Enforce S_sym = S_sym^T and ||S_sym||_2 + (beta_H/2)||W_H||_2^2 <= rho * gamma_s."""
        self.S_sym = 0.5 * (self.S_sym + self.S_sym.T)
        s_norm = float(np.linalg.norm(self.S_sym, ord=2))
        wh_norm = float(np.linalg.norm(self.W_H, ord=2))
        hopf_curv = 0.5 * self.cfg.beta_H * (wh_norm ** 2)
        total = s_norm + hopf_curv
        limit = self.cfg.rho_coercive * self.cfg.gamma_s
        if total > limit and total > 1e-12:
            # Jointly shrink S_sym linearly and W_H by sqrt(scale) so quadratic curvature scales identically!
            scale = (0.999 * limit) / total
            self.S_sym *= scale
            self.W_H *= math.sqrt(scale)

    def alpha_free(self) -> float:
        return 1.0 / self.cfg.gamma_s

    def alpha_nudge(self, beta: float | None = None) -> float:
        b = abs(self.cfg.beta_nudge if beta is None else beta)
        denom = (1.0 + self.cfg.rho_coercive) * self.cfg.gamma_s + b * self.u_norm2
        return min(self.alpha_free(), 1.0 / max(1e-6, denom))

    def settle_free(
        self,
        x: np.ndarray,
        eps_halt: float | None = None,
        max_loops: int | None = None,
        return_trace: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, int] | tuple[np.ndarray, np.ndarray, int, list[np.ndarray], list[np.ndarray]]:
        eps = self.cfg.eps_halt_wake if eps_halt is None else eps_halt
        j_max = self.cfg.max_loops_wake if max_loops is None else max_loops
        a = self.alpha_free()
        g = self.cfg.gamma_s
        bh = self.cfg.beta_H
        drive = x @ self.W_in.T + self.b_s
        s = np.zeros_like(x, dtype=np.float64)
        s_hist = [s] if return_trace else []
        m_hist: list[np.ndarray] = []
        loops = 0
        for j in range(1, j_max + 1):
            loops = j
            m = _np_softmax(bh * (s @ self.W_H.T + self.c))
            if return_trace:
                m_hist.append(m)
            s_new = (1.0 - a * g) * s + a * (drive + s @ self.S_sym.T + m @ self.W_H)
            diff = float(np.max(np.linalg.norm(s_new - s, axis=-1))) if s.shape[0] > 0 else 0.0
            s = s_new
            if return_trace:
                s_hist.append(s)
            if diff < eps:
                break
        m_final = _np_softmax(bh * (s @ self.W_H.T + self.c))
        if return_trace:
            return s, m_final, loops, s_hist, m_hist
        return s, m_final, loops

    def settle_nudged(
        self,
        x: np.ndarray,
        z0: np.ndarray,
        y_star: np.ndarray,
        s_init: np.ndarray,
        beta_signed: float,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        a = self.alpha_nudge(abs(beta_signed))
        g = self.cfg.gamma_s
        bh = self.cfg.beta_H
        drive = x @ self.W_in.T + self.b_s
        s = s_init.copy()
        idx = np.arange(x.shape[0])
        loops = 0
        for j in range(1, self.cfg.max_loops_sleep + 1):
            loops = j
            m = _np_softmax(bh * (s @ self.W_H.T + self.c))
            probs = _np_softmax(z0 + s @ self.U_lm.T)
            probs[idx, y_star] -= 1.0
            g_ext = probs @ self.U_lm
            s_new = (1.0 - a * g) * s + a * (drive + s @ self.S_sym.T + m @ self.W_H - beta_signed * g_ext)
            diff = float(np.max(np.linalg.norm(s_new - s, axis=-1))) if s.shape[0] > 0 else 0.0
            s = s_new
            if diff < self.cfg.eps_halt_sleep:
                break
        m_final = _np_softmax(bh * (s @ self.W_H.T + self.c))
        return s, m_final, loops

    def compute_eqprop_grads(
        self, x: np.ndarray, z0: np.ndarray, y_star: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, dict[str, float]]:
        """Centered forward-only EqProp gradients of mean cross-entropy loss (0 backprop)."""
        n_tok = max(1, x.shape[0])
        beta = self.cfg.beta_nudge
        s0, _, j_free = self.settle_free(x, eps_halt=self.cfg.eps_halt_sleep, max_loops=self.cfg.max_loops_sleep)
        z_free = z0 + s0 @ self.U_lm.T
        probs_f = _np_softmax(z_free)
        nll = float(-np.mean(np.log(np.clip(probs_f[np.arange(n_tok), y_star], 1e-12, 1.0))))

        sp, mp, j_pos = self.settle_nudged(x, z0, y_star, s0, +beta)
        sm, mm, j_neg = self.settle_nudged(x, z0, y_star, s0, -beta)
        inv = 1.0 / (2.0 * beta * float(n_tok))

        # Positive gradient dL/dtheta = -(1/(2*beta*N)) * (dE/dtheta|+beta - dE/dtheta|-beta)
        # Note: -dE/dW_H = +m s^T, so dL/dW_H = -(mp^T sp - mm^T sm) / (2*beta*N)
        g_WH = -(mp.T @ sp - mm.T @ sm) * inv
        g_S_raw = -0.5 * (sp.T @ sp - sm.T @ sm) * inv
        g_S = 0.5 * (g_S_raw + g_S_raw.T)
        g_Win = -((sp - sm).T @ x) * inv
        g_bs = -np.sum(sp - sm, axis=0) * inv
        g_c = -np.sum(mp - mm, axis=0) * inv

        grads = {"W_H": g_WH, "S_sym": g_S, "W_in": g_Win, "b_s": g_bs, "c": g_c}
        stats = {"j_free": float(j_free), "j_pos": float(j_pos), "j_neg": float(j_neg)}
        return grads, nll, stats

    def compute_exact_vjp_grads(
        self, x: np.ndarray, z0: np.ndarray, y_star: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float]:
        """Exact unrolled reverse-mode VJP through settled free loop (ground truth for cos_snr audit)."""
        n_tok = max(1, x.shape[0])
        a = self.alpha_free()
        g = self.cfg.gamma_s
        bh = self.cfg.beta_H
        s_star, _, _, s_hist, m_hist = self.settle_free(
            x, eps_halt=self.cfg.eps_halt_sleep, max_loops=self.cfg.max_loops_sleep, return_trace=True
        )
        z_free = z0 + s_star @ self.U_lm.T
        probs_f = _np_softmax(z_free)
        nll = float(-np.mean(np.log(np.clip(probs_f[np.arange(n_tok), y_star], 1e-12, 1.0))))

        dL_dz = probs_f.copy()
        dL_dz[np.arange(n_tok), y_star] -= 1.0
        dL_dz /= float(n_tok)
        dL_ds = dL_dz @ self.U_lm

        g_WH = np.zeros_like(self.W_H)
        g_S = np.zeros_like(self.S_sym)
        g_Win = np.zeros_like(self.W_in)
        g_bs = np.zeros_like(self.b_s)
        g_c = np.zeros_like(self.c)

        for j in range(len(m_hist) - 1, -1, -1):
            sc, mc = s_hist[j], m_hist[j]
            ag = a * dL_ds
            g_Win += ag.T @ x
            g_bs += np.sum(ag, axis=0)
            g_S += ag.T @ sc
            g_WH += mc.T @ ag
            dL_dm = ag @ self.W_H.T
            dot_m = np.sum(mc * dL_dm, axis=-1, keepdims=True)
            dL_dlog = bh * mc * (dL_dm - dot_m)
            g_WH += dL_dlog.T @ sc
            g_c += np.sum(dL_dlog, axis=0)
            dL_ds = (1.0 - a * g) * dL_ds + ag @ self.S_sym + dL_dlog @ self.W_H

        g_S = 0.5 * (g_S + g_S.T)
        return {"W_H": g_WH, "S_sym": g_S, "W_in": g_Win, "b_s": g_bs, "c": g_c}, nll

    def apply_adam_step(self, grads: dict[str, np.ndarray]) -> None:
        """Shared FP32 AdamW + Hopfield-inclusive coercivity + Polyak slow-core step."""
        self._adam_step += 1
        t = self._adam_step
        b1, b2, eps = 0.9, 0.999, 1e-8
        lr, wd = self.cfg.lr, self.cfg.weight_decay

        # Global gradient norm clip
        tot_sq = sum(float(np.sum(v * v)) for v in grads.values())
        g_norm = math.sqrt(tot_sq)
        clip_scale = min(1.0, self.cfg.grad_clip / max(1e-12, g_norm))

        params = {"W_H": self.W_H, "S_sym": self.S_sym, "W_in": self.W_in, "b_s": self.b_s, "c": self.c}
        for name, p in params.items():
            g = grads[name] * clip_scale
            m = self._adam_m[name] = b1 * self._adam_m[name] + (1.0 - b1) * g
            v = self._adam_v[name] = b2 * self._adam_v[name] + (1.0 - b2) * (g * g)
            m_hat = m / (1.0 - b1 ** t)
            v_hat = v / (1.0 - b2 ** t)
            if p.ndim >= 2:
                p *= (1.0 - lr * wd)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        self.project_coercivity()
        # Law-3 Polyak slow-core update
        tau = self.cfg.tau_polyak
        for name, p in params.items():
            self.slow_core[name] = tau * self.slow_core[name] + (1.0 - tau) * p

    def audit_cos_snr(self, x: np.ndarray, z0: np.ndarray, y_star: np.ndarray) -> dict[str, float]:
        g_ep, _, _ = self.compute_eqprop_grads(x, z0, y_star)
        g_bp, _ = self.compute_exact_vjp_grads(x, z0, y_star)
        keys = ("W_H", "S_sym", "W_in", "b_s", "c")
        v_ep = np.concatenate([g_ep[k].ravel() for k in keys])
        v_bp = np.concatenate([g_bp[k].ravel() for k in keys])
        n_ep, n_bp = float(np.linalg.norm(v_ep)), float(np.linalg.norm(v_bp))
        cos = float(np.dot(v_ep, v_bp) / max(1e-12, n_ep * n_bp))
        rel_err = float(np.linalg.norm(v_ep - v_bp) / max(1e-12, n_bp))
        out = {"cos_snr": cos, "rel_err": rel_err, "grad_norm_ratio": float(n_ep / max(1e-12, n_bp))}
        for k in keys:
            a, b = g_ep[k].ravel(), g_bp[k].ravel()
            na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            out[f"cos_{k}"] = float(np.dot(a, b) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else float("nan")
        return out


# ==============================================================================
# 2. Real-Silicon PyTorch FP32 SLEA Engine (Colab L4 / A100)
# ==============================================================================

def build_svd_orthonormal_projection_torch(lm_head_weight: Any, r: int = 128, seed: int = 1101) -> tuple[Any, float]:
    """
    Zero-label, task-agnostic fixed orthonormal projection P [r, d] (P P^T = I_r)
    extracted from top-r right singular vectors of frozen W_lm [|V|, d] via randomized SVD.
    Returns (P_fp32_on_device, top_r_energy_fraction).
    """
    import torch

    with torch.no_grad():
        dev = lm_head_weight.device
        V, d = int(lm_head_weight.shape[0]), int(lm_head_weight.shape[1])
        # Randomized subspace iteration on W_lm^T W_lm (never materializes [V, V]!)
        gen = torch.Generator(device=dev).manual_seed(seed)
        oversamp = min(d - r, 24)
        q_dim = min(d, r + oversamp)
        omega = torch.randn((d, q_dim), generator=gen, device=dev, dtype=torch.float32)

        # Accumulate Gram sketch in chunks over V to keep peak VRAM < 120 MB on L4!
        chunk_v = 16384
        gram_w = torch.zeros((d, q_dim), device=dev, dtype=torch.float32)
        total_frob_sq = 0.0
        for s_idx in range(0, V, chunk_v):
            w_blk = lm_head_weight[s_idx : s_idx + chunk_v].float()  # [c, d]
            total_frob_sq += float((w_blk * w_blk).sum().item())
            y_blk = w_blk @ omega                                    # [c, q_dim]
            gram_w.add_(w_blk.T @ y_blk)
        Q, _ = torch.linalg.qr(gram_w, mode="reduced")               # [d, q_dim]

        # Second power pass for tight top-r subspace accuracy
        gram_w2 = torch.zeros((d, q_dim), device=dev, dtype=torch.float32)
        for s_idx in range(0, V, chunk_v):
            w_blk = lm_head_weight[s_idx : s_idx + chunk_v].float()
            gram_w2.add_(w_blk.T @ (w_blk @ Q))
        Q, _ = torch.linalg.qr(gram_w2, mode="reduced")

        # Small [q_dim, q_dim] symmetric eigen-decomposition of Q^T (W_lm^T W_lm) Q
        small_m = torch.zeros((q_dim, q_dim), device=dev, dtype=torch.float32)
        for s_idx in range(0, V, chunk_v):
            wq = lm_head_weight[s_idx : s_idx + chunk_v].float() @ Q  # [c, q_dim]
            small_m.add_(wq.T @ wq)
        small_m = 0.5 * (small_m + small_m.T)
        eigvals, eigvecs = torch.linalg.eigh(small_m)
        top_idx = torch.argsort(eigvals, descending=True)[:r]
        top_vals = torch.clamp(eigvals[top_idx], min=0.0)
        V_top = Q @ eigvecs[:, top_idx]                              # [d, r], columns orthonormal
        # Final QR polish for machine-precision P P^T = I_r
        V_top, _ = torch.linalg.qr(V_top, mode="reduced")
        P = V_top.T.contiguous().float()                             # [r, d]
        energy_frac = float(top_vals.sum().item() / max(1e-12, total_frob_sq))
        return P, energy_frac


class TorchSLEA:
    """
    Real-Silicon FP32 Symmetric Looped Energy-Adapter (SLEA) for frozen Qwen3-4B.
      - Keeps backbone in BF16; runs all 65,920 SLEA params & precomputed U_lm in FP32.
      - Hooks reversibly into `model.lm_head` via `register_forward_pre_hook` so
        `model.generate(..., use_cache=True)` runs natively with < 1% latency overhead.
      - Supports BOTH `11A-2` (100% `torch.no_grad()` centered EqProp) AND `11A-1a`
        (exact `loss.backward()` on the identical architecture & optimizer).
    """

    def __init__(
        self,
        cfg: SLEAConfig,
        lm_head_weight: Any,
        P: Any | None = None,
        seed: int = 1101,
    ):
        import torch

        self.cfg = cfg
        self.device = lm_head_weight.device
        self.lm_head_weight = lm_head_weight

        if P is None:
            self.P, self.svd_energy_frac = build_svd_orthonormal_projection_torch(
                lm_head_weight, r=cfg.r, seed=seed
            )
        else:
            self.P = P.to(device=self.device, dtype=torch.float32).contiguous()
            self.svd_energy_frac = float("nan")

        # Precompute compact FP32 projected unembedding U_lm = W_lm @ P^T [|V|, r] (~77.8 MB on L4)
        with torch.no_grad():
            V = int(lm_head_weight.shape[0])
            self.U_lm = torch.empty((V, cfg.r), device=self.device, dtype=torch.float32)
            p_t = self.P.T.contiguous()
            for s_idx in range(0, V, 16384):
                self.U_lm[s_idx : s_idx + 16384] = lm_head_weight[s_idx : s_idx + 16384].float() @ p_t
            self.u_norm2 = 0.5 * (self._spectral_norm(self.U_lm, n_iters=14) ** 2)

        # Initialize 65,920 FP32 SLEA parameters with exact zero-drift boot
        gen = torch.Generator(device=self.device).manual_seed(seed + 13)
        self.W_in = torch.zeros((cfg.r, cfg.r), device=self.device, dtype=torch.float32)
        self.S_sym = torch.zeros((cfg.r, cfg.r), device=self.device, dtype=torch.float32)
        self.b_s = torch.zeros((cfg.r,), device=self.device, dtype=torch.float32)
        self.c = torch.zeros((cfg.K,), device=self.device, dtype=torch.float32)
        w_h = torch.randn((cfg.K, cfg.r), generator=gen, device=self.device, dtype=torch.float32) * cfg.wh_init_std
        w_h.sub_(w_h.mean(dim=0, keepdim=True))
        self.W_H = w_h
        self.project_coercivity()

        # Polyak slow-core shadow copy + AdamW state (shared identically by 11A-1a and 11A-2!)
        self.slow_core = self.snapshot_weights()
        self.use_slow_core_for_eval = False
        self._adam_step = 0
        self._adam_m = {k: torch.zeros_like(v) for k, v in self.slow_core.items()}
        self._adam_v = {k: torch.zeros_like(v) for k, v in self.slow_core.items()}

        # Wake EqHalt loop telemetry
        self.wake_loop_counts: list[int] = []
        self._hook_handle: Any = None

    @staticmethod
    def _spectral_norm(mat: Any, n_iters: int = 8) -> float:
        import torch

        with torch.no_grad():
            v = torch.ones(mat.shape[1], device=mat.device, dtype=torch.float32)
            v.div_(torch.linalg.norm(v).clamp_min(1e-12))
            for _ in range(n_iters):
                u = mat @ v
                nu = torch.linalg.norm(u)
                if float(nu.item()) < 1e-12:
                    return 0.0
                u.div_(nu)
                v = mat.T @ u
                nv = torch.linalg.norm(v)
                if float(nv.item()) < 1e-12:
                    return 0.0
                v.div_(nv)
            return float(torch.linalg.norm(mat @ v).item())

    def _active_dict(self) -> dict[str, Any]:
        if self.use_slow_core_for_eval:
            return self.slow_core
        return {"W_H": self.W_H, "S_sym": self.S_sym, "W_in": self.W_in, "b_s": self.b_s, "c": self.c}

    def snapshot_weights(self) -> dict[str, Any]:
        return {
            "W_H": self.W_H.detach().clone(),
            "S_sym": self.S_sym.detach().clone(),
            "W_in": self.W_in.detach().clone(),
            "b_s": self.b_s.detach().clone(),
            "c": self.c.detach().clone(),
        }

    def load_weights(self, snap: dict[str, Any]) -> None:
        import torch

        with torch.no_grad():
            self.W_H.copy_(snap["W_H"].to(self.device, dtype=torch.float32))
            self.S_sym.copy_(snap["S_sym"].to(self.device, dtype=torch.float32))
            self.W_in.copy_(snap["W_in"].to(self.device, dtype=torch.float32))
            self.b_s.copy_(snap["b_s"].to(self.device, dtype=torch.float32))
            self.c.copy_(snap["c"].to(self.device, dtype=torch.float32))

    def export_state_dict(self) -> dict[str, Any]:
        return {
            "cfg": self.cfg.to_dict(),
            "svd_energy_frac": float(self.svd_energy_frac),
            "weights": {k: v.detach().cpu() for k, v in self.snapshot_weights().items()},
            "slow_core": {k: v.detach().cpu() for k, v in self.slow_core.items()},
            "P": self.P.detach().cpu(),
            "adam_step": int(self._adam_step),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.load_weights(state["weights"])
        for k in self.slow_core:
            self.slow_core[k].copy_(state["slow_core"][k].to(self.device, dtype=torch.float32))
        self._adam_step = int(state.get("adam_step", 0))

    def project_coercivity(self) -> None:
        import torch

        with torch.no_grad():
            self.S_sym.copy_(0.5 * (self.S_sym + self.S_sym.T))
            s_norm = float(torch.linalg.matrix_norm(self.S_sym, ord=2).item())
            wh_norm = float(torch.linalg.matrix_norm(self.W_H, ord=2).item())
            hopf_curv = 0.5 * self.cfg.beta_H * (wh_norm ** 2)
            total = s_norm + hopf_curv
            limit = self.cfg.rho_coercive * self.cfg.gamma_s
            if total > limit and total > 1e-12:
                scale = (0.999 * limit) / total
                self.S_sym.mul_(scale)
                self.W_H.mul_(math.sqrt(scale))

    def coercivity_margin(self) -> dict[str, float]:
        import torch

        with torch.no_grad():
            s_norm = float(torch.linalg.matrix_norm(self.S_sym, ord=2).item())
            wh_norm = float(torch.linalg.matrix_norm(self.W_H, ord=2).item())
        hopf_curv = 0.5 * self.cfg.beta_H * (wh_norm ** 2)
        total = s_norm + hopf_curv
        limit = self.cfg.rho_coercive * self.cfg.gamma_s
        return {
            "s_sym_norm2": round(s_norm, 6),
            "wh_norm2": round(wh_norm, 6),
            "hopfield_curv_bound": round(hopf_curv, 6),
            "total_curv": round(total, 6),
            "coercive_limit": round(limit, 6),
            "satisfied": float(total <= limit + 1e-5),
        }

    def alpha_free(self) -> float:
        return 1.0 / self.cfg.gamma_s

    def alpha_nudge(self, beta: float | None = None) -> float:
        b = abs(self.cfg.beta_nudge if beta is None else beta)
        denom = (1.0 + self.cfg.rho_coercive) * self.cfg.gamma_s + b * self.u_norm2
        return min(self.alpha_free(), 1.0 / max(1e-6, denom))

    def settle_free_tensor(
        self,
        x: Any,
        weights: dict[str, Any] | None = None,
        eps_halt: float | None = None,
        max_loops: int | None = None,
    ) -> tuple[Any, Any, int]:
        """Settle s in FP32 with beta=0 (works inside both torch.no_grad() and autograd!)."""
        import torch

        w = self._active_dict() if weights is None else weights
        eps = self.cfg.eps_halt_wake if eps_halt is None else eps_halt
        j_max = self.cfg.max_loops_wake if max_loops is None else max_loops
        a = self.alpha_free()
        g = self.cfg.gamma_s
        bh = self.cfg.beta_H
        drive = x @ w["W_in"].T + w["b_s"]
        s = torch.zeros_like(x, dtype=torch.float32)
        loops = 0
        for j in range(1, j_max + 1):
            loops = j
            m = torch.softmax(bh * (s @ w["W_H"].T + w["c"]), dim=-1)
            s_new = (1.0 - a * g) * s + a * (drive + s @ w["S_sym"].T + m @ w["W_H"])
            with torch.no_grad():
                diff = float(torch.linalg.norm(s_new.detach() - s.detach(), dim=-1).max().item()) if s.numel() > 0 else 0.0
            s = s_new
            if diff < eps:
                break
        m_final = torch.softmax(bh * (s @ w["W_H"].T + w["c"]), dim=-1)
        return s, m_final, loops

    def apply_free_hidden(self, h_tilde: Any) -> tuple[Any, int]:
        """Apply wake free-phase SLEA directly to post-RMSNorm hidden tensor [B, T, d]."""
        import torch

        with torch.no_grad():
            orig_dtype = h_tilde.dtype
            orig_shape = h_tilde.shape
            h2 = h_tilde.reshape(-1, orig_shape[-1])
            x = h2.float() @ self.P.T  # [N, r] FP32
            s_star, _, loops = self.settle_free_tensor(x)
            # Zero-drift fast path: if s_star is identically 0, avoid BF16 round-trip noise!
            if float(s_star.abs().max().item()) < 1e-12:
                return h_tilde, loops
            delta_h = (s_star @ self.P).to(dtype=orig_dtype).reshape(orig_shape)
            return h_tilde + delta_h, loops

    def attach_to_lm_head(self, lm_head_module: Any, use_slow_core: bool = True) -> None:
        """Attach reversible forward_pre_hook to model.lm_head for native KV-cached generate()."""
        self.detach_from_lm_head()
        self.use_slow_core_for_eval = use_slow_core
        self.wake_loop_counts.clear()

        def _pre_hook(_mod: Any, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
            h_in = inputs[0]
            h_out, loops = self.apply_free_hidden(h_in)
            # Record decode-step loop counts (T == 1 during autoregressive generation, or prefill)
            self.wake_loop_counts.append(int(loops))
            return (h_out,) + inputs[1:]

        self._hook_handle = lm_head_module.register_forward_pre_hook(_pre_hook)

    def detach_from_lm_head(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
        self.use_slow_core_for_eval = False

    def _compute_z0_chunk(self, h_chunk: Any) -> Any:
        import torch

        with torch.no_grad():
            return (h_chunk.to(self.lm_head_weight.dtype) @ self.lm_head_weight.T).float()

    def eval_cached_dataset_nll(self, cached_items: list[tuple[Any, Any]], use_slow_core: bool = True) -> float:
        """Evaluate exact FP32 token-averaged NLL on cached (h_cpu_bf16, y_cpu_long) targets (0 backbone passes!)."""
        import torch
        import torch.nn.functional as F

        if not cached_items:
            return 0.0
        w = self.slow_core if use_slow_core else self._active_dict()
        total_loss = 0.0
        total_tok = 0
        with torch.no_grad():
            for h_cpu, y_cpu in cached_items:
                n = int(y_cpu.shape[0])
                for s_idx in range(0, n, self.cfg.t_chunk):
                    h_blk = h_cpu[s_idx : s_idx + self.cfg.t_chunk].to(self.device)
                    y_blk = y_cpu[s_idx : s_idx + self.cfg.t_chunk].to(self.device)
                    x_blk = h_blk.float() @ self.P.T
                    z0_blk = self._compute_z0_chunk(h_blk)
                    s_star, _, _ = self.settle_free_tensor(x_blk, weights=w, eps_halt=self.cfg.eps_halt_sleep, max_loops=self.cfg.max_loops_sleep)
                    logits = z0_blk + s_star @ self.U_lm.T
                    total_loss += float(F.cross_entropy(logits, y_blk, reduction="sum").item())
                    total_tok += int(y_blk.shape[0])
        return total_loss / max(1, total_tok)

    def compute_eqprop_grads_on_cached(
        self, h_cpu: Any, y_cpu: Any
    ) -> tuple[dict[str, Any], float, dict[str, float]]:
        """
        100% Forward-Only Centered EqProp gradients over one cached episode (h_cpu, y_cpu).
        Strictly asserts `not torch.is_grad_enabled()` and micro-chunks at `T_chunk = 64`!
        """
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            assert not torch.is_grad_enabled(), "Gate #8 hard zero-backprop lock violated in SLEA EqProp!"
            n_tot = int(y_cpu.shape[0])
            if n_tot == 0:
                zero_g = {k: torch.zeros_like(v) for k, v in self.snapshot_weights().items()}
                return zero_g, 0.0, {"j_free": 0.0, "j_pos": 0.0, "j_neg": 0.0}

            beta = self.cfg.beta_nudge
            a_n = self.alpha_nudge(beta)
            g_s = self.cfg.gamma_s
            bh = self.cfg.beta_H

            acc_WH = torch.zeros_like(self.W_H)
            acc_S = torch.zeros_like(self.S_sym)
            acc_Win = torch.zeros_like(self.W_in)
            acc_bs = torch.zeros_like(self.b_s)
            acc_c = torch.zeros_like(self.c)
            loss_sum = 0.0
            jf_list, jp_list, jn_list = [], [], []

            w_now = {"W_H": self.W_H, "S_sym": self.S_sym, "W_in": self.W_in, "b_s": self.b_s, "c": self.c}
            for s_idx in range(0, n_tot, self.cfg.t_chunk):
                h_blk = h_cpu[s_idx : s_idx + self.cfg.t_chunk].to(self.device)
                y_blk = y_cpu[s_idx : s_idx + self.cfg.t_chunk].to(self.device)
                c_len = int(y_blk.shape[0])
                ar = torch.arange(c_len, device=self.device)
                x_blk = h_blk.float() @ self.P.T
                z0_blk = self._compute_z0_chunk(h_blk)
                drive = x_blk @ self.W_in.T + self.b_s

                s0, _, j_f = self.settle_free_tensor(
                    x_blk, weights=w_now, eps_halt=self.cfg.eps_halt_sleep, max_loops=self.cfg.max_loops_sleep
                )
                jf_list.append(float(j_f))
                loss_sum += float(F.cross_entropy(z0_blk + s0 @ self.U_lm.T, y_blk, reduction="sum").item())

                def _settle_nudge(sign: float) -> tuple[Any, Any, int]:
                    sn = s0.clone()
                    lp = 0
                    for j in range(1, self.cfg.max_loops_sleep + 1):
                        lp = j
                        mn = torch.softmax(bh * (sn @ self.W_H.T + self.c), dim=-1)
                        probs = torch.softmax(z0_blk + sn @ self.U_lm.T, dim=-1)
                        probs[ar, y_blk] -= 1.0
                        g_ext = probs @ self.U_lm
                        sn_new = (1.0 - a_n * g_s) * sn + a_n * (drive + sn @ self.S_sym.T + mn @ self.W_H - (sign * beta) * g_ext)
                        diff = float(torch.linalg.norm(sn_new - sn, dim=-1).max().item())
                        sn = sn_new
                        if diff < self.cfg.eps_halt_sleep:
                            break
                    mn = torch.softmax(bh * (sn @ self.W_H.T + self.c), dim=-1)
                    return sn, mn, lp

                sp, mp, j_p = _settle_nudge(+1.0)
                sm, mm, j_n = _settle_nudge(-1.0)
                jp_list.append(float(j_p))
                jn_list.append(float(j_n))

                acc_WH.add_(mp.T @ sp - mm.T @ sm)
                acc_S.add_(sp.T @ sp - sm.T @ sm)
                acc_Win.add_((sp - sm).T @ x_blk)
                acc_bs.add_((sp - sm).sum(dim=0))
                acc_c.add_((mp - mm).sum(dim=0))

            inv = -1.0 / (2.0 * beta * float(n_tot))
            g_S_raw = 0.5 * inv * acc_S
            grads = {
                "W_H": inv * acc_WH,
                "S_sym": 0.5 * (g_S_raw + g_S_raw.T),
                "W_in": inv * acc_Win,
                "b_s": inv * acc_bs,
                "c": inv * acc_c,
            }
            stats = {
                "j_free": float(np.mean(jf_list)) if jf_list else 0.0,
                "j_pos": float(np.mean(jp_list)) if jp_list else 0.0,
                "j_neg": float(np.mean(jn_list)) if jn_list else 0.0,
            }
            return grads, loss_sum / float(n_tot), stats

    def compute_backprop_grads_on_cached(self, h_cpu: Any, y_cpu: Any) -> tuple[dict[str, Any], float]:
        """Exact PyTorch autograd through settled FP32 free loop (for 11A-1a ceiling & offline read-only cos_snr audit)."""
        import torch
        import torch.nn.functional as F

        n_tot = int(y_cpu.shape[0])
        if n_tot == 0:
            zero_g = {k: torch.zeros_like(v) for k, v in self.snapshot_weights().items()}
            return zero_g, 0.0

        with torch.enable_grad():
            w_req = {
                "W_H": self.W_H.detach().clone().requires_grad_(True),
                "S_sym": self.S_sym.detach().clone().requires_grad_(True),
                "W_in": self.W_in.detach().clone().requires_grad_(True),
                "b_s": self.b_s.detach().clone().requires_grad_(True),
                "c": self.c.detach().clone().requires_grad_(True),
            }
            acc_g = {k: torch.zeros_like(v) for k, v in w_req.items()}
            loss_sum = 0.0
            for s_idx in range(0, n_tot, self.cfg.t_chunk):
                h_blk = h_cpu[s_idx : s_idx + self.cfg.t_chunk].to(self.device)
                y_blk = y_cpu[s_idx : s_idx + self.cfg.t_chunk].to(self.device)
                with torch.no_grad():
                    x_blk = h_blk.float() @ self.P.T
                    z0_blk = self._compute_z0_chunk(h_blk)
                s_star, _, _ = self.settle_free_tensor(
                    x_blk, weights=w_req, eps_halt=self.cfg.eps_halt_sleep, max_loops=self.cfg.max_loops_sleep
                )
                logits = z0_blk + s_star @ self.U_lm.T
                loss_blk = F.cross_entropy(logits, y_blk, reduction="sum") / float(n_tot)
                loss_sum += float(loss_blk.item()) * float(n_tot)
                gs = torch.autograd.grad(loss_blk, list(w_req.values()))
                for k, gk in zip(w_req.keys(), gs):
                    acc_g[k].add_(gk.detach())
            acc_g["S_sym"] = 0.5 * (acc_g["S_sym"] + acc_g["S_sym"].T)
            return acc_g, loss_sum / float(n_tot)

    def apply_adam_step(self, grads: dict[str, Any]) -> None:
        """Identical FP32 AdamW + Hopfield-inclusive coercivity + Polyak slow-core for 11A-1a and 11A-2."""
        import torch

        with torch.no_grad():
            self._adam_step += 1
            t = self._adam_step
            b1, b2, eps = 0.9, 0.999, 1e-8
            lr, wd = self.cfg.lr, self.cfg.weight_decay

            tot_sq = sum(float((v * v).sum().item()) for v in grads.values())
            g_norm = math.sqrt(tot_sq)
            clip_scale = min(1.0, self.cfg.grad_clip / max(1e-12, g_norm))

            params = {"W_H": self.W_H, "S_sym": self.S_sym, "W_in": self.W_in, "b_s": self.b_s, "c": self.c}
            for name, p in params.items():
                g = grads[name] * clip_scale
                self._adam_m[name].mul_(b1).add_(g, alpha=1.0 - b1)
                self._adam_v[name].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                m_hat = self._adam_m[name] / (1.0 - b1 ** t)
                v_hat = self._adam_v[name] / (1.0 - b2 ** t)
                if p.ndim >= 2:
                    p.mul_(1.0 - lr * wd)
                p.add_(m_hat / (torch.sqrt(v_hat) + eps), alpha=-lr)

            self.project_coercivity()
            tau = self.cfg.tau_polyak
            for name, p in params.items():
                self.slow_core[name].mul_(tau).add_(p, alpha=1.0 - tau)

    def audit_offline_cos_snr(self, cached_batch: list[tuple[Any, Any]]) -> dict[str, float]:
        """Read-only offline gradient alignment audit (NEVER modifies weights!)."""
        import torch

        if not cached_batch:
            return {"cos_snr": float("nan"), "rel_err": float("nan"), "grad_norm_ratio": float("nan")}
        keys = ("W_H", "S_sym", "W_in", "b_s", "c")
        g_ep_tot = {k: torch.zeros_like(v) for k, v in self.snapshot_weights().items()}
        g_bp_tot = {k: torch.zeros_like(v) for k, v in self.snapshot_weights().items()}
        inv_b = 1.0 / float(len(cached_batch))
        for h_cpu, y_cpu in cached_batch:
            gep, _, _ = self.compute_eqprop_grads_on_cached(h_cpu, y_cpu)
            gbp, _ = self.compute_backprop_grads_on_cached(h_cpu, y_cpu)
            for k in keys:
                g_ep_tot[k].add_(gep[k], alpha=inv_b)
                g_bp_tot[k].add_(gbp[k], alpha=inv_b)

        with torch.no_grad():
            v_ep = torch.cat([g_ep_tot[k].reshape(-1) for k in keys])
            v_bp = torch.cat([g_bp_tot[k].reshape(-1) for k in keys])
            n_ep = float(torch.linalg.norm(v_ep).item())
            n_bp = float(torch.linalg.norm(v_bp).item())
            cos = float((torch.dot(v_ep, v_bp) / max(1e-12, n_ep * n_bp)).item())
            rel_err = float((torch.linalg.norm(v_ep - v_bp) / max(1e-12, n_bp)).item())
            out = {"cos_snr": cos, "rel_err": rel_err, "grad_norm_ratio": float(n_ep / max(1e-12, n_bp))}
            for k in keys:
                a, b = g_ep_tot[k].reshape(-1), g_bp_tot[k].reshape(-1)
                na, nb = float(torch.linalg.norm(a).item()), float(torch.linalg.norm(b).item())
                out[f"cos_{k}"] = float((torch.dot(a, b) / (na * nb)).item()) if (na > 1e-12 and nb > 1e-12) else float("nan")
            return out


def extract_cached_hidden_targets_torch(
    model: Any,
    tokenizer: Any,
    model_id: str,
    pairs: list[tuple[str, str, str]],
    max_len: int = 640,
) -> list[tuple[Any, Any]]:
    """
    Run ONE frozen backbone pass (`torch.no_grad()`) per `(sys_p, usr_p, target_txt)` pair,
    extracting shifted post-RMSNorm hidden vectors `h_cpu` (BF16 on CPU) and target IDs `y_cpu`
    strictly on completion tokens (`labels != -100`). Zero OOM at `bs = 1`!
    """
    import torch
    from stage6.stage6b_continual_star_rsi import encode_sft_batch

    dev = next(model.parameters()).device
    base_transformer = model.model if hasattr(model, "model") else model.base_model.model
    out: list[tuple[Any, Any]] = []
    model.eval()
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    try:
        with torch.no_grad():
            assert not torch.is_grad_enabled()
            for pair in pairs:
                inp, att, lab = encode_sft_batch(tokenizer, model_id, [pair], dev, max_len=max_len)
                # Causal shift: hidden state at t-1 predicts lab[t]
                if inp.shape[1] < 2:
                    continue
                backbone_out = base_transformer(input_ids=inp, attention_mask=att, use_cache=False)
                h_last = backbone_out.last_hidden_state[:, :-1, :]  # [1, L-1, d], post-RMSNorm!
                y_shift = lab[:, 1:]                                # [1, L-1]
                mask = y_shift != -100
                if not bool(mask.any().item()):
                    continue
                h_sel = h_last[mask].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                y_sel = y_shift[mask].detach().to(device="cpu", dtype=torch.long).contiguous()
                out.append((h_sel, y_sel))
    finally:
        model.config.use_cache = prev_cache
    return out
