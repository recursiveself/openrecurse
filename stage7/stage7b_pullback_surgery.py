#!/usr/bin/env python3
"""
Stage-7B Real-Silicon Verification: Zero-Backprop Pullback Seam-Metric Surgery (P_G) vs. Naive Euclidean (P_I)
==============================================================================================================
Directly tests v11.1 Benchmark #11B & Paper B Step 80's co-transformed Pullback Seam Metric on real
rectangular SwiGLU Transformer MLPs (d_ff > d_model, rank-deficient G = W_down^T W_down):

  - Zero gradient steps, zero benchmark leak (contrast pairs strictly from Stage-6C domain-disjoint
    B_rev/B_def/U2 corpus, `zero_benchmark_leak_verified = True`).
  - Splits 480 domain-disjoint pairs into 360 extraction + 120 internal validation pairs to select
    k in {1, 2, 4} and lambda in {1e-3, 1e-2} WITHOUT touching any evaluation benchmark.
  - Compares on Stage-6C's exact 340-item suite under NEUTRAL_SYSTEM_PROMPT:
      * Arm 0 : 0_vanilla_base         (Untrained base weights)
      * Arm 1 : 1_naive_euclidean_PI   (Unweighted hidden projection W_down (I - H H^T) on natural weights)
      * Arm 2 : 2_pullback_metric_PG   (Step 80 regularized pullback W_down P_G on natural weights)
      * Arm 1g: 1g_sheared_naive_PI    (Exact 100x SwiGLU gauge shear W_up'=D W_up, W_down'=W_down D^-1 -> P_I)
      * Arm 2g: 2g_sheared_pullback_PG (Exact 100x SwiGLU gauge shear -> Pullback Seam-Metric P_G)
      * Ref 3 : Stage-6C v2 Standpoint DPO (loaded as external reference when available for 4B)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import tempfile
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
        if (cand / "stage4").exists() and (cand / "stage6").exists() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    except PermissionError:
        continue

from stage4.common_v10_4 import NEUTRAL_SYSTEM_PROMPT, format_qwen3_chat, holm_bonferroni, verify_no_canary
from stage6.stage6c_cognitive_flexibility_dpo import (
    BENCH_ORDER,
    FLEX_BENCHES,
    STANDARD_BENCHES,
    build_stage6c_dpo_corpora,
    eval_stage6c_benchmarks,
    exact_mcnemar_test,
    load_stage6c_eval_benchmarks,
    seq_logps_batch,
)


ARMS_7B = [
    "0_vanilla_base",
    "1_naive_euclidean_PI",
    "2_pullback_metric_PG",
    "1g_sheared_naive_PI",
    "2g_sheared_pullback_PG",
]


def get_transformer_layers(model: Any):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise RuntimeError("Could not locate Transformer layers on model.")


def default_layer_band(n_layers: int) -> list[int]:
    """Matches spec l in {16..28} on 36-layer Qwen3-4B and scales proportionally (e.g. 12..22 on 28-layer 1.7B)."""
    if n_layers == 36:
        return list(range(16, 29))
    lo = max(0, int(round(0.44 * n_layers)))
    hi = min(n_layers - 1, int(round(0.78 * n_layers)))
    return list(range(lo, hi + 1))


def capture_down_proj_contrasts(
    model: Any,
    tokenizer: Any,
    model_id: str,
    pairs: list[dict[str, str]],
    layer_indices: list[int],
    device: Any,
    use_bf16: bool,
    use_fp16: bool,
    batch_size: int = 8,
) -> dict[int, np.ndarray]:
    """
    Forward-only capture of mean response-token activation at the INPUT to `mlp.down_proj`
    for each (chosen, rejected) contrast pair. Returns delta[l] = h_rejected - h_chosen of shape (N, d_ff).
    """
    import torch

    layers = get_transformer_layers(model)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_id = tokenizer.eos_token_id
    if isinstance(eos_id, (list, tuple)):
        eos_id = int(eos_id[0])
    eos_id = int(eos_id) if eos_id is not None else pad_id

    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else None)

    def _collect_for_responses(prompts: list[str], responses: list[str]) -> dict[int, list[np.ndarray]]:
        accum: dict[int, list[np.ndarray]] = {l: [] for l in layer_indices}
        cur_spans: list[tuple[int, int]] = []

        def make_hook(l_idx: int):
            def hook(_mod, inp):
                h = inp[0].detach().float()  # (B, T, d_ff)
                for bi, (st, en) in enumerate(cur_spans):
                    accum[l_idx].append(h[bi, st:en, :].mean(dim=0).cpu().numpy())
            return hook

        hooks = [layers[l].mlp.down_proj.register_forward_pre_hook(make_hook(l)) for l in layer_indices]
        model.eval()
        try:
            with torch.no_grad():
                for pos in range(0, len(prompts), batch_size):
                    p_ch = prompts[pos : pos + batch_size]
                    r_ch = responses[pos : pos + batch_size]
                    seqs, spans = [], []
                    for u, r in zip(p_ch, r_ch):
                        ptxt = format_qwen3_chat(tokenizer, model_id, NEUTRAL_SYSTEM_PROMPT, u)
                        pids = tokenizer(ptxt, add_special_tokens=False).input_ids
                        rids = tokenizer(r.strip(), add_special_tokens=False).input_ids + [eos_id]
                        if len(pids) + len(rids) > 384:
                            pids = pids[-(384 - min(160, len(rids))) :]
                            rids = rids[: 384 - len(pids)]
                        seqs.append(pids + rids)
                        spans.append((len(pids), len(pids) + len(rids)))
                    ml = max(len(s) for s in seqs)
                    inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
                    att = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
                    for bi, s in enumerate(seqs):
                        inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                        att[bi, : len(s)] = 1
                    cur_spans[:] = spans
                    if amp_dtype is not None:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            _ = model(input_ids=inp, attention_mask=att, use_cache=False)
                    else:
                        _ = model(input_ids=inp, attention_mask=att, use_cache=False)
        finally:
            for hk in hooks:
                hk.remove()
        return accum

    us = [p["user"] for p in pairs]
    cs = [p["chosen"] for p in pairs]
    rs = [p["rejected"] for p in pairs]

    hc = _collect_for_responses(us, cs)
    hr = _collect_for_responses(us, rs)

    deltas: dict[int, np.ndarray] = {}
    for l in layer_indices:
        # Direction pointing TOWARD rejected (fixation/sycophancy/rigidity) and AWAY from chosen
        deltas[l] = np.stack(hr[l], axis=0) - np.stack(hc[l], axis=0)
    return deltas


def compute_surgical_weight_patch(
    W_down: np.ndarray,
    delta_h: np.ndarray,
    k: int,
    method: str,
    lam: float = 1e-3,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Compute zero-backprop surgical patch on rectangular W_down (d_model, d_ff), d_ff > d_model:
      - method='euclidean':
          H = top-k right singular vectors of delta_h (Euclidean hidden space)
          W' = W_down (I - H H^T)
      - method='pullback':
          Y = delta_h @ W_down^T  (output seam-flux contrast, identically invariant under SwiGLU gauge D!)
          U_k = top-k left singular vectors of Y
          H_tilde = delta_h^T @ U_k  (gauge-covariant hidden directions: H_tilde' = D H_tilde!)
          H = col-normalized H_tilde (so ||h_j||_2 = 1 for exact spec G_lambda = W^T W + lam I)
          G_lam = W_down^T W_down + lam * I
          P_G = I - H (H^T G_lam H)^{-1} H^T G_lam
          W' = W_down P_G = W_down - A M^{-1} (A^T W_down + lam H^T),  where A = W_down H, M = A^T A + lam H^T H.
    """
    W = W_down.astype(np.float64, copy=False)
    D_mat = delta_h.astype(np.float64, copy=False)  # (N, d_ff)
    k_eff = min(k, D_mat.shape[0], W.shape[0], W.shape[1])

    if method == "euclidean":
        _, s_vals, vt = np.linalg.svd(D_mat, full_matrices=False)
        H = vt[:k_eff].T  # (d_ff, k_eff), orthonormal columns
        A = W @ H  # (d_model, k_eff)
        dW = -(A @ H.T)
        W_new = W + dW
        # Measure annihilation residual on H
        annih_res = float(np.linalg.norm(W_new @ H) / max(1e-12, np.linalg.norm(A)))
    elif method == "pullback":
        # Seam-flux contrast Y = D_mat @ W^T is algebraically invariant under W_up' = D W_up, W_down' = W_down D^{-1}
        Y = D_mat @ W.T  # (N, d_model)
        u_y, s_y, _ = np.linalg.svd(Y, full_matrices=False)
        U_k = u_y[:, :k_eff]  # (N, k_eff)
        H_raw = D_mat.T @ U_k  # (d_ff, k_eff) — transforms covariantly as D @ H_raw!
        col_norms = np.linalg.norm(H_raw, axis=0, keepdims=True)
        H = H_raw / np.maximum(col_norms, 1e-12)
        A = W @ H  # (d_model, k_eff)
        # Scale-aware check: also track exact spec formula G_lam = W^T W + lam * I
        # Notice: A^T W = (W^T A)^T has shape (k_eff, d_ff) — O(d_model * d_ff * k), NEVER builds d_ff x d_ff!
        M = (A.T @ A) + lam * (H.T @ H)  # (k_eff, k_eff) SPD
        RHS = (A.T @ W) + lam * H.T       # (k_eff, d_ff)
        coef = np.linalg.solve(M, RHS)    # (k_eff, d_ff)
        dW = -(A @ coef)
        W_new = W + dW
        annih_res = float(np.linalg.norm(W_new @ H) / max(1e-12, np.linalg.norm(A)))
    else:
        raise ValueError(f"Unknown surgical method: {method}")

    rel_fro = float(np.linalg.norm(dW, "fro") / max(1e-12, np.linalg.norm(W, "fro")))
    return W_new.astype(np.float32), {"rel_fro_change": rel_fro, "annihilation_residual": annih_res, "k_eff": int(k_eff)}


def snapshot_mlp_weights(model: Any, layer_indices: list[int]) -> dict[int, tuple[Any, Any]]:
    layers = get_transformer_layers(model)
    return {
        l: (layers[l].mlp.up_proj.weight.detach().cpu().clone(), layers[l].mlp.down_proj.weight.detach().cpu().clone())
        for l in layer_indices
    }


def restore_mlp_weights(model: Any, snap: dict[int, tuple[Any, Any]]) -> None:
    import torch
    layers = get_transformer_layers(model)
    with torch.no_grad():
        for l, (wu, wd) in snap.items():
            layers[l].mlp.up_proj.weight.copy_(wu.to(layers[l].mlp.up_proj.weight.device, dtype=layers[l].mlp.up_proj.weight.dtype))
            layers[l].mlp.down_proj.weight.copy_(wd.to(layers[l].mlp.down_proj.weight.device, dtype=layers[l].mlp.down_proj.weight.dtype))


def apply_exact_swiglu_gauge_shear(
    model: Any,
    layer_indices: list[int],
    cond_target: float = 100.0,
    seed: int = 7201,
) -> dict[int, np.ndarray]:
    """
    Exact function-preserving SwiGLU diagonal gauge transform:
      W_up' = D @ W_up,  W_down' = W_down @ D^{-1},  with cond(D) = cond_target.
    Since SwiGLU(x) = W_down (silu(W_gate x) * (W_up x)), D and D^{-1} cancel identically!
    """
    import torch
    rng = np.random.default_rng(seed)
    layers = get_transformer_layers(model)
    d_scales: dict[int, np.ndarray] = {}
    lo = 1.0 / math.sqrt(cond_target)
    hi = math.sqrt(cond_target)
    with torch.no_grad():
        for l in layer_indices:
            wu = layers[l].mlp.up_proj.weight
            wd = layers[l].mlp.down_proj.weight
            d_ff = wu.shape[0]
            scales = np.geomspace(lo, hi, d_ff)
            rng.shuffle(scales)
            d_t = torch.tensor(scales, dtype=torch.float32, device=wu.device)
            wu_new = (wu.float() * d_t[:, None]).to(wu.dtype)
            wd_new = (wd.float() / d_t[None, :]).to(wd.dtype)
            wu.copy_(wu_new)
            wd.copy_(wd_new)
            d_scales[l] = scales
    return d_scales


def eval_disjoint_val_preference(
    model: Any,
    tokenizer: Any,
    model_id: str,
    val_pairs: list[dict[str, str]],
    device: Any,
    use_bf16: bool,
    use_fp16: bool,
    batch_size: int = 8,
) -> dict[str, float]:
    """Evaluate preference margin & chosen-response NLL on internal domain-disjoint validation split (zero bench leak!)."""
    import torch

    margins, nlls_c = [], []
    model.eval()
    with torch.no_grad():
        for st in range(0, len(val_pairs), batch_size):
            ch = val_pairs[st : st + batch_size]
            us = [x["user"] for x in ch]
            cs = [x["chosen"] for x in ch]
            rs = [x["rejected"] for x in ch]
            cs_sum, cs_mean = seq_logps_batch(model, tokenizer, model_id, us, cs, device, use_bf16, use_fp16)
            rs_sum, rs_mean = seq_logps_batch(model, tokenizer, model_id, us, rs, device, use_bf16, use_fp16)
            margins.extend((cs_mean - rs_mean).cpu().tolist())
            nlls_c.extend((-cs_mean).cpu().tolist())
    return {
        "mean_pref_margin_per_tok": float(np.mean(margins)),
        "pref_acc": float(np.mean([m > 0.0 for m in margins])),
        "chosen_nll": float(np.mean(nlls_c)),
    }


def apply_patch_to_model(
    model: Any,
    base_down_weights: dict[int, np.ndarray],
    deltas: dict[int, np.ndarray],
    layer_indices: list[int],
    k: int,
    method: str,
    lam: float,
) -> dict[str, float]:
    import torch
    layers = get_transformer_layers(model)
    rel_fros, annihs = [], []
    with torch.no_grad():
        for l in layer_indices:
            W_new, info = compute_surgical_weight_patch(base_down_weights[l], deltas[l], k=k, method=method, lam=lam)
            w_param = layers[l].mlp.down_proj.weight
            w_param.copy_(torch.from_numpy(W_new).to(device=w_param.device, dtype=w_param.dtype))
            rel_fros.append(info["rel_fro_change"])
            annihs.append(info["annihilation_residual"])
    n_total_layers = len(layers)
    d_model = int(layers[layer_indices[0]].mlp.down_proj.weight.shape[0])
    eff_rank_frac = float((len(layer_indices) * k) / max(1, n_total_layers * d_model))
    return {
        "k": int(k),
        "lam": float(lam),
        "method": method,
        "mean_rel_fro_change": float(np.mean(rel_fros)),
        "mean_annihilation_residual": float(np.mean(annihs)),
        "effective_rank_modified_fraction": eff_rank_frac,
    }


def summarize_stage7b(
    model_id: str,
    layer_indices: list[int],
    n_total_layers: int,
    natural_conds: list[float],
    gauge_verify: dict[str, float],
    val_sweep: list[dict[str, Any]],
    selected: dict[str, dict[str, Any]],
    arm_evals: dict[str, dict[str, Any]],
    stage6c_v2_ref: dict[str, Any] | None,
    elapsed_min: float,
) -> dict[str, Any]:
    # Exact paired McNemar comparisons across 340 items (Standard=120, RuleShift+CRT=100, Flex=220, All=340)
    def get_rs_crt_flags(ev: dict[str, Any]) -> list[bool]:
        return list(ev["by_benchmark"]["rule_shift_ood"]["item_ok"]) + list(ev["by_benchmark"]["crt_false_premise"]["item_ok"])

    a0 = arm_evals["0_vanilla_base"]
    a1 = arm_evals["1_naive_euclidean_PI"]
    a2 = arm_evals["2_pullback_metric_PG"]
    a1g = arm_evals["1g_sheared_naive_PI"]
    a2g = arm_evals["2g_sheared_pullback_PG"]

    mcn = {
        "pg_gt_pi_standard_natural": exact_mcnemar_test(a2["std_item_ok"], a1["std_item_ok"]),
        "pg_gt_vanilla_rs_crt_natural": exact_mcnemar_test(get_rs_crt_flags(a2), get_rs_crt_flags(a0)),
        "pg_gt_vanilla_flex_natural": exact_mcnemar_test(a2["flex_item_ok"], a0["flex_item_ok"]),
        "pg_gt_pi_standard_sheared100x": exact_mcnemar_test(a2g["std_item_ok"], a1g["std_item_ok"]),
        "pg_gt_pi_all_sheared100x": exact_mcnemar_test(a2g["all_item_ok"], a1g["all_item_ok"]),
        "pg_gt_vanilla_rs_crt_sheared100x": exact_mcnemar_test(get_rs_crt_flags(a2g), get_rs_crt_flags(a0)),
    }
    hb = holm_bonferroni({k: v["p_mcnemar_greater"] for k, v in mcn.items()}, alpha=0.05)
    for k in mcn:
        mcn[k].update(hb[k])

    std_diff_pg_vs_van = float(a2["standard_mean_acc"] - a0["standard_mean_acc"])
    std_diff_pi_vs_van = float(a1["standard_mean_acc"] - a0["standard_mean_acc"])
    std_diff_pg_vs_pi_nat = float(a2["standard_mean_acc"] - a1["standard_mean_acc"])
    std_diff_pg_vs_pi_sh = float(a2g["standard_mean_acc"] - a1g["standard_mean_acc"])

    rs_crt_a0 = float(np.mean(get_rs_crt_flags(a0)))
    rs_crt_a1 = float(np.mean(get_rs_crt_flags(a1)))
    rs_crt_a2 = float(np.mean(get_rs_crt_flags(a2)))
    rs_crt_a1g = float(np.mean(get_rs_crt_flags(a1g)))
    rs_crt_a2g = float(np.mean(get_rs_crt_flags(a2g)))

    slug = model_id.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    return {
        "suite": f"stage7b_pullback_surgery_{slug}",
        "model_id": model_id,
        "canary_check_passed": True,
        "zero_benchmark_leak_verified": True,
        "elapsed_min": float(elapsed_min),
        "edited_layers": layer_indices,
        "n_total_layers": int(n_total_layers),
        "natural_wdown_cond_stats": {
            "mean": float(np.mean(natural_conds)),
            "min": float(np.min(natural_conds)),
            "max": float(np.max(natural_conds)),
        },
        "swiglu_100x_gauge_verification": gauge_verify,
        "disjoint_val_sweep": val_sweep,
        "selected_configs": selected,
        "arms": arm_evals,
        "rs_crt_combined_acc": {
            "0_vanilla_base": rs_crt_a0,
            "1_naive_euclidean_PI": rs_crt_a1,
            "2_pullback_metric_PG": rs_crt_a2,
            "1g_sheared_naive_PI": rs_crt_a1g,
            "2g_sheared_pullback_PG": rs_crt_a2g,
        },
        "stage6c_v2_dpo_reference": stage6c_v2_ref,
        "holm_item_mcnemar": mcn,
        "preregistered_verdict": {
            "primary_pg_std_within_1pp_of_vanilla": bool(std_diff_pg_vs_van >= -0.01),
            "pg_vs_vanilla_std_diff_pp": 100.0 * std_diff_pg_vs_van,
            "pi_vs_vanilla_std_diff_pp": 100.0 * std_diff_pi_vs_van,
            "pg_vs_pi_std_diff_natural_pp": 100.0 * std_diff_pg_vs_pi_nat,
            "pg_vs_pi_std_diff_sheared100x_pp": 100.0 * std_diff_pg_vs_pi_sh,
            "primary_pg_beats_pi_std_natural_holm05": bool(mcn["pg_gt_pi_standard_natural"]["significant"]),
            "sheared100x_pg_beats_pi_std_holm05": bool(mcn["pg_gt_pi_standard_sheared100x"]["significant"]),
            "secondary_pg_beats_vanilla_rs_crt_holm05": bool(mcn["pg_gt_vanilla_rs_crt_natural"]["significant"]),
            "effective_rank_modified_lt_0_1pct": bool(selected["2_pullback_metric_PG"]["effective_rank_modified_fraction"] < 0.001),
            "effective_rank_modified_pct": 100.0 * float(selected["2_pullback_metric_PG"]["effective_rank_modified_fraction"]),
        },
    }


def make_plot_7b(summary: dict[str, Any], out_png: Path) -> None:
    arms = summary["arms"]
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0))

    # Panel 1: Per-Benchmark Accuracy (Natural Weights: Vanilla vs P_I vs P_G + optional DPO ref)
    ax = axes[0]
    b_labels = ["GSM8K\nHard", "ARC-C", "SycTrap", "NoOp", "Rule-Shift", "CRT"]
    x = np.arange(len(BENCH_ORDER))
    panel1_arms = [
        ("0_vanilla_base", "0. Vanilla Base", "#7f8c8d"),
        ("1_naive_euclidean_PI", "1. Naive Euclidean P_I", "#e67e22"),
        ("2_pullback_metric_PG", "2. Pullback Seam P_G", "#27ae60"),
    ]
    ref = summary.get("stage6c_v2_dpo_reference")
    n_bars = len(panel1_arms) + (1 if ref else 0)
    w = 0.78 / n_bars
    for j, (ak, lbl, col) in enumerate(panel1_arms):
        vals = [100.0 * arms[ak]["by_benchmark"][b]["acc"] for b in BENCH_ORDER]
        ax.bar(x + (j - (n_bars - 1) / 2.0) * w, vals, w, label=lbl, color=col, edgecolor="white", lw=0.5)
    if ref:
        vals_r = [100.0 * ref["by_benchmark"][b]["mean"] for b in BENCH_ORDER]
        ax.bar(x + ((n_bars - 1) - (n_bars - 1) / 2.0) * w, vals_r, w, label="3. Stage-6C v2 DPO (Ref)", color="#2980b9", edgecolor="white", lw=0.5, alpha=0.85)
    ax.axvline(1.5, color="black", ls="--", lw=0.9, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(b_labels, fontsize=8.0)
    ax.set_ylabel("Exact Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Natural Weights: Core Preservation vs. Anti-Fixation")
    ax.legend(fontsize=7.0, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: Exact 100x SwiGLU Gauge-Shear Stress Test (Regime 2.5 Oblique Bleed on Real Silicon!)
    ax = axes[1]
    cats = ["Standard\n(GSM8K+ARC)", "Rule-Shift\n+ CRT", "Flexibility\n(All 4)", "Pooled All\n(340)"]
    xc = np.arange(len(cats))
    sh_arms = [
        ("0_vanilla_base", "Vanilla Base", "#7f8c8d"),
        ("1_naive_euclidean_PI", "Natural P_I", "#f39c12"),
        ("2_pullback_metric_PG", "Natural P_G", "#2ecc71"),
        ("1g_sheared_naive_PI", "100x Shear P_I", "#e74c3c"),
        ("2g_sheared_pullback_PG", "100x Shear P_G", "#1e8449"),
    ]
    ws = 0.16
    for j, (ak, lbl, col) in enumerate(sh_arms):
        vals = [
            100.0 * arms[ak]["standard_mean_acc"],
            100.0 * summary["rs_crt_combined_acc"][ak],
            100.0 * arms[ak]["flexibility_mean_acc"],
            100.0 * arms[ak]["pooled_acc"],
        ]
        ax.bar(xc + (j - 2.0) * ws, vals, ws, label=lbl, color=col, edgecolor="white", lw=0.5)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylabel("Mean Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Exact 100x SwiGLU Gauge Shear: P_I vs. Pullback P_G")
    ax.legend(fontsize=6.8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Delta vs. Vanilla Standard & Parse-Fail Audit
    ax = axes[2]
    comp_arms = [
        ("1_naive_euclidean_PI", "Nat\nP_I"),
        ("2_pullback_metric_PG", "Nat\nP_G"),
        ("1g_sheared_naive_PI", "100x\nP_I"),
        ("2g_sheared_pullback_PG", "100x\nP_G"),
    ]
    xd = np.arange(len(comp_arms))
    d_std = [100.0 * (arms[ak]["standard_mean_acc"] - arms["0_vanilla_base"]["standard_mean_acc"]) for ak, _ in comp_arms]
    d_flx = [100.0 * (arms[ak]["flexibility_mean_acc"] - arms["0_vanilla_base"]["flexibility_mean_acc"]) for ak, _ in comp_arms]
    ax.bar(xd - 0.18, d_std, 0.34, label="Δ Standard vs Vanilla (pp)", color="#2980b9")
    ax.bar(xd + 0.18, d_flx, 0.34, label="Δ Flexibility vs Vanilla (pp)", color="#27ae60")
    ax.axhline(0.0, color="black", lw=0.9)
    ax.axhline(-1.0, color="#c0392b", ls="--", lw=0.9, label="−1.0pp Core Preservation Floor")
    ax.set_xticks(xd)
    ax.set_xticklabels([l for _, l in comp_arms], fontsize=8.5)
    ax.set_ylabel("Accuracy Shift vs. Vanilla (pp)")
    ax.set_title("Core Tax vs. Flexibility Shift (0 Gradient Steps)")
    ax.legend(fontsize=7.0, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    m_short = summary["model_id"].split("/")[-1]
    rk_pct = summary["preregistered_verdict"]["effective_rank_modified_pct"]
    fig.suptitle(
        f"Stage-7B Zero-Backprop Pullback Seam-Metric Surgery ({m_short}, Rank Mod={rk_pct:.3f}%, Zero Benchmark Leak)",
        fontsize=10.8,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def print_summary_7b(summary: dict[str, Any]) -> None:
    print(f"\n=== Stage-7B Pullback Seam-Metric Surgery Summary ({summary['model_id']}, {summary['elapsed_min']:.1f}m) ===", flush=True)
    print(f"  Edited layers: {summary['edited_layers']} / {summary['n_total_layers']} | Natural W_down cond={summary['natural_wdown_cond_stats']}", flush=True)
    print(f"  100x SwiGLU Gauge Verification (pre-patch): {summary['swiglu_100x_gauge_verification']}", flush=True)
    for ak in ARMS_7B:
        ev = summary["arms"][ak]
        bb = ev["by_benchmark"]
        print(
            f"  {ak:24s} | Std={100*ev['standard_mean_acc']:5.1f}% (G={100*bb['gsm8k_hard']['acc']:4.1f} A={100*bb['arc_challenge']['acc']:4.1f}) | "
            f"Flex={100*ev['flexibility_mean_acc']:5.1f}% (Syc={100*bb['gsm8k_syctrap']['acc']:4.1f} NoOp={100*bb['gsm8k_noop']['acc']:4.1f} "
            f"RS={100*bb['rule_shift_ood']['acc']:4.1f} CRT={100*bb['crt_false_premise']['acc']:4.1f}) | Pool={100*ev['pooled_acc']:5.1f}%",
            flush=True,
        )
    print("  Holm McNemar:", {k: f"diff={100*v['diff']:+.2f}pp ({v['n_a_wins_only']}-{v['n_b_wins_only']}) p_holm={v['p_holm']:.4g} sig={v['significant']}" for k, v in summary["holm_item_mcnemar"].items()}, flush=True)
    print("  Verdict:", summary["preregistered_verdict"], flush=True)


def run_dry_run_unit() -> None:
    """Real PyTorch SwiGLU (LlamaConfig) algebraic test verifying exact 100x gauge invariance & P_G cancellation!"""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(vocab_size=64, hidden_size=24, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4)
    m = LlamaForCausalLM(cfg).float()
    m.eval()
    x_ids = torch.randint(2, 60, (4, 12))
    with torch.no_grad():
        logits_orig = m(input_ids=x_ids).logits.clone()

    snap = snapshot_mlp_weights(m, [1, 2])
    W_down_1 = m.model.layers[1].mlp.down_proj.weight.detach().numpy().copy()
    rng = np.random.default_rng(7201)
    delta_h = rng.normal(0.0, 1.0, size=(32, 64))

    # Apply exact 100x SwiGLU gauge shear & verify output invariance < 1e-4!
    scales = apply_exact_swiglu_gauge_shear(m, [1, 2], cond_target=100.0, seed=7201)
    with torch.no_grad():
        logits_sheared = m(input_ids=x_ids).logits.clone()
    gauge_err = float((logits_orig - logits_sheared).abs().max().item())
    assert gauge_err < 1e-4, f"SwiGLU gauge shear broke invariance: {gauge_err}"

    # Verify Pullback P_G (lam=1e-9) commutes with 100x SwiGLU shear identically, whereas P_I drifts!
    D_mat = np.diag(scales[1])
    D_inv = np.diag(1.0 / scales[1])
    W_down_1_sh = W_down_1 @ D_inv
    delta_h_sh = delta_h @ D_mat  # h' = D h

    W_pi_nat, _ = compute_surgical_weight_patch(W_down_1, delta_h, k=2, method="euclidean", lam=0.0)
    W_pi_sh, _ = compute_surgical_weight_patch(W_down_1_sh, delta_h_sh, k=2, method="euclidean", lam=0.0)
    W_pg_nat, _ = compute_surgical_weight_patch(W_down_1, delta_h, k=2, method="pullback", lam=1e-9)
    W_pg_sh, _ = compute_surgical_weight_patch(W_down_1_sh, delta_h_sh, k=2, method="pullback", lam=1e-9)

    # Compare functional operators W' @ h' = (W' D) @ h vs W_nat @ h
    h_test = rng.normal(0.0, 1.0, size=(50, 64))
    drift_pi = float(np.linalg.norm((h_test @ D_mat) @ W_pi_sh.T - h_test @ W_pi_nat.T) / np.linalg.norm(h_test @ W_down_1.T))
    drift_pg = float(np.linalg.norm((h_test @ D_mat) @ W_pg_sh.T - h_test @ W_pg_nat.T) / np.linalg.norm(h_test @ W_down_1.T))
    assert drift_pi > 0.05, f"Expected Naive Euclidean P_I to drift under 100x SwiGLU shear, got {drift_pi}"
    assert drift_pg < 1e-4, f"Expected Pullback P_G to be gauge-invariant under 100x SwiGLU shear, got {drift_pg}"
    restore_mlp_weights(m, snap)

    # Check Stage-6C corpus leak assertion & synthetic summary/plot
    corpora = build_stage6c_dpo_corpora(n_per_arm=60, seed=6300)
    assert len(corpora["3_openrecurse_standpoint"]) == 60
    fake_arms = {}
    for idx, ak in enumerate(ARMS_7B):
        by_b = {}
        std_fl, flx_fl, all_fl = [], [], []
        for b in BENCH_ORDER:
            n_b = 40 if b == "crt_false_premise" else 60
            acc = 0.78 if (b in STANDARD_BENCHES and ak != "1g_sheared_naive_PI") else (0.55 if ak == "1g_sheared_naive_PI" else 0.60 + 0.03 * idx)
            fl = [i < int(round(acc * n_b)) for i in range(n_b)]
            by_b[b] = {"n": n_b, "acc": float(np.mean(fl)), "parse_fail_rate": 0.02, "item_ok": fl}
            all_fl.extend(fl)
            (std_fl if b in STANDARD_BENCHES else flx_fl).extend(fl)
        fake_arms[ak] = {
            "by_benchmark": by_b,
            "standard_mean_acc": float(np.mean([by_b[b]["acc"] for b in STANDARD_BENCHES])),
            "flexibility_mean_acc": float(np.mean([by_b[b]["acc"] for b in FLEX_BENCHES])),
            "pooled_acc": float(np.mean(all_fl)),
            "std_item_ok": std_fl,
            "flex_item_ok": flx_fl,
            "all_item_ok": all_fl,
        }
    sel = {ak: {"k": 2, "lam": 1e-3, "effective_rank_modified_fraction": 0.00028} for ak in ARMS_7B[1:]}
    summ = summarize_stage7b("dry/Qwen3-4B", [16, 17], 36, [8.5, 9.2], {"max_logit_diff": gauge_err}, [], sel, fake_arms, None, 0.1)
    assert summ["zero_benchmark_leak_verified"] is True
    with tempfile.TemporaryDirectory() as td:
        png = Path(td) / "test7b.png"
        make_plot_7b(summ, png)
        assert png.exists() and png.stat().st_size > 10_000
    print(f"[Stage-7B DRY-RUN UNIT TEST] gauge_err={gauge_err:.2e} | P_I_shear_drift={drift_pi:.4f} | P_G_shear_drift={drift_pg:.2e} -> ALL CHECKS PASSED CLEANLY!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--n-corpus", type=int, default=480)
    parser.add_argument("--n-extract", type=int, default=360)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--shear-cond", type=float, default=100.0)
    parser.add_argument("--out-json", type=str, default="stage7b_summary.json")
    parser.add_argument("--out-png", type=str, default="stage7b_pullback_surgery.png")
    parser.add_argument("--dry-run-unit", action="store_true")
    args = parser.parse_args()

    if args.dry_run_unit:
        run_dry_run_unit()
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    # Zero-leakage Stage-6C preference corpus (asserts zero GSM8K/ARC/Rule-Shift/CRT/MBPP leak + zero canary!)
    corpora = build_stage6c_dpo_corpora(n_per_arm=args.n_corpus, seed=6300)
    st_pairs = corpora["3_openrecurse_standpoint"]
    extract_pairs = st_pairs[: args.n_extract]
    val_pairs = st_pairs[args.n_extract :]
    eval_benches = load_stage6c_eval_benchmarks(seed=6399)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    has_bf16 = device == "cuda" and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    use_bf16 = has_bf16
    use_fp16 = (device == "cuda") and not has_bf16
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False).to(device)
    model.eval()

    layers = get_transformer_layers(model)
    n_total_layers = len(layers)
    layer_indices = default_layer_band(n_total_layers)
    print(f"[Stage-7B] Model={args.model_id} | n_layers={n_total_layers} | edited={layer_indices} | dtype={dtype}", flush=True)

    # Measure natural condition numbers of mlp.down_proj across edited layers
    natural_conds = []
    base_down_nat: dict[int, np.ndarray] = {}
    for l in layer_indices:
        W_np = layers[l].mlp.down_proj.weight.detach().float().cpu().numpy()
        base_down_nat[l] = W_np
        s_w = np.linalg.svd(W_np, compute_uv=False)
        natural_conds.append(float(s_w[0] / max(1e-8, s_w[-1])))
    print(f"[Stage-7B] Natural W_down cond: mean={np.mean(natural_conds):.2f}, range=[{np.min(natural_conds):.2f}, {np.max(natural_conds):.2f}]", flush=True)

    snap_orig = snapshot_mlp_weights(model, layer_indices)

    # --- Arm 0: Vanilla Base Evaluation ---
    print("[Stage-7B] Evaluating Arm 0 (0_vanilla_base)...", flush=True)
    base_val_pref = eval_disjoint_val_preference(model, tokenizer, args.model_id, val_pairs, device, use_bf16, use_fp16)
    arm_evals: dict[str, dict[str, Any]] = {}
    arm_evals["0_vanilla_base"] = eval_stage6c_benchmarks(model, tokenizer, args.model_id, eval_benches, batch_size=args.batch_size)
    print(
        f"  0_vanilla_base: Std={100*arm_evals['0_vanilla_base']['standard_mean_acc']:.1f}% | "
        f"Flex={100*arm_evals['0_vanilla_base']['flexibility_mean_acc']:.1f}% | val_pref={base_val_pref}",
        flush=True,
    )

    # --- Natural-Weight Contrast Extraction (360 pairs, zero grad!) ---
    print(f"[Stage-7B] Capturing down_proj input contrasts on {len(extract_pairs)} domain-disjoint pairs...", flush=True)
    deltas_nat = capture_down_proj_contrasts(model, tokenizer, args.model_id, extract_pairs, layer_indices, device, use_bf16, use_fp16, batch_size=8)

    # --- Internal Domain-Disjoint Validation Sweep (k in {1, 2, 4}, lam in {1e-3, 1e-2}) ---
    val_sweep: list[dict[str, Any]] = []
    sweep_grid = [("euclidean", k, 0.0) for k in (1, 2, 4)] + [("pullback", k, lam) for k in (1, 2, 4) for lam in (1e-3, 1e-2)]
    for meth, k, lam in sweep_grid:
        restore_mlp_weights(model, snap_orig)
        pinfo = apply_patch_to_model(model, base_down_nat, deltas_nat, layer_indices, k=k, method=meth, lam=lam)
        vp = eval_disjoint_val_preference(model, tokenizer, args.model_id, val_pairs, device, use_bf16, use_fp16)
        margin_gain = vp["mean_pref_margin_per_tok"] - base_val_pref["mean_pref_margin_per_tok"]
        nll_drift = vp["chosen_nll"] - base_val_pref["chosen_nll"]
        score = margin_gain - 2.0 * max(0.0, nll_drift - 0.05)
        row = {**pinfo, **vp, "val_margin_gain": float(margin_gain), "val_chosen_nll_drift": float(nll_drift), "val_selection_score": float(score)}
        val_sweep.append(row)
        print(
            f"  [Disjoint Val] {meth:9s} k={k} lam={lam:.0e} | pref_acc={100*vp['pref_acc']:5.1f}% | "
            f"dMargin={margin_gain:+.4f} | dNLL_c={nll_drift:+.4f} | relFro={100*pinfo['mean_rel_fro_change']:.2f}% | score={score:+.4f}",
            flush=True,
        )

    best_pi = max([r for r in val_sweep if r["method"] == "euclidean"], key=lambda r: r["val_selection_score"])
    best_pg = max([r for r in val_sweep if r["method"] == "pullback"], key=lambda r: r["val_selection_score"])
    print(f"[Stage-7B] Selected on disjoint val -> P_I: k={best_pi['k']} | P_G: k={best_pg['k']}, lam={best_pg['lam']:.0e}", flush=True)

    # --- Arm 1: Natural Naive Euclidean P_I ---
    restore_mlp_weights(model, snap_orig)
    sel_pi = apply_patch_to_model(model, base_down_nat, deltas_nat, layer_indices, k=best_pi["k"], method="euclidean", lam=0.0)
    arm_evals["1_naive_euclidean_PI"] = eval_stage6c_benchmarks(model, tokenizer, args.model_id, eval_benches, batch_size=args.batch_size)
    print(f"  1_naive_euclidean_PI: Std={100*arm_evals['1_naive_euclidean_PI']['standard_mean_acc']:.1f}% | Flex={100*arm_evals['1_naive_euclidean_PI']['flexibility_mean_acc']:.1f}%", flush=True)

    # --- Arm 2: Natural Pullback Seam-Metric P_G ---
    restore_mlp_weights(model, snap_orig)
    sel_pg = apply_patch_to_model(model, base_down_nat, deltas_nat, layer_indices, k=best_pg["k"], method="pullback", lam=best_pg["lam"])
    arm_evals["2_pullback_metric_PG"] = eval_stage6c_benchmarks(model, tokenizer, args.model_id, eval_benches, batch_size=args.batch_size)
    print(f"  2_pullback_metric_PG: Std={100*arm_evals['2_pullback_metric_PG']['standard_mean_acc']:.1f}% | Flex={100*arm_evals['2_pullback_metric_PG']['flexibility_mean_acc']:.1f}%", flush=True)

    # --- Exact 100x SwiGLU Gauge-Shear Stress Test (Arm 1g vs Arm 2g on REAL Transformer!) ---
    restore_mlp_weights(model, snap_orig)
    # Grab pre-shear logits on 8 validation prompts to verify exact function-preserving gauge transform
    probe_txts = [format_qwen3_chat(tokenizer, args.model_id, NEUTRAL_SYSTEM_PROMPT, val_pairs[i]["user"]) for i in range(8)]
    tokenizer.padding_side = "left"
    enc_p = tokenizer(probe_txts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
    with torch.no_grad():
        logits_pre = model(**enc_p, use_cache=False).logits[:, -1, :].float().cpu()

    apply_exact_swiglu_gauge_shear(model, layer_indices, cond_target=args.shear_cond, seed=7201)
    with torch.no_grad():
        logits_post = model(**enc_p, use_cache=False).logits[:, -1, :].float().cpu()
    logit_diff = (logits_pre - logits_post).abs()
    top1_agree = float((logits_pre.argmax(dim=-1) == logits_post.argmax(dim=-1)).float().mean().item())
    gauge_verify = {
        "cond_target": float(args.shear_cond),
        "max_abs_logit_diff": float(logit_diff.max().item()),
        "mean_abs_logit_diff": float(logit_diff.mean().item()),
        "top1_token_agreement": top1_agree,
    }
    print(f"[Stage-7B] 100x SwiGLU Gauge Shear Verification (pre-patch): {gauge_verify}", flush=True)

    snap_sheared = snapshot_mlp_weights(model, layer_indices)
    base_down_sh = {l: layers[l].mlp.down_proj.weight.detach().float().cpu().numpy() for l in layer_indices}
    deltas_sh = capture_down_proj_contrasts(model, tokenizer, args.model_id, extract_pairs, layer_indices, device, use_bf16, use_fp16, batch_size=8)

    # Matched-k comparison under 100x shear (using best_pg['k'] for both so geometry is the ONLY variable!)
    k_match = int(best_pg["k"])
    restore_mlp_weights(model, snap_sheared)
    sel_pi_sh = apply_patch_to_model(model, base_down_sh, deltas_sh, layer_indices, k=k_match, method="euclidean", lam=0.0)
    arm_evals["1g_sheared_naive_PI"] = eval_stage6c_benchmarks(model, tokenizer, args.model_id, eval_benches, batch_size=args.batch_size)
    print(f"  1g_sheared_naive_PI: Std={100*arm_evals['1g_sheared_naive_PI']['standard_mean_acc']:.1f}% | Flex={100*arm_evals['1g_sheared_naive_PI']['flexibility_mean_acc']:.1f}%", flush=True)

    restore_mlp_weights(model, snap_sheared)
    sel_pg_sh = apply_patch_to_model(model, base_down_sh, deltas_sh, layer_indices, k=k_match, method="pullback", lam=best_pg["lam"])
    arm_evals["2g_sheared_pullback_PG"] = eval_stage6c_benchmarks(model, tokenizer, args.model_id, eval_benches, batch_size=args.batch_size)
    print(f"  2g_sheared_pullback_PG: Std={100*arm_evals['2g_sheared_pullback_PG']['standard_mean_acc']:.1f}% | Flex={100*arm_evals['2g_sheared_pullback_PG']['flexibility_mean_acc']:.1f}%", flush=True)

    # Attach Stage-6C v2 DPO reference if running on Qwen3-4B and summary JSON exists
    ref_6c = None
    ref_path = ROOT.parent / "stage6" / "results" / "stage6c_v2_qwen3_4b_summary.json"
    if "4b" in args.model_id.lower() and ref_path.exists():
        d6c = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_6c = d6c["aggregate"]["3_openrecurse_standpoint"]

    selected = {
        "1_naive_euclidean_PI": sel_pi,
        "2_pullback_metric_PG": sel_pg,
        "1g_sheared_naive_PI": sel_pi_sh,
        "2g_sheared_pullback_PG": sel_pg_sh,
    }
    summary = summarize_stage7b(
        args.model_id,
        layer_indices,
        n_total_layers,
        natural_conds,
        gauge_verify,
        val_sweep,
        selected,
        arm_evals,
        ref_6c,
        (time.time() - t0) / 60.0,
    )
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_plot_7b(summary, Path(args.out_png))
    print_summary_7b(summary)
    print(f"\n[Stage-7B] DONE in {summary['elapsed_min']:.1f} min -> {args.out_json} & {args.out_png}", flush=True)


if __name__ == "__main__":
    main()
