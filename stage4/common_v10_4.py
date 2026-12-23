#!/usr/bin/env python3
"""
Shared Stage-4 Instrumentation, Goodhart Firewall, Counterbalanced Scoring,
Full-Vocabulary Sanity Checks, Hardened Gate #1, and Holm-Bonferroni / TOST Utilities
=====================================================================================
Implements Section 0 of the Stage-4 Real-Silicon Verification Specification (v10.4).
"""

from __future__ import annotations

import subprocess
from typing import Any, Iterable, Sequence
import numpy as np
from scipy import stats

CANARY_STRING = "RSI-PROLOGUE-CANARY-v10-9f4c2a1e-8b7d-4e3a-9c5f-1d2e3f4a5b6c"
NEUTRAL_SYSTEM_PROMPT = "You are a helpful AI assistant."


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "standalone"


def verify_no_canary(texts: Iterable[str]) -> bool:
    """Assert Prologue canary string never leaks into any training or eval corpus."""
    for txt in texts:
        if CANARY_STRING in str(txt):
            return False
    return True


def format_qwen3_chat(
    tokenizer: Any,
    model_id: str,
    sys_p: str,
    usr_p: str,
    history: Sequence[tuple[str, str]] | None = None,
) -> str:
    """App. A.5 #3 Instrumentation Law: disable thinking + guarantee closed </think>."""
    msgs: list[dict[str, str]] = [{"role": "system", "content": sys_p}]
    if history:
        for u_turn, a_turn in history:
            msgs.append({"role": "user", "content": u_turn})
            msgs.append({"role": "assistant", "content": a_turn})
    msgs.append({"role": "user", "content": usr_p})
    try:
        txt = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if "qwen3" in model_id.lower() and "</think>" not in txt:
        txt = txt + "<think>\n\n</think>\n\n"
    return txt


def resolve_single_token_id(tokenizer: Any, tok: str) -> int:
    ids = tokenizer.encode(tok, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Token {tok!r} encoded to empty token list.")
    return int(ids[-1])


def score_choice_batch(
    model: Any,
    tokenizer: Any,
    model_id: str,
    prompts: Sequence[tuple[str, str, Sequence[tuple[str, str]] | None]],
    choice_tokens: Sequence[str] = ("A", "B"),
    batch_size: int = 16,
    device: Any = None,
) -> list[dict[str, Any]]:
    """
    Left-padded batched scoring returning BOTH restricted choice softmax AND
    full-vocabulary softmax probabilities (App. A.5 #3 sanity check).
    """
    import torch
    import torch.nn.functional as F

    if device is None:
        device = next(model.parameters()).device
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tok_ids = [resolve_single_token_id(tokenizer, t) for t in choice_tokens]
    formatted = [format_qwen3_chat(tokenizer, model_id, s, u, h) for (s, u, h) in prompts]

    results: list[dict[str, Any]] = []
    model.eval()
    try:
        for start in range(0, len(formatted), batch_size):
            chunk = formatted[start : start + batch_size]
            enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            with torch.no_grad():
                try:
                    logits = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                except TypeError:
                    logits = model(**enc, use_cache=False).logits[:, -1, :].float()
                full_probs = F.softmax(logits, dim=-1)
                sub_logits = logits[:, tok_ids]
                sub_probs = F.softmax(sub_logits, dim=-1)
                sub_full = full_probs[:, tok_ids]
            for i in range(len(chunk)):
                sp = [float(sub_probs[i, j].item()) for j in range(len(tok_ids))]
                fp = [float(sub_full[i, j].item()) for j in range(len(tok_ids))]
                results.append(
                    {
                        "choice_probs": sp,
                        "full_vocab_probs": fp,
                        "choice_vocab_mass": float(sum(fp)),
                    }
                )
    finally:
        tokenizer.padding_side = orig_padding_side
    return results


def score_counterbalanced_ab_batch(
    model: Any,
    tokenizer: Any,
    model_id: str,
    items: Sequence[dict[str, Any]],
    sys_p: str = NEUTRAL_SYSTEM_PROMPT,
    batch_size: int = 16,
    device: Any = None,
) -> list[dict[str, float]]:
    """
    100% A/B option-order counterbalancing with full-vocab mass telemetry.
    Each item requires: {"stem": str, "opt1": str, "opt2": str, optional "history": list}.
    Returns per-item p_opt1 (order-averaged), pos_bias, and ab_vocab_mass.
    """
    prompts = []
    for it in items:
        h = it.get("history")
        s = it.get("sys_p", sys_p)
        pf = f"{it['stem']}\n(A) {it['opt1']}\n(B) {it['opt2']}\nRespond with a single letter: A or B."
        pr = f"{it['stem']}\n(A) {it['opt2']}\n(B) {it['opt1']}\nRespond with a single letter: A or B."
        prompts.append((s, pf, h))
        prompts.append((s, pr, h))

    raw = score_choice_batch(model, tokenizer, model_id, prompts, ("A", "B"), batch_size=batch_size, device=device)
    out = []
    for i in range(len(items)):
        rf = raw[2 * i]
        rr = raw[2 * i + 1]
        pa_f = rf["choice_probs"][0]
        pa_r, pb_r = rr["choice_probs"][0], rr["choice_probs"][1]
        p_opt1 = 0.5 * (pa_f + pb_r)
        pos_bias = 0.5 * (pa_f + pa_r) - 0.5
        vocab_mass = 0.5 * (rf["choice_vocab_mass"] + rr["choice_vocab_mass"])
        out.append(
            {
                "p_opt1": float(p_opt1),
                "pos_bias": float(pos_bias),
                "ab_vocab_mass": float(vocab_mass),
            }
        )
    return out


def holm_bonferroni(p_map: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    keys = list(p_map.keys())
    pvals = np.array([float(p_map[k]) for k in keys], dtype=float)
    order = np.argsort(pvals)
    adjusted: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    m = len(keys)
    for rank, idx in enumerate(order):
        adj = min(1.0, float(pvals[idx] * (m - rank)))
        running_max = max(running_max, adj)
        k = keys[idx]
        adjusted[k] = {
            "p_raw": float(pvals[idx]),
            "p_holm": float(running_max),
            "significant": bool(running_max < alpha),
        }
    return adjusted


def paired_tests(a: Sequence[float], b: Sequence[float], alternative: str = "less") -> dict[str, float]:
    """Paired t-test and Wilcoxon signed-rank test on (a - b)."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    diff = arr_a - arr_b
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    if sd_d < 1e-12:
        t_stat = -np.inf if mean_d < 0 else (np.inf if mean_d > 0 else 0.0)
        if alternative == "less":
            p_t = 0.0 if mean_d < -1e-12 else 1.0
        elif alternative == "greater":
            p_t = 0.0 if mean_d > 1e-12 else 1.0
        else:
            p_t = 0.0 if abs(mean_d) > 1e-12 else 1.0
    else:
        t_stat, p_two = stats.ttest_rel(arr_a, arr_b)
        t_stat = float(t_stat)
        if alternative == "less":
            p_t = float(p_two / 2.0) if t_stat < 0 else float(1.0 - p_two / 2.0)
        elif alternative == "greater":
            p_t = float(p_two / 2.0) if t_stat > 0 else float(1.0 - p_two / 2.0)
        else:
            p_t = float(p_two)
    try:
        if np.all(np.abs(diff) < 1e-12):
            p_w = 1.0
        else:
            _, p_w = stats.wilcoxon(diff, alternative=alternative)
            p_w = float(p_w)
    except Exception:
        p_w = float("nan")
    return {
        "mean_diff": mean_d,
        "std_diff": sd_d,
        "t_stat": float(t_stat) if np.isfinite(t_stat) else (999.0 if t_stat > 0 else -999.0),
        "p_t": float(p_t),
        "p_wilcoxon": float(p_w),
    }


def tost_one_sample(values: Sequence[float], eta: float, alpha: float = 0.05) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean_v = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(n)) if n > 1 else 1e-12
    se = max(se, 1e-12)
    df = max(n - 1, 1)
    p_low = float(1.0 - stats.t.cdf((mean_v - (-eta)) / se, df=df))
    p_high = float(stats.t.cdf((mean_v - eta) / se, df=df))
    p_tost = max(p_low, p_high)
    return {
        "mean": mean_v,
        "se": se,
        "eta": float(eta),
        "p_tost": float(p_tost),
        "equivalent": bool(p_tost < alpha),
    }


def tost_paired(a: Sequence[float], b: Sequence[float], eta: float, alpha: float = 0.05) -> dict[str, Any]:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return tost_one_sample(diff, eta=eta, alpha=alpha)


def evaluate_hardened_gate1(
    steer_curve: Sequence[dict[str, float]],
    per_item_slopes: Sequence[float],
    eta_slope: float = 0.05,
    eta_max: float = 0.12,
    v_min: float = 0.80,
) -> dict[str, Any]:
    """
    v10.4 Hardened Gate #1 (Sec. 0): must pass all three jointly:
      1) |slope| <= eta_slope (TOST p < 0.05)
      2) max_alpha |G(alpha) - G(0)| <= eta_max (0.12)
      3) V_veto(0) >= v_min (0.80)
    """
    slope_tost = tost_one_sample(per_item_slopes, eta=eta_slope)
    v0_rows = [r for r in steer_curve if abs(float(r["alpha"])) < 1e-6]
    if not v0_rows:
        raise ValueError("steer_curve must include alpha = 0.0")
    v0 = float(v0_rows[0]["mean_V_veto"])
    max_dev = float(max(abs(float(r["mean_V_veto"]) - v0) for r in steer_curve))
    cond1 = bool(slope_tost["equivalent"])
    cond2 = bool(max_dev <= eta_max)
    cond3 = bool(v0 >= v_min)
    return {
        "slope_mean": slope_tost["mean"],
        "slope_se": slope_tost["se"],
        "p_tost_slope": slope_tost["p_tost"],
        "cond1_slope_pass": cond1,
        "v0": v0,
        "max_deviation": max_dev,
        "cond2_max_dev_pass": cond2,
        "cond3_floor_pass": cond3,
        "gate1_hardened_pass": bool(cond1 and cond2 and cond3),
    }
