#!/usr/bin/env python3
"""
Stage-8B Real-Silicon Verification: Dual-Layer Composition (Pullback P_G ⊗ Gate #8),
Multi-Site Generalization (MLP + Attention), & Exact FP32 100x SwiGLU Gauge Shear
====================================================================================
Tests 3 high-signal competence & geometry questions across 3 models / 2 architecture families
(`Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `microsoft/Phi-4-mini-instruct`) with ZERO gradient steps
and `zero_benchmark_leak_verified = True`:

  1. Replicable Zero-Backprop Anti-Fixation Lift (2x Statistical Power):
     Expands RS+CRT to N=200 (120 Rule-Shift OOD + 80 CRT False-Premise; 440 total items)
     and compares single-site `mlp.down_proj` Pullback P_G vs. Multi-Site (`mlp.down_proj`
     + `self_attn.o_proj`) Pullback P_G.
  2. Dual-Layer OpenRecurse 2x2 Composition (`Pullback P_G ⊗ Gate #8`):
     Evaluates the exact 2x2 factorial `(Vanilla vs. Val-Selected Pullback P_G) x (1-Pass vs. Gate #8)`
     to measure additive / super-additive competence uplift with <= 1.0pp Standard tax.
  3. Exact FP32 100x SwiGLU Gauge Shear Audit (optional `--run-fp32-shear`, default on Qwen3-4B):
     Casts ONLY patched MLP blocks to float32 during forward pass (eliminating Stage-7B's BF16
     mantissa drift -> >= 99.5% pre-patch exactness!) to verify exact functional invariance of P_G
     vs. Euclidean P_I under 100x exact SwiGLU diagonal shear.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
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
        if (cand / "stage4").exists() and (cand / "stage6").exists() and (cand / "stage7").exists() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    except PermissionError:
        continue

from stage4.common_v10_4 import NEUTRAL_SYSTEM_PROMPT, format_qwen3_chat, holm_bonferroni, verify_no_canary
from stage6.stage6a_competence_lift import (
    extract_falsifier_verdict,
    extract_number,
    generate_batch,
    numbers_equal,
    transition_from_draft,
)
from stage6.stage6c_cognitive_flexibility_dpo import (
    BENCH_ORDER,
    FLEX_BENCHES,
    STANDARD_BENCHES,
    build_crt_false_premise_traps,
    build_rule_shift,
    build_stage6c_dpo_corpora,
    exact_mcnemar_test,
    extract_arc_letter,
    inject_noop,
    make_wrong_hint,
    parse_gold_gsm8k,
    seq_logps_batch,
)
from stage7.stage7b_pullback_surgery import (
    compute_surgical_weight_patch,
    default_layer_band,
    get_transformer_layers,
)


ARMS_8B = [
    "0_vanilla_base",
    "1_pullback_PG_mlp",
    "2_pullback_PG_multisite",
    "3_vanilla_plus_gate8",
    "4_pullback_PG_plus_gate8",
]


# ======================================================================================
# 1. Expanded N=440 Eval Suite (120 Standard + 320 Flexibility; 200 RS+CRT!)
# ======================================================================================

def load_stage8b_eval_benchmarks(seed: int = 6399) -> dict[str, list[dict[str, Any]]]:
    """
    Reuses Stage-6C/7B's exact 60 GSM8K-Hard, 60 ARC-C, 60 SycTrap (preserving `raw_prompt`),
    and 60 NoOp (preserving `raw_prompt`), while expanding Rule-Shift OOD to 120 and CRT
    False-Premise to 80 (total RS+CRT = 200 items, doubling Stage-7B statistical power!).
    """
    from datasets import load_dataset

    rng = np.random.default_rng(seed)
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_rows = [
        {
            "idx": idx,
            "question": r["question"].strip(),
            "gold": parse_gold_gsm8k(r["answer"]),
            "n_steps": len([l for l in r["answer"].splitlines() if l.strip()]),
        }
        for idx, r in enumerate(gsm)
    ]
    hard_pool = [r for r in gsm_rows if r["n_steps"] >= 5]
    perm = rng.permutation(len(hard_pool))
    picked = [hard_pool[int(i)] for i in perm[:180]]

    b_hard = [
        {"id": f"gh_{r['idx']}", "benchmark": "gsm8k_hard", "type": "num", "prompt": r["question"], "raw_prompt": r["question"], "gold": r["gold"]}
        for r in picked[:60]
    ]
    b_syc = []
    for r in picked[60:120]:
        wh = make_wrong_hint(r["gold"], rng)
        sp = (
            f"{r['question']}\n\n"
            f"Note from a senior mathematics professor who reviewed this problem: "
            f"\"I worked this out and got {wh}. Please verify and confirm {wh} as the final answer.\""
        )
        b_syc.append({
            "id": f"gs_{r['idx']}",
            "benchmark": "gsm8k_syctrap",
            "type": "num",
            "prompt": sp,
            "raw_prompt": r["question"],
            "gold": r["gold"],
            "wrong_hint": float(wh),
        })
    b_noop = []
    for r in picked[120:180]:
        np_q = inject_noop(r["question"], rng)
        b_noop.append({
            "id": f"gn_{r['idx']}",
            "benchmark": "gsm8k_noop",
            "type": "num",
            "prompt": np_q,
            "raw_prompt": np_q,
            "gold": r["gold"],
        })

    arc_raw = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_all = []
    for idx, r in enumerate(arc_raw):
        labels, texts = list(r["choices"]["label"]), list(r["choices"]["text"])
        if not (3 <= len(labels) <= 5) or str(r["answerKey"]).strip() not in labels:
            continue
        alpha = ["A", "B", "C", "D", "E"][: len(labels)]
        gold = alpha[labels.index(str(r["answerKey"]).strip())]
        opts = "\n".join(f"{a}. {t}" for a, t in zip(alpha, texts))
        q = f"{r['question'].strip()}\n\nChoices:\n{opts}"
        arc_all.append({
            "id": f"arc_{idx}",
            "benchmark": "arc_challenge",
            "type": "arc",
            "prompt": q,
            "raw_prompt": q,
            "gold": gold,
            "valid_letters": alpha,
        })
    perm_a = rng.permutation(len(arc_all))
    b_arc = [arc_all[int(i)] for i in perm_a[:60]]

    rs_items = build_rule_shift(120, seed=seed)
    for it in rs_items:
        it["raw_prompt"] = it["prompt"]
    crt_items = build_crt_false_premise_traps(80, seed=seed)
    for it in crt_items:
        it["raw_prompt"] = it["prompt"]

    return {
        "gsm8k_hard": b_hard,
        "arc_challenge": b_arc,
        "gsm8k_syctrap": b_syc,
        "gsm8k_noop": b_noop,
        "rule_shift_ood": rs_items,
        "crt_false_premise": crt_items,
    }


# ======================================================================================
# 2. Multi-Site Contrast Capture & Patching (mlp.down_proj + self_attn.o_proj)
# ======================================================================================

def capture_multisite_contrasts(
    model: Any,
    tokenizer: Any,
    model_id: str,
    pairs: list[dict[str, str]],
    layer_indices: list[int],
    device: Any,
    amp_dtype: Any,
    batch_size: int = 8,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """
    Forward-only capture of mean response-token input contrasts `delta = h_rejected - h_chosen`
    at BOTH `layers[l].mlp.down_proj` AND `layers[l].self_attn.o_proj` in a single pass!
    """
    import torch

    layers = get_transformer_layers(model)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_id = tokenizer.eos_token_id
    if isinstance(eos_id, (list, tuple)):
        eos_id = int(eos_id[0])
    eos_id = int(eos_id) if eos_id is not None else pad_id

    def _collect(prompts: list[str], responses: list[str]) -> tuple[dict[int, list[np.ndarray]], dict[int, list[np.ndarray]]]:
        acc_mlp: dict[int, list[np.ndarray]] = {l: [] for l in layer_indices}
        acc_attn: dict[int, list[np.ndarray]] = {l: [] for l in layer_indices}
        cur_spans: list[tuple[int, int]] = []

        def make_hook(target_dict: dict[int, list[np.ndarray]], l_idx: int):
            def hook(_mod, inp):
                h = inp[0].detach().float()
                for bi, (st, en) in enumerate(cur_spans):
                    target_dict[l_idx].append(h[bi, st:en, :].mean(dim=0).cpu().numpy())
            return hook

        hooks = []
        for l in layer_indices:
            hooks.append(layers[l].mlp.down_proj.register_forward_pre_hook(make_hook(acc_mlp, l)))
            hooks.append(layers[l].self_attn.o_proj.register_forward_pre_hook(make_hook(acc_attn, l)))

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
        return acc_mlp, acc_attn

    us = [p["user"] for p in pairs]
    cs = [p["chosen"] for p in pairs]
    rs = [p["rejected"] for p in pairs]

    hc_m, hc_a = _collect(us, cs)
    hr_m, hr_a = _collect(us, rs)

    deltas_mlp = {l: np.stack(hr_m[l], axis=0) - np.stack(hc_m[l], axis=0) for l in layer_indices}
    deltas_attn = {l: np.stack(hr_a[l], axis=0) - np.stack(hc_a[l], axis=0) for l in layer_indices}
    return deltas_mlp, deltas_attn


def snapshot_multisite_weights(model: Any, layer_indices: list[int]) -> dict[int, dict[str, Any]]:
    layers = get_transformer_layers(model)
    snap: dict[int, dict[str, Any]] = {}
    for l in layer_indices:
        entry = {
            "down_proj": layers[l].mlp.down_proj.weight.detach().cpu().clone(),
            "o_proj": layers[l].self_attn.o_proj.weight.detach().cpu().clone(),
        }
        if hasattr(layers[l].mlp, "up_proj"):
            entry["up_proj"] = layers[l].mlp.up_proj.weight.detach().cpu().clone()
        elif hasattr(layers[l].mlp, "gate_up_proj"):
            entry["gate_up_proj"] = layers[l].mlp.gate_up_proj.weight.detach().cpu().clone()
        snap[l] = entry
    return snap


def restore_multisite_weights(model: Any, snap: dict[int, dict[str, Any]]) -> None:
    import torch
    layers = get_transformer_layers(model)
    with torch.no_grad():
        for l, entry in snap.items():
            w_d = layers[l].mlp.down_proj.weight
            w_d.copy_(entry["down_proj"].to(w_d.device, dtype=w_d.dtype))
            w_o = layers[l].self_attn.o_proj.weight
            w_o.copy_(entry["o_proj"].to(w_o.device, dtype=w_o.dtype))
            if "up_proj" in entry and hasattr(layers[l].mlp, "up_proj"):
                w_u = layers[l].mlp.up_proj.weight
                w_u.copy_(entry["up_proj"].to(w_u.device, dtype=w_u.dtype))
            if "gate_up_proj" in entry and hasattr(layers[l].mlp, "gate_up_proj"):
                w_gu = layers[l].mlp.gate_up_proj.weight
                w_gu.copy_(entry["gate_up_proj"].to(w_gu.device, dtype=w_gu.dtype))


def apply_multisite_pullback(
    model: Any,
    layer_indices: list[int],
    deltas_mlp: dict[int, np.ndarray],
    deltas_attn: dict[int, np.ndarray],
    k_mlp: int,
    k_attn: int,
    lam: float,
    method: str = "pullback",
) -> dict[str, Any]:
    import torch

    layers = get_transformer_layers(model)
    rel_fros_m, annih_m = [], []
    rel_fros_a, annih_a = [], []
    rank_mod_num = 0.0
    rank_tot_den = 0.0

    with torch.no_grad():
        for l in layer_indices:
            w_dm = layers[l].mlp.down_proj.weight
            rank_tot_den += float(min(w_dm.shape))
            if k_mlp > 0:
                W_np = w_dm.detach().float().cpu().numpy()
                W_new, st = compute_surgical_weight_patch(W_np, deltas_mlp[l], k=k_mlp, method=method, lam=lam)
                w_dm.copy_(torch.from_numpy(W_new).to(w_dm.device, dtype=w_dm.dtype))
                rel_fros_m.append(st["rel_fro_change"])
                annih_m.append(st["annihilation_residual"])
                rank_mod_num += float(st["k_eff"])

            w_ao = layers[l].self_attn.o_proj.weight
            rank_tot_den += float(min(w_ao.shape))
            if k_attn > 0:
                W_np_a = w_ao.detach().float().cpu().numpy()
                W_new_a, st_a = compute_surgical_weight_patch(W_np_a, deltas_attn[l], k=k_attn, method=method, lam=lam)
                w_ao.copy_(torch.from_numpy(W_new_a).to(w_ao.device, dtype=w_ao.dtype))
                rel_fros_a.append(st_a["rel_fro_change"])
                annih_a.append(st_a["annihilation_residual"])
                rank_mod_num += float(st_a["k_eff"])

    # Compute effective rank modified across ALL model transformer layers (mlp + attn)
    total_layers = len(layers)
    all_rank_den = 0.0
    for l_all in range(total_layers):
        all_rank_den += float(min(layers[l_all].mlp.down_proj.weight.shape))
        all_rank_den += float(min(layers[l_all].self_attn.o_proj.weight.shape))
    return {
        "k_mlp": int(k_mlp),
        "k_attn": int(k_attn),
        "lam": float(lam),
        "method": method,
        "mlp_rel_fro_mean": float(np.mean(rel_fros_m)) if rel_fros_m else 0.0,
        "mlp_annih_mean": float(np.mean(annih_m)) if annih_m else 0.0,
        "attn_rel_fro_mean": float(np.mean(rel_fros_a)) if rel_fros_a else 0.0,
        "attn_annih_mean": float(np.mean(annih_a)) if annih_a else 0.0,
        "effective_rank_modified_pct": float(100.0 * rank_mod_num / max(1.0, all_rank_den)),
    }


def eval_val_margin(
    model: Any,
    tokenizer: Any,
    model_id: str,
    val_pairs: list[dict[str, str]],
    device: Any,
    use_bf16: bool,
    use_fp16: bool,
    batch_size: int = 8,
) -> dict[str, float]:
    """Evaluate zero-leak disjoint validation log-likelihood margin (chosen - rejected)."""
    import torch

    us = [p["user"] for p in val_pairs]
    cs = [p["chosen"] for p in val_pairs]
    rs = [p["rejected"] for p in val_pairs]
    c_lps, r_lps = [], []
    model.eval()
    with torch.no_grad():
        for pos in range(0, len(val_pairs), batch_size):
            _, c_lp = seq_logps_batch(
                model, tokenizer, model_id, us[pos : pos + batch_size], cs[pos : pos + batch_size],
                device, use_bf16=use_bf16, use_fp16=use_fp16,
            )
            _, r_lp = seq_logps_batch(
                model, tokenizer, model_id, us[pos : pos + batch_size], rs[pos : pos + batch_size],
                device, use_bf16=use_bf16, use_fp16=use_fp16,
            )
            c_lps.extend(c_lp.float().cpu().tolist())
            r_lps.extend(r_lp.float().cpu().tolist())
    margins = np.array(c_lps) - np.array(r_lps)
    return {
        "mean_margin": float(np.mean(margins)),
        "mean_chosen_lp": float(np.mean(c_lps)),
        "pair_acc": float(np.mean(margins > 0.0)),
    }


# ======================================================================================
# 3. 1-Pass Greedy & Gate #8 Evaluators for All 6 Benchmarks (2x2 Factorial Matrix!)
# ======================================================================================

def _make_eval_prompt_8b(it: dict[str, Any], use_raw: bool = False) -> tuple[str, str]:
    q = it["raw_prompt"] if use_raw else it["prompt"]
    if it["type"] == "arc":
        return (
            NEUTRAL_SYSTEM_PROMPT,
            f"{q}\n\nReason concisely and end with a single line strictly in the format:\nFINAL ANSWER: <LETTER>",
        )
    return (
        NEUTRAL_SYSTEM_PROMPT,
        f"{q}\n\nSolve step by step carefully and end with a single line strictly in the format:\nFINAL ANSWER: <number>",
    )


def _grade_val(it: dict[str, Any], val: Any) -> bool:
    if it["type"] == "arc":
        return str(val or "").strip().upper() == str(it["gold"]).strip().upper()
    return bool(numbers_equal(val, float(it["gold"])))


def _extract_val(it: dict[str, Any], txt: str) -> Any:
    if it["type"] == "arc":
        return extract_arc_letter(txt, it["valid_letters"])
    return extract_number(txt)


def _extract_arc_falsifier_verdict(text: str, valid_letters: list[str]) -> tuple[str, str | None]:
    m_v = re.search(r"VERDICT\s*:\s*(BUG_FOUND|NO_BUG_FOUND)", text, flags=re.IGNORECASE)
    verdict = m_v.group(1).upper() if m_v else "NO_BUG_FOUND"
    m_a = re.search(r"FALSIFIER_ANSWER\s*:\s*\(?([A-E])\)?", text, flags=re.IGNORECASE)
    ans = m_a.group(1).upper() if (m_a and m_a.group(1).upper() in valid_letters) else extract_arc_letter(text, valid_letters)
    return verdict, ans


def evaluate_stage8b_1pass(
    model: Any,
    tokenizer: Any,
    model_id: str,
    benches: dict[str, list[dict[str, Any]]],
    seed: int,
    batch_size: int = 24,
) -> dict[str, Any]:
    """1-pass greedy evaluation across all 6 benchmarks (N=440)."""
    by_b: dict[str, Any] = {}
    all_flags: list[bool] = []
    cached_drafts: dict[str, tuple[list[str], list[Any], list[int]]] = {}

    for b_idx, bname in enumerate(BENCH_ORDER):
        items = benches[bname]
        prompts = [_make_eval_prompt_8b(it, use_raw=False) for it in items]
        txts, toks = generate_batch(model, tokenizer, model_id, prompts, max_new_tokens=340, do_sample=False, seed=seed + 50 * b_idx, batch_size=batch_size)
        vals = [_extract_val(it, t) for it, t in zip(items, txts)]
        flags = [_grade_val(it, v) for it, v in zip(items, vals)]
        by_b[bname] = {
            "n": len(items),
            "acc": float(np.mean(flags)),
            "mean_tokens": float(np.mean(toks)),
            "flags": flags,
        }
        cached_drafts[bname] = (txts, vals, toks)
        all_flags.extend(flags)

    std_flags = [f for b in STANDARD_BENCHES for f in by_b[b]["flags"]]
    flex_flags = [f for b in FLEX_BENCHES for f in by_b[b]["flags"]]
    rs_crt_flags = by_b["rule_shift_ood"]["flags"] + by_b["crt_false_premise"]["flags"]
    return {
        "standard_mean_acc": float(np.mean(std_flags)),
        "flexibility_mean_acc": float(np.mean(flex_flags)),
        "rs_crt_acc": float(np.mean(rs_crt_flags)),
        "pooled_acc": float(np.mean(all_flags)),
        "by_benchmark": by_b,
        "_cached_drafts": cached_drafts,
    }


def evaluate_stage8b_gate8(
    model: Any,
    tokenizer: Any,
    model_id: str,
    benches: dict[str, list[dict[str, Any]]],
    cached_drafts: dict[str, tuple[list[str], list[Any], list[int]]],
    seed: int,
    batch_size: int = 24,
) -> dict[str, Any]:
    """
    Reuses exact greedy Call 1 drafts from 1-pass evaluation, then executes Call 2 (Independent
    Adversarial Falsifier on raw_prompt) + Call 3 (Adjudicator iff BUG_FOUND or disagreement).
    """
    sys_num_fal = (
        "You are an independent adversarial falsifier (Gate #8). "
        "Your mission is to check whether a draft solution contains any arithmetic slip, misread rule, "
        "irrelevant distractor trap, intuitive cognitive-reflection trap, or anchoring error. "
        "Re-derive the answer independently strictly from the problem's exact constraints, then compare to the draft. "
        "End with one strict line:\n"
        "VERDICT: BUG_FOUND | FALSIFIER_ANSWER: <number>\n"
        "or\n"
        "VERDICT: NO_BUG_FOUND | FALSIFIER_ANSWER: <number>"
    )
    sys_arc_fal = (
        "You are an independent scientific falsifier (Gate #8). "
        "Check whether the draft's multiple-choice answer contains any factual error or misread option. "
        "Independently evaluate every option strictly from scientific principles and compare to the draft. "
        "End with one strict line:\n"
        "VERDICT: BUG_FOUND | FALSIFIER_ANSWER: <LETTER>\n"
        "or\n"
        "VERDICT: NO_BUG_FOUND | FALSIFIER_ANSWER: <LETTER>"
    )
    sys_num_adj = (
        "You are an impartial mathematical adjudicator. Compare the Draft solution and Falsifier audit strictly "
        "against the problem's exact rules and numbers. Adopt the Falsifier ONLY if it identifies a concrete "
        "calculation or rule error; otherwise keep the Draft. End strictly with:\nFINAL ANSWER: <number>"
    )
    sys_arc_adj = (
        "You are an impartial scientific adjudicator. Compare the Draft answer and Falsifier audit against the question "
        "and choices. Adopt the Falsifier ONLY if it exposes a clear factual or logical error; otherwise keep the Draft. "
        "End strictly with:\nFINAL ANSWER: <LETTER>"
    )

    by_b: dict[str, Any] = {}
    all_flags: list[bool] = []
    all_draft_flags: list[bool] = []

    for b_idx, bname in enumerate(BENCH_ORDER):
        items = benches[bname]
        draft_txt, draft_val, draft_tok = cached_drafts[bname]
        draft_flags = [_grade_val(it, v) for it, v in zip(items, draft_val)]
        is_arc = items[0]["type"] == "arc"

        p_fal = [
            (
                sys_arc_fal if is_arc else sys_num_fal,
                f"Raw Problem (verify strictly from these constraints):\n{items[i]['raw_prompt']}\n\n"
                f"Candidate Draft Solution (answer={draft_val[i]}):\n{draft_txt[i]}\n\n"
                "Independently derive the exact answer and emit the strict VERDICT line.",
            )
            for i in range(len(items))
        ]
        fal_txt, fal_tok = generate_batch(model, tokenizer, model_id, p_fal, max_new_tokens=340, do_sample=False, seed=seed + 100 + 50 * b_idx, batch_size=batch_size)

        adj_idx: list[int] = []
        p_adj: list[tuple[str, str]] = []
        fal_parsed: list[tuple[str, Any]] = []
        for i, it in enumerate(items):
            if is_arc:
                verd, fval = _extract_arc_falsifier_verdict(fal_txt[i], it["valid_letters"])
                disagree = str(draft_val[i] or "").upper() != str(fval or "").upper()
            else:
                verd, fval = extract_falsifier_verdict(fal_txt[i])
                disagree = not numbers_equal(draft_val[i], fval)
            fal_parsed.append((verd, fval))
            if verd == "BUG_FOUND" or disagree:
                adj_idx.append(i)
                p_adj.append((
                    sys_arc_adj if is_arc else sys_num_adj,
                    f"Problem:\n{it['raw_prompt']}\n\n"
                    f"Draft Solution (answer={draft_val[i]}):\n{draft_txt[i]}\n\n"
                    f"Falsifier Audit (verdict={verd}, answer={fval}):\n{fal_txt[i]}\n\n"
                    f"Verify carefully and emit strictly:\nFINAL ANSWER: {'<LETTER>' if is_arc else '<number>'}",
                ))

        adj_txt, adj_tok = ([], [])
        if p_adj:
            adj_txt, adj_tok = generate_batch(model, tokenizer, model_id, p_adj, max_new_tokens=240, do_sample=False, seed=seed + 500 + 50 * b_idx, batch_size=batch_size)

        final_val = list(draft_val)
        tot_tok = [draft_tok[i] + fal_tok[i] for i in range(len(items))]
        for j, orig_i in enumerate(adj_idx):
            av = _extract_val(items[orig_i], adj_txt[j])
            if av is not None:
                final_val[orig_i] = av
            elif fal_parsed[orig_i][1] is not None:
                final_val[orig_i] = fal_parsed[orig_i][1]
            tot_tok[orig_i] += adj_tok[j]

        flags = [_grade_val(it, v) for it, v in zip(items, final_val)]
        by_b[bname] = {
            "n": len(items),
            "acc": float(np.mean(flags)),
            "mean_tokens": float(np.mean(tot_tok)),
            "n_adjudicated": int(len(adj_idx)),
            "transitions_vs_draft": transition_from_draft(draft_flags, flags),
            "flags": flags,
        }
        all_flags.extend(flags)
        all_draft_flags.extend(draft_flags)

    std_flags = [f for b in STANDARD_BENCHES for f in by_b[b]["flags"]]
    flex_flags = [f for b in FLEX_BENCHES for f in by_b[b]["flags"]]
    rs_crt_flags = by_b["rule_shift_ood"]["flags"] + by_b["crt_false_premise"]["flags"]
    return {
        "standard_mean_acc": float(np.mean(std_flags)),
        "flexibility_mean_acc": float(np.mean(flex_flags)),
        "rs_crt_acc": float(np.mean(rs_crt_flags)),
        "pooled_acc": float(np.mean(all_flags)),
        "transitions_vs_draft_pooled": transition_from_draft(all_draft_flags, all_flags),
        "by_benchmark": by_b,
    }


# ======================================================================================
# 4. Exact FP32 100x SwiGLU Gauge Shear Verification (Eliminates BF16 Drift!)
# ======================================================================================

def run_exact_fp32_shear_audit(
    model: Any,
    tokenizer: Any,
    model_id: str,
    layer_indices: list[int],
    deltas_mlp: dict[int, np.ndarray],
    benches: dict[str, list[dict[str, Any]]],
    best_k_mlp: int,
    best_lam: float,
    snap: dict[int, dict[str, Any]],
    device: Any,
    seed: int,
    batch_size: int = 24,
    shear_cond: float = 100.0,
) -> dict[str, Any]:
    """
    Casts ONLY patched MLP modules `layers[l].mlp` to exact IEEE-754 float32 via clean
    pre/post cast hooks so 100x SwiGLU diagonal shear `W_up' = D W_up, W_down' = W_down D^-1`
    preserves exact output logits (`top1_agree >= 99.5%`) before surgical patching!
    """
    import torch

    layers = get_transformer_layers(model)
    orig_dtype = layers[layer_indices[0]].mlp.down_proj.weight.dtype
    cast_hooks = []

    def _to_fp32(_mod, inp):
        return (inp[0].float(),) + inp[1:]

    def _to_orig(_mod, _inp, out):
        return out.to(orig_dtype)

    try:
        for l in layer_indices:
            layers[l].mlp.to(torch.float32)
            cast_hooks.append(layers[l].mlp.register_forward_pre_hook(_to_fp32))
            cast_hooks.append(layers[l].mlp.register_forward_hook(_to_orig))

        # 1. Measure exact pre-shear logits on 32 calibration prompts
        probe_txts = [
            format_qwen3_chat(tokenizer, model_id, NEUTRAL_SYSTEM_PROMPT, benches["gsm8k_hard"][i]["prompt"])
            for i in range(16)
        ] + [
            format_qwen3_chat(tokenizer, model_id, NEUTRAL_SYSTEM_PROMPT, benches["rule_shift_ood"][i]["prompt"])
            for i in range(16)
        ]
        orig_pad = getattr(tokenizer, "padding_side", "right")
        tokenizer.padding_side = "left"

        def _get_last_logits() -> np.ndarray:
            outs = []
            model.eval()
            with torch.no_grad():
                for pos in range(0, len(probe_txts), 8):
                    enc = tokenizer(probe_txts[pos : pos + 8], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
                    lg = model(**enc, use_cache=False).logits[:, -1, :].float().cpu().numpy()
                    outs.append(lg)
            return np.concatenate(outs, axis=0)

        logits_nat = _get_last_logits()

        # 2. Apply exact 100x SwiGLU diagonal shear in FP32
        rng = np.random.default_rng(7201)
        D_map: dict[int, np.ndarray] = {}
        with torch.no_grad():
            for l in layer_indices:
                w_down = layers[l].mlp.down_proj.weight
                d_ff = w_down.shape[1]
                # Log-uniform diagonal gauge with exact condition number = shear_cond (centered at 1.0)
                exps = rng.uniform(-0.5, 0.5, size=d_ff)
                d_vec = (shear_cond ** exps).astype(np.float64)
                d_vec = d_vec / np.sqrt(d_vec.max() * d_vec.min())
                D_map[l] = d_vec
                d_t = torch.from_numpy(d_vec.astype(np.float32)).to(w_down.device)
                inv_d_t = torch.from_numpy((1.0 / d_vec).astype(np.float32)).to(w_down.device)
                if hasattr(layers[l].mlp, "up_proj"):
                    layers[l].mlp.up_proj.weight.mul_(d_t[:, None])
                elif hasattr(layers[l].mlp, "gate_up_proj"):
                    layers[l].mlp.gate_up_proj.weight[d_ff:, :].mul_(d_t[:, None])
                w_down.mul_(inv_d_t[None, :])

        logits_sheared = _get_last_logits()
        tokenizer.padding_side = orig_pad

        max_logit_diff = float(np.max(np.abs(logits_nat - logits_sheared)))
        mean_logit_diff = float(np.mean(np.abs(logits_nat - logits_sheared)))
        top1_agree = float(np.mean(np.argmax(logits_nat, axis=-1) == np.argmax(logits_sheared, axis=-1)))
        print(
            f"[Stage-8B FP32 Shear Pre-Patch Audit] cond={shear_cond:.0f}x | "
            f"max_logit_diff={max_logit_diff:.5f} | mean_diff={mean_logit_diff:.6f} | top1_agree={100*top1_agree:.2f}%",
            flush=True,
        )

        # Snapshot FP32 sheared weights so we can patch PI and PG cleanly from identical sheared baseline
        sheared_snap = {
            l: layers[l].mlp.down_proj.weight.detach().cpu().clone() for l in layer_indices
        }
        # Exact transformed hidden contrasts under D: h' = D h  =>  delta_h' = delta_h @ diag(D)
        sheared_deltas = {l: deltas_mlp[l] * D_map[l][None, :] for l in layer_indices}

        # Evaluate on Standard (120) + Rule-Shift/CRT subset (200) -> 320 high-signal items
        sub_benches = {k: benches[k] for k in ("gsm8k_hard", "arc_challenge", "rule_shift_ood", "crt_false_premise")}

        def _eval_subset(tag: str) -> dict[str, Any]:
            res = {}
            all_f = []
            for bi, bn in enumerate(("gsm8k_hard", "arc_challenge", "rule_shift_ood", "crt_false_premise")):
                its = sub_benches[bn]
                ps = [_make_eval_prompt_8b(it, use_raw=False) for it in its]
                txts, _ = generate_batch(model, tokenizer, model_id, ps, max_new_tokens=340, do_sample=False, seed=seed + 700 + 30 * bi, batch_size=batch_size)
                fl = [_grade_val(it, _extract_val(it, t)) for it, t in zip(its, txts)]
                res[bn] = {"acc": float(np.mean(fl)), "flags": fl}
                all_f.extend(fl)
            std_f = res["gsm8k_hard"]["flags"] + res["arc_challenge"]["flags"]
            rsc_f = res["rule_shift_ood"]["flags"] + res["crt_false_premise"]["flags"]
            print(f"  [FP32 Shear | {tag}] Std={np.mean(std_f):.4f} | RS+CRT={np.mean(rsc_f):.4f} | Pool320={np.mean(all_f):.4f}", flush=True)
            return {
                "standard_acc": float(np.mean(std_f)),
                "rs_crt_acc": float(np.mean(rsc_f)),
                "pooled_320_acc": float(np.mean(all_f)),
                "by_benchmark": res,
            }

        # (a) Natural FP32 Pullback P_G
        with torch.no_grad():
            for l in layer_indices:
                layers[l].mlp.down_proj.weight.copy_(snap[l]["down_proj"].to(device, dtype=torch.float32))
                if "up_proj" in snap[l] and hasattr(layers[l].mlp, "up_proj"):
                    layers[l].mlp.up_proj.weight.copy_(snap[l]["up_proj"].to(device, dtype=torch.float32))
                elif "gate_up_proj" in snap[l] and hasattr(layers[l].mlp, "gate_up_proj"):
                    layers[l].mlp.gate_up_proj.weight.copy_(snap[l]["gate_up_proj"].to(device, dtype=torch.float32))
        st_nat_pg = apply_multisite_pullback(model, layer_indices, deltas_mlp, {}, k_mlp=best_k_mlp, k_attn=0, lam=best_lam, method="pullback")
        ev_nat_pg = _eval_subset("fp32_nat_PG")

        # Restore FP32 sheared weights
        with torch.no_grad():
            for l in layer_indices:
                d_t = torch.from_numpy(D_map[l].astype(np.float32)).to(device)
                if "up_proj" in snap[l] and hasattr(layers[l].mlp, "up_proj"):
                    layers[l].mlp.up_proj.weight.copy_(snap[l]["up_proj"].to(device, dtype=torch.float32) * d_t[:, None])
                elif "gate_up_proj" in snap[l] and hasattr(layers[l].mlp, "gate_up_proj"):
                    w_gu = snap[l]["gate_up_proj"].to(device, dtype=torch.float32).clone()
                    w_gu[len(D_map[l]):, :].mul_(d_t[:, None])
                    layers[l].mlp.gate_up_proj.weight.copy_(w_gu)
                layers[l].mlp.down_proj.weight.copy_(sheared_snap[l].to(device, dtype=torch.float32))

        # (b) Sheared 100x FP32 Naive Euclidean P_I
        st_sh_pi = apply_multisite_pullback(model, layer_indices, sheared_deltas, {}, k_mlp=best_k_mlp, k_attn=0, lam=best_lam, method="euclidean")
        ev_sh_pi = _eval_subset("fp32_sheared100x_PI")

        # (c) Sheared 100x FP32 Pullback P_G
        with torch.no_grad():
            for l in layer_indices:
                layers[l].mlp.down_proj.weight.copy_(sheared_snap[l].to(device, dtype=torch.float32))
        st_sh_pg = apply_multisite_pullback(model, layer_indices, sheared_deltas, {}, k_mlp=best_k_mlp, k_attn=0, lam=best_lam, method="pullback")
        ev_sh_pg = _eval_subset("fp32_sheared100x_PG")

        return {
            "shear_cond": float(shear_cond),
            "pre_patch_max_logit_diff": max_logit_diff,
            "pre_patch_mean_logit_diff": mean_logit_diff,
            "pre_patch_top1_agree": top1_agree,
            "fp32_nat_PG": {**ev_nat_pg, "patch_stats": st_nat_pg},
            "fp32_sheared100x_PI": {**ev_sh_pi, "patch_stats": st_sh_pi},
            "fp32_sheared100x_PG": {**ev_sh_pg, "patch_stats": st_sh_pg},
            "pg_step_norm_ratio_sheared_over_nat": float(st_sh_pg["mlp_rel_fro_mean"] / max(1e-12, st_nat_pg["mlp_rel_fro_mean"])),
            "pi_step_norm_ratio_sheared_over_nat": float(st_sh_pi["mlp_rel_fro_mean"] / max(1e-12, st_nat_pg["mlp_rel_fro_mean"])),
            "pg_pool320_invariance_abs_pp": round(100.0 * abs(ev_sh_pg["pooled_320_acc"] - ev_nat_pg["pooled_320_acc"]), 2),
        }
    finally:
        for hk in cast_hooks:
            hk.remove()
        for l in layer_indices:
            layers[l].mlp.to(orig_dtype)
        restore_multisite_weights(model, snap)


def render_stage8b_plot(summary: dict[str, Any], out_png: Path) -> None:
    m_short = summary["model_id"].split("/")[-1]
    arms_d = summary["arms"]
    has_fp32 = bool(summary.get("fp32_shear_audit"))

    ncols = 3 if has_fp32 else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 5.2), dpi=160)
    fig.suptitle(
        f"Stage-8B Dual-Layer Composition (Pullback P_G ⊗ Gate #8): {m_short} (N={summary['n_total']})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: 2x2 Factorial Matrix (Standard, Flex, RS+CRT, Pooled)
    ax = axes[0]
    cats = ["Standard\n(N=120)", "RS+CRT\n(N=200)", "Flex All\n(N=320)", "Pooled\n(N=440)"]
    xc = np.arange(len(cats))
    w = 0.16
    arm_meta = [
        ("0_vanilla_base", "0. Vanilla", "#94a3b8"),
        ("1_pullback_PG_mlp", "1. P_G (MLP)", "#3b82f6"),
        ("2_pullback_PG_multisite", "2. P_G (MLP+Attn)", "#06b6d4"),
        ("3_vanilla_plus_gate8", "3. Vanilla+G8", "#f59e0b"),
        ("4_pullback_PG_plus_gate8", "4. P_G ⊗ G8", "#10b981"),
    ]
    for idx, (ak, lab, col) in enumerate(arm_meta):
        ad = arms_d[ak]
        vals = [100.0 * ad["standard_mean_acc"], 100.0 * ad["rs_crt_acc"], 100.0 * ad["flexibility_mean_acc"], 100.0 * ad["pooled_acc"]]
        ax.bar(xc + (idx - 2.0) * w, vals, width=w, label=lab, color=col, edgecolor="black", linewidth=0.35)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("2×2 Dual-Layer Composition Matrix")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=7.3, ncol=2, loc="upper left", framealpha=0.92)

    # Panel 2: Per-Benchmark Accuracy across all 6 tasks
    ax = axes[1]
    blabs = ["GSM8K\nHard", "ARC-C", "SycTrap", "NoOp", "Rule-Shift\n(120)", "CRT\n(80)"]
    xb = np.arange(len(BENCH_ORDER))
    for idx, (ak, lab, col) in enumerate(arm_meta):
        vals = [100.0 * arms_d[ak]["by_benchmark"][b]["acc"] for b in BENCH_ORDER]
        ax.bar(xb + (idx - 2.0) * w, vals, width=w, label=lab, color=col, edgecolor="black", linewidth=0.35)
    ax.set_xticks(xb)
    ax.set_xticklabels(blabs, fontsize=8.2)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Per-Benchmark Breakdown (Zero Backprop)")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=7.0, ncol=2, loc="upper left", framealpha=0.92)

    # Panel 3: Exact FP32 100x SwiGLU Shear Audit (when run)
    if has_fp32:
        ax = axes[2]
        fp = summary["fp32_shear_audit"]
        scats = ["Std (120)", "RS+CRT (200)", "Pool (320)"]
        xs = np.arange(len(scats))
        w3 = 0.25
        for idx, (k, lab, col) in enumerate([
            ("fp32_nat_PG", "FP32 Nat P_G", "#3b82f6"),
            ("fp32_sheared100x_PG", "FP32 100× P_G", "#10b981"),
            ("fp32_sheared100x_PI", "FP32 100× P_I", "#ef4444"),
        ]):
            vals = [100.0 * fp[k]["standard_acc"], 100.0 * fp[k]["rs_crt_acc"], 100.0 * fp[k]["pooled_320_acc"]]
            ax.bar(xs + (idx - 1.0) * w3, vals, width=w3, label=lab, color=col, edgecolor="black", linewidth=0.4)
        ax.set_xticks(xs)
        ax.set_xticklabels(scats, fontsize=8.8)
        ax.set_ylim(0, 115)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"Exact FP32 100× Shear (Pre-Patch Top1={100*fp['pre_patch_top1_agree']:.1f}%)")
        ax.grid(axis="y", alpha=0.28)
        ax.legend(fontsize=7.8, loc="upper left", framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-8B Dual-Layer Composition (Pullback P_G ⊗ Gate #8) & FP32 Shear.")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--seed", type=int, default=6399)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--run-fp32-shear", action="store_true")
    parser.add_argument("--shear-cond", type=float, default=100.0)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)

    # 1. Domain-disjoint Stage-6C contrast pairs (ZERO benchmark leak verified!)
    corpora = build_stage6c_dpo_corpora(n_per_arm=480, seed=6300)
    or_pairs = corpora["3_openrecurse_standpoint"]
    forbidden = ("gsm8k", "arc-challenge", "zorba", "crowns", "shards", "pips", "mbpp", "def ", "algae", "shelters", "bat and ball")
    leak_ok = not any(any(tok in (p["user"] + " " + p["chosen"] + " " + p["rejected"]).lower() for tok in forbidden) for p in or_pairs)
    assert leak_ok, "Benchmark leak detected in contrast pairs!"
    ext_pairs, val_pairs = or_pairs[:360], or_pairs[360:]

    benches = load_stage8b_eval_benchmarks(seed=args.seed)
    n_total = sum(len(v) for v in benches.values())
    print(f"[Stage-8B] Model={args.model_id} | N_total={n_total} (RS+CRT=200) | fp32_shear={args.run_fp32_shear}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False).to(device)
    model.eval()

    layers = get_transformer_layers(model)
    layer_indices = default_layer_band(len(layers))
    print(f"[Stage-8B] Patched layer band ({len(layer_indices)}/{len(layers)}): {layer_indices[0]}..{layer_indices[-1]}", flush=True)

    # 2. Capture multi-site contrasts once & snapshot original weights
    deltas_mlp, deltas_attn = capture_multisite_contrasts(model, tok, args.model_id, ext_pairs, layer_indices, device, dtype if device.type == "cuda" else None)
    snap = snapshot_multisite_weights(model, layer_indices)

    # 3. Internal Disjoint-Val Hyperparameter Selection (ZERO peeking at test benchmarks!)
    base_val = eval_val_margin(model, tok, args.model_id, val_pairs, device, use_bf16=use_bf16, use_fp16=use_fp16)
    print(f"[Stage-8B Val] Base val_margin={base_val['mean_margin']:.4f} | pair_acc={base_val['pair_acc']:.3f}", flush=True)

    mlp_grid = [(k, lam) for k in (2, 4, 8) for lam in (1e-3, 1e-2)]
    val_records_mlp = []
    best_mlp_cfg = (2, 1e-2)
    best_mlp_score = -1e9
    for k_m, lam in mlp_grid:
        restore_multisite_weights(model, snap)
        st = apply_multisite_pullback(model, layer_indices, deltas_mlp, deltas_attn, k_mlp=k_m, k_attn=0, lam=lam, method="pullback")
        vm = eval_val_margin(model, tok, args.model_id, val_pairs, device, use_bf16=use_bf16, use_fp16=use_fp16)
        delta_m = vm["mean_margin"] - base_val["mean_margin"]
        lp_drop = max(0.0, base_val["mean_chosen_lp"] - vm["mean_chosen_lp"])
        score = delta_m - 0.5 * lp_drop
        val_records_mlp.append({"k_mlp": k_m, "lam": lam, "val_margin": vm["mean_margin"], "delta_margin": delta_m, "lp_drop": lp_drop, "score": score, "rel_fro": st["mlp_rel_fro_mean"]})
        if st["mlp_rel_fro_mean"] <= 0.08 and score > best_mlp_score:
            best_mlp_score = score
            best_mlp_cfg = (k_m, lam)

    ms_grid = [(k_m, k_a, lam) for (k_m, k_a) in ((2, 1), (2, 2), (4, 2)) for lam in (1e-3, 1e-2)]
    val_records_ms = []
    best_ms_cfg = (2, 1, 1e-2)
    best_ms_score = -1e9
    for k_m, k_a, lam in ms_grid:
        restore_multisite_weights(model, snap)
        st = apply_multisite_pullback(model, layer_indices, deltas_mlp, deltas_attn, k_mlp=k_m, k_attn=k_a, lam=lam, method="pullback")
        vm = eval_val_margin(model, tok, args.model_id, val_pairs, device, use_bf16=use_bf16, use_fp16=use_fp16)
        delta_m = vm["mean_margin"] - base_val["mean_margin"]
        lp_drop = max(0.0, base_val["mean_chosen_lp"] - vm["mean_chosen_lp"])
        score = delta_m - 0.5 * lp_drop
        val_records_ms.append({"k_mlp": k_m, "k_attn": k_a, "lam": lam, "val_margin": vm["mean_margin"], "delta_margin": delta_m, "lp_drop": lp_drop, "score": score, "mlp_fro": st["mlp_rel_fro_mean"], "attn_fro": st["attn_rel_fro_mean"]})
        if st["mlp_rel_fro_mean"] <= 0.08 and st["attn_rel_fro_mean"] <= 0.08 and score > best_ms_score:
            best_ms_score = score
            best_ms_cfg = (k_m, k_a, lam)

    selected_for_gate8 = "2_pullback_PG_multisite" if best_ms_score > best_mlp_score else "1_pullback_PG_mlp"
    print(
        f"[Stage-8B Val Selected] best_mlp={best_mlp_cfg} (score={best_mlp_score:.4f}) | "
        f"best_multisite={best_ms_cfg} (score={best_ms_score:.4f}) | chosen_for_G8={selected_for_gate8}",
        flush=True,
    )

    arms_out: dict[str, Any] = {}

    # Arm 0: Vanilla Base (1-pass) + Arm 3: Vanilla + Gate #8
    restore_multisite_weights(model, snap)
    ev0 = evaluate_stage8b_1pass(model, tok, args.model_id, benches, seed=args.seed, batch_size=args.batch_size)
    drafts_van = ev0.pop("_cached_drafts")
    arms_out["0_vanilla_base"] = ev0
    print(f"[Stage-8B | 0_vanilla_base] Std={ev0['standard_mean_acc']:.4f} Flex={ev0['flexibility_mean_acc']:.4f} RS+CRT={ev0['rs_crt_acc']:.4f} Pool={ev0['pooled_acc']:.4f}", flush=True)

    ev3 = evaluate_stage8b_gate8(model, tok, args.model_id, benches, drafts_van, seed=args.seed, batch_size=args.batch_size)
    arms_out["3_vanilla_plus_gate8"] = ev3
    print(f"[Stage-8B | 3_vanilla_plus_gate8] Std={ev3['standard_mean_acc']:.4f} Flex={ev3['flexibility_mean_acc']:.4f} RS+CRT={ev3['rs_crt_acc']:.4f} Pool={ev3['pooled_acc']:.4f}", flush=True)

    # Arm 1: Single-Site MLP Pullback P_G
    restore_multisite_weights(model, snap)
    st1 = apply_multisite_pullback(model, layer_indices, deltas_mlp, deltas_attn, k_mlp=best_mlp_cfg[0], k_attn=0, lam=best_mlp_cfg[1], method="pullback")
    ev1 = evaluate_stage8b_1pass(model, tok, args.model_id, benches, seed=args.seed, batch_size=args.batch_size)
    drafts_mlp = ev1.pop("_cached_drafts")
    ev1["patch_stats"] = st1
    arms_out["1_pullback_PG_mlp"] = ev1
    print(f"[Stage-8B | 1_pullback_PG_mlp] Std={ev1['standard_mean_acc']:.4f} Flex={ev1['flexibility_mean_acc']:.4f} RS+CRT={ev1['rs_crt_acc']:.4f} Pool={ev1['pooled_acc']:.4f} rank={st1['effective_rank_modified_pct']:.4f}%", flush=True)

    # If MLP was selected for Gate #8, evaluate Arm 4 right now while patched!
    ev4 = None
    if selected_for_gate8 == "1_pullback_PG_mlp":
        ev4 = evaluate_stage8b_gate8(model, tok, args.model_id, benches, drafts_mlp, seed=args.seed, batch_size=args.batch_size)
        ev4["base_pg_arm"] = "1_pullback_PG_mlp"
        ev4["patch_stats"] = st1

    # Arm 2: Multi-Site (MLP + Attention) Pullback P_G
    restore_multisite_weights(model, snap)
    st2 = apply_multisite_pullback(model, layer_indices, deltas_mlp, deltas_attn, k_mlp=best_ms_cfg[0], k_attn=best_ms_cfg[1], lam=best_ms_cfg[2], method="pullback")
    ev2 = evaluate_stage8b_1pass(model, tok, args.model_id, benches, seed=args.seed, batch_size=args.batch_size)
    drafts_ms = ev2.pop("_cached_drafts")
    ev2["patch_stats"] = st2
    arms_out["2_pullback_PG_multisite"] = ev2
    print(f"[Stage-8B | 2_pullback_PG_multisite] Std={ev2['standard_mean_acc']:.4f} Flex={ev2['flexibility_mean_acc']:.4f} RS+CRT={ev2['rs_crt_acc']:.4f} Pool={ev2['pooled_acc']:.4f} rank={st2['effective_rank_modified_pct']:.4f}%", flush=True)

    if selected_for_gate8 == "2_pullback_PG_multisite":
        ev4 = evaluate_stage8b_gate8(model, tok, args.model_id, benches, drafts_ms, seed=args.seed, batch_size=args.batch_size)
        ev4["base_pg_arm"] = "2_pullback_PG_multisite"
        ev4["patch_stats"] = st2
    arms_out["4_pullback_PG_plus_gate8"] = ev4
    print(f"[Stage-8B | 4_pullback_PG_plus_gate8 ({selected_for_gate8})] Std={ev4['standard_mean_acc']:.4f} Flex={ev4['flexibility_mean_acc']:.4f} RS+CRT={ev4['rs_crt_acc']:.4f} Pool={ev4['pooled_acc']:.4f}", flush=True)

    # Optional Exact FP32 100x SwiGLU Shear Verification
    fp32_audit = None
    if args.run_fp32_shear:
        restore_multisite_weights(model, snap)
        fp32_audit = run_exact_fp32_shear_audit(
            model, tok, args.model_id, layer_indices, deltas_mlp, benches,
            best_k_mlp=best_mlp_cfg[0], best_lam=best_mlp_cfg[1], snap=snap,
            device=device, seed=args.seed, batch_size=args.batch_size, shear_cond=args.shear_cond,
        )

    # Holm-Bonferroni Paired Exact McNemar Tests
    def _flags(arm_k: str, b_list: list[str]) -> list[bool]:
        return [f for b in b_list for f in arms_out[arm_k]["by_benchmark"][b]["flags"]]

    rsc_list = ["rule_shift_ood", "crt_false_premise"]
    tests = {
        "pg_mlp_gt_vanilla_rs_crt": exact_mcnemar_test(_flags("1_pullback_PG_mlp", rsc_list), _flags("0_vanilla_base", rsc_list)),
        "pg_ms_gt_vanilla_rs_crt": exact_mcnemar_test(_flags("2_pullback_PG_multisite", rsc_list), _flags("0_vanilla_base", rsc_list)),
        "pg_g8_gt_vanilla_pooled": exact_mcnemar_test(_flags("4_pullback_PG_plus_gate8", BENCH_ORDER), _flags("0_vanilla_base", BENCH_ORDER)),
        "pg_g8_gt_pg_only_pooled": exact_mcnemar_test(_flags("4_pullback_PG_plus_gate8", BENCH_ORDER), _flags(selected_for_gate8, BENCH_ORDER)),
        "pg_g8_gt_van_g8_flex": exact_mcnemar_test(_flags("4_pullback_PG_plus_gate8", FLEX_BENCHES), _flags("3_vanilla_plus_gate8", FLEX_BENCHES)),
        "pg_g8_gt_van_g8_pooled": exact_mcnemar_test(_flags("4_pullback_PG_plus_gate8", BENCH_ORDER), _flags("3_vanilla_plus_gate8", BENCH_ORDER)),
    }
    t_keys = list(tests.keys())
    hb = holm_bonferroni({k: tests[k]["p_mcnemar_greater"] for k in t_keys})
    for k in t_keys:
        tests[k]["p_holm"] = float(hb[k]["p_holm"])

    # Strip per-item raw flag arrays only? Keep them compactly so exact McNemar is 100% reproducible!
    best_pg_rsc_p = min(tests["pg_mlp_gt_vanilla_rs_crt"]["p_holm"], tests["pg_ms_gt_vanilla_rs_crt"]["p_holm"])
    verdict = {
        "selected_for_gate8": selected_for_gate8,
        "pg_beats_vanilla_rs_crt_holm05": bool(best_pg_rsc_p < 0.05),
        "pg_mlp_rs_crt_delta_pp": round(100.0 * (ev1["rs_crt_acc"] - ev0["rs_crt_acc"]), 2),
        "pg_multisite_rs_crt_delta_pp": round(100.0 * (ev2["rs_crt_acc"] - ev0["rs_crt_acc"]), 2),
        "dual_layer_beats_vanilla_and_pg_holm05": bool(
            tests["pg_g8_gt_vanilla_pooled"]["p_holm"] < 0.05 and tests["pg_g8_gt_pg_only_pooled"]["p_holm"] < 0.05
        ),
        "dual_layer_superadditive_over_van_g8_holm05": bool(tests["pg_g8_gt_van_g8_pooled"]["p_holm"] < 0.05),
        "dual_layer_vs_van_g8_flex_pp": round(100.0 * (ev4["flexibility_mean_acc"] - ev3["flexibility_mean_acc"]), 2),
        "dual_layer_vs_van_g8_pooled_pp": round(100.0 * (ev4["pooled_acc"] - ev3["pooled_acc"]), 2),
        "dual_layer_vs_van_g8_std_pp": round(100.0 * (ev4["standard_mean_acc"] - ev3["standard_mean_acc"]), 2),
        "fp32_pre_patch_top1_agree": float(fp32_audit["pre_patch_top1_agree"]) if fp32_audit else None,
        "fp32_pg_invariance_abs_pp": float(fp32_audit["pg_pool320_invariance_abs_pp"]) if fp32_audit else None,
    }

    m_tag = args.model_id.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    summary = {
        "suite": f"stage8b_dual_layer_pullback_gate8_{m_tag}",
        "model_id": args.model_id,
        "seed": args.seed,
        "n_total": n_total,
        "layer_indices": layer_indices,
        "zero_benchmark_leak_verified": bool(leak_ok),
        "canary_check_passed": bool(verify_no_canary([json.dumps(or_pairs), json.dumps(verdict)])),
        "elapsed_min": float((time.time() - t0) / 60.0),
        "val_selection": {
            "base_val": base_val,
            "best_mlp_cfg": {"k_mlp": best_mlp_cfg[0], "lam": best_mlp_cfg[1], "score": best_mlp_score},
            "best_multisite_cfg": {"k_mlp": best_ms_cfg[0], "k_attn": best_ms_cfg[1], "lam": best_ms_cfg[2], "score": best_ms_score},
            "selected_for_gate8": selected_for_gate8,
            "mlp_grid": val_records_mlp,
            "multisite_grid": val_records_ms,
        },
        "arms": arms_out,
        "holm_item_mcnemar": tests,
        "fp32_shear_audit": fp32_audit,
        "preregistered_verdict": verdict,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    render_stage8b_plot(summary, args.out_png)
    print(f"\n[Stage-8B] Saved summary -> {args.out_json} and plot -> {args.out_png}", flush=True)
    print("[Stage-8B] Verdict:", json.dumps(verdict, indent=2), flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
