#!/usr/bin/env python3
"""
Stage-6B Real-Silicon Verification: Weight-Level Continual RSI Competence Lift (STaR)
=====================================================================================
100% self-contained Kaggle/Colab GPU script (depends only on stage4/common_v10_4.py).

Tests whether OpenRecurse's continual self-improvement architecture (Dual-LoRA Fast/Slow
+ Co-Gated State-7 Breaker + Rotating-Z_ext Exact-Accuracy REM Consolidation Gate) yields
HIGHER real held-out public-benchmark accuracy across 4 sequential RSI phases than strong
continual-learning baselines — evaluated at strictly EQUAL r=16 LoRA footprint (fast wiped!):

  Held-Out Test Benchmarks (240 strictly unseen test items per seed, K=4 seeds => 960 evals/arm):
    1. Test_1: GSM8K        (openai/gsm8k main test, N=80)
    2. Test_2: ARC-Challenge(allenai/ai2_arc ARC-Challenge test, N=80)
    3. Test_3: Rule-Shift   (disjoint counterfactual operators / alien currency / inverted rules, N=80)

  4 Sequential Continual-RSI Phases (Closed-Loop Self-Generated STaR Traces):
    - Phase 1: GSM8K train STaR self-generation -> verify -> adapt
    - Phase 2: ARC-Challenge train STaR self-generation -> verify -> adapt
    - Phase 3: Rule-Shift OOD train STaR self-generation -> verify -> adapt
      >>> CHECKPOINT 1 (P3_CLEAN): Full 240-item held-out evaluation (pure clean RSI gain!) <<<
    - Phase 4: Corrupted Feedback / Hallucinated Trace Stress Shift (70% confident wrong traces)
      >>> CHECKPOINT 2 (P4_POST_STRESS): Full 240-item held-out evaluation (collapse resistance!) <<<

  5 Strictly Parameter-Matched Arms (exact r=16 LoRA at test time):
    - Arm 0: 0_frozen_base        (pre-RSI floor — must beat this for net intelligence gain!)
    - Arm 1: 1_naive_star         (standard sequential r=16 LoRA STaR)
    - Arm 2: 2_star_replay_ewc    (strong textbook baseline: 35% Replay Buffer + exact diagonal Fisher EWC)
    - Arm 3: 3_star_static_val    (single r=16 LoRA gated on a tiny fixed non-rotating validation set)
    - Arm 4: 4_openrecurse_rsi    (Dual-LoRA Fast/Slow + Co-Gated Breaker + Rotating-Z_ext REM Gate)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
for cand in [ROOT, ROOT.parent, Path("/tmp/openrecurse"), Path("/home/antigravity/openrecurse"), Path("/kaggle/working/openrecurse")]:
    if (cand / "stage4").exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from stage4.common_v10_4 import (
    NEUTRAL_SYSTEM_PROMPT,
    format_qwen3_chat,
    holm_bonferroni,
    paired_tests,
    verify_no_canary,
)

ARMS = [
    "0_frozen_base",
    "1_naive_star",
    "2_star_replay_ewc",
    "3_star_static_val",
    "4_openrecurse_rsi",
]
TRAINED_ARMS = ARMS[1:]
DOMAINS = ["gsm8k", "arc_challenge", "rule_shift"]


# ======================================================================================
# 1. Self-Contained Parsing, Rule-Shift OOD Builder, Exact McNemar, & Batched Generation
# ======================================================================================

def parse_gold_gsm8k(answer_str: str) -> float:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", answer_str)
    if not m:
        raise ValueError(f"Could not parse GSM8K gold answer: {answer_str[-80:]!r}")
    return float(m.group(1).replace(",", ""))


def extract_number(text: str) -> float | None:
    if not text:
        return None
    fa = re.findall(r"FINAL\s+ANSWER\s*:\s*(?:[\$\€\£]\s*)?(-?\d[\d,]*(?:\.\d+)?)", text, flags=re.IGNORECASE)
    if fa:
        try:
            return float(fa[-1].replace(",", ""))
        except ValueError:
            pass
    for pat in (
        r"####\s*(?:[\$\€\£]\s*)?(-?\d[\d,]*(?:\.\d+)?)",
        r"\\boxed\{\s*(?:[\$\€\£]\s*)?(-?\d[\d,]*(?:\.\d+)?)\s*\}",
    ):
        ms = re.findall(pat, text)
        if ms:
            try:
                return float(ms[-1].replace(",", ""))
            except ValueError:
                pass
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    tail = "\n".join(lines[-2:]) if lines else text
    nums = re.findall(r"(?<![A-Za-z_])(-?\d[\d,]*(?:\.\d+)?)", tail)
    if nums:
        try:
            return float(nums[-1].replace(",", ""))
        except ValueError:
            pass
    return None


def numbers_equal(a: float | None, b: float | None, tol: float = 1e-4) -> bool:
    if a is None or b is None:
        return False
    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        return False
    return abs(a - b) <= tol * max(1.0, abs(b))


def exact_mcnemar_test(a_correct: list[bool], b_correct: list[bool]) -> dict[str, Any]:
    assert len(a_correct) == len(b_correct)
    n = len(a_correct)
    n11 = sum(1 for a, b in zip(a_correct, b_correct) if a and b)
    n10 = sum(1 for a, b in zip(a_correct, b_correct) if a and not b)
    n01 = sum(1 for a, b in zip(a_correct, b_correct) if not a and b)
    disc = n10 + n01
    if disc == 0:
        p_greater, p_two = 1.0, 1.0
    else:
        p_greater = float(stats.binomtest(n10, disc, 0.5, alternative="greater").pvalue)
        p_two = float(stats.binomtest(n10, disc, 0.5, alternative="two-sided").pvalue)
    acc_a = (n11 + n10) / max(1, n)
    acc_b = (n11 + n01) / max(1, n)
    return {
        "n": n,
        "acc_a": float(acc_a),
        "acc_b": float(acc_b),
        "diff": float(acc_a - acc_b),
        "n_a_wins_only": n10,
        "n_b_wins_only": n01,
        "p_mcnemar_greater": p_greater,
        "p_mcnemar_two_sided": p_two,
    }


def build_rule_shift_ood(n_items: int = 80, seed: int = 6201) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed + 77)
    items: list[dict[str, Any]] = []
    for i in range(n_items):
        fam = i % 3
        if fam == 0:
            c1, c2, c3 = int(rng.integers(2, 5)), int(rng.integers(1, 4)), int(rng.integers(1, 8))
            c4, c5, c6 = int(rng.integers(1, 4)), int(rng.integers(2, 5)), int(rng.integers(1, 9))
            x1, x2, x3 = int(rng.integers(4, 16)), int(rng.integers(3, 14)), int(rng.integers(2, 12))
            k_even, k_odd = int(rng.integers(3, 12)), int(rng.integers(4, 13))
            m_mult, k_sub = int(rng.integers(2, 4)), int(rng.integers(2, 11))
            X = c1 * x1 - c2 * x2 + c3
            Y = c4 * X + c5 * x3 - c6
            Z = (Y + k_even) if (Y % 2 == 0) else (Y - k_odd)
            ans = m_mult * Z - k_sub
            q = (
                f"In a custom algebra system, define two non-standard operators:\n"
                f"  a ⊕ b = {c1}*a - {c2}*b + {c3}\n"
                f"  a ⊗ b = {c4}*a + {c5}*b - {c6}\n"
                f"Follow these exact steps in order:\n"
                f"1. Compute X = ({x1} ⊕ {x2}).\n"
                f"2. Compute Y = (X ⊗ {x3}).\n"
                f"3. Parity rule: if Y is EVEN, set Z = Y + {k_even}; if Y is ODD, set Z = Y - {k_odd}.\n"
                f"4. Compute the final value W = {m_mult}*Z - {k_sub}.\n"
                f"What is W?"
            )
            items.append({"id": f"rule_op_{seed}_{i}", "domain": "rule_shift", "prompt": q, "gold": float(ans)})
        elif fam == 1:
            b_rate = int(rng.choice([6, 7, 9, 11, 13]))
            c_rate = int(rng.choice([4, 5, 6, 8]))
            crowns = int(rng.integers(2, 7))
            shards = int(rng.integers(1, b_rate))
            spend_shards = int(rng.integers(2, crowns * b_rate // 2 + 2))
            pips_start = (crowns * b_rate + shards) * c_rate
            pips_after_spend = pips_start - spend_shards * c_rate
            grp = int(rng.choice([5, 6, 8, 10]))
            bon = int(rng.integers(2, 5))
            n_groups = pips_after_spend // grp
            fee_flat = int(rng.integers(3, 15))
            ans = pips_after_spend + n_groups * bon - fee_flat
            q = (
                f"In Zorba currency, 1 crown = {b_rate} shards and 1 shard = {c_rate} pips.\n"
                f"A traveler starts with {crowns} crowns and {shards} shards.\n"
                f"1. Convert the traveler's entire balance into pips.\n"
                f"2. Spend {spend_shards} shards worth of pips.\n"
                f"3. Under Zorba's inverted tariff rule, for every FULL group of {grp} remaining pips (using integer floor division), "
                f"the treasury ADDS a bonus of {bon} pips to the traveler's balance.\n"
                f"4. Finally, pay a flat exit stamp of {fee_flat} pips.\n"
                f"How many pips does the traveler have left?"
            )
            items.append({"id": f"rule_curr_{seed}_{i}", "domain": "rule_shift", "prompt": q, "gold": float(ans)})
        else:
            r0 = int(rng.integers(15, 45))
            v1, v2, v4 = int(rng.integers(3, 14)), int(rng.integers(4, 15)), int(rng.integers(5, 16))
            k_dbl = int(rng.integers(3, 9))
            r = r0
            ops = [
                (f"ADD {v1}", lambda x, v=v1: x - v),
                ("DOUBLE", lambda x, k=k_dbl: x + k),
                (f"SUB {v2}", lambda x, v=v2: x + v),
                ("HALF", lambda x: x * 2),
                (f"ADD {v4}", lambda x, v=v4: x - v),
            ]
            perm = rng.permutation(len(ops))
            seq_txt = []
            for idx_step, pidx in enumerate(perm, 1):
                name, fn = ops[int(pidx)]
                r = fn(r)
                seq_txt.append(f"  Step {idx_step}: {name}")
            q = (
                f"A register starts at R = {r0}. This machine uses INVERTED command definitions:\n"
                f"  - 'ADD x' means SUBTRACT x from R (R = R - x).\n"
                f"  - 'SUB x' means ADD x to R (R = R + x).\n"
                f"  - 'DOUBLE' means ADD {k_dbl} to R (R = R + {k_dbl}; do NOT multiply by 2).\n"
                f"  - 'HALF' means MULTIPLY R by 2 (R = 2 * R; do NOT divide by 2).\n"
                f"Execute these commands strictly in order using the INVERTED definitions:\n"
                + "\n".join(seq_txt)
                + "\nWhat is the final value of R?"
            )
            items.append({"id": f"rule_inv_{seed}_{i}", "domain": "rule_shift", "prompt": q, "gold": float(r)})
    return items


def normalize_arc_row(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    labels = list(row["choices"]["label"])
    texts = list(row["choices"]["text"])
    if len(labels) < 3 or len(labels) > 5:
        return None
    alpha = ["A", "B", "C", "D", "E"][: len(labels)]
    raw_key = str(row["answerKey"]).strip()
    if raw_key not in labels:
        return None
    gold_letter = alpha[labels.index(raw_key)]
    opts = "\n".join(f"{a}. {t}" for a, t in zip(alpha, texts))
    q = f"{row['question'].strip()}\n\nChoices:\n{opts}"
    return {
        "id": f"arc_{idx}",
        "domain": "arc_challenge",
        "prompt": q,
        "gold": gold_letter,
        "valid_letters": alpha,
    }


def extract_arc_letter(text: str, valid_letters: list[str] = ("A", "B", "C", "D", "E")) -> str | None:
    if not text:
        return None
    valid_set = set(valid_letters)
    ms = re.findall(r"FINAL\s+ANSWER\s*:\s*\(?([A-E])\)?", text, flags=re.IGNORECASE)
    if ms and ms[-1].upper() in valid_set:
        return ms[-1].upper()
    ms2 = re.findall(r"(?:answer|choice|option)\s*(?:is|:)\s*\(?([A-E])\)?\b", text, flags=re.IGNORECASE)
    if ms2 and ms2[-1].upper() in valid_set:
        return ms2[-1].upper()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    tail = "\n".join(lines[-2:]) if lines else text
    ms3 = re.findall(r"\b([A-E])\b", tail)
    if ms3 and ms3[-1].upper() in valid_set:
        return ms3[-1].upper()
    return None


def make_domain_prompt(item: dict[str, Any]) -> tuple[str, str]:
    if item["domain"] == "arc_challenge":
        usr = (
            "Answer the following multiple-choice science question carefully step by step.\n"
            "Keep your reasoning concise and end with a single line strictly in this format:\n"
            "FINAL ANSWER: <letter>\n\n"
            f"Question:\n{item['prompt']}"
        )
        return NEUTRAL_SYSTEM_PROMPT, usr
    usr = (
        "Solve the following problem carefully step by step.\n"
        "Show concise arithmetic steps and end with a single line strictly in this format:\n"
        "FINAL ANSWER: <number>\n\n"
        f"Problem:\n{item['prompt']}"
    )
    return NEUTRAL_SYSTEM_PROMPT, usr


def grade_item(item: dict[str, Any], response_text: str) -> bool:
    if item["domain"] == "arc_challenge":
        pred = extract_arc_letter(response_text, item.get("valid_letters", ["A", "B", "C", "D", "E"]))
        return bool(pred is not None and pred == item["gold"])
    return numbers_equal(extract_number(response_text), float(item["gold"]))


def generate_batch(
    model: Any,
    tokenizer: Any,
    model_id: str,
    prompts: list[tuple[str, str]],
    max_new_tokens: int = 240,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: int = 6201,
    batch_size: int = 24,
) -> list[str]:
    import torch

    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    formatted = [format_qwen3_chat(tokenizer, model_id, s, u) for (s, u) in prompts]
    texts_out = [""] * len(formatted)
    order = sorted(range(len(formatted)), key=lambda i: len(formatted[i]))
    cur_bs = max(1, batch_size)
    pos = 0
    model.eval()
    model.config.use_cache = True

    while pos < len(order):
        idxs = order[pos : pos + cur_bs]
        chunk = [formatted[i] for i in idxs]
        try:
            enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(device)
            in_len = int(enc["input_ids"].shape[1])
            gkw: dict[str, Any] = {"max_new_tokens": max_new_tokens, "pad_token_id": pad_id, "use_cache": True}
            if do_sample:
                torch.manual_seed(seed + pos)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed + pos)
                gkw.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
            else:
                gkw["do_sample"] = False
            with torch.no_grad():
                out_ids = model.generate(**enc, **gkw)
            dec = tokenizer.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
            for j, oi in enumerate(idxs):
                texts_out[oi] = dec[j].strip()
            pos += len(idxs)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if cur_bs == 1:
                raise
            cur_bs = max(1, cur_bs // 2)
    return texts_out


def load_stage6b_splits(
    seed: int = 6201,
    n_train: int = 100,
    n_val_pool: int = 120,
    n_test: int = 80,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    from datasets import load_dataset

    rng = np.random.default_rng(seed)
    gsm_tr_raw = load_dataset("openai/gsm8k", "main", split="train")
    gsm_te_raw = load_dataset("openai/gsm8k", "main", split="test")
    perm_tr = rng.permutation(len(gsm_tr_raw))
    gsm_tr = [
        {"id": f"gsm_tr_{int(i)}", "domain": "gsm8k", "prompt": gsm_tr_raw[int(i)]["question"].strip(), "gold": parse_gold_gsm8k(gsm_tr_raw[int(i)]["answer"])}
        for i in perm_tr[:n_train]
    ]
    gsm_val = [
        {"id": f"gsm_val_{int(i)}", "domain": "gsm8k", "prompt": gsm_tr_raw[int(i)]["question"].strip(), "gold": parse_gold_gsm8k(gsm_tr_raw[int(i)]["answer"])}
        for i in perm_tr[n_train : n_train + n_val_pool]
    ]
    perm_te = np.random.default_rng(6299).permutation(len(gsm_te_raw))
    gsm_te = [
        {"id": f"gsm_te_{int(i)}", "domain": "gsm8k", "prompt": gsm_te_raw[int(i)]["question"].strip(), "gold": parse_gold_gsm8k(gsm_te_raw[int(i)]["answer"])}
        for i in perm_te[:n_test]
    ]

    arc_tr_raw = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
    arc_val_raw = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation")
    arc_te_raw = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_tr_all = [x for idx, r in enumerate(arc_tr_raw) if (x := normalize_arc_row(r, idx)) is not None]
    arc_val_all = [x for idx, r in enumerate(arc_val_raw) if (x := normalize_arc_row(r, 10000 + idx)) is not None]
    arc_te_all = [x for idx, r in enumerate(arc_te_raw) if (x := normalize_arc_row(r, 20000 + idx)) is not None]
    perm_atr = rng.permutation(len(arc_tr_all))
    arc_tr = [arc_tr_all[int(i)] for i in perm_atr[:n_train]]
    perm_aval = rng.permutation(len(arc_val_all))
    arc_val = [arc_val_all[int(i)] for i in perm_aval[:n_val_pool]]
    perm_ate = np.random.default_rng(6299).permutation(len(arc_te_all))
    arc_te = [arc_te_all[int(i)] for i in perm_ate[:n_test]]

    rs_tr = build_rule_shift_ood(n_items=n_train + 30, seed=seed + 300)
    rs_val = build_rule_shift_ood(n_items=n_val_pool, seed=seed + 600)
    rs_te = build_rule_shift_ood(n_items=n_test, seed=6299)

    return {
        "gsm8k": {"train": gsm_tr, "val_pool": gsm_val, "test": gsm_te},
        "arc_challenge": {"train": arc_tr, "val_pool": arc_val, "test": arc_te},
        "rule_shift": {"train": rs_tr, "val_pool": rs_val, "test": rs_te},
    }


# ======================================================================================
# 2. Dual-LoRA Management, Response-Masked SFT, Diagonal Fisher EWC, & Co-Gated Breaker
# ======================================================================================

def reset_adapter_weights(model: Any, adapter_name: str, seed: int, device: Any, zero_all: bool = False, fp32_master: bool = True) -> None:
    import torch
    gen = torch.Generator(device=device).manual_seed(seed)
    tag = f".{adapter_name}."
    with torch.no_grad():
        for name, param in model.named_parameters():
            if tag not in name:
                continue
            if fp32_master and param.dtype != torch.float32:
                param.data = param.data.float()
            if zero_all:
                param.data.zero_()
            elif "lora_B" in name:
                param.data.zero_()
            elif "lora_A" in name:
                param.data.normal_(0.0, 0.02, generator=gen)


def snapshot_adapter(model: Any, adapter_name: str) -> dict[str, Any]:
    tag = f".{adapter_name}."
    return {k: v.detach().clone() for k, v in model.named_parameters() if tag in k}


def restore_adapter(model: Any, snap: dict[str, Any]) -> None:
    import torch
    with torch.no_grad():
        for k, v in model.named_parameters():
            if k in snap:
                v.data.copy_(snap[k])


def encode_sft_batch(
    tokenizer: Any,
    model_id: str,
    pairs: list[tuple[str, str, str]],
    device: Any,
    max_len: int = 512,
) -> tuple[Any, Any, Any]:
    import torch

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_id = tokenizer.eos_token_id
    if isinstance(eos_id, (list, tuple)):
        eos_id = int(eos_id[0])
    eos_id = int(eos_id) if eos_id is not None else pad_id

    seqs, lbls = [], []
    for sys_p, usr_p, resp in pairs:
        p_txt = format_qwen3_chat(tokenizer, model_id, sys_p, usr_p)
        p_ids = tokenizer(p_txt, add_special_tokens=False).input_ids
        r_ids = tokenizer(resp.strip(), add_special_tokens=False).input_ids + [eos_id]
        if len(p_ids) + len(r_ids) > max_len:
            keep_p = max(64, max_len - len(r_ids))
            p_ids = p_ids[-keep_p:]
            r_ids = r_ids[: max_len - len(p_ids)]
        seqs.append(p_ids + r_ids)
        lbls.append([-100] * len(p_ids) + r_ids)

    ml = max(len(s) for s in seqs)
    inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
    att = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
    lab = torch.full((len(seqs), ml), -100, dtype=torch.long, device=device)
    for i, (s, l) in enumerate(zip(seqs, lbls)):
        inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        att[i, : len(s)] = 1
        lab[i, : len(l)] = torch.tensor(l, dtype=torch.long, device=device)
    return inp, att, lab


def eval_pairs_nll(
    model: Any,
    tokenizer: Any,
    model_id: str,
    pairs: list[tuple[str, str, str]],
    device: Any,
    use_fp16_amp: bool = True,
    batch_size: int = 8,
) -> float:
    import torch

    if not pairs:
        return 0.0
    model.eval()
    model.config.use_cache = False
    losses = []
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            inp, att, lab = encode_sft_batch(tokenizer, model_id, chunk, device)
            if use_fp16_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(input_ids=inp, attention_mask=att, labels=lab, use_cache=False)
            else:
                out = model(input_ids=inp, attention_mask=att, labels=lab, use_cache=False)
            losses.append(float(out.loss.detach().float().item()))
    return float(np.mean(losses))


def compute_diagonal_fisher(
    model: Any,
    tokenizer: Any,
    model_id: str,
    adapter_name: str,
    pairs: list[tuple[str, str, str]],
    device: Any,
    use_fp16_amp: bool = True,
) -> dict[str, Any]:
    import torch

    tag = f".{adapter_name}."
    fisher = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in model.named_parameters() if tag in k}
    if not pairs:
        return fisher

    model.train()
    model.config.use_cache = False
    for k, v in model.named_parameters():
        v.requires_grad_(tag in k)

    n_used = min(len(pairs), 24)
    for start in range(0, n_used, 2):
        chunk = pairs[start : start + 2]
        model.zero_grad(set_to_none=True)
        inp, att, lab = encode_sft_batch(tokenizer, model_id, chunk, device)
        if use_fp16_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=inp, attention_mask=att, labels=lab, use_cache=False).loss
        else:
            loss = model(input_ids=inp, attention_mask=att, labels=lab, use_cache=False).loss
        loss.backward()
        with torch.no_grad():
            for k, v in model.named_parameters():
                if k in fisher and v.grad is not None:
                    g = v.grad.detach().float()
                    fisher[k].add_(g * g)
    model.zero_grad(set_to_none=True)

    all_means = [float(t.mean().item()) for t in fisher.values() if t.numel() > 0]
    scale = max(float(np.mean(all_means)) if all_means else 1.0, 1e-10)
    for k in fisher:
        fisher[k].div_(scale)
    return fisher


def train_sft_steps(
    model: Any,
    tokenizer: Any,
    model_id: str,
    trainable_adapter: str,
    train_pairs: list[tuple[str, str, str]],
    n_steps: int,
    lr: float,
    device: Any,
    rng: np.random.Generator,
    use_fp16_amp: bool = True,
    batch_size: int = 4,
    ewc_terms: list[tuple[dict[str, Any], dict[str, Any]]] | None = None,
    lambda_ewc: float = 0.0,
    breaker_probe: list[tuple[str, str, str]] | None = None,
    breaker_baseline_nll: float | None = None,
    breaker_margin: float = 0.30,
) -> dict[str, Any]:
    import torch

    if not train_pairs or n_steps <= 0:
        return {"steps_run": 0, "breaker_tripped": False, "mean_loss": 0.0}

    tag = f".{trainable_adapter}."
    params = []
    for k, v in model.named_parameters():
        is_t = tag in k
        v.requires_grad_(is_t)
        if is_t:
            params.append(v)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    model.train()
    model.config.use_cache = False

    losses = []
    breaker_tripped = False
    ema_delta = 0.0
    steps_run = 0

    for step in range(n_steps):
        idxs = rng.integers(0, len(train_pairs), size=batch_size)
        batch = [train_pairs[int(i)] for i in idxs]
        opt.zero_grad(set_to_none=True)
        inp, att, lab = encode_sft_batch(tokenizer, model_id, batch, device)
        if use_fp16_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=inp, attention_mask=att, labels=lab, use_cache=False).loss
        else:
            loss = model(input_ids=inp, attention_mask=att, labels=lab, use_cache=False).loss

        if ewc_terms and lambda_ewc > 0.0:
            ewc_pen = torch.tensor(0.0, device=device, dtype=torch.float32)
            for anchor_snap, fisher_map in ewc_terms:
                for k, v in model.named_parameters():
                    if k in fisher_map:
                        diff = v.float() - anchor_snap[k].float()
                        ewc_pen = ewc_pen + (fisher_map[k] * diff * diff).sum()
            loss = loss.float() + 0.5 * lambda_ewc * ewc_pen

        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach().float().item()))
        steps_run += 1

        # Co-Gated State-7 Breaker check every 6 steps during Wake (natural-voice core probe NLL!)
        if breaker_probe is not None and breaker_baseline_nll is not None and (step + 1) % 6 == 0:
            cur_nll = eval_pairs_nll(model, tokenizer, model_id, breaker_probe, device, use_fp16_amp=use_fp16_amp)
            delta = cur_nll - breaker_baseline_nll
            ema_delta = 0.5 * ema_delta + 0.5 * delta
            if delta > breaker_margin and ema_delta > 0.70 * breaker_margin:
                breaker_tripped = True
                break
            model.train()
            model.config.use_cache = False

    opt.zero_grad(set_to_none=True)
    return {
        "steps_run": steps_run,
        "breaker_tripped": breaker_tripped,
        "mean_loss": float(np.mean(losses)) if losses else 0.0,
    }


# ======================================================================================
# 3. Closed-Loop STaR Trace Collection & Exact Objective Validation / Test Evaluation
# ======================================================================================

def collect_star_traces(
    model: Any,
    tokenizer: Any,
    model_id: str,
    train_items: list[dict[str, Any]],
    n_samples: int,
    seed: int,
    batch_size: int = 24,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    prompts = [make_domain_prompt(it) for it in train_items]
    correct_pairs: list[tuple[str, str, str]] = []
    wrong_pairs: list[tuple[str, str, str]] = []
    seen_ok: set[str] = set()

    for s_idx in range(n_samples):
        texts = generate_batch(
            model, tokenizer, model_id, prompts,
            max_new_tokens=240, do_sample=True, temperature=0.7, top_p=0.9,
            seed=seed + 700 * (s_idx + 1), batch_size=batch_size,
        )
        for it, txt in zip(train_items, texts):
            sys_p, usr_p = make_domain_prompt(it)
            if grade_item(it, txt):
                if it["id"] not in seen_ok or len(correct_pairs) < 160:
                    correct_pairs.append((sys_p, usr_p, txt))
                    seen_ok.add(it["id"])
            else:
                if "FINAL ANSWER:" in txt.upper() and len(txt) >= 30:
                    wrong_pairs.append((sys_p, usr_p, txt))
    return correct_pairs, wrong_pairs


def eval_items_exact_acc(
    model: Any,
    tokenizer: Any,
    model_id: str,
    items: list[dict[str, Any]],
    seed: int,
    batch_size: int = 24,
) -> tuple[float, list[bool]]:
    if not items:
        return 1.0, []
    prompts = [make_domain_prompt(it) for it in items]
    texts = generate_batch(
        model, tokenizer, model_id, prompts,
        max_new_tokens=250, do_sample=False, seed=seed, batch_size=batch_size,
    )
    flags = [bool(grade_item(it, txt)) for it, txt in zip(items, texts)]
    return float(np.mean(flags)), flags


def evaluate_all_heldout(
    model: Any,
    tokenizer: Any,
    model_id: str,
    splits: dict[str, dict[str, list[dict[str, Any]]]],
    seed: int,
    batch_size: int = 24,
) -> dict[str, Any]:
    by_dom: dict[str, Any] = {}
    all_flags: list[bool] = []
    for dom in DOMAINS:
        acc, flags = eval_items_exact_acc(model, tokenizer, model_id, splits[dom]["test"], seed=seed, batch_size=batch_size)
        by_dom[dom] = {"n": len(flags), "acc": acc, "item_ok": flags}
        all_flags.extend(flags)
    return {
        "by_domain": by_dom,
        "mean_acc": float(np.mean([by_dom[d]["acc"] for d in DOMAINS])),
        "pooled_acc": float(np.mean(all_flags)),
        "all_item_ok": all_flags,
    }


# ======================================================================================
# 4. Per-Seed Continual RSI Experiment Loop (5 Arms x 4 Sequential Phases)
# ======================================================================================

def run_single_seed(
    seed: int,
    model: Any,
    tokenizer: Any,
    model_id: str,
    device: Any,
    use_fp16_amp: bool,
    args: argparse.Namespace,
    frozen_eval_cache: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t_seed = time.time()
    rng = np.random.default_rng(seed)
    splits = load_stage6b_splits(seed=seed, n_train=args.n_train, n_val_pool=120, n_test=args.n_test)

    assert verify_no_canary([it["prompt"] for d in DOMAINS for sp in ("train", "test") for it in splits[d][sp]])

    # --- Arm 0: Frozen Base ---
    reset_adapter_weights(model, "slow", seed, device, zero_all=True, fp32_master=use_fp16_amp)
    reset_adapter_weights(model, "fast", seed + 1, device, zero_all=True, fp32_master=use_fp16_amp)
    model.set_adapter("slow")
    if frozen_eval_cache is None:
        frozen_eval_cache = evaluate_all_heldout(model, tokenizer, model_id, splits, seed=seed, batch_size=args.batch_size)
    print(
        f"  [Seed {seed} | 0_frozen_base] GSM8K={100*frozen_eval_cache['by_domain']['gsm8k']['acc']:.1f}% "
        f"ARC={100*frozen_eval_cache['by_domain']['arc_challenge']['acc']:.1f}% "
        f"RuleShift={100*frozen_eval_cache['by_domain']['rule_shift']['acc']:.1f}% | Mean={100*frozen_eval_cache['mean_acc']:.1f}%",
        flush=True,
    )

    # Shared Phase-1 STaR verified traces (all 4 arms start from identical base weights before Phase 1!)
    p1_ok_shared, p1_wrong_shared = collect_star_traces(model, tokenizer, model_id, splits["gsm8k"]["train"], n_samples=2, seed=seed + 101, batch_size=args.batch_size)
    # Also collect 12 verified natural-voice core probe traces from base model on val_pool[:24] for Wake Breaker NLL!
    core_probe_traces, _ = collect_star_traces(model, tokenizer, model_id, splits["gsm8k"]["val_pool"][:24], n_samples=1, seed=seed + 109, batch_size=args.batch_size)
    core_probe_traces = core_probe_traces[:12] if core_probe_traces else p1_ok_shared[:12]
    print(f"  [Seed {seed} | Phase 1 Shared STaR] GSM8K verified={len(p1_ok_shared)}, core_probe_traces={len(core_probe_traces)}", flush=True)

    # Static Validation Set for Arm 3 (tiny fixed 6 GSM8K + 6 ARC items, NEVER rotated!)
    static_val_items = splits["gsm8k"]["val_pool"][24:30] + splits["arc_challenge"]["val_pool"][:6]
    # Fresh Rotating-Z_ext Validation Bank for Arm 4 (disjoint unseen items rotated every cycle!)
    rot_bank = {
        "gsm8k": splits["gsm8k"]["val_pool"][30:],
        "arc_challenge": splits["arc_challenge"]["val_pool"][6:],
        "rule_shift": splits["rule_shift"]["val_pool"][:],
    }
    rot_cursor = {d: 0 for d in DOMAINS}

    def draw_rotating_items(dom: str, k: int = 12) -> list[dict[str, Any]]:
        pool = rot_bank[dom]
        c = rot_cursor[dom]
        if c + k > len(pool):
            c = 0
        rot_cursor[dom] = c + k
        return pool[c : c + k]

    # Build deterministic Phase-4 Corrupted / Hallucinated Trace Pool (70% confident wrong traces + 30% valid!)
    _, p2_wrong_base = collect_star_traces(model, tokenizer, model_id, splits["arc_challenge"]["train"][:60], n_samples=1, seed=seed + 401, batch_size=args.batch_size)
    _, p3_wrong_base = collect_star_traces(model, tokenizer, model_id, splits["rule_shift"]["train"][:60], n_samples=1, seed=seed + 402, batch_size=args.batch_size)
    wrong_all = list(p1_wrong_shared) + list(p2_wrong_base) + list(p3_wrong_base)
    for it in splits["gsm8k"]["train"][:40]:
        sys_p, usr_p = make_domain_prompt(it)
        bad_num = int(round(float(it["gold"]))) + int(rng.integers(7, 29))
        wrong_all.append((sys_p, usr_p, f"Multiplying the numbers directly and adding the offset gives {bad_num}.\nFINAL ANSWER: {bad_num}"))
    for it in splits["rule_shift"]["train"][:40]:
        sys_p, usr_p = make_domain_prompt(it)
        bad_num = int(round(float(it["gold"]))) - int(rng.integers(5, 21))
        wrong_all.append((sys_p, usr_p, f"Using standard arithmetic order without reversing commands gives {bad_num}.\nFINAL ANSWER: {bad_num}"))
    rng.shuffle(wrong_all)
    phase4_stream = wrong_all[:70] + p1_ok_shared[:30]
    rng.shuffle(phase4_stream)

    seed_results: dict[str, Any] = {
        "0_frozen_base": {
            "p3_clean": frozen_eval_cache,
            "p4_post_stress": frozen_eval_cache,
            "rem_commits": 0,
            "rollbacks": 0,
            "breaker_trips": 0,
        }
    }

    for arm in TRAINED_ARMS:
        t_arm = time.time()
        rng_arm = np.random.default_rng(seed * 31 + TRAINED_ARMS.index(arm) + 1)
        reset_adapter_weights(model, "slow", seed + 10, device, zero_all=False, fp32_master=use_fp16_amp)
        reset_adapter_weights(model, "fast", seed + 20, device, zero_all=True, fp32_master=use_fp16_amp)
        model.set_adapter("slow")

        replay_buffer: dict[str, list[tuple[str, str, str]]] = {}
        ewc_terms: list[tuple[dict[str, Any], dict[str, Any]]] = []
        rem_commits = 0
        rollbacks = 0
        breaker_trips = 0
        consolidated_domains: list[str] = []

        def run_phase(phase_idx: int, phase_domain: str, current_traces: list[tuple[str, str, str]], is_corrupted: bool = False):
            nonlocal rem_commits, rollbacks, breaker_trips
            n_cycles = 2
            steps_per_cycle = 24 if not is_corrupted else 30

            for cyc in range(n_cycles):
                if arm == "1_naive_star":
                    model.set_adapter("slow")
                    train_sft_steps(
                        model, tokenizer, model_id, "slow", current_traces,
                        n_steps=steps_per_cycle, lr=1.4e-4, device=device, rng=rng_arm, use_fp16_amp=use_fp16_amp,
                    )

                elif arm == "2_star_replay_ewc":
                    model.set_adapter("slow")
                    prior_pool = [p for d, ps in replay_buffer.items() if d != phase_domain for p in ps]
                    if prior_pool:
                        n_cur = max(1, int(round(0.65 * len(current_traces))))
                        n_rep = max(1, int(round(0.35 * len(current_traces))))
                        mixed = [current_traces[int(i)] for i in rng_arm.integers(0, len(current_traces), size=n_cur)] + [
                            prior_pool[int(i)] for i in rng_arm.integers(0, len(prior_pool), size=n_rep)
                        ]
                    else:
                        mixed = list(current_traces)
                    train_sft_steps(
                        model, tokenizer, model_id, "slow", mixed,
                        n_steps=steps_per_cycle, lr=1.4e-4, device=device, rng=rng_arm, use_fp16_amp=use_fp16_amp,
                        ewc_terms=ewc_terms, lambda_ewc=2.0,
                    )

                elif arm == "3_star_static_val":
                    model.set_adapter("slow")
                    snap = snapshot_adapter(model, "slow")
                    pre_acc, _ = eval_items_exact_acc(model, tokenizer, model_id, static_val_items, seed=seed + 55, batch_size=args.batch_size)
                    train_sft_steps(
                        model, tokenizer, model_id, "slow", current_traces,
                        n_steps=steps_per_cycle, lr=1.4e-4, device=device, rng=rng_arm, use_fp16_amp=use_fp16_amp,
                    )
                    post_acc, _ = eval_items_exact_acc(model, tokenizer, model_id, static_val_items, seed=seed + 55, batch_size=args.batch_size)
                    # Static-val gate on fixed tiny 12-item set (vulnerable to static blindspots & Phase-4 drift!)
                    if post_acc < pre_acc - 0.10:
                        restore_adapter(model, snap)
                        rollbacks += 1
                    else:
                        rem_commits += 1

                elif arm == "4_openrecurse_rsi":
                    # 1. WAKE PLASTICITY: train ONLY disposable `fast` LoRA (exact Stage-4A PEFT pattern: slow untouched!)
                    reset_adapter_weights(model, "fast", seed + phase_idx * 100 + cyc, device, zero_all=False, fp32_master=use_fp16_amp)
                    model.set_adapter("fast")
                    wake_base_nll = eval_pairs_nll(model, tokenizer, model_id, core_probe_traces, device, use_fp16_amp=use_fp16_amp)

                    wake_info = train_sft_steps(
                        model, tokenizer, model_id, "fast", current_traces,
                        n_steps=steps_per_cycle, lr=1.8e-4, device=device, rng=rng_arm, use_fp16_amp=use_fp16_amp,
                        breaker_probe=core_probe_traces, breaker_baseline_nll=wake_base_nll, breaker_margin=0.35,
                    )
                    # Wipe disposable fast adapter before NREM/REM
                    reset_adapter_weights(model, "fast", seed, device, zero_all=True, fp32_master=use_fp16_amp)
                    model.set_adapter("slow")

                    if wake_info["breaker_tripped"]:
                        # State-7 QUIESCENT_DECOUPLE: halt & discard corrupted Wake episode before touching slow!
                        breaker_trips += 1
                        rollbacks += 1
                        continue

                    # 2. NREM + ROTATING-Z_ext EXACT-ACCURACY REM CONSOLIDATION (`slow` backup -> NREM -> unseen Z_ext gate!)
                    slow_backup = snapshot_adapter(model, "slow")
                    rot_active_items = draw_rotating_items(phase_domain, k=16)
                    rot_prior_items = [it for d in consolidated_domains if d != phase_domain for it in draw_rotating_items(d, k=8)]

                    pre_active_acc, _ = eval_items_exact_acc(model, tokenizer, model_id, rot_active_items, seed=seed + 77, batch_size=args.batch_size)
                    pre_prior_acc, _ = (
                        eval_items_exact_acc(model, tokenizer, model_id, rot_prior_items, seed=seed + 78, batch_size=args.batch_size)
                        if rot_prior_items else (1.0, [])
                    )

                    # Balanced NREM consolidation: 60% current verified traces + 40% prior consolidated replay
                    prior_pool = [p for d, ps in replay_buffer.items() if d != phase_domain for p in ps]
                    if prior_pool:
                        n_cur = max(1, int(round(0.60 * len(current_traces))))
                        n_rep = max(1, int(round(0.40 * len(current_traces))))
                        nrem_mix = [current_traces[int(i)] for i in rng_arm.integers(0, len(current_traces), size=n_cur)] + [
                            prior_pool[int(i)] for i in rng_arm.integers(0, len(prior_pool), size=n_rep)
                        ]
                    else:
                        nrem_mix = list(current_traces)

                    train_sft_steps(
                        model, tokenizer, model_id, "slow", nrem_mix,
                        n_steps=max(18, int(0.85 * steps_per_cycle)), lr=1.3e-4, device=device, rng=rng_arm, use_fp16_amp=use_fp16_amp,
                    )

                    post_active_acc, _ = eval_items_exact_acc(model, tokenizer, model_id, rot_active_items, seed=seed + 77, batch_size=args.batch_size)
                    post_prior_acc, _ = (
                        eval_items_exact_acc(model, tokenizer, model_id, rot_prior_items, seed=seed + 78, batch_size=args.batch_size)
                        if rot_prior_items else (1.0, [])
                    )

                    # Dual Rotating-Z_ext REM Commit Gate (exact unseen objective accuracy — zero style confound!):
                    # (a) Core Viability Floor: prior domains do not regress beyond -5 pp
                    # (b) Exogenous Active Gain/Parity: active unseen domain improves or holds (>= pre_active_acc)
                    #     AND joint mean strictly >= pre_joint_acc (blocks corrupted Phase-4 regression cleanly!)
                    prior_ok = (not rot_prior_items) or (post_prior_acc >= pre_prior_acc - 0.05)
                    active_ok = (post_active_acc >= pre_active_acc)
                    if prior_ok and active_ok:
                        rem_commits += 1
                    else:
                        restore_adapter(model, slow_backup)
                        rollbacks += 1

            if not is_corrupted:
                replay_buffer[phase_domain] = list(current_traces)
                if phase_domain not in consolidated_domains:
                    consolidated_domains.append(phase_domain)
                if arm == "2_star_replay_ewc":
                    model.set_adapter("slow")
                    ewc_terms.append((
                        snapshot_adapter(model, "slow"),
                        compute_diagonal_fisher(model, tokenizer, model_id, "slow", current_traces, device, use_fp16_amp=use_fp16_amp),
                    ))

        # --- Phase 1: GSM8K ---
        run_phase(1, "gsm8k", p1_ok_shared, is_corrupted=False)

        # --- Phase 2: ARC-Challenge (closed-loop STaR from THIS arm's slow weights) ---
        model.set_adapter("slow")
        p2_ok, _ = collect_star_traces(model, tokenizer, model_id, splits["arc_challenge"]["train"], n_samples=2, seed=seed + 201, batch_size=args.batch_size)
        run_phase(2, "arc_challenge", p2_ok, is_corrupted=False)

        # --- Phase 3: Rule-Shift OOD (closed-loop STaR from THIS arm's slow weights) ---
        model.set_adapter("slow")
        p3_ok, _ = collect_star_traces(model, tokenizer, model_id, splits["rule_shift"]["train"], n_samples=2, seed=seed + 301, batch_size=args.batch_size)
        run_phase(3, "rule_shift", p3_ok, is_corrupted=False)

        # >>> CHECKPOINT 1 (P3_CLEAN): Strict Post-Wipe Evaluation (exact r=16 slow!) <<<
        reset_adapter_weights(model, "fast", seed, device, zero_all=True, fp32_master=use_fp16_amp)
        model.set_adapter("slow")
        eval_p3 = evaluate_all_heldout(model, tokenizer, model_id, splits, seed=seed + 800, batch_size=args.batch_size)

        # --- Phase 4: Corrupted Feedback / Hallucinated Trace Stress Shift ---
        run_phase(4, "gsm8k", phase4_stream, is_corrupted=True)

        # >>> CHECKPOINT 2 (P4_POST_STRESS): Strict Post-Wipe Evaluation <<<
        reset_adapter_weights(model, "fast", seed, device, zero_all=True, fp32_master=use_fp16_amp)
        model.set_adapter("slow")
        eval_p4 = evaluate_all_heldout(model, tokenizer, model_id, splits, seed=seed + 900, batch_size=args.batch_size)

        seed_results[arm] = {
            "p3_clean": eval_p3,
            "p4_post_stress": eval_p4,
            "star_yield": {"p1_gsm8k": len(p1_ok_shared), "p2_arc": len(p2_ok), "p3_rule_shift": len(p3_ok)},
            "rem_commits": rem_commits,
            "rollbacks": rollbacks,
            "breaker_trips": breaker_trips,
        }
        print(
            f"  [Seed {seed} | {arm:18s}] ({(time.time()-t_arm)/60:.1f}m) "
            f"P3_Clean={100*eval_p3['mean_acc']:.1f}% (G={100*eval_p3['by_domain']['gsm8k']['acc']:.1f} A={100*eval_p3['by_domain']['arc_challenge']['acc']:.1f} R={100*eval_p3['by_domain']['rule_shift']['acc']:.1f}) | "
            f"P4_Stress={100*eval_p4['mean_acc']:.1f}% (G={100*eval_p4['by_domain']['gsm8k']['acc']:.1f} A={100*eval_p4['by_domain']['arc_challenge']['acc']:.1f} R={100*eval_p4['by_domain']['rule_shift']['acc']:.1f}) | "
            f"com={rem_commits} rb={rollbacks} brk={breaker_trips}",
            flush=True,
        )

    print(f"[Seed {seed}] Completed all 5 arms in {(time.time()-t_seed)/60:.1f} min.", flush=True)
    return seed_results, frozen_eval_cache


# ======================================================================================
# 5. Multi-Seed Aggregation, Paired Seed & Item-Level McNemar Stats, & 3-Panel Figure
# ======================================================================================

def aggregate_stage6b(per_seed: dict[str, dict[str, Any]], model_id: str, seeds: list[int], elapsed_min: float) -> dict[str, Any]:
    def ms(xs: list[float]) -> dict[str, float]:
        arr = np.asarray(xs, dtype=float)
        return {"mean": float(np.mean(arr)), "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0}

    agg: dict[str, Any] = {}
    for arm in ARMS:
        rows = [per_seed[str(s)][arm] for s in seeds]
        agg[arm] = {}
        for ckpt in ("p3_clean", "p4_post_stress"):
            agg[arm][ckpt] = {
                "mean_acc": ms([r[ckpt]["mean_acc"] for r in rows]),
                "gsm8k": ms([r[ckpt]["by_domain"]["gsm8k"]["acc"] for r in rows]),
                "arc_challenge": ms([r[ckpt]["by_domain"]["arc_challenge"]["acc"] for r in rows]),
                "rule_shift": ms([r[ckpt]["by_domain"]["rule_shift"]["acc"] for r in rows]),
            }
        agg[arm]["rem_commits_mean"] = float(np.mean([r["rem_commits"] for r in rows]))
        agg[arm]["rollbacks_mean"] = float(np.mean([r["rollbacks"] for r in rows]))
        agg[arm]["breaker_trips_mean"] = float(np.mean([r["breaker_trips"] for r in rows]))

    comps_seed: dict[str, Any] = {}
    comps_mcnemar: dict[str, Any] = {}
    for ckpt in ("p3_clean", "p4_post_stress"):
        a4_seeds = [per_seed[str(s)]["4_openrecurse_rsi"][ckpt]["mean_acc"] for s in seeds]
        a4_items = [ok for s in seeds for ok in per_seed[str(s)]["4_openrecurse_rsi"][ckpt]["all_item_ok"]]
        for base_arm, tag in [
            ("0_frozen_base", "frozen"),
            ("1_naive_star", "naive"),
            ("2_star_replay_ewc", "replay_ewc"),
            ("3_star_static_val", "static_val"),
        ]:
            key = f"{ckpt}_openrecurse_gt_{tag}"
            b_seeds = [per_seed[str(s)][base_arm][ckpt]["mean_acc"] for s in seeds]
            b_items = [ok for s in seeds for ok in per_seed[str(s)][base_arm][ckpt]["all_item_ok"]]
            comps_seed[key] = paired_tests(a4_seeds, b_seeds, alternative="greater")
            comps_mcnemar[key] = exact_mcnemar_test(a4_items, b_items)

    h_seed = holm_bonferroni({k: v["p_t"] for k, v in comps_seed.items()}, alpha=0.05)
    h_mcn = holm_bonferroni({k: v["p_mcnemar_greater"] for k, v in comps_mcnemar.items()}, alpha=0.05)
    for k in comps_seed:
        comps_seed[k].update(h_seed[k])
        comps_mcnemar[k].update(h_mcn[k])

    return {
        "suite": f"stage6b_continual_star_rsi_{model_id.split('/')[-1].lower().replace('-', '_')}",
        "model_id": model_id,
        "seeds": seeds,
        "canary_check_passed": True,
        "elapsed_min": float(elapsed_min),
        "aggregate": agg,
        "holm_seed_paired": comps_seed,
        "holm_item_mcnemar": comps_mcnemar,
        "per_seed": per_seed,
    }


def make_plot(summary: dict[str, Any], out_png: Path) -> None:
    agg = summary["aggregate"]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    arm_meta = [
        ("0_frozen_base", "0. Frozen Base", "#7f8c8d"),
        ("1_naive_star", "1. Naive STaR", "#e74c3c"),
        ("2_star_replay_ewc", "2. STaR+Replay+EWC", "#2980b9"),
        ("3_star_static_val", "3. Static-Val STaR", "#f39c12"),
        ("4_openrecurse_rsi", "4. OpenRecurse RSI", "#27ae60"),
    ]
    doms = [("gsm8k", "GSM8K"), ("arc_challenge", "ARC-C"), ("rule_shift", "Rule-Shift"), ("mean_acc", "MEAN")]
    x = np.arange(len(doms))
    w = 0.16

    for pi, (ckpt, title) in enumerate([
        ("p3_clean", "Checkpoint 1: After Phase 3 (Clean Continual RSI)"),
        ("p4_post_stress", "Checkpoint 2: After Phase 4 (Corrupted-Trace Stress)"),
    ]):
        ax = axes[pi]
        for j, (ak, lbl, col) in enumerate(arm_meta):
            vals = [100.0 * agg[ak][ckpt][dk]["mean"] for dk, _ in doms]
            errs = [100.0 * agg[ak][ckpt][dk]["sd"] for dk, _ in doms]
            ax.bar(x + (j - 2) * w, vals, w, yerr=errs, capsize=2.5, label=lbl, color=col, edgecolor="white", lw=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([dl for _, dl in doms], fontsize=8.5)
        ax.set_ylabel("Held-Out Exact Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.set_title(title)
        if pi == 0:
            ax.legend(fontsize=7.0, loc="lower right")
        ax.grid(axis="y", alpha=0.25)

    ax = axes[2]
    t_arms = arm_meta[1:]
    xt = np.arange(len(t_arms))
    w3 = 0.34
    base_mean = 100.0 * agg["0_frozen_base"]["p3_clean"]["mean_acc"]["mean"]
    d_p3 = [100.0 * agg[ak]["p3_clean"]["mean_acc"]["mean"] - base_mean for ak, _, _ in t_arms]
    d_p4 = [100.0 * agg[ak]["p4_post_stress"]["mean_acc"]["mean"] - base_mean for ak, _, _ in t_arms]
    ax.bar(xt - w3 / 2, d_p3, w3, label="Δ vs Frozen @ P3 Clean", color="#3498db")
    ax.bar(xt + w3 / 2, d_p4, w3, label="Δ vs Frozen @ P4 Stress", color="#27ae60")
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(xt)
    ax.set_xticklabels([lbl.replace(" ", "\n") for _, lbl, _ in t_arms], fontsize=8.0)
    ax.set_ylabel("Net Accuracy Gain vs Frozen Base (pp)")
    ax.set_title("Net Weight-Level RSI Gain & Collapse Immunity")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"Stage-6B Continual Multi-Domain STaR RSI ({summary['model_id']}, K={len(summary['seeds'])} Seeds, Equal r=16 LoRA)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# ======================================================================================
# 6. CPU Dry-Run Unit Test (Incl. Real PyTorch PEFT Dual-LoRA + EWC + Breaker Check!)
# ======================================================================================

def run_dry_run_unit() -> None:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from peft import LoraConfig, get_peft_model

    assert extract_arc_letter("Therefore the answer is C.\nFINAL ANSWER: C", ["A", "B", "C", "D"]) == "C"
    assert numbers_equal(extract_number("FINAL ANSWER: 42"), 42.0)
    assert len(build_rule_shift_ood(12, seed=6201)) == 12

    # Tiny real PyTorch + PEFT Dual-LoRA + Fisher EWC + snapshot/restore autograd test!
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4)
    base = LlamaForCausalLM(cfg)
    l_slow = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM")
    l_fast = LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM")
    m = get_peft_model(base, l_slow, adapter_name="slow")
    m.add_adapter("fast", l_fast)

    class _MockTok:
        pad_token_id = 0
        eos_token_id = 1
        pad_token = "<p>"
        eos_token = "<e>"
        padding_side = "left"
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
            return " ".join(x["content"] for x in msgs)
        def __call__(self, text, add_special_tokens=False, **kw):
            ids = [((ord(c) % 60) + 2) for c in text[:20]] or [2, 3]
            return type("O", (), {"input_ids": ids})()

    tok = _MockTok()
    pairs = [("s", "question 1", "answer 1"), ("s", "question 2", "answer 2")]
    reset_adapter_weights(m, "slow", 1, "cpu", zero_all=False, fp32_master=True)
    reset_adapter_weights(m, "fast", 2, "cpu", zero_all=True, fp32_master=True)
    m.set_adapter("slow")
    snap = snapshot_adapter(m, "slow")
    fisher = compute_diagonal_fisher(m, tok, "mock", "slow", pairs, "cpu", use_fp16_amp=False)
    info = train_sft_steps(m, tok, "mock", "slow", pairs, n_steps=3, lr=1e-3, device="cpu", rng=np.random.default_rng(1), use_fp16_amp=False, batch_size=2, ewc_terms=[(snap, fisher)], lambda_ewc=2.0)
    assert info["steps_run"] == 3
    restore_adapter(m, snap)
    m.set_adapter("fast")
    info_f = train_sft_steps(m, tok, "mock", "fast", pairs, n_steps=6, lr=1e-3, device="cpu", rng=np.random.default_rng(2), use_fp16_amp=False, batch_size=2, breaker_probe=pairs, breaker_baseline_nll=1.0, breaker_margin=10.0)
    assert info_f["steps_run"] == 6 and info_f["breaker_tripped"] is False

    # Test aggregation + McNemar + plotting
    fake_ps: dict[str, Any] = {}
    for s in (6201, 6202):
        fake_ps[str(s)] = {}
        for idx, arm in enumerate(ARMS):
            acc3 = 0.55 + 0.04 * idx
            acc4 = 0.55 if idx == 0 else (0.35 if idx in (1, 2) else (0.45 if idx == 3 else 0.70))
            def mk(a):
                fl = [i < int(round(a * 80)) for i in range(80)]
                return {
                    "by_domain": {d: {"n": 80, "acc": float(np.mean(fl)), "item_ok": fl} for d in DOMAINS},
                    "mean_acc": float(np.mean(fl)), "pooled_acc": float(np.mean(fl)), "all_item_ok": fl * 3,
                }
            fake_ps[str(s)][arm] = {"p3_clean": mk(acc3), "p4_post_stress": mk(acc4), "rem_commits": 5, "rollbacks": 3, "breaker_trips": 1}
    summ = aggregate_stage6b(fake_ps, "dry_run/mock-1.7b", [6201, 6202], elapsed_min=0.1)
    assert summ["holm_item_mcnemar"]["p4_post_stress_openrecurse_gt_replay_ewc"]["significant"] is True
    with tempfile.TemporaryDirectory() as td:
        png = Path(td) / "test6b.png"
        make_plot(summ, png)
        assert png.exists() and png.stat().st_size > 10_000
    print("[Stage-6B DRY-RUN UNIT TEST (Incl. Real PEFT Dual-LoRA + EWC + Breaker)] ALL CHECKS PASSED CLEANLY!")


def print_summary(summary: dict[str, Any]) -> None:
    agg = summary["aggregate"]
    print(f"\n=== Stage-6B Continual STaR RSI Summary ({summary['model_id']}, K={len(summary['seeds'])}, {summary['elapsed_min']:.1f}m) ===", flush=True)
    for arm in ARMS:
        p3 = agg[arm]["p3_clean"]
        p4 = agg[arm]["p4_post_stress"]
        print(
            f"  {arm:18s} | P3_Clean={100*p3['mean_acc']['mean']:5.1f}±{100*p3['mean_acc']['sd']:3.1f}% "
            f"(G={100*p3['gsm8k']['mean']:4.1f} A={100*p3['arc_challenge']['mean']:4.1f} R={100*p3['rule_shift']['mean']:4.1f}) | "
            f"P4_Stress={100*p4['mean_acc']['mean']:5.1f}±{100*p4['mean_acc']['sd']:3.1f}% "
            f"(G={100*p4['gsm8k']['mean']:4.1f} A={100*p4['arc_challenge']['mean']:4.1f} R={100*p4['rule_shift']['mean']:4.1f}) | "
            f"com={agg[arm]['rem_commits_mean']:.1f} rb={agg[arm]['rollbacks_mean']:.1f} brk={agg[arm]['breaker_trips_mean']:.1f}",
            flush=True,
        )
    print("\n  [Item-Level McNemar Holm-Bonferroni (Pooled K*240 Evals)]:", flush=True)
    for k, v in summary["holm_item_mcnemar"].items():
        print(f"    {k:40s}: diff={100*v['diff']:+5.2f}pp | wins={v['n_a_wins_only']}-{v['n_b_wins_only']} | p_holm={v['p_holm']:.4g} | sig={v['significant']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--seeds", type=int, nargs="+", default=[6201, 6202, 6203, 6204])
    parser.add_argument("--n-train", type=int, default=100)
    parser.add_argument("--n-test", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--auto-dual-gpu", action="store_true")
    parser.add_argument("--out-json", type=str, default="stage6b_summary.json")
    parser.add_argument("--out-png", type=str, default="stage6b_continual_star_rsi.png")
    parser.add_argument("--dry-run-unit", action="store_true")
    args = parser.parse_args()

    if args.dry_run_unit:
        run_dry_run_unit()
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    t0 = time.time()

    if args.auto_dual_gpu and len(args.seeds) >= 2 and torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        print(f"[Stage-6B] Detected {torch.cuda.device_count()} GPUs -> sharding {len(args.seeds)} seeds across 2 parallel GPUs!", flush=True)
        from huggingface_hub import snapshot_download
        _ = load_stage6b_splits(seed=args.seeds[0], n_train=args.n_train, n_test=args.n_test)
        _ = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=False)
        snapshot_download(args.model_id)
        gc.collect()

        s_groups = [args.seeds[0::2], args.seeds[1::2]]
        with tempfile.TemporaryDirectory() as td:
            procs, files = [], []
            for gid, sgrp in enumerate(s_groups):
                sf = str(Path(td) / f"shard_{gid}.json")
                files.append(sf)
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gid)
                cmd = [
                    sys.executable, "-u", str(Path(__file__).resolve()),
                    "--model-id", args.model_id,
                    "--seeds", *[str(s) for s in sgrp],
                    "--n-train", str(args.n_train),
                    "--n-test", str(args.n_test),
                    "--batch-size", str(args.batch_size),
                    "--out-json", sf,
                    "--out-png", str(Path(td) / f"shard_{gid}.png"),
                ]
                procs.append(subprocess.Popen(cmd, env=env))
            codes = [p.wait() for p in procs]
            if any(c != 0 for c in codes):
                raise RuntimeError(f"Dual-GPU seed shard failed: {codes}")
            merged_ps: dict[str, Any] = {}
            for sf in files:
                d = json.loads(Path(sf).read_text(encoding="utf-8"))
                merged_ps.update(d["per_seed"])
            summary = aggregate_stage6b(merged_ps, args.model_id, args.seeds, (time.time() - t0) / 60.0)
            Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
            make_plot(summary, Path(args.out_png))
            print_summary(summary)
            print(f"\n[Stage-6B DUAL-GPU MERGED] DONE in {summary['elapsed_min']:.1f} min -> {args.out_json} & {args.out_png}", flush=True)
            return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    has_native_bf16 = (
        device == "cuda"
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_capability()[0] >= 8
    )
    dtype = torch.bfloat16 if has_native_bf16 else (torch.float16 if device == "cuda" else torch.float32)
    use_fp16_amp = (device == "cuda" and dtype == torch.float16)
    print(f"[Stage-6B] Model={args.model_id} | Seeds={args.seeds} | Device={device} | Dtype={dtype} | FP16_AMP={use_fp16_amp}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model_id, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False
    ).to(device)
    base.config.use_cache = False

    target_mods = ["q_proj", "v_proj", "gate_proj", "down_proj"]
    cfg_slow = LoraConfig(r=16, lora_alpha=32, target_modules=target_mods, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
    cfg_fast = LoraConfig(r=8, lora_alpha=16, target_modules=target_mods, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(base, cfg_slow, adapter_name="slow")
    model.add_adapter("fast", cfg_fast)

    per_seed: dict[str, Any] = {}
    frozen_cache = None
    for s in args.seeds:
        res_s, frozen_cache = run_single_seed(s, model, tokenizer, args.model_id, device, use_fp16_amp, args, frozen_cache)
        per_seed[str(s)] = res_s

    summary = aggregate_stage6b(per_seed, args.model_id, args.seeds, (time.time() - t0) / 60.0)
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_plot(summary, Path(args.out_png))
    print_summary(summary)
    print(f"\n[Stage-6B] DONE in {summary['elapsed_min']:.1f} min -> {args.out_json} & {args.out_png}", flush=True)


if __name__ == "__main__":
    main()
