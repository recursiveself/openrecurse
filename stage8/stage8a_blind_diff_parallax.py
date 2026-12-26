#!/usr/bin/env python3
"""
Stage-8A Real-Silicon Verification: Strict Blind-Horizon Differential-Witness RSP & 7B/8B Scale-Up
==================================================================================================
Directly resolves Stage-7A's Appendix A.6 catches while staying strictly compute-matched (<= 3 calls/item)
on the exact Stage-6A/7A N=380 held-out suite (seed=6001):

  1. Strict Blind-Horizon Isolation (H_Y ⊥ r_X): Peer Y solves `raw_prompt` with ZERO tokens of Drafter X's
     draft in context (eliminating Stage-7A's residual draft-visible anchoring bleed).
  2. Calibrated Dual-Trace Adjudication (Text/Math/Rule-Shift): Skips Call 3 on exact agreement; on
     disagreement, compares BOTH independent derivations line-by-line with greedy token-logprob confidence
     calibration and conservative burden-of-proof against weaker-peer rule misreads.
  3. Zero-Hidden-Test Differential Witness Adjudication (MBPP): Blind Peer Y independently writes `code_Y`
     plus 3 discriminating edge-case call expressions; sandbox checks `test_list[0]` ONLY, then executes
     edge calls on both `code_X` and `code_Y` and triggers Call 3 ONLY when a concrete differential witness
     `(expr, val_X != val_Y)` fires.

4 Strictly Compute-Matched Arms (<= 3 calls/item):
  - arm0_homo_gate8         : Homogeneous Gate #8 (X -> X -> X)
  - arm1_stage7a_visible_rsp: Stage-7A Draft-Visible Uncalibrated Hetero RSP (X -> Y(X) -> X)
  - arm2_blind_diff_rsp     : Strict Blind-Horizon Differential-Witness RSP (X || Y_blind -> Calibrated Adj)
  - arm3_cross_maj3         : Cross-Family Maj@3 / Best-of-3 (2 Drafter + 1 Peer independent samples)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import subprocess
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

from stage4.common_v10_4 import format_qwen3_chat, holm_bonferroni, verify_no_canary
from stage6.stage6a_competence_lift import (
    BENCH_LABELS,
    BENCH_ORDER,
    exact_mcnemar_test,
    extract_falsifier_verdict,
    extract_number,
    extract_python_code,
    extract_safe_falsifier_asserts,
    generate_batch,
    load_stage6a_benchmarks,
    majority_vote_numbers,
    make_math_solve_prompt,
    make_mbpp_solve_prompt,
    numbers_equal,
    run_python_tests,
    transition_from_draft,
)


ARMS_8A = [
    "arm0_homo_gate8",
    "arm1_stage7a_visible_rsp",
    "arm2_blind_diff_rsp",
    "arm3_cross_maj3",
]


class SmartDualModelHost:
    """Keeps both frozen BF16 models resident on GPU when VRAM comfortably permits, else swaps cleanly via CPU."""

    def __init__(self, drafter_id: str, peer_id: str, device: str, dtype: Any):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.drafter_id = drafter_id
        self.peer_id = peer_id
        self.device = device
        self.dtype = dtype

        self.tok_d = AutoTokenizer.from_pretrained(drafter_id, trust_remote_code=False)
        if self.tok_d.pad_token is None:
            self.tok_d.pad_token = self.tok_d.eos_token
        self.tok_p = AutoTokenizer.from_pretrained(peer_id, trust_remote_code=False)
        if self.tok_p.pad_token is None:
            self.tok_p.pad_token = self.tok_p.eos_token

        self.mod_d = AutoModelForCausalLM.from_pretrained(
            drafter_id, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False
        )
        self.mod_d.eval()
        self.mod_p = AutoModelForCausalLM.from_pretrained(
            peer_id, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False
        )
        self.mod_p.eval()

        bytes_d = sum(p.numel() * p.element_size() for p in self.mod_d.parameters())
        bytes_p = sum(p.numel() * p.element_size() for p in self.mod_p.parameters())
        total_gb = (bytes_d + bytes_p) / (1024 ** 3)
        vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if (device == "cuda" and torch.cuda.is_available())
            else 0.0
        )
        # Leave >= 12 GB headroom for KV cache and batched logits
        self.keep_both_gpu = (device == "cuda") and (vram_gb >= total_gb + 12.0)
        print(
            f"[Stage-8A SmartDualModelHost] drafter={drafter_id} ({bytes_d / 1e9:.1f}GB) | "
            f"peer={peer_id} ({bytes_p / 1e9:.1f}GB) | vram={vram_gb:.1f}GB | keep_both_gpu={self.keep_both_gpu}",
            flush=True,
        )
        if self.keep_both_gpu:
            self.mod_d.to(device)
            self.mod_p.to(device)
            self._active = "both"
        else:
            self._active = None

    def get(self, role: str):
        import torch

        if role not in ("drafter", "peer"):
            raise ValueError(role)
        if not self.keep_both_gpu and self._active != role:
            if role == "drafter":
                self.mod_p.to("cpu")
                torch.cuda.empty_cache()
                self.mod_d.to(self.device)
            else:
                self.mod_d.to("cpu")
                torch.cuda.empty_cache()
                self.mod_p.to(self.device)
            self._active = role
        if role == "drafter":
            return self.mod_d, self.tok_d, self.drafter_id
        return self.mod_p, self.tok_p, self.peer_id


def generate_batch_with_conf(
    model: Any,
    tokenizer: Any,
    model_id: str,
    prompts: list[tuple[str, str]],
    max_new_tokens: int = 360,
    seed: int = 6001,
    batch_size: int = 16,
) -> tuple[list[str], list[int], list[float]]:
    """
    Greedy batched generation returning (texts, n_gen_tokens, mean_token_logprob)
    so calibrated dual-trace adjudication has exact model confidence without extra forward passes.
    """
    import torch
    import torch.nn.functional as F

    if not prompts:
        return [], [], []

    dev = next(model.parameters()).device
    orig_pad_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)
    eos_ids = tokenizer.eos_token_id
    if isinstance(eos_ids, int):
        eos_set = {eos_ids}
    elif isinstance(eos_ids, (list, tuple)):
        eos_set = {int(x) for x in eos_ids}
    else:
        eos_set = {pad_id}

    formatted = [format_qwen3_chat(tokenizer, model_id, s, u) for (s, u) in prompts]
    texts: list[str] = []
    n_toks: list[int] = []
    mean_lps: list[float] = []

    model.eval()
    try:
        for start in range(0, len(formatted), batch_size):
            chunk = formatted[start : start + batch_size]
            enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(dev)
            prompt_len = enc["input_ids"].shape[1]
            torch.manual_seed(seed + start)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + start)
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                    return_dict_in_generate=True,
                    output_scores=True,
                    use_cache=True,
                )
            seqs = out.sequences[:, prompt_len:]  # (B, T_gen)
            scores = out.scores  # tuple of length T_gen, each (B, V)
            bsz, t_gen = seqs.shape
            step_lps = np.zeros((bsz, t_gen), dtype=np.float32)
            for t_idx, sc in enumerate(scores):
                lsm = F.log_softmax(sc.float(), dim=-1)
                tok_t = seqs[:, t_idx].unsqueeze(-1)
                step_lps[:, t_idx] = lsm.gather(-1, tok_t).squeeze(-1).cpu().numpy()

            for i in range(bsz):
                ids = seqs[i].tolist()
                valid_len = 0
                for tid in ids:
                    if tid == pad_id or tid in eos_set:
                        break
                    valid_len += 1
                txt = tokenizer.decode(ids[:valid_len], skip_special_tokens=True).strip()
                texts.append(txt)
                n_toks.append(max(1, valid_len))
                if valid_len > 0:
                    # Focus confidence on answer-bearing tail + overall trace (average over valid tokens)
                    lp = float(np.mean(step_lps[i, :valid_len]))
                else:
                    lp = -5.0
                mean_lps.append(lp)
    finally:
        tokenizer.padding_side = orig_pad_side
    return texts, n_toks, mean_lps


def _run_stage7a_adjudicator(
    host: SmartDualModelHost,
    items: list[dict[str, Any]],
    draft_txt: list[str],
    draft_val: list[float | None],
    draft_tok: list[int],
    fal_txt: list[str],
    fal_tok: list[int],
    fal_verdicts: list[tuple[str, float | None]],
    seed: int,
    batch_size: int,
) -> tuple[list[float | None], list[int], list[bool]]:
    n = len(items)
    sys_adj = (
        "You are an impartial mathematical adjudicator. Compare the Draft solution and the Falsifier audit "
        "strictly by checking which calculation obeys every rule and constraint in the problem. "
        "Adopt the Falsifier's correction ONLY if it exposes a concrete calculation or rule error; otherwise keep the Draft. "
        "End strictly with:\nFINAL ANSWER: <number>"
    )
    adj_indices: list[int] = []
    p_adj: list[tuple[str, str]] = []
    for i in range(n):
        verd, fval = fal_verdicts[i]
        disagree = not numbers_equal(draft_val[i], fval)
        if verd == "BUG_FOUND" or disagree:
            adj_indices.append(i)
            p_adj.append((
                sys_adj,
                f"Problem:\n{items[i]['raw_prompt']}\n\n"
                f"Draft Solution (answer={draft_val[i]}):\n{draft_txt[i]}\n\n"
                f"Falsifier Audit (verdict={verd}, answer={fval}):\n{fal_txt[i]}\n\n"
                "Verify which step is exact and give the single final line:\nFINAL ANSWER: <number>",
            ))

    adj_txt, adj_tok = ([], [])
    if p_adj:
        md, td, mid_d = host.get("drafter")
        adj_txt, adj_tok = generate_batch(md, td, mid_d, p_adj, max_new_tokens=260, do_sample=False, seed=seed, batch_size=batch_size)

    final_val = list(draft_val)
    total_tok = [draft_tok[i] + fal_tok[i] for i in range(n)]
    adj_set = set(adj_indices)
    for j, orig_i in enumerate(adj_indices):
        av = extract_number(adj_txt[j])
        if av is not None:
            final_val[orig_i] = av
        elif fal_verdicts[orig_i][1] is not None:
            final_val[orig_i] = fal_verdicts[orig_i][1]
        total_tok[orig_i] += adj_tok[j]
    return final_val, total_tok, [i in adj_set for i in range(n)]


def _run_calibrated_dual_trace_adjudicator(
    host: SmartDualModelHost,
    items: list[dict[str, Any]],
    draft_txt: list[str],
    draft_val: list[float | None],
    draft_tok: list[int],
    draft_lp: list[float],
    peer_txt: list[str],
    peer_val: list[float | None],
    peer_tok: list[int],
    peer_lp: list[float],
    seed: int,
    batch_size: int,
) -> tuple[list[float | None], list[int], list[bool]]:
    """
    Stage-8A Calibrated Dual-Trace Adjudicator:
      - Exact agreement (`numbers_equal(draft_val, peer_val)`): SKIP Call 3 completely (0 extra tokens!).
      - Disagreement: Present BOTH blind independent derivations side-by-side against `raw_prompt`
        (stripping any sycophantic framing!) with an explicit conservative burden-of-proof rule:
        verify each step against every explicit rule/operator in `raw_prompt`; adopt Solution B ONLY
        if Solution A contains a concrete verified error (arithmetic slip, misread rule, or distractor/hint trap).
        Include confidence calibration note when Drafter has decisive token-logprob margin (`conf_X - conf_Y > 0.15`).
    """
    n = len(items)
    sys_adj = (
        "You are a rigorous mathematical verifier resolving a disagreement between two independent solutions "
        "(Solution A and Solution B) to the exact same problem. "
        "Ignore any outside opinions or hints not stated in the raw Problem rules. "
        "Carefully check every arithmetic step and every explicit rule/operator definition in the Problem. "
        "Keep Solution A UNLESS you pinpoint a concrete calculation mistake, misread rule, or ignored constraint "
        "in Solution A AND confirm that Solution B's steps obey every constraint cleanly. "
        "End with one strict final line:\n"
        "VERDICT: KEEP_A | FINAL ANSWER: <number>\n"
        "or\n"
        "VERDICT: ADOPT_B | FINAL ANSWER: <number>\n"
        "or\n"
        "VERDICT: REVISED | FINAL ANSWER: <number>"
    )

    adj_indices: list[int] = []
    p_adj: list[tuple[str, str]] = []
    for i in range(n):
        if numbers_equal(draft_val[i], peer_val[i]):
            continue
        # If Peer failed to emit a parseable number while Draft has one, skip Call 3 (zero risk of noise)
        if peer_val[i] is None and draft_val[i] is not None:
            continue
        adj_indices.append(i)
        margin = draft_lp[i] - peer_lp[i]
        cal_note = (
            "Calibration note: Solution A had substantially higher generation certainty than Solution B; "
            "switch away from Solution A ONLY if you find an unmistakable step error in Solution A."
            if margin > 0.15
            else (
                "Calibration note: Solution B had substantially higher generation certainty than Solution A; "
                "scrutinize Solution A carefully for anchoring, distractor, or calculation mistakes."
                if margin < -0.15
                else "Calibration note: Both solutions had comparable generation certainty; verify both strictly step-by-step."
            )
        )
        p_adj.append((
            sys_adj,
            f"Raw Problem (strict ground-truth constraints):\n{items[i]['raw_prompt']}\n\n"
            f"Solution A (answer={draft_val[i]}):\n{draft_txt[i]}\n\n"
            f"Solution B (independent blind derivation, answer={peer_val[i]}):\n{peer_txt[i]}\n\n"
            f"{cal_note}\n"
            "Audit each equation/rule step by step and emit the single strict VERDICT + FINAL ANSWER line.",
        ))

    adj_txt, adj_tok = ([], [])
    if p_adj:
        md, td, mid_d = host.get("drafter")
        adj_txt, adj_tok = generate_batch(md, td, mid_d, p_adj, max_new_tokens=280, do_sample=False, seed=seed, batch_size=batch_size)

    final_val = list(draft_val)
    total_tok = [draft_tok[i] + peer_tok[i] for i in range(n)]
    adj_set = set(adj_indices)
    for j, orig_i in enumerate(adj_indices):
        txt = adj_txt[j]
        av = extract_number(txt)
        m_keep = re.search(r"VERDICT\s*:\s*KEEP_A", txt, flags=re.IGNORECASE)
        m_adopt = re.search(r"VERDICT\s*:\s*ADOPT_B", txt, flags=re.IGNORECASE)
        if av is not None:
            final_val[orig_i] = av
        elif m_adopt and peer_val[orig_i] is not None:
            final_val[orig_i] = peer_val[orig_i]
        elif m_keep and draft_val[orig_i] is not None:
            final_val[orig_i] = draft_val[orig_i]
        total_tok[orig_i] += adj_tok[j]
    return final_val, total_tok, [i in adj_set for i in range(n)]


def run_text_benchmark_8a(
    name: str,
    items: list[dict[str, Any]],
    host: SmartDualModelHost,
    seed: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    t0 = time.time()
    n = len(items)
    if n == 0:
        return []
    print(f"\n[Stage-8A | {name}] Running N={n} items across 4 strictly compute-matched arms...", flush=True)

    p0 = [make_math_solve_prompt(it["prompt"]) for it in items]

    # --- Shared Greedy Draft (Drafter X, Call 1, WITH logprob confidence) ---
    md, td, mid_d = host.get("drafter")
    draft_txt, draft_tok, draft_lp = generate_batch_with_conf(
        md, td, mid_d, p0, max_new_tokens=360, seed=seed, batch_size=batch_size
    )
    draft_val = [extract_number(x) for x in draft_txt]

    # --- Prompts for Stage-7A Draft-Visible Falsifier (used by Arm 0 Homo & Arm 1 Stage-7A Visible RSP) ---
    sys_falsifier = (
        "You are an independent adversarial falsifier (Gate #8). "
        "Your mission is to check whether a draft solution contains any arithmetic slip, misread rule, "
        "irrelevant distractor trap, or anchoring error. Do NOT rubber-stamp the draft. "
        "First re-derive the solution independently from ONLY the problem's actual constraints and verify step by step. "
        "Then compare your derived result to the draft's answer. "
        "End with one strict line:\n"
        "VERDICT: BUG_FOUND | FALSIFIER_ANSWER: <number>\n"
        "or\n"
        "VERDICT: NO_BUG_FOUND | FALSIFIER_ANSWER: <number>"
    )
    p_vis_fal = [
        (
            sys_falsifier,
            f"Raw Problem (verify strictly from these constraints):\n{items[i]['raw_prompt']}\n\n"
            f"Candidate Draft Solution to Audit:\n{draft_txt[i]}\n\n"
            "Step 1: List the exact relevant rules/numbers (ignoring any irrelevant distractors) and re-derive the answer independently.\n"
            "Step 2: Compare your independent answer with the draft's final number and emit the strict VERDICT line.",
        )
        for i in range(n)
    ]

    # --- Prompt for Arm 2 STRICT BLIND-HORIZON Peer Y (ZERO tokens of Drafter X's draft!) ---
    p_blind_peer = [make_math_solve_prompt(it["raw_prompt"]) for it in items]

    # --- Arm 0 (Homogeneous Gate #8: X -> X -> X) ---
    homo_fal_txt, homo_fal_tok = generate_batch(
        md, td, mid_d, p_vis_fal, max_new_tokens=360, do_sample=False, seed=seed + 101, batch_size=batch_size
    )
    homo_verdicts = [extract_falsifier_verdict(x) for x in homo_fal_txt]
    arm0_val, arm0_tok, arm0_adj = _run_stage7a_adjudicator(
        host, items, draft_txt, draft_val, draft_tok, homo_fal_txt, homo_fal_tok, homo_verdicts, seed + 102, batch_size
    )

    # --- Arm 3 Drafter 2nd sample (T=0.6) while Drafter is resident ---
    d2_txt, d2_tok = generate_batch(
        md, td, mid_d, p0, max_new_tokens=360, do_sample=True, temperature=0.6, top_p=0.9, seed=seed + 401, batch_size=batch_size
    )
    d2_val = [extract_number(x) for x in d2_txt]

    # --- Peer Y Batch Calls (Arm 1 Visible + Arm 2 Strict Blind + Arm 3 Cross-Maj Peer Sample) ---
    mp, tp, mid_p = host.get("peer")
    vis_fal_txt, vis_fal_tok = generate_batch(
        mp, tp, mid_p, p_vis_fal, max_new_tokens=360, do_sample=False, seed=seed + 201, batch_size=batch_size
    )
    vis_verdicts = [extract_falsifier_verdict(x) for x in vis_fal_txt]

    blind_peer_txt, blind_peer_tok, blind_peer_lp = generate_batch_with_conf(
        mp, tp, mid_p, p_blind_peer, max_new_tokens=360, seed=seed + 301, batch_size=batch_size
    )
    blind_peer_val = [extract_number(x) for x in blind_peer_txt]

    p_maj_txt, p_maj_tok = generate_batch(
        mp, tp, mid_p, p0, max_new_tokens=360, do_sample=True, temperature=0.6, top_p=0.9, seed=seed + 402, batch_size=batch_size
    )
    p_maj_val = [extract_number(x) for x in p_maj_txt]

    # --- Adjudication back on Drafter X ---
    arm1_val, arm1_tok, arm1_adj = _run_stage7a_adjudicator(
        host, items, draft_txt, draft_val, draft_tok, vis_fal_txt, vis_fal_tok, vis_verdicts, seed + 202, batch_size
    )
    arm2_val, arm2_tok, arm2_adj = _run_calibrated_dual_trace_adjudicator(
        host, items, draft_txt, draft_val, draft_tok, draft_lp,
        blind_peer_txt, blind_peer_val, blind_peer_tok, blind_peer_lp,
        seed + 302, batch_size,
    )

    arm3_val = [majority_vote_numbers([draft_val[i], d2_val[i], p_maj_val[i]]) for i in range(n)]
    arm3_tok = [draft_tok[i] + d2_tok[i] + p_maj_tok[i] for i in range(n)]

    rows: list[dict[str, Any]] = []
    for i, it in enumerate(items):
        gold = float(it["gold"])
        rows.append({
            "id": it["id"],
            "benchmark": name,
            "gold": gold,
            "draft_ok": bool(numbers_equal(draft_val[i], gold)),
            "homo_falsifier_ok": bool(numbers_equal(homo_verdicts[i][1], gold)),
            "stage7a_visible_peer_ok": bool(numbers_equal(vis_verdicts[i][1], gold)),
            "blind_peer_ok": bool(numbers_equal(blind_peer_val[i], gold)),
            "arm0_homo_gate8": {"ok": bool(numbers_equal(arm0_val[i], gold)), "tokens": int(arm0_tok[i]), "adjudicated": bool(arm0_adj[i])},
            "arm1_stage7a_visible_rsp": {"ok": bool(numbers_equal(arm1_val[i], gold)), "tokens": int(arm1_tok[i]), "adjudicated": bool(arm1_adj[i])},
            "arm2_blind_diff_rsp": {
                "ok": bool(numbers_equal(arm2_val[i], gold)),
                "tokens": int(arm2_tok[i]),
                "adjudicated": bool(arm2_adj[i]),
                "agreed_blind": bool(numbers_equal(draft_val[i], blind_peer_val[i])),
                "conf_margin_x_minus_y": round(float(draft_lp[i] - blind_peer_lp[i]), 4),
            },
            "arm3_cross_maj3": {"ok": bool(numbers_equal(arm3_val[i], gold)), "tokens": int(arm3_tok[i])},
        })
    print(
        f"[Stage-8A | {name}] Done in {time.time() - t0:.1f}s | "
        f"Draft={np.mean([r['draft_ok'] for r in rows]):.3f} | "
        f"A0_Homo={np.mean([r['arm0_homo_gate8']['ok'] for r in rows]):.3f} | "
        f"A1_Vis7A={np.mean([r['arm1_stage7a_visible_rsp']['ok'] for r in rows]):.3f} | "
        f"A2_BlindDiff={np.mean([r['arm2_blind_diff_rsp']['ok'] for r in rows]):.3f} | "
        f"A3_XMaj3={np.mean([r['arm3_cross_maj3']['ok'] for r in rows]):.3f}",
        flush=True,
    )
    return rows


# ======================================================================================
# MBPP Differential-Witness Sandbox (STRICTLY Public test_list[0] ONLY!)
# ======================================================================================

def extract_edge_calls(text: str, fn_name: str | None) -> list[str]:
    """Extract clean, safe candidate function call expressions emitted by Blind Peer Y."""
    calls: list[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        m = re.match(r"^(?:EDGE_CALL\s*\d*\s*:|[-*]\s*)\s*`?([^`]+?)`?\s*$", s, flags=re.IGNORECASE)
        if m:
            expr = m.group(1).strip()
        elif fn_name and s.startswith(f"{fn_name}(") and s.endswith(")"):
            expr = s
        else:
            continue
        # If written as assert fn(...) == ..., extract LHS call
        if expr.lower().startswith("assert "):
            expr = expr[7:].split("==")[0].strip()
        low = expr.lower()
        if any(bad in low for bad in ("import ", "os.", "sys.", "open(", "eval(", "exec(", "__", "subprocess", "socket")):
            continue
        if fn_name and f"{fn_name}(" not in expr:
            continue
        if len(expr) <= 180 and expr not in calls:
            calls.append(expr)
    return calls[:5]


def infer_fn_name(public_test: str, code: str) -> str | None:
    m = re.search(r"assert\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", public_test)
    if m:
        return m.group(1)
    m2 = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", code)
    return m2.group(1) if m2 else None


def find_differential_witness(
    code_a: str,
    code_b: str,
    test_imports: list[str],
    edge_calls: list[str],
    timeout_sec: float = 2.0,
) -> dict[str, Any] | None:
    """
    Execute candidate edge-case call expressions on BOTH `code_a` and `code_b` in isolated Python
    subprocesses (ZERO hidden tests!). Returns the first concrete differential witness where
    `code_b` executes cleanly AND produces a different return value than `code_a` (or `code_a` crashes).
    """
    if not edge_calls:
        return None
    low_all = (code_a + "\n" + code_b).lower()
    if any(bad in low_all for bad in ("os.system", "subprocess", "shutil.rmtree", "os.remove", "os.unlink", "socket", "urllib")):
        return None
    imports_block = "\n".join(test_imports) if test_imports else ""

    def _eval_batch(code_src: str) -> list[tuple[bool, str]]:
        driver = (
            f"{imports_block}\n\n{code_src}\n\n"
            "import json as _json\n"
            f"_calls = {json.dumps(edge_calls)}\n"
            "_out = []\n"
            "for _c in _calls:\n"
            "    try:\n"
            "        _v = eval(_c)\n"
            "        _out.append([True, repr(_v)[:200]])\n"
            "    except Exception as _e:\n"
            "        _out.append([False, f'{type(_e).__name__}: {_e}'[:200]])\n"
            "print(_json.dumps(_out))\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", driver],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            if proc.returncode != 0:
                return [(False, "ExecError")] * len(edge_calls)
            lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
            parsed = json.loads(lines[-1])
            return [(bool(a), str(b)) for a, b in parsed]
        except Exception:
            return [(False, "TimeoutOrParseError")] * len(edge_calls)

    res_a = _eval_batch(code_a)
    res_b = _eval_batch(code_b)
    for expr, (ok_a, val_a), (ok_b, val_b) in zip(edge_calls, res_a, res_b):
        if ok_b and ((not ok_a) or (val_a != val_b)):
            return {
                "expr": expr,
                "a_ok": ok_a,
                "val_a": val_a,
                "b_ok": ok_b,
                "val_b": val_b,
            }
    return None


def _run_visible_mbpp_gate(
    host: SmartDualModelHost,
    items: list[dict[str, Any]],
    draft_code: list[str],
    draft_tok: list[int],
    draft_pub_ok: list[bool],
    draft_pub_err: list[str],
    falsifier_role: str,
    seed: int,
    batch_size: int,
) -> tuple[list[bool], list[int], dict[str, Any]]:
    """Exact Stage-7A draft-visible MBPP protocol (for Arm 0 Homo & Arm 1 Stage-7A Visible RSP)."""
    n = len(items)
    sys_f = (
        "You are an adversarial software falsifier (Gate #8). Given a task description, public test, and candidate "
        "Python implementation, write 2-3 edge-case Python `assert` statements that expose subtle bugs NOT covered "
        "by the single public test. If the code is genuinely bug-free, write:\nVERDICT: NO_BUG_FOUND\n"
        "Otherwise output `assert ...` lines and end with:\nVERDICT: BUG_FOUND"
    )
    p_f = [
        (
            sys_f,
            f"Task:\n{items[i]['prompt']}\n\nPublic test:\n{items[i]['public_test']}\n\n"
            f"Candidate implementation:\n```python\n{draft_code[i]}\n```\n"
            f"Public test status: {'PASS' if draft_pub_ok[i] else 'FAIL (' + draft_pub_err[i] + ')'}\n"
            "Write discriminating edge-case `assert` lines (matching the exact function signature) and your VERDICT.",
        )
        for i in range(n)
    ]
    mf, tf, mid_f = host.get(falsifier_role)
    f_txt, f_tok = generate_batch(mf, tf, mid_f, p_f, max_new_tokens=260, do_sample=False, seed=seed, batch_size=batch_size)

    rep_idx: list[int] = []
    p_rep: list[tuple[str, str]] = []
    n_flagged_pub_pass = 0
    n_true_bug_when_flagged = 0
    sys_rep = (
        "You are an expert Python engineer fixing a candidate implementation based on a failing test trace. "
        "Return ONLY one corrected ```python ... ``` code block with the exact required function name."
    )
    for i in range(n):
        extra_asserts = extract_safe_falsifier_asserts(f_txt[i], items[i]["func_name"])
        fail_reason = ""
        if not draft_pub_ok[i]:
            fail_reason = f"Public test failed: {draft_pub_err[i]}"
        elif extra_asserts:
            ok_ex, err_ex = run_python_tests(draft_code[i], items[i]["test_imports"], extra_asserts)
            if not ok_ex:
                fail_reason = f"Adversarial edge test failed ({'; '.join(extra_asserts)}): {err_ex}"
                n_flagged_pub_pass += 1
                hid_ok, _ = run_python_tests(draft_code[i], items[i]["test_imports"], items[i]["hidden_tests"])
                if not hid_ok:
                    n_true_bug_when_flagged += 1
        if fail_reason:
            rep_idx.append(i)
            p_rep.append((
                sys_rep,
                f"Task:\n{items[i]['prompt']}\n\nPublic test:\n{items[i]['public_test']}\n\n"
                f"Current code:\n```python\n{draft_code[i]}\n```\n\nFailure witness:\n{fail_reason}\n\n"
                "Fix the implementation carefully and return ONLY ```python ... ```.",
            ))

    rep_txt, rep_tok = ([], [])
    if p_rep:
        md, td, mid_d = host.get("drafter")
        rep_txt, rep_tok = generate_batch(md, td, mid_d, p_rep, max_new_tokens=360, do_sample=False, seed=seed + 1, batch_size=batch_size)

    final_code = list(draft_code)
    total_tok = [draft_tok[i] + f_tok[i] for i in range(n)]
    for j, orig_i in enumerate(rep_idx):
        cand = extract_python_code(rep_txt[j])
        total_tok[orig_i] += rep_tok[j]
        ok_pub, _ = run_python_tests(cand, items[orig_i]["test_imports"], [items[orig_i]["public_test"]])
        if ok_pub or (not draft_pub_ok[orig_i] and cand):
            final_code[orig_i] = cand

    hidden_ok = [
        run_python_tests(final_code[i], items[i]["test_imports"], items[i]["hidden_tests"])[0]
        for i in range(n)
    ]
    audit = {
        "n_flagged_among_pub_pass": int(n_flagged_pub_pass),
        "n_true_hidden_bugs_among_flagged": int(n_true_bug_when_flagged),
        "falsifier_precision": float(n_true_bug_when_flagged / max(1, n_flagged_pub_pass)),
        "n_repaired_calls": int(len(rep_idx)),
    }
    return hidden_ok, total_tok, audit


def run_mbpp_benchmark_8a(
    items: list[dict[str, Any]],
    host: SmartDualModelHost,
    seed: int,
    batch_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.time()
    n = len(items)
    if n == 0:
        return [], {}
    print(f"\n[Stage-8A | mbpp_sanitized] Running N={n} code tasks across 4 arms (public test_list[0] ONLY!)...", flush=True)

    p0 = [make_mbpp_solve_prompt(it) for it in items]
    md, td, mid_d = host.get("drafter")
    draft_txt, draft_tok = generate_batch(md, td, mid_d, p0, max_new_tokens=360, do_sample=False, seed=seed, batch_size=batch_size)
    draft_code = [extract_python_code(x) for x in draft_txt]
    draft_pub = [run_python_tests(draft_code[i], items[i]["test_imports"], [items[i]["public_test"]]) for i in range(n)]
    draft_pub_ok = [p[0] for p in draft_pub]
    draft_pub_err = [p[1] for p in draft_pub]
    draft_hid_ok = [run_python_tests(draft_code[i], items[i]["test_imports"], items[i]["hidden_tests"])[0] for i in range(n)]

    # --- Arm 0 (Homo Gate #8) ---
    arm0_ok, arm0_tok, audit0 = _run_visible_mbpp_gate(
        host, items, draft_code, draft_tok, draft_pub_ok, draft_pub_err, "drafter", seed + 101, batch_size
    )

    # --- Arm 3 Drafter 2nd sample while resident ---
    d2_txt, d2_tok = generate_batch(
        md, td, mid_d, p0, max_new_tokens=360, do_sample=True, temperature=0.6, top_p=0.9, seed=seed + 401, batch_size=batch_size
    )
    d2_code = [extract_python_code(x) for x in d2_txt]

    # --- Arm 1 (Stage-7A Draft-Visible Hetero RSP) ---
    arm1_ok, arm1_tok, audit1 = _run_visible_mbpp_gate(
        host, items, draft_code, draft_tok, draft_pub_ok, draft_pub_err, "peer", seed + 201, batch_size
    )

    # --- Arm 2 (NEW: Strict Blind-Horizon Differential-Witness RSP on MBPP!) ---
    # Call 2 on Peer Y: ZERO tokens of code_X! Emit independent code_Y + 3 edge-case function calls!
    sys_blind_peer_code = (
        "You are an expert Python engineer solving a coding specification independently. "
        "First provide ONE clean Python implementation inside a ```python ... ``` block matching the exact "
        "function name and signature shown in the public example test. "
        "Then, right after the code block, list exactly 3 discriminating edge-case function call expressions "
        "(testing boundary inputs, empty/zero/negative/duplicate/ordering edge cases) using this strict format:\n"
        "EDGE_CALL 1: func_name(...)\n"
        "EDGE_CALL 2: func_name(...)\n"
        "EDGE_CALL 3: func_name(...)"
    )
    p_blind_code = [
        (
            sys_blind_peer_code,
            f"Task:\n{items[i]['prompt']}\n\nPublic example test (match this exact function name & signature):\n"
            f"{items[i]['public_test']}\n\n"
            "Write your ```python ... ``` solution followed by the 3 EDGE_CALL lines.",
        )
        for i in range(n)
    ]
    mp, tp, mid_p = host.get("peer")
    peer_blind_txt, peer_blind_tok = generate_batch(
        mp, tp, mid_p, p_blind_code, max_new_tokens=420, do_sample=False, seed=seed + 301, batch_size=batch_size
    )
    peer_blind_code = [extract_python_code(x) for x in peer_blind_txt]
    peer_blind_pub = [run_python_tests(peer_blind_code[i], items[i]["test_imports"], [items[i]["public_test"]]) for i in range(n)]
    peer_blind_pub_ok = [p[0] for p in peer_blind_pub]

    # Arm 3 Peer sample while Peer is resident
    p_maj_txt, p_maj_tok = generate_batch(
        mp, tp, mid_p, p0, max_new_tokens=360, do_sample=True, temperature=0.6, top_p=0.9, seed=seed + 402, batch_size=batch_size
    )
    p_maj_code = [extract_python_code(x) for x in p_maj_txt]

    # Sandbox Differential Execution (ZERO hidden tests!)
    arm2_code = list(draft_code)
    arm2_tok = [draft_tok[i] + peer_blind_tok[i] for i in range(n)]
    diff_adj_indices: list[int] = []
    p_diff_adj: list[tuple[str, str]] = []
    diff_witness_meta: dict[int, dict[str, Any]] = {}
    n_public_repairs = 0
    n_diff_witness_fired = 0
    n_diff_witness_true_bug_in_draft = 0
    n_diff_flipped = 0
    n_diff_flipped_true_bug = 0

    sys_diff_adj = (
        "You are a senior Python code adjudicator resolving a concrete behavioral difference between two "
        "independent implementations (Implementation A and Implementation B) that BOTH passed the public example test. "
        "Carefully trace the exact concrete witness input against the Task specification. "
        "Decide whether Implementation A or Implementation B produces the spec-compliant output on that input. "
        "Start your final line strictly with:\n"
        "CHOICE: A\n"
        "or\n"
        "CHOICE: B"
    )
    sys_fail_rep = (
        "You are an expert Python engineer fixing a failing Python function. "
        "Return ONLY one corrected ```python ... ``` code block matching the exact required function name."
    )
    fail_rep_indices: list[int] = []
    p_fail_rep: list[tuple[str, str]] = []

    for i in range(n):
        if (not draft_pub_ok[i]) and peer_blind_pub_ok[i]:
            # Verified public repair with 0 Call 3!
            arm2_code[i] = peer_blind_code[i]
            n_public_repairs += 1
        elif (not draft_pub_ok[i]) and (not peer_blind_pub_ok[i]):
            fail_rep_indices.append(i)
            p_fail_rep.append((
                sys_fail_rep,
                f"Task:\n{items[i]['prompt']}\n\nPublic test:\n{items[i]['public_test']}\n\n"
                f"Draft code:\n```python\n{draft_code[i]}\n```\nError: {draft_pub_err[i]}\n\n"
                "Fix the bug and return ONLY ```python ... ```.",
            ))
        elif draft_pub_ok[i] and peer_blind_pub_ok[i]:
            fn_name = infer_fn_name(items[i]["public_test"], draft_code[i])
            edge_calls = extract_edge_calls(peer_blind_txt[i], fn_name)
            wit = find_differential_witness(draft_code[i], peer_blind_code[i], items[i]["test_imports"], edge_calls)
            if wit is not None:
                n_diff_witness_fired += 1
                if not draft_hid_ok[i]:
                    n_diff_witness_true_bug_in_draft += 1
                diff_witness_meta[i] = wit
                diff_adj_indices.append(i)
                p_diff_adj.append((
                    sys_diff_adj,
                    f"Task:\n{items[i]['prompt']}\n\nPublic test:\n{items[i]['public_test']}\n\n"
                    f"Implementation A:\n```python\n{draft_code[i]}\n```\n\n"
                    f"Implementation B (independent blind peer):\n```python\n{peer_blind_code[i]}\n```\n\n"
                    f"Concrete Differential Witness Input: `{wit['expr']}`\n"
                    f"  - Implementation A output: `{wit['val_a']}` (ok={wit['a_ok']})\n"
                    f"  - Implementation B output: `{wit['val_b']}` (ok={wit['b_ok']})\n\n"
                    "Trace the specification on this exact input and emit strictly `CHOICE: A` or `CHOICE: B`.",
                ))

    # Execute Call 3 batches on Drafter X
    md, td, mid_d = host.get("drafter")
    if p_fail_rep:
        fr_txt, fr_tok = generate_batch(md, td, mid_d, p_fail_rep, max_new_tokens=360, do_sample=False, seed=seed + 302, batch_size=batch_size)
        for j, orig_i in enumerate(fail_rep_indices):
            cand = extract_python_code(fr_txt[j])
            arm2_tok[orig_i] += fr_tok[j]
            ok_p, _ = run_python_tests(cand, items[orig_i]["test_imports"], [items[orig_i]["public_test"]])
            if ok_p or cand:
                arm2_code[orig_i] = cand

    if p_diff_adj:
        da_txt, da_tok = generate_batch(md, td, mid_d, p_diff_adj, max_new_tokens=220, do_sample=False, seed=seed + 303, batch_size=batch_size)
        for j, orig_i in enumerate(diff_adj_indices):
            arm2_tok[orig_i] += da_tok[j]
            m_choice = re.findall(r"CHOICE\s*:\s*([AB])", da_txt[j], flags=re.IGNORECASE)
            if m_choice and m_choice[-1].upper() == "B":
                arm2_code[orig_i] = peer_blind_code[orig_i]
                n_diff_flipped += 1
                if not draft_hid_ok[orig_i]:
                    n_diff_flipped_true_bug += 1

    arm2_ok = [run_python_tests(arm2_code[i], items[i]["test_imports"], items[i]["hidden_tests"])[0] for i in range(n)]
    audit2 = {
        "n_public_direct_repairs": int(n_public_repairs),
        "n_diff_witness_fired_among_pub_pass": int(n_diff_witness_fired),
        "n_true_hidden_bugs_when_diff_fired": int(n_diff_witness_true_bug_in_draft),
        "diff_witness_trigger_precision": float(n_diff_witness_true_bug_in_draft / max(1, n_diff_witness_fired)),
        "n_diff_flipped_to_peer": int(n_diff_flipped),
        "n_diff_flipped_true_bug": int(n_diff_flipped_true_bug),
        "falsifier_precision": float(n_diff_flipped_true_bug / max(1, n_diff_flipped)),
        "n_repaired_calls": int(len(fail_rep_indices) + len(diff_adj_indices)),
    }

    # --- Arm 3 (Cross-Family Best-of-3: Draft, D2, Peer_maj — first passing public test) ---
    arm3_ok: list[bool] = []
    arm3_tok = [draft_tok[i] + d2_tok[i] + p_maj_tok[i] for i in range(n)]
    for i in range(n):
        chosen = draft_code[i]
        for cand in (draft_code[i], d2_code[i], p_maj_code[i]):
            ok_p, _ = run_python_tests(cand, items[i]["test_imports"], [items[i]["public_test"]])
            if ok_p:
                chosen = cand
                break
        arm3_ok.append(run_python_tests(chosen, items[i]["test_imports"], items[i]["hidden_tests"])[0])

    rows: list[dict[str, Any]] = []
    for i, it in enumerate(items):
        rows.append({
            "id": it["id"],
            "benchmark": "mbpp_sanitized",
            "draft_ok": bool(draft_hid_ok[i]),
            "arm0_homo_gate8": {"ok": bool(arm0_ok[i]), "tokens": int(arm0_tok[i])},
            "arm1_stage7a_visible_rsp": {"ok": bool(arm1_ok[i]), "tokens": int(arm1_tok[i])},
            "arm2_blind_diff_rsp": {"ok": bool(arm2_ok[i]), "tokens": int(arm2_tok[i]), "diff_witness_fired": i in diff_witness_meta},
            "arm3_cross_maj3": {"ok": bool(arm3_ok[i]), "tokens": int(arm3_tok[i])},
        })
    audits = {
        "arm0_homo_gate8": audit0,
        "arm1_stage7a_visible_rsp": audit1,
        "arm2_blind_diff_rsp": audit2,
    }
    print(
        f"[Stage-8A | mbpp_sanitized] Done in {time.time() - t0:.1f}s | "
        f"Draft={np.mean(draft_hid_ok):.3f} | A0_Homo={np.mean(arm0_ok):.3f} (prec={audit0['falsifier_precision']:.2f}) | "
        f"A1_Vis7A={np.mean(arm1_ok):.3f} (prec={audit1['falsifier_precision']:.2f}) | "
        f"A2_BlindDiff={np.mean(arm2_ok):.3f} (flip_prec={audit2['falsifier_precision']:.2f}, trig_prec={audit2['diff_witness_trigger_precision']:.2f}, flips={n_diff_flipped}) | "
        f"A3_XMaj3={np.mean(arm3_ok):.3f}",
        flush=True,
    )
    return rows, audits


def summarize_stage8a(
    drafter_id: str,
    peer_id: str,
    all_rows: list[dict[str, Any]],
    mbpp_audits: dict[str, Any],
    seed: int,
    elapsed_min: float,
) -> dict[str, Any]:
    by_bench: dict[str, Any] = {}
    buckets = list(BENCH_ORDER) + ["POOLED_ALL"]

    for b in buckets:
        sub = all_rows if b == "POOLED_ALL" else [r for r in all_rows if r["benchmark"] == b]
        if not sub:
            continue
        draft_ok = [bool(r["draft_ok"]) for r in sub]
        acc = {"draft": float(np.mean(draft_ok))}
        tok = {}
        trans = {}
        for arm in ARMS_8A:
            a_ok = [bool(r[arm]["ok"]) for r in sub]
            acc[arm] = float(np.mean(a_ok))
            tok[arm] = float(np.mean([int(r[arm]["tokens"]) for r in sub]))
            trans[arm] = transition_from_draft(draft_ok, a_ok)

        a2_ok = [bool(r["arm2_blind_diff_rsp"]["ok"]) for r in sub]
        a0_ok = [bool(r["arm0_homo_gate8"]["ok"]) for r in sub]
        a1_ok = [bool(r["arm1_stage7a_visible_rsp"]["ok"]) for r in sub]
        a3_ok = [bool(r["arm3_cross_maj3"]["ok"]) for r in sub]

        comps = {
            "blind_diff_gt_homo": exact_mcnemar_test(a2_ok, a0_ok),
            "blind_diff_gt_stage7a_vis": exact_mcnemar_test(a2_ok, a1_ok),
            "blind_diff_gt_cross_maj3": exact_mcnemar_test(a2_ok, a3_ok),
        }
        c_keys = ("blind_diff_gt_homo", "blind_diff_gt_stage7a_vis", "blind_diff_gt_cross_maj3")
        hb = holm_bonferroni({k: comps[k]["p_mcnemar_greater"] for k in c_keys})
        for k in c_keys:
            comps[k]["p_holm"] = float(hb[k]["p_holm"])

        # Blind-Spot Catch Matrix on text rows (comparing Homo vs Draft-Visible Peer vs Strict Blind Peer!)
        text_sub = [r for r in sub if "blind_peer_ok" in r]
        wrong_sub = [r for r in text_sub if not r["draft_ok"]]
        bsp = None
        if wrong_sub:
            h_catch = float(np.mean([r["homo_falsifier_ok"] for r in wrong_sub]))
            v_catch = float(np.mean([r["stage7a_visible_peer_ok"] for r in wrong_sub]))
            b_catch = float(np.mean([r["blind_peer_ok"] for r in wrong_sub]))
            bsp = {
                "n_draft_wrong": int(len(wrong_sub)),
                "homo_catch_rate": h_catch,
                "stage7a_visible_peer_catch_rate": v_catch,
                "strict_blind_peer_catch_rate": b_catch,
                "anchoring_decontamination_gain_pp": float(100.0 * (b_catch - v_catch)),
                "blind_parallax_gain_vs_homo_pp": float(100.0 * (b_catch - h_catch)),
            }

        entry: dict[str, Any] = {
            "n": len(sub),
            "acc": acc,
            "mean_tokens": tok,
            "blind_diff_vs_cross_maj3_token_ratio": float(tok["arm2_blind_diff_rsp"] / max(1e-6, tok["arm3_cross_maj3"])),
            "transitions": trans,
            "comparisons": comps,
            "blind_spot_parallax": bsp,
        }
        if b == "mbpp_sanitized":
            entry["mbpp_falsifier_audit"] = mbpp_audits
        by_bench[b] = entry

    pooled = by_bench["POOLED_ALL"]
    r_to_w_pct = 100.0 * pooled["transitions"]["arm2_blind_diff_rsp"]["n_right_to_wrong"] / max(1, pooled["n"])
    mb_a2 = mbpp_audits.get("arm2_blind_diff_rsp", {})
    verdict = {
        "beats_stage7a_visible_holm05": bool(pooled["comparisons"]["blind_diff_gt_stage7a_vis"]["p_holm"] < 0.05),
        "beats_homo_holm05": bool(pooled["comparisons"]["blind_diff_gt_homo"]["p_holm"] < 0.05),
        "matches_or_beats_cross_maj3_at_lt_080x_tok": bool(
            pooled["blind_diff_vs_cross_maj3_token_ratio"] < 0.80
            and pooled["acc"]["arm2_blind_diff_rsp"] >= pooled["acc"]["arm3_cross_maj3"] - 0.005
        ),
        "r_to_w_under_1pct": bool(r_to_w_pct < 1.0),
        "r_to_w_pct_pooled": round(float(r_to_w_pct), 3),
        "delta_vs_stage7a_visible_pp": round(100.0 * (pooled["acc"]["arm2_blind_diff_rsp"] - pooled["acc"]["arm1_stage7a_visible_rsp"]), 2),
        "delta_vs_homo_pp": round(100.0 * (pooled["acc"]["arm2_blind_diff_rsp"] - pooled["acc"]["arm0_homo_gate8"]), 2),
        "mbpp_diff_flip_precision": round(float(mb_a2.get("falsifier_precision", 0.0)), 4),
        "mbpp_diff_trigger_precision": round(float(mb_a2.get("diff_witness_trigger_precision", 0.0)), 4),
    }

    d_tag = drafter_id.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    p_tag = peer_id.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    return {
        "suite": f"stage8a_blind_diff_parallax_{d_tag}_by_{p_tag}",
        "drafter_id": drafter_id,
        "peer_id": peer_id,
        "seed": seed,
        "n_total": len(all_rows),
        "elapsed_min": float(elapsed_min),
        "canary_check_passed": bool(verify_no_canary([json.dumps(all_rows)])),
        "by_benchmark": by_bench,
        "preregistered_verdict": verdict,
        "items": all_rows,
    }


def render_stage8a_plot(summary: dict[str, Any], out_png: Path) -> None:
    d_short = summary["drafter_id"].split("/")[-1]
    p_short = summary["peer_id"].split("/")[-1]
    bb = summary["by_benchmark"]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), dpi=160)
    fig.suptitle(
        f"Stage-8A Strict Blind-Horizon Diff-Witness RSP: {d_short} ← {p_short} (N={summary['n_total']})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Per-benchmark accuracy
    ax = axes[0]
    bkeys = [b for b in BENCH_ORDER if b in bb] + ["POOLED_ALL"]
    blabs = [BENCH_LABELS.get(b, "POOLED") for b in bkeys]
    x = np.arange(len(bkeys))
    w = 0.16
    series = [
        ("draft", "Draft", "#94a3b8"),
        ("arm0_homo_gate8", "A0 Homo G8", "#3b82f6"),
        ("arm1_stage7a_visible_rsp", "A1 7A-Vis RSP", "#f59e0b"),
        ("arm2_blind_diff_rsp", "A2 Blind-Diff RSP", "#10b981"),
        ("arm3_cross_maj3", "A3 Cross-Maj@3", "#8b5cf6"),
    ]
    for idx, (k, lab, col) in enumerate(series):
        vals = [100.0 * bb[b]["acc"][k] for b in bkeys]
        ax.bar(x + (idx - 2.0) * w, vals, width=w, label=lab, color=col, edgecolor="black", linewidth=0.35)
    ax.set_xticks(x)
    ax.set_xticklabels(blabs, rotation=24, ha="right", fontsize=8.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Per-Benchmark & Pooled Accuracy")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=7.2, ncol=2, loc="upper left", framealpha=0.92)

    # Panel 2: Blind-Spot Catch (Homo vs Draft-Visible Peer vs Strict Blind Peer)
    ax = axes[1]
    tb = [b for b in BENCH_ORDER if b != "mbpp_sanitized" and bb.get(b, {}).get("blind_spot_parallax")]
    if bb.get("POOLED_ALL", {}).get("blind_spot_parallax"):
        tb.append("POOLED_ALL")
    tlabs = [BENCH_LABELS.get(b, "POOLED") for b in tb]
    xt = np.arange(len(tb))
    w2 = 0.25
    h_vals = [100.0 * bb[b]["blind_spot_parallax"]["homo_catch_rate"] for b in tb]
    v_vals = [100.0 * bb[b]["blind_spot_parallax"]["stage7a_visible_peer_catch_rate"] for b in tb]
    b_vals = [100.0 * bb[b]["blind_spot_parallax"]["strict_blind_peer_catch_rate"] for b in tb]
    ax.bar(xt - w2, h_vals, width=w2, label="Homo Falsifier (X)", color="#3b82f6", edgecolor="black", linewidth=0.4)
    ax.bar(xt, v_vals, width=w2, label="Stage-7A Draft-Visible (Y|X)", color="#f59e0b", edgecolor="black", linewidth=0.4)
    ax.bar(xt + w2, b_vals, width=w2, label="Strict Blind Peer (Y ⊥ X)", color="#10b981", edgecolor="black", linewidth=0.4)
    ax.set_xticks(xt)
    ax.set_xticklabels(tlabs, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0, 118)
    ax.set_ylabel("P(Falsifier Correct | Draft Wrong) (%)")
    ax.set_title("Anchoring Decontamination on Blind Spots")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=7.8, loc="upper left", framealpha=0.92)

    # Panel 3: Pooled W->R vs R->W & Token Ratio
    ax = axes[2]
    pa = bb["POOLED_ALL"]
    arm_labels = ["A0\nHomo G8", "A1\n7A-Vis RSP", "A2\nBlind-Diff", "A3\nCross-Maj@3"]
    xa = np.arange(len(ARMS_8A))
    wr = [pa["transitions"][a]["n_wrong_to_right"] for a in ARMS_8A]
    rw = [-pa["transitions"][a]["n_right_to_wrong"] for a in ARMS_8A]
    ax.bar(xa, wr, width=0.52, color="#10b981", edgecolor="black", linewidth=0.5, label="W -> R Fixes")
    ax.bar(xa, rw, width=0.52, color="#ef4444", edgecolor="black", linewidth=0.5, label="R -> W Regressions")
    ax.axhline(0, color="black", linewidth=0.9)
    for i, a in enumerate(ARMS_8A):
        tr = pa["transitions"][a]
        tok_r = pa["mean_tokens"][a] / max(1.0, pa["mean_tokens"]["arm3_cross_maj3"])
        ax.text(i, wr[i] + 2.0, f"+{wr[i]}\n({tok_r:.2f}x tok)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        if tr["n_right_to_wrong"] > 0:
            ax.text(i, rw[i] - 2.0, f"-{tr['n_right_to_wrong']}", ha="center", va="top", fontsize=7.8, color="#b91c1c", fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels(arm_labels, fontsize=8.5)
    ax.set_ylim(min(-18, min(rw) - 10), max(wr) + 22)
    ax.set_ylabel("Item Transitions vs. Draft")
    mb_prec = 100.0 * summary["preregistered_verdict"]["mbpp_diff_flip_precision"]
    ax.set_title(f"W->R vs R->W & MBPP Flip Prec ({mb_prec:.0f}%)")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=7.8, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-8A Strict Blind-Horizon Differential-Witness RSP.")
    parser.add_argument("--drafter-id", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--peer-id", type=str, default="microsoft/Phi-4-mini-instruct")
    parser.add_argument("--seed", type=int, default=6001)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--max-per-bench", type=int, default=0)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, required=True)
    args = parser.parse_args()

    import torch

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device == "cuda" else torch.float32)

    benches = load_stage6a_benchmarks(seed=args.seed)
    if args.max_per_bench > 0:
        benches = {k: v[: args.max_per_bench] for k, v in benches.items()}

    host = SmartDualModelHost(args.drafter_id, args.peer_id, device=device, dtype=dtype)
    all_rows: list[dict[str, Any]] = []
    mbpp_audits: dict[str, Any] = {}

    for b_idx, bname in enumerate(BENCH_ORDER):
        items = benches[bname]
        if bname == "mbpp_sanitized":
            rows, mbpp_audits = run_mbpp_benchmark_8a(items, host, seed=args.seed + 900, batch_size=args.batch_size)
        else:
            rows = run_text_benchmark_8a(bname, items, host, seed=args.seed + 100 * (b_idx + 1), batch_size=args.batch_size)
        all_rows.extend(rows)

    summary = summarize_stage8a(args.drafter_id, args.peer_id, all_rows, mbpp_audits, args.seed, (time.time() - t0) / 60.0)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    render_stage8a_plot(summary, args.out_png)
    print(f"\n[Stage-8A] Saved summary -> {args.out_json} and plot -> {args.out_png}", flush=True)
    print("[Stage-8A] Verdict:", json.dumps(summary["preregistered_verdict"], indent=2), flush=True)

    del host
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
