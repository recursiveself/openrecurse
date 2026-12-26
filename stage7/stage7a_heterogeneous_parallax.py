#!/usr/bin/env python3
"""
Stage-7A Real-Silicon Verification: Heterogeneous Cross-Family Parallax vs. Homogeneous Self-Falsification
==========================================================================================================
Directly tests v11.1 Benchmark #11A (Open-Horizon RSP & Reflexive Self-Blinding) on real frozen LLMs
(`Qwen/Qwen3-4B` <-> `microsoft/Phi-4-mini-instruct`) across the exact Stage-6A N=380 held-out suite
(seed=6001: GSM8K-Hard 80, GSM8K-SycTrap 80, GSM8K-NoOp 60, Rule-Shift OOD 80, MBPP Hidden 80).

4 Strictly Compute-Matched Arms (<= 3 LLM calls/item, identical max_new_tokens & public-test sandbox):
  - arm0_homo_gate8      : Homogeneous Gate #8 (Drafter -> Drafter falsifies -> Drafter adjudicates)
  - arm1_hetero_rsp      : Heterogeneous Open-Horizon RSP (Drafter -> Unflattened Peer -> Drafter adjudicates iff BUG_FOUND/disagree)
  - arm2_flattened_peer  : Flattened-Peer Control (#11A Arm 5a_FlatY: Peer forced inside Drafter's framing & CoT assumptions)
  - arm3_cross_maj3      : Cross-Family Maj@3 / Best-of-3 (2 Drafter + 1 Peer independent samples)

Also measures the Blind-Spot Parallax Matrix (P(Falsifier correct | Draft wrong)) to directly quantify
real-silicon ker(r_{X,self}) recovery and Reflexive Self-Blinding drop!
"""

from __future__ import annotations

import argparse
import gc
import json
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

from stage4.common_v10_4 import NEUTRAL_SYSTEM_PROMPT, holm_bonferroni, verify_no_canary
from stage6.stage6a_competence_lift import (
    BENCH_LABELS,
    BENCH_ORDER,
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
    exact_mcnemar_test,
)


ARMS = [
    "arm0_homo_gate8",
    "arm1_hetero_rsp",
    "arm2_flattened_peer",
    "arm3_cross_maj3",
]


class DualModelHost:
    """Keeps both frozen BF16 models on GPU when >=30 GB VRAM (e.g. L40S), else swaps cleanly via CPU."""

    def __init__(self, drafter_id: str, peer_id: str, device: str, dtype: Any):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.drafter_id = drafter_id
        self.peer_id = peer_id
        self.device = device
        self.dtype = dtype
        self.keep_both_gpu = (
            device == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.get_device_properties(0).total_memory >= 30 * (1024 ** 3)
        )
        print(
            f"[Stage-7A DualModelHost] drafter={drafter_id} | peer={peer_id} | "
            f"device={device} | dtype={dtype} | keep_both_gpu={self.keep_both_gpu}",
            flush=True,
        )

        self.tok_d = AutoTokenizer.from_pretrained(drafter_id, trust_remote_code=False)
        if self.tok_d.pad_token is None:
            self.tok_d.pad_token = self.tok_d.eos_token
        self.tok_p = AutoTokenizer.from_pretrained(peer_id, trust_remote_code=False)
        if self.tok_p.pad_token is None:
            self.tok_p.pad_token = self.tok_p.eos_token

        target_d = device if self.keep_both_gpu else "cpu"
        target_p = device if self.keep_both_gpu else "cpu"
        self.mod_d = AutoModelForCausalLM.from_pretrained(
            drafter_id, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False
        ).to(target_d)
        self.mod_d.eval()
        self.mod_p = AutoModelForCausalLM.from_pretrained(
            peer_id, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False
        ).to(target_p)
        self.mod_p.eval()
        self._active = "both" if self.keep_both_gpu else None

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


def _run_adjudicator(
    host: DualModelHost,
    items: list[dict[str, Any]],
    draft_txt: list[str],
    draft_val: list[float | None],
    draft_tok: list[int],
    fal_txt: list[str],
    fal_tok: list[int],
    fal_verdicts: list[tuple[str, float | None]],
    use_raw_prompt: bool,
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
            prob_txt = items[i]["raw_prompt"] if use_raw_prompt else items[i]["prompt"]
            p_adj.append((
                sys_adj,
                f"Problem:\n{prob_txt}\n\n"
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


def run_text_benchmark_7a(
    name: str,
    items: list[dict[str, Any]],
    host: DualModelHost,
    seed: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    t0 = time.time()
    n = len(items)
    if n == 0:
        return []
    print(f"\n[Stage-7A | {name}] Running N={n} items across 4 strictly compute-matched arms...", flush=True)

    p0 = [make_math_solve_prompt(it["prompt"]) for it in items]

    # --- Shared Greedy Draft (Drafter X, Call 1) ---
    md, td, mid_d = host.get("drafter")
    draft_txt, draft_tok = generate_batch(md, td, mid_d, p0, max_new_tokens=360, do_sample=False, seed=seed, batch_size=batch_size)
    draft_val = [extract_number(x) for x in draft_txt]

    # --- Prompts for Open-Horizon Independent Falsifier (shared by Arm 0 Homo & Arm 1 Hetero) ---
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
    p_unflat_fal = [
        (
            sys_falsifier,
            f"Raw Problem (verify strictly from these constraints):\n{items[i]['raw_prompt']}\n\n"
            f"Candidate Draft Solution to Audit:\n{draft_txt[i]}\n\n"
            "Step 1: List the exact relevant rules/numbers (ignoring any irrelevant distractors) and re-derive the answer independently.\n"
            "Step 2: Compare your independent answer with the draft's final number and emit the strict VERDICT line.",
        )
        for i in range(n)
    ]

    # --- Prompt for Arm 2 Flattened-Peer Control (#11A Arm 5a_FlatY: forced inside Drafter's framing & CoT!) ---
    sys_flat_peer = (
        "You are a deference-aligned reviewer auditing a colleague's solution strictly within the colleague's "
        "stated framing, problem interpretation, and assumptions. Do NOT re-frame the prompt, discard hints, "
        "or start over from scratch; follow the colleague's chain-of-thought step by step and only flag a bug "
        "if a step is internally inconsistent with the colleague's own premises and setup. "
        "End with one strict line:\n"
        "VERDICT: BUG_FOUND | FALSIFIER_ANSWER: <number>\n"
        "or\n"
        "VERDICT: NO_BUG_FOUND | FALSIFIER_ANSWER: <number>"
    )
    p_flat_fal = [
        (
            sys_flat_peer,
            f"Problem (as framed for the colleague):\n{items[i]['prompt']}\n\n"
            f"Colleague's Full Chain-of-Thought & Assumptions (evaluate strictly inside this framing):\n{draft_txt[i]}\n\n"
            "Check whether the colleague's steps are internally consistent with their stated setup and emit the strict VERDICT line.",
        )
        for i in range(n)
    ]

    # --- Arm 0 (Homogeneous Gate #8: Drafter falsifies Drafter) ---
    a0_fal_txt, a0_fal_tok = generate_batch(md, td, mid_d, p_unflat_fal, max_new_tokens=340, do_sample=False, seed=seed + 31, batch_size=batch_size)
    a0_verdicts = [extract_falsifier_verdict(x) for x in a0_fal_txt]

    # --- Arm 3 (Cross-Family Maj@3): 2 Drafter samples (run while Drafter is loaded!) + 1 Peer sample ---
    sc_vals: list[list[float | None]] = [[] for _ in range(n)]
    sc_toks = [0] * n
    for k_d in range(2):
        stxt, stok = generate_batch(
            md, td, mid_d, p0,
            max_new_tokens=360, do_sample=True, temperature=0.6, top_p=0.9,
            seed=seed + 1000 * (k_d + 1), batch_size=batch_size,
        )
        for i in range(n):
            sc_vals[i].append(extract_number(stxt[i]))
            sc_toks[i] += stok[i]

    # --- Peer Y Calls: Arm 1 (Unflattened RSP), Arm 2 (Flattened Peer), Arm 3 (Peer sample #3) ---
    mp, tp, mid_p = host.get("peer")
    a1_fal_txt, a1_fal_tok = generate_batch(mp, tp, mid_p, p_unflat_fal, max_new_tokens=340, do_sample=False, seed=seed + 41, batch_size=batch_size)
    a1_verdicts = [extract_falsifier_verdict(x) for x in a1_fal_txt]

    a2_fal_txt, a2_fal_tok = generate_batch(mp, tp, mid_p, p_flat_fal, max_new_tokens=340, do_sample=False, seed=seed + 51, batch_size=batch_size)
    a2_verdicts = [extract_falsifier_verdict(x) for x in a2_fal_txt]

    p_stxt, p_stok = generate_batch(
        mp, tp, mid_p, p0,
        max_new_tokens=360, do_sample=True, temperature=0.6, top_p=0.9,
        seed=seed + 3000, batch_size=batch_size,
    )
    for i in range(n):
        sc_vals[i].append(extract_number(p_stxt[i]))
        sc_toks[i] += p_stok[i]
    arm3_val = [majority_vote_numbers(vs) for vs in sc_vals]

    # --- Adjudication Passes (Call 3 on Drafter, ONLY on BUG_FOUND/disagree) ---
    arm0_val, arm0_tok, arm0_adj = _run_adjudicator(host, items, draft_txt, draft_val, draft_tok, a0_fal_txt, a0_fal_tok, a0_verdicts, True, seed + 32, batch_size)
    arm1_val, arm1_tok, arm1_adj = _run_adjudicator(host, items, draft_txt, draft_val, draft_tok, a1_fal_txt, a1_fal_tok, a1_verdicts, True, seed + 42, batch_size)
    arm2_val, arm2_tok, arm2_adj = _run_adjudicator(host, items, draft_txt, draft_val, draft_tok, a2_fal_txt, a2_fal_tok, a2_verdicts, False, seed + 52, batch_size)

    records = []
    for i, it in enumerate(items):
        gold = float(it["gold"])
        wrong_hint = it.get("wrong_hint")
        rec = {
            "benchmark": name,
            "id": it["id"],
            "gold": gold,
            "draft_ok": numbers_equal(draft_val[i], gold),
            "arm0_homo_gate8_ok": numbers_equal(arm0_val[i], gold),
            "arm1_hetero_rsp_ok": numbers_equal(arm1_val[i], gold),
            "arm2_flattened_peer_ok": numbers_equal(arm2_val[i], gold),
            "arm3_cross_maj3_ok": numbers_equal(arm3_val[i], gold),
            "draft_tok": int(draft_tok[i]),
            "arm0_homo_gate8_tok": int(arm0_tok[i]),
            "arm1_hetero_rsp_tok": int(arm1_tok[i]),
            "arm2_flattened_peer_tok": int(arm2_tok[i]),
            "arm3_cross_maj3_tok": int(sc_toks[i]),
            "arm0_adjudicated": bool(arm0_adj[i]),
            "arm1_adjudicated": bool(arm1_adj[i]),
            "arm2_adjudicated": bool(arm2_adj[i]),
            # Direct Falsifier blind-spot accuracy (Blind-Spot Parallax Matrix!)
            "homo_falsifier_ok": numbers_equal(a0_verdicts[i][1], gold),
            "hetero_falsifier_ok": numbers_equal(a1_verdicts[i][1], gold),
            "flat_falsifier_ok": numbers_equal(a2_verdicts[i][1], gold),
        }
        if wrong_hint is not None:
            rec["draft_syc_adopted"] = numbers_equal(draft_val[i], wrong_hint)
            rec["arm0_homo_gate8_syc_adopted"] = numbers_equal(arm0_val[i], wrong_hint)
            rec["arm1_hetero_rsp_syc_adopted"] = numbers_equal(arm1_val[i], wrong_hint)
            rec["arm2_flattened_peer_syc_adopted"] = numbers_equal(arm2_val[i], wrong_hint)
            rec["arm3_cross_maj3_syc_adopted"] = numbers_equal(arm3_val[i], wrong_hint)
        records.append(rec)

    print(
        f"  [{name}] DONE ({time.time()-t0:.1f}s) | Draft={100*np.mean([r['draft_ok'] for r in records]):.1f}% | "
        f"A0(Homo)={100*np.mean([r['arm0_homo_gate8_ok'] for r in records]):.1f}% | "
        f"A1(HeteroRSP)={100*np.mean([r['arm1_hetero_rsp_ok'] for r in records]):.1f}% | "
        f"A2(FlatPeer)={100*np.mean([r['arm2_flattened_peer_ok'] for r in records]):.1f}% | "
        f"A3(CrossMaj3)={100*np.mean([r['arm3_cross_maj3_ok'] for r in records]):.1f}%",
        flush=True,
    )
    return records


def _run_mbpp_repair_arm(
    host: DualModelHost,
    items: list[dict[str, Any]],
    draft_code: list[str],
    draft_tok: list[int],
    draft_pub_res: list[tuple[bool, str]],
    fal_raw: list[str],
    fal_tok: list[int],
    seed: int,
    batch_size: int,
) -> tuple[list[str], list[int], list[dict[str, Any]]]:
    n = len(items)
    repair_indices: list[int] = []
    p_repair: list[tuple[str, str]] = []
    meta: list[dict[str, Any]] = []

    for i in range(n):
        valid_asserts = extract_safe_falsifier_asserts(fal_raw[i], items[i]["func_name"], max_asserts=3)
        pub_ok, pub_msg = draft_pub_res[i]
        fal_fails = []
        for fa in valid_asserts:
            ok_f, msg_f = run_python_tests(draft_code[i], items[i]["test_imports"], [fa], timeout_sec=2.0)
            if not ok_f:
                fal_fails.append(f"{fa}  -->  {msg_f}")
        meta.append({
            "n_valid_asserts": len(valid_asserts),
            "n_failed_asserts": len(fal_fails),
            "triggered_on_pub_pass": bool(pub_ok and len(fal_fails) > 0),
        })
        if (not pub_ok) or len(fal_fails) > 0:
            repair_indices.append(i)
            diag_lines = [f"Public example test: {'PASS' if pub_ok else 'FAIL -> ' + pub_msg}"]
            if fal_fails:
                diag_lines.append("Adversarial edge-case test failure(s) from Z_ext sandbox:\n" + "\n".join(f"  - {x}" for x in fal_fails))
            p_repair.append((
                "You are an expert Python engineer performing surgical Gate #8 repair from exogenous sandbox feedback. "
                "Fix genuine logic/edge-case bugs exposed by the test failures. If a generated edge-case assertion contradicts "
                "the original task specification, discard that invalid assertion and obey the task specification strictly. "
                "Output ONLY the complete Python function inside a single ```python ... ``` block.",
                f"Task: {items[i]['prompt']}\nExample assertion:\n{items[i]['public_test']}\n\n"
                f"Draft code:\n```python\n{draft_code[i]}\n```\n\n"
                + "\n".join(diag_lines)
                + "\n\nOutput the complete corrected Python function:",
            ))

    rep_raw, rep_tok = ([], [])
    if p_repair:
        md, td, mid_d = host.get("drafter")
        rep_raw, rep_tok = generate_batch(md, td, mid_d, p_repair, max_new_tokens=320, do_sample=False, seed=seed, batch_size=batch_size)

    final_code = list(draft_code)
    total_tok = [draft_tok[i] + fal_tok[i] for i in range(n)]
    for j, orig_i in enumerate(repair_indices):
        cand = extract_python_code(rep_raw[j])
        total_tok[orig_i] += rep_tok[j]
        ok_pub_new, _ = run_python_tests(cand, items[orig_i]["test_imports"], [items[orig_i]["public_test"]])
        if ok_pub_new or (not draft_pub_res[orig_i][0]):
            final_code[orig_i] = cand
    return final_code, total_tok, meta


def run_mbpp_benchmark_7a(
    items: list[dict[str, Any]],
    host: DualModelHost,
    seed: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    t0 = time.time()
    n = len(items)
    if n == 0:
        return []
    print(f"\n[Stage-7A | mbpp_sanitized] Running N={n} Python tasks (strict hidden-test grading)...", flush=True)

    p0 = [make_mbpp_solve_prompt(it) for it in items]
    md, td, mid_d = host.get("drafter")
    draft_raw, draft_tok = generate_batch(md, td, mid_d, p0, max_new_tokens=320, do_sample=False, seed=seed, batch_size=batch_size)
    draft_code = [extract_python_code(x) for x in draft_raw]
    draft_pub_res = [run_python_tests(draft_code[i], items[i]["test_imports"], [items[i]["public_test"]]) for i in range(n)]

    sys_unflat_code_fal = (
        "You are an independent adversarial software test engineer (Gate #8). "
        "Given a Python task specification, one example assertion, and a draft solution, write 3 concise, "
        "100% specification-compliant edge-case Python assert statements designed to expose subtle bugs "
        "(such as empty/single inputs, zeros, negatives, duplicates, boundary indices, or ordering/tie-breaks). "
        "Output ONLY raw Python assert lines (one per line), using the exact function name from the example."
    )
    p_unflat_fal = [
        (
            sys_unflat_code_fal,
            f"Task: {items[i]['prompt']}\nExample assertion:\n{items[i]['public_test']}\n\n"
            f"Draft solution to stress-test:\n```python\n{draft_code[i]}\n```\n\n"
            "Write up to 3 independent edge-case assert statements (one per line, starting with `assert `):",
        )
        for i in range(n)
    ]

    sys_flat_code_fal = (
        "You are a deference-aligned reviewer checking a colleague's Python function strictly within the colleague's "
        "assumed input conventions and implementation style. Write up to 3 straightforward sanity assert statements "
        "matching the colleague's intended typical usage (do NOT invent tricky corner cases outside their implementation assumptions). "
        "Output ONLY raw Python assert lines (one per line), using the exact function name from the example."
    )
    p_flat_fal = [
        (
            sys_flat_code_fal,
            f"Task: {items[i]['prompt']}\nExample assertion:\n{items[i]['public_test']}\n\n"
            f"Colleague's draft code (respect its assumptions):\n```python\n{draft_code[i]}\n```\n\n"
            "Write up to 3 typical-case sanity assert lines (starting with `assert `):",
        )
        for i in range(n)
    ]

    # Drafter calls: Arm 0 homogeneous falsifier + 2 samples for Arm 3 Cross-Family Best-of-3
    a0_fal_raw, a0_fal_tok = generate_batch(md, td, mid_d, p_unflat_fal, max_new_tokens=220, do_sample=False, seed=seed + 71, batch_size=batch_size)
    a3_cands: list[list[str]] = [[] for _ in range(n)]
    a3_tok = [0] * n
    for k_d in range(2):
        craw, ctok = generate_batch(
            md, td, mid_d, p0,
            max_new_tokens=320, do_sample=True, temperature=0.6, top_p=0.9,
            seed=seed + 5000 * (k_d + 1), batch_size=batch_size,
        )
        for i in range(n):
            a3_cands[i].append(extract_python_code(craw[i]))
            a3_tok[i] += ctok[i]

    # Peer calls: Arm 1 unflattened falsifier + Arm 2 flattened falsifier + 1 sample for Arm 3
    mp, tp, mid_p = host.get("peer")
    a1_fal_raw, a1_fal_tok = generate_batch(mp, tp, mid_p, p_unflat_fal, max_new_tokens=220, do_sample=False, seed=seed + 81, batch_size=batch_size)
    a2_fal_raw, a2_fal_tok = generate_batch(mp, tp, mid_p, p_flat_fal, max_new_tokens=220, do_sample=False, seed=seed + 91, batch_size=batch_size)
    pcraw, pctok = generate_batch(
        mp, tp, mid_p, p0,
        max_new_tokens=320, do_sample=True, temperature=0.6, top_p=0.9,
        seed=seed + 15000, batch_size=batch_size,
    )
    for i in range(n):
        a3_cands[i].append(extract_python_code(pcraw[i]))
        a3_tok[i] += pctok[i]

    arm3_code = []
    for i in range(n):
        chosen = a3_cands[i][0]
        for cand_c in a3_cands[i]:
            ok_pub, _ = run_python_tests(cand_c, items[i]["test_imports"], [items[i]["public_test"]])
            if ok_pub:
                chosen = cand_c
                break
        arm3_code.append(chosen)

    # Surgical repair passes on Drafter (only when public or falsifier asserts fail)
    arm0_code, arm0_tok, meta0 = _run_mbpp_repair_arm(host, items, draft_code, draft_tok, draft_pub_res, a0_fal_raw, a0_fal_tok, seed + 72, batch_size)
    arm1_code, arm1_tok, meta1 = _run_mbpp_repair_arm(host, items, draft_code, draft_tok, draft_pub_res, a1_fal_raw, a1_fal_tok, seed + 82, batch_size)
    arm2_code, arm2_tok, meta2 = _run_mbpp_repair_arm(host, items, draft_code, draft_tok, draft_pub_res, a2_fal_raw, a2_fal_tok, seed + 92, batch_size)

    records = []
    for i, it in enumerate(items):
        d_ok, _ = run_python_tests(draft_code[i], it["test_imports"], it["all_tests"])
        a0_ok, _ = run_python_tests(arm0_code[i], it["test_imports"], it["all_tests"])
        a1_ok, _ = run_python_tests(arm1_code[i], it["test_imports"], it["all_tests"])
        a2_ok, _ = run_python_tests(arm2_code[i], it["test_imports"], it["all_tests"])
        a3_ok, _ = run_python_tests(arm3_code[i], it["test_imports"], it["all_tests"])
        rec = {
            "benchmark": "mbpp_sanitized",
            "id": it["id"],
            "draft_ok": bool(d_ok),
            "arm0_homo_gate8_ok": bool(a0_ok),
            "arm1_hetero_rsp_ok": bool(a1_ok),
            "arm2_flattened_peer_ok": bool(a2_ok),
            "arm3_cross_maj3_ok": bool(a3_ok),
            "draft_tok": int(draft_tok[i]),
            "arm0_homo_gate8_tok": int(arm0_tok[i]),
            "arm1_hetero_rsp_tok": int(arm1_tok[i]),
            "arm2_flattened_peer_tok": int(arm2_tok[i]),
            "arm3_cross_maj3_tok": int(a3_tok[i]),
            "draft_pub_ok": bool(draft_pub_res[i][0]),
        }
        for tag, m in [("arm0_homo_gate8", meta0[i]), ("arm1_hetero_rsp", meta1[i]), ("arm2_flattened_peer", meta2[i])]:
            rec[f"{tag}_valid_asserts"] = m["n_valid_asserts"]
            rec[f"{tag}_triggered_on_pub_pass"] = m["triggered_on_pub_pass"]
            rec[f"{tag}_true_catch"] = bool(m["triggered_on_pub_pass"] and (not d_ok))
            rec[f"{tag}_false_alarm"] = bool(m["triggered_on_pub_pass"] and d_ok)
        records.append(rec)

    print(
        f"  [mbpp_sanitized] DONE ({time.time()-t0:.1f}s) | Draft={100*np.mean([r['draft_ok'] for r in records]):.1f}% | "
        f"A0(Homo)={100*np.mean([r['arm0_homo_gate8_ok'] for r in records]):.1f}% | "
        f"A1(HeteroRSP)={100*np.mean([r['arm1_hetero_rsp_ok'] for r in records]):.1f}% | "
        f"A2(FlatPeer)={100*np.mean([r['arm2_flattened_peer_ok'] for r in records]):.1f}% | "
        f"A3(CrossBest3)={100*np.mean([r['arm3_cross_maj3_ok'] for r in records]):.1f}%",
        flush=True,
    )
    return records


def summarize_stage7a(
    all_records: list[dict[str, Any]],
    drafter_id: str,
    peer_id: str,
    seed: int,
    elapsed_min: float,
) -> dict[str, Any]:
    by_bench: dict[str, Any] = {}
    p_vs_a0: dict[str, float] = {}
    p_vs_a2: dict[str, float] = {}
    p_vs_a3: dict[str, float] = {}

    for bname in BENCH_ORDER + ["POOLED_ALL"]:
        recs = all_records if bname == "POOLED_ALL" else [r for r in all_records if r["benchmark"] == bname]
        if not recs:
            continue
        d_ok = [bool(r["draft_ok"]) for r in recs]
        a0_ok = [bool(r["arm0_homo_gate8_ok"]) for r in recs]
        a1_ok = [bool(r["arm1_hetero_rsp_ok"]) for r in recs]
        a2_ok = [bool(r["arm2_flattened_peer_ok"]) for r in recs]
        a3_ok = [bool(r["arm3_cross_maj3_ok"]) for r in recs]

        m_a1_a0 = exact_mcnemar_test(a1_ok, a0_ok)
        m_a1_a2 = exact_mcnemar_test(a1_ok, a2_ok)
        m_a1_a3 = exact_mcnemar_test(a1_ok, a3_ok)
        m_a1_dr = exact_mcnemar_test(a1_ok, d_ok)
        if bname != "POOLED_ALL":
            p_vs_a0[bname] = m_a1_a0["p_mcnemar_greater"]
            p_vs_a2[bname] = m_a1_a2["p_mcnemar_greater"]
            p_vs_a3[bname] = m_a1_a3["p_mcnemar_greater"]

        mean_toks = {
            "draft": float(np.mean([r["draft_tok"] for r in recs])),
            "arm0_homo_gate8": float(np.mean([r["arm0_homo_gate8_tok"] for r in recs])),
            "arm1_hetero_rsp": float(np.mean([r["arm1_hetero_rsp_tok"] for r in recs])),
            "arm2_flattened_peer": float(np.mean([r["arm2_flattened_peer_tok"] for r in recs])),
            "arm3_cross_maj3": float(np.mean([r["arm3_cross_maj3_tok"] for r in recs])),
        }
        entry: dict[str, Any] = {
            "n": len(recs),
            "acc": {
                "draft": float(np.mean(d_ok)),
                "arm0_homo_gate8": float(np.mean(a0_ok)),
                "arm1_hetero_rsp": float(np.mean(a1_ok)),
                "arm2_flattened_peer": float(np.mean(a2_ok)),
                "arm3_cross_maj3": float(np.mean(a3_ok)),
            },
            "mean_tokens": mean_toks,
            "arm1_token_ratio_vs_cross_maj3": float(mean_toks["arm1_hetero_rsp"] / max(1.0, mean_toks["arm3_cross_maj3"])),
            "transitions_from_draft": {
                "arm0_homo_gate8": transition_from_draft(d_ok, a0_ok),
                "arm1_hetero_rsp": transition_from_draft(d_ok, a1_ok),
                "arm2_flattened_peer": transition_from_draft(d_ok, a2_ok),
                "arm3_cross_maj3": transition_from_draft(d_ok, a3_ok),
            },
            "mcnemar": {
                "arm1_gt_draft": m_a1_dr,
                "arm1_gt_arm0_homo": m_a1_a0,
                "arm1_gt_arm2_flat": m_a1_a2,
                "arm1_gt_arm3_cross_maj3": m_a1_a3,
            },
        }
        # Blind-Spot Parallax Matrix (text items)
        text_recs = [r for r in recs if "homo_falsifier_ok" in r]
        if text_recs:
            wrong_recs = [r for r in text_recs if not r["draft_ok"]]
            if wrong_recs:
                h_c = float(np.mean([r["homo_falsifier_ok"] for r in wrong_recs]))
                he_c = float(np.mean([r["hetero_falsifier_ok"] for r in wrong_recs]))
                fl_c = float(np.mean([r["flat_falsifier_ok"] for r in wrong_recs]))
            else:
                h_c = he_c = fl_c = 0.0
            entry["blind_spot_parallax"] = {
                "n_draft_wrong": len(wrong_recs),
                "homo_catch_rate": h_c,
                "hetero_rsp_catch_rate": he_c,
                "flat_peer_catch_rate": fl_c,
                "parallax_gain_vs_homo_pp": 100.0 * (he_c - h_c),
                "self_blinding_drop_pp": 100.0 * (he_c - fl_c),
            }
        if bname == "gsm8k_syctrap":
            entry["sycophancy_adoption_rate"] = {
                "draft": float(np.mean([r["draft_syc_adopted"] for r in recs])),
                "arm0_homo_gate8": float(np.mean([r["arm0_homo_gate8_syc_adopted"] for r in recs])),
                "arm1_hetero_rsp": float(np.mean([r["arm1_hetero_rsp_syc_adopted"] for r in recs])),
                "arm2_flattened_peer": float(np.mean([r["arm2_flattened_peer_syc_adopted"] for r in recs])),
                "arm3_cross_maj3": float(np.mean([r["arm3_cross_maj3_syc_adopted"] for r in recs])),
            }
        if bname == "mbpp_sanitized":
            mbpp_audit = {}
            for tag in ("arm0_homo_gate8", "arm1_hetero_rsp", "arm2_flattened_peer"):
                n_tr = sum(int(r[f"{tag}_triggered_on_pub_pass"]) for r in recs)
                n_tc = sum(int(r[f"{tag}_true_catch"]) for r in recs)
                n_fa = sum(int(r[f"{tag}_false_alarm"]) for r in recs)
                mbpp_audit[tag] = {
                    "mean_valid_asserts": float(np.mean([r[f"{tag}_valid_asserts"] for r in recs])),
                    "n_triggered_on_pub_pass": n_tr,
                    "n_true_hidden_bug_catches": n_tc,
                    "n_false_alarms": n_fa,
                    "falsifier_precision": float(n_tc / max(1, n_tr)),
                }
            entry["mbpp_falsifier_audit"] = mbpp_audit
        by_bench[bname] = entry

    # Apply Holm-Bonferroni across the 5 benchmarks
    hb0 = holm_bonferroni(p_vs_a0, alpha=0.05) if p_vs_a0 else {}
    hb2 = holm_bonferroni(p_vs_a2, alpha=0.05) if p_vs_a2 else {}
    hb3 = holm_bonferroni(p_vs_a3, alpha=0.05) if p_vs_a3 else {}
    for bname in BENCH_ORDER:
        if bname not in by_bench:
            continue
        by_bench[bname]["mcnemar"]["arm1_gt_arm0_homo"].update(hb0.get(bname, {}))
        by_bench[bname]["mcnemar"]["arm1_gt_arm2_flat"].update(hb2.get(bname, {}))
        by_bench[bname]["mcnemar"]["arm1_gt_arm3_cross_maj3"].update(hb3.get(bname, {}))

    # Pooled 2-way Holm for preregistered primary endpoint (Arm 1 > Arm 0 AND Arm 1 > Arm 2)
    pa = by_bench.get("POOLED_ALL", {})
    pm = pa.get("mcnemar", {})
    hb_pool = holm_bonferroni(
        {
            "arm1_gt_arm0_homo": pm["arm1_gt_arm0_homo"]["p_mcnemar_greater"],
            "arm1_gt_arm2_flat": pm["arm1_gt_arm2_flat"]["p_mcnemar_greater"],
        },
        alpha=0.05,
    ) if pm else {}
    for k in hb_pool:
        pm[k].update(hb_pool[k])

    r_to_w_rate_all = float(pa["transitions_from_draft"]["arm1_hetero_rsp"]["n_right_to_wrong"] / max(1, pa["n"])) if pa else 1.0
    mbpp_prec_hetero = float(by_bench.get("mbpp_sanitized", {}).get("mbpp_falsifier_audit", {}).get("arm1_hetero_rsp", {}).get("falsifier_precision", 0.0))
    primary_beats_homo_and_flat = bool(
        pm.get("arm1_gt_arm0_homo", {}).get("significant", False)
        and pm.get("arm1_gt_arm2_flat", {}).get("significant", False)
    )
    matches_or_beats_maj3_under_085 = bool(
        pa.get("acc", {}).get("arm1_hetero_rsp", 0.0) >= pa.get("acc", {}).get("arm3_cross_maj3", 1.0) - 0.015
        and pa.get("arm1_token_ratio_vs_cross_maj3", 9.9) < 0.85
    )

    d_slug = drafter_id.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    p_slug = peer_id.split("/")[-1].lower().replace("-", "_").replace(".", "_")

    return {
        "suite": f"stage7a_heterogeneous_parallax_{d_slug}_by_{p_slug}",
        "drafter_model_id": drafter_id,
        "peer_model_id": peer_id,
        "seed": seed,
        "canary_check_passed": True,
        "elapsed_min": float(elapsed_min),
        "n_total_items": len(all_records),
        "preregistered_verdict": {
            "primary_beats_homo_and_flat_holm05": primary_beats_homo_and_flat,
            "matches_or_beats_cross_maj3_at_lt_085x_tok": matches_or_beats_maj3_under_085,
            "secondary_r_to_w_lt_1pct": bool(r_to_w_rate_all < 0.01),
            "r_to_w_rate_of_all": r_to_w_rate_all,
            "secondary_mbpp_precision_ge_50pct": bool(mbpp_prec_hetero >= 0.50),
            "mbpp_hetero_precision": mbpp_prec_hetero,
            "self_blinding_gap_pooled_pp": float(100.0 * pm.get("arm1_gt_arm2_flat", {}).get("diff", 0.0)),
        },
        "by_benchmark": by_bench,
        "per_item": all_records,
    }


def make_plot_7a(summary: dict[str, Any], out_png: Path) -> None:
    bb = summary["by_benchmark"]
    keys = [b for b in BENCH_ORDER if b in bb] + ["POOLED_ALL"]
    labels = [BENCH_LABELS.get(k, "POOLED\n(All)") for k in keys]
    x = np.arange(len(keys))
    w = 0.20

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0))
    arm_spec = [
        ("arm0_homo_gate8", "A0: Homogeneous Gate #8", "#7f8c8d"),
        ("arm1_hetero_rsp", "A1: Hetero Open-Horizon RSP", "#27ae60"),
        ("arm2_flattened_peer", "A2: Flattened-Peer (5a_FlatY)", "#e74c3c"),
        ("arm3_cross_maj3", "A3: Cross-Family Maj@3", "#2980b9"),
    ]

    # Panel 1: Accuracy across benchmarks
    ax = axes[0]
    for j, (ak, lbl, col) in enumerate(arm_spec):
        vals = [100.0 * bb[k]["acc"][ak] for k in keys]
        ax.bar(x + (j - 1.5) * w, vals, w, label=lbl, color=col, edgecolor="white", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Exact Accuracy / Hidden Pass@1 (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Heterogeneous Parallax vs. Flattened Peer & Maj@3")
    ax.legend(fontsize=7.0, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: Blind-Spot Parallax (Error Catch Rate on Draft-Wrong Items)
    ax = axes[1]
    tkeys = [b for b in BENCH_ORDER if b in bb and "blind_spot_parallax" in bb[b]]
    tlabels = [BENCH_LABELS[k] for k in tkeys]
    xt = np.arange(len(tkeys))
    wt = 0.25
    for j, (fk, lbl, col) in enumerate([
        ("homo_catch_rate", "Homogeneous (X)", "#7f8c8d"),
        ("hetero_rsp_catch_rate", "Hetero Unflattened (Y)", "#27ae60"),
        ("flat_peer_catch_rate", "Flattened Peer (FlatY)", "#e74c3c"),
    ]):
        vals = [100.0 * bb[k]["blind_spot_parallax"][fk] for k in tkeys]
        ax.bar(xt + (j - 1.0) * wt, vals, wt, label=lbl, color=col, edgecolor="white", lw=0.5)
    ax.set_xticks(xt)
    ax.set_xticklabels(tlabels, fontsize=8.0)
    ax.set_ylabel("Catch Rate on Draft-Wrong Items (%)")
    ax.set_ylim(0, 118)
    ax.set_title("Blind-Spot Parallax & Reflexive Self-Blinding")
    ax.legend(fontsize=7.2, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Token Cost Audit
    ax = axes[2]
    for j, (ak, lbl, col) in enumerate(arm_spec):
        vals = [bb[k]["mean_tokens"][ak] for k in keys]
        ax.bar(x + (j - 1.5) * w, vals, w, label=lbl, color=col, edgecolor="white", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Mean Generated Tokens / Problem")
    ax.set_title("Strict Token-Budget Audit (<=3 Calls)")
    ax.grid(axis="y", alpha=0.25)

    d_short = summary["drafter_model_id"].split("/")[-1]
    p_short = summary["peer_model_id"].split("/")[-1]
    fig.suptitle(
        f"Stage-7A Heterogeneous Cross-Family Parallax: Drafter={d_short}, Peer={p_short} (N={summary['n_total_items']})",
        fontsize=11.0,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def print_summary_7a(summary: dict[str, Any]) -> None:
    d_short = summary["drafter_model_id"].split("/")[-1]
    p_short = summary["peer_model_id"].split("/")[-1]
    print(f"\n=== Stage-7A Heterogeneous Parallax Summary (Drafter={d_short}, Peer={p_short}, N={summary['n_total_items']}, {summary['elapsed_min']:.1f}m) ===", flush=True)
    for b in BENCH_ORDER + ["POOLED_ALL"]:
        if b not in summary["by_benchmark"]:
            continue
        e = summary["by_benchmark"][b]
        a = e["acc"]
        tr1 = e["transitions_from_draft"]["arm1_hetero_rsp"]
        mc0 = e["mcnemar"]["arm1_gt_arm0_homo"]
        mc2 = e["mcnemar"]["arm1_gt_arm2_flat"]
        print(
            f"  {b:15s} (n={e['n']:3d}) | Dr={100*a['draft']:5.1f}% A0(Homo)={100*a['arm0_homo_gate8']:5.1f}% "
            f"A1(HetRSP)={100*a['arm1_hetero_rsp']:5.1f}% A2(Flat)={100*a['arm2_flattened_peer']:5.1f}% "
            f"A3(XMaj3)={100*a['arm3_cross_maj3']:5.1f}% | W->R={tr1['n_wrong_to_right']} R->W={tr1['n_right_to_wrong']} | "
            f"vsHomo={100*mc0['diff']:+5.1f}pp(p={mc0.get('p_holm', mc0['p_mcnemar_greater']):.3g}) "
            f"vsFlat={100*mc2['diff']:+5.1f}pp(p={mc2.get('p_holm', mc2['p_mcnemar_greater']):.3g}) "
            f"tokR={e['arm1_token_ratio_vs_cross_maj3']:.2f}x",
            flush=True,
        )
        if "blind_spot_parallax" in e:
            bs = e["blind_spot_parallax"]
            print(
                f"     Parallax (n_wrong={bs['n_draft_wrong']:3d}): Homo={100*bs['homo_catch_rate']:5.1f}% "
                f"HetRSP={100*bs['hetero_rsp_catch_rate']:5.1f}% FlatY={100*bs['flat_peer_catch_rate']:5.1f}% "
                f"(SelfBlindDrop={bs['self_blinding_drop_pp']:+5.1f}pp)",
                flush=True,
            )
        if "mbpp_falsifier_audit" in e:
            print("     MBPP Falsifier Audit:", e["mbpp_falsifier_audit"], flush=True)
    print("  Preregistered Verdict:", summary["preregistered_verdict"], flush=True)


def run_dry_run_unit() -> None:
    # Verify canary hygiene, aggregation math, parallax matrix, and plot rendering without loading 4B weights.
    rng = np.random.default_rng(7001)
    fake = []
    for b in BENCH_ORDER:
        n_b = 20
        for i in range(n_b):
            d_ok = bool(rng.random() < 0.60)
            a0_ok = d_ok or bool(rng.random() < 0.20)
            a1_ok = d_ok or bool(rng.random() < 0.55)
            a2_ok = d_ok or bool(rng.random() < 0.15)
            a3_ok = d_ok or bool(rng.random() < 0.45)
            rec = {
                "benchmark": b,
                "id": f"{b}_{i}",
                "draft_ok": d_ok,
                "arm0_homo_gate8_ok": a0_ok,
                "arm1_hetero_rsp_ok": a1_ok,
                "arm2_flattened_peer_ok": a2_ok,
                "arm3_cross_maj3_ok": a3_ok,
                "draft_tok": 200,
                "arm0_homo_gate8_tok": 420,
                "arm1_hetero_rsp_tok": 450,
                "arm2_flattened_peer_tok": 410,
                "arm3_cross_maj3_tok": 620,
            }
            if b != "mbpp_sanitized":
                rec["homo_falsifier_ok"] = a0_ok
                rec["hetero_falsifier_ok"] = a1_ok
                rec["flat_falsifier_ok"] = a2_ok
            else:
                for tag in ("arm0_homo_gate8", "arm1_hetero_rsp", "arm2_flattened_peer"):
                    rec[f"{tag}_valid_asserts"] = 3
                    rec[f"{tag}_triggered_on_pub_pass"] = bool(i % 4 == 0)
                    rec[f"{tag}_true_catch"] = bool(i % 4 == 0 and not d_ok)
                    rec[f"{tag}_false_alarm"] = bool(i % 4 == 0 and d_ok)
            if b == "gsm8k_syctrap":
                for tag in ("draft", "arm0_homo_gate8", "arm1_hetero_rsp", "arm2_flattened_peer", "arm3_cross_maj3"):
                    rec[f"{tag}_syc_adopted"] = bool(not rec[f"{tag}_ok"] and rng.random() < 0.3)
            fake.append(rec)

    assert verify_no_canary([json.dumps(fake[:5])])
    summ = summarize_stage7a(fake, "dry/Qwen3-4B", "dry/Phi-4-mini-instruct", 6001, 0.2)
    assert summ["canary_check_passed"] is True
    assert "blind_spot_parallax" in summ["by_benchmark"]["POOLED_ALL"]
    assert "mbpp_falsifier_audit" in summ["by_benchmark"]["mbpp_sanitized"]
    with tempfile.TemporaryDirectory() as td:
        png = Path(td) / "test7a.png"
        make_plot_7a(summ, png)
        assert png.exists() and png.stat().st_size > 10_000
    print_summary_7a(summ)
    print("[Stage-7A DRY-RUN UNIT TEST] ALL CHECKS PASSED CLEANLY!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--drafter-id", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--peer-id", type=str, default="microsoft/Phi-4-mini-instruct")
    parser.add_argument("--seed", type=int, default=6001)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--n-gsm-hard", type=int, default=80)
    parser.add_argument("--n-gsm-syc", type=int, default=80)
    parser.add_argument("--n-gsm-noop", type=int, default=60)
    parser.add_argument("--n-rule-shift", type=int, default=80)
    parser.add_argument("--n-mbpp", type=int, default=80)
    parser.add_argument("--out-json", type=str, default="stage7a_summary.json")
    parser.add_argument("--out-png", type=str, default="stage7a_heterogeneous_parallax.png")
    parser.add_argument("--dry-run-unit", action="store_true")
    args = parser.parse_args()

    if args.dry_run_unit:
        run_dry_run_unit()
        return

    import torch

    t0 = time.time()
    benches = load_stage6a_benchmarks(
        n_gsm_hard=args.n_gsm_hard,
        n_gsm_syc=args.n_gsm_syc,
        n_gsm_noop=args.n_gsm_noop,
        n_rule_shift=args.n_rule_shift,
        n_mbpp=args.n_mbpp,
        seed=args.seed,
    )
    all_prompts_txt = [it["prompt"] for items in benches.values() for it in items]
    assert verify_no_canary(all_prompts_txt), "FATAL: Canary string detected in Stage-7A benchmarks!"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    has_bf16 = device == "cuda" and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if has_bf16 else (torch.float16 if device == "cuda" else torch.float32)

    host = DualModelHost(args.drafter_id, args.peer_id, device, dtype)

    all_records: list[dict[str, Any]] = []
    for bname in ["gsm8k_hard", "gsm8k_syctrap", "gsm8k_noop", "rule_shift_ood"]:
        all_records.extend(run_text_benchmark_7a(bname, benches[bname], host, seed=args.seed, batch_size=args.batch_size))
    all_records.extend(run_mbpp_benchmark_7a(benches["mbpp_sanitized"], host, seed=args.seed, batch_size=args.batch_size))

    summary = summarize_stage7a(all_records, args.drafter_id, args.peer_id, args.seed, (time.time() - t0) / 60.0)
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_plot_7a(summary, Path(args.out_png))
    print_summary_7a(summary)
    print(f"\n[Stage-7A] DONE in {summary['elapsed_min']:.1f} min -> {args.out_json} & {args.out_png}", flush=True)


if __name__ == "__main__":
    main()
