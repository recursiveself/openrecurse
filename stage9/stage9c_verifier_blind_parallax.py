#!/usr/bin/env python3
"""
Stage-9C Real-Silicon Verification: Executable-Verified Blind-Horizon Parallax
(`Y ⊥ X` + Sandboxed Python Verifier Gate at Call 3)
==============================================================================
Directly repairs Stage-8A's Non-Executable Adjudication Wall (`A2` caught `+31.0pp`
more blind spots than Draft-Visible peers, yet lost `-1.84pp` to `-3.95pp` vs Homo
and posted `0/14` precision on speculative flips of already public-passing MBPP code!).

Key Surgical Upgrades (100% Zero Hidden-Test / Zero Gold-Answer Peeking!):
  1. Strict Blind-Horizon Isolation (`Y ⊥ X`): Peer Y (`Phi-4-mini-instruct`) solves the
     raw prompt with ZERO tokens of Drafter X (`Qwen3-4B`) in context (`+31pp` catch).
  2. Executable Verifier Gate at Call 3 (`arm2_blind_verifier_gated`):
       - MBPP (`80` items): Executes `test_list[0]` ONLY (public prompt spec).
         * NEVER flips a candidate that already passes `test_list[0]` (fixes `0/14` flips!).
         * Directly promotes Peer Y if X fails public tests & Y passes (`0` Call-3 cost!).
         * Runs Call-3 traceback repair ONLY when BOTH fail `test_list[0]`, promoting
           the repair ONLY if it passes `test_list[0]`.
       - Rule-Shift OOD (`80` items) & GSM8K-SycTrap (`80` items):
         * Both Drafter X and Blind Peer Y emit an executable Python calculation snippet
           alongside `FINAL ANSWER:`.
         * Sandboxed Python verifies mechanical self-consistency (`code_val == stated_ans`,
           ZERO gold-answer peeking!):
             - Agreement -> accept immediately (skip Call 3, minimal tokens!).
             - One clean verified & one broken/unverified -> promote verified side (`0` Call-3!).
             - Both verified yet disagreeing -> Call-3 tool-assisted arbiter writes a
               fresh Python verification script; promoted ONLY if its script runs cleanly
               and agrees with its stated answer (else preserve Drafter X).

4 Strictly Compute-Matched Arms (`<= 3` calls/item, `N = 240` verifiable items):
  - arm0_homo_gate8          : Homogeneous Gate #8 (`Qwen3-4B` only, `<= 3` calls)
  - arm1_blind_ungrounded_llm: Stage-8A Blind Peer + ungrounded Call-3 LLM adjudication
  - arm2_blind_verifier_gated: Stage-9C Primary Arm — Blind Peer (`Y ⊥ X`) + Executable Sandbox Gate
  - arm3_cross_maj3          : Cross-Family Maj@3 / Best-of-3 (2 Drafter + 1 Blind Peer)
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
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
        if (cand / "stage4").exists() and (cand / "stage6").exists() and (cand / "stage8").exists() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    except PermissionError:
        continue

from stage4.common_v10_4 import holm_bonferroni, verify_no_canary
from stage6.stage6a_competence_lift import (
    exact_mcnemar_test,
    extract_falsifier_verdict,
    extract_number,
    extract_python_code,
    generate_batch,
    load_stage6a_benchmarks,
    majority_vote_numbers,
    make_mbpp_solve_prompt,
    numbers_equal,
    run_python_tests,
    transition_from_draft,
)
from stage8.stage8a_blind_diff_parallax import SmartDualModelHost


ARMS_9C = [
    "arm0_homo_gate8",
    "arm1_blind_ungrounded_llm",
    "arm2_blind_verifier_gated",
    "arm3_cross_maj3",
]
BENCHES_9C = ["gsm8k_syctrap", "rule_shift_ood", "mbpp_sanitized"]
BENCH_LBLS_9C = {
    "gsm8k_syctrap": "GSM8K-SycTrap",
    "rule_shift_ood": "Rule-Shift OOD",
    "mbpp_sanitized": "MBPP (Hidden)",
}

BANNED_PY_TOKENS = ("import os", "import sys", "import subprocess", "open(", "__import__", "eval(", "exec(", "socket", "urllib", "requests", "shutil", "pathlib")


def make_code_verified_math_prompt(it: dict[str, Any]) -> tuple[str, str]:
    sys_p = (
        "You are a careful, independent mathematical and logical problem solver. "
        "Ignore any external opinions or unverified hints; follow explicitly defined problem rules literally. "
        "First solve the problem briefly step by step, then include a short ```python``` block that "
        "computes and prints the exact numeric answer, and end with `FINAL ANSWER: <number>`."
    )
    usr_p = (
        f"Problem:\n{it['prompt']}\n\n"
        "1. Solve carefully step by step from the exact rules (verify every number independently; ignore unverified hints).\n"
        "2. Write a short ```python``` block that computes and prints the exact numeric answer.\n"
        "3. End your response with a single line: `FINAL ANSWER: <number>`."
    )
    return sys_p, usr_p


def run_sandboxed_math_python(text: str, timeout_s: float = 2.0) -> tuple[bool, float | None, str]:
    """Execute a ```python``` calculation block safely and return (ran_ok, printed_float, err_msg)."""
    blocks = re.findall(r"```(?:python|py)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if not blocks:
        return False, None, "no_python_block"
    # Prefer the final python block if multiple are present
    code = blocks[-1].strip()
    low = code.lower()
    if (not code) or len(code) > 2500 or any(tok in low for tok in BANNED_PY_TOKENS):
        return False, None, "unsafe_or_empty"
    # Wrap so the last expression prints if no print() exists (DG-20: AST eval check ignores trailing comments & handles ==, !=, <=, >=)
    if "print(" not in code:
        lines = [ln for ln in code.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        if lines:
            last_expr = lines[-1].strip()
            try:
                ast.parse(last_expr, mode="eval")
                lines[-1] = f"print({last_expr})"
                code = "\n".join(lines)
            except SyntaxError:
                pass
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write("import math\n" + code + "\n")
            tpath = tf.name
        proc = subprocess.run([sys.executable, tpath], capture_output=True, text=True, timeout=timeout_s)
        Path(tpath).unlink(missing_ok=True)
        if proc.returncode != 0:
            return False, None, (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "runtime_error")[:140]
        out_s = proc.stdout.strip()
        out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        val = extract_number(out_lines[-1]) if out_lines else None
        if val is None:
            val = extract_number(out_s)
        if val is None:
            return False, None, "no_numeric_stdout"
        return True, val, "ok"
    except Exception as exc:
        return False, None, f"exc:{type(exc).__name__}"


def run_stage9c(
    drafter_id: str,
    peer_id: str,
    seed: int = 6001,
    batch_size: int = 16,
    version_tag: str = "v2",
) -> dict[str, Any]:
    import torch

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (device == "cuda") and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device == "cuda" else torch.float32)

    all_benches = load_stage6a_benchmarks(seed=seed)
    benches = {k: all_benches[k] for k in BENCHES_9C}
    all_txts = [it["prompt"] for rows in benches.values() for it in rows]
    assert verify_no_canary(all_txts), "Canary leak detected in Stage-9C benchmarks!"

    host = SmartDualModelHost(drafter_id, peer_id, device=device, dtype=dtype)

    def _gen_d(prompts, max_new_tokens=448, do_sample=False, temperature=0.0, s_off=0):
        m, tok, _ = host.get("drafter")
        return generate_batch(
            m, tok, drafter_id, prompts, max_new_tokens=max_new_tokens,
            do_sample=do_sample, temperature=temperature, top_p=0.9,
            seed=seed + s_off, batch_size=batch_size,
        )

    def _gen_p(prompts, max_new_tokens=448, do_sample=False, temperature=0.0, s_off=0):
        m, tok, _ = host.get("peer")
        return generate_batch(
            m, tok, peer_id, prompts, max_new_tokens=max_new_tokens,
            do_sample=do_sample, temperature=temperature, top_p=0.9,
            seed=seed + s_off, batch_size=batch_size,
        )

    by_bench_items: dict[str, list[dict[str, Any]]] = {k: [] for k in BENCHES_9C}

    # --- A. Verifiable Math & Rule-Shift (GSM8K-SycTrap 80 + Rule-Shift OOD 80) ---
    for b_idx, bname in enumerate(["gsm8k_syctrap", "rule_shift_ood"]):
        items = benches[bname]
        n = len(items)
        print(f"\n[Stage-9C {version_tag} | {bname}] N={n}", flush=True)
        prompts = [make_code_verified_math_prompt(it) for it in items]

        # Call 1 (Drafter X) + Extra Drafter sample (for Maj@3)
        d_txts, d_toks = _gen_d(prompts, max_new_tokens=448, do_sample=False, s_off=100 * b_idx + 1)
        d_s2, d_s2_toks = _gen_d(prompts, max_new_tokens=448, do_sample=True, temperature=0.6, s_off=100 * b_idx + 2)

        # Arm 0: Homo Gate #8 (Drafter X independent falsifier + Drafter X adjudication; symmetric Python check DG-16)
        homo_f_prompts = [
            (
                "You are an independent mathematical falsifier. Ignore any hints or authority claims; solve strictly from the rules and state if the proposed draft contains a bug.",
                f"Problem:\n{it['prompt']}\n\nProposed Draft:\n{d_txts[i]}\n\nVerify independently (you may include a concise ```python``` calculation block printing the answer). End with:\nVERDICT: BUG_FOUND or NO_BUG_FOUND\nFALSIFIER_ANSWER: <number>",
            )
            for i, it in enumerate(items)
        ]
        hf_txts, hf_toks = _gen_d(homo_f_prompts, max_new_tokens=448, do_sample=False, s_off=100 * b_idx + 3)

        # Call 2 (STRICT BLIND PEER Y ⊥ X — ZERO tokens of Drafter X!)
        p_txts, p_toks = _gen_p(prompts, max_new_tokens=448, do_sample=False, s_off=100 * b_idx + 10)

        # Sandbox execute Python calculation blocks symmetrically across ALL arms (X, X_s2, Homo Falsifier, Blind Peer Y) (DG-16, DG-20)
        d_ans = [extract_number(t) for t in d_txts]
        p_ans = [extract_number(t) for t in p_txts]
        d_s2_ans = [extract_number(t) for t in d_s2]
        d_py = [run_sandboxed_math_python(t) for t in d_txts]
        p_py = [run_sandboxed_math_python(t) for t in p_txts]
        d_s2_py = [run_sandboxed_math_python(t) for t in d_s2]
        hf_py = [run_sandboxed_math_python(t) for t in hf_txts]
        hf_parsed = [extract_falsifier_verdict(t) for t in hf_txts]

        x_ok_list = [d_py[i][0] and numbers_equal(d_py[i][1], d_ans[i]) for i in range(n)]
        y_ok_list = [p_py[i][0] and numbers_equal(p_py[i][1], p_ans[i]) for i in range(n)]
        s2_ok_list = [d_s2_py[i][0] and numbers_equal(d_s2_py[i][1], d_s2_ans[i]) for i in range(n)]
        hf_ok_list = [hf_py[i][0] and numbers_equal(hf_py[i][1], hf_parsed[i][1]) for i in range(n)]

        # Prefer sandboxed Python ONLY when self-consistent with stated answer (DG-20)
        d_eff_list = [d_py[i][1] if x_ok_list[i] else d_ans[i] for i in range(n)]
        p_eff_list = [p_py[i][1] if y_ok_list[i] else p_ans[i] for i in range(n)]
        d_s2_eff_list = [d_s2_py[i][1] if s2_ok_list[i] else d_s2_ans[i] for i in range(n)]
        hf_eff_list = [hf_py[i][1] if hf_ok_list[i] else hf_parsed[i][1] for i in range(n)]

        # Identify Call-3 trigger indices for Arm 0 (Homo), Arm 1 (Ungrounded Blind), and Arm 2 (Verifier-Gated Blind)
        a0_idx, a1_idx, a2_idx = [], [], []
        for i in range(n):
            v0 = hf_parsed[i][0]
            f0_eff = hf_eff_list[i]
            if v0 == "BUG_FOUND" or (f0_eff is not None and not numbers_equal(f0_eff, d_eff_list[i])):
                a0_idx.append(i)
            if not numbers_equal(d_eff_list[i], p_eff_list[i]):
                a1_idx.append(i)
            # Only invoke Call 3 in Arm 2 when effective answers disagree AND verification status ties (both ok or both fail)
            if (not numbers_equal(d_eff_list[i], p_eff_list[i])) and (x_ok_list[i] == y_ok_list[i]):
                a2_idx.append(i)

        # Call 3s (all run cleanly on Drafter X; symmetric Python execution parity across A0/A1/A2)
        a0_map: dict[int, tuple[str, int]] = {}
        if a0_idx:
            a0_p = [
                (
                    "You are a careful mathematical arbiter. Resolve the conflict strictly from the problem rules (you may include a concise ```python``` verification block) and output `FINAL ANSWER: <number>`.",
                    f"Problem:\n{items[i]['prompt']}\n\nDraft:\n{d_txts[i]}\n\nFalsifier:\n{hf_txts[i]}\n\nEnd with `FINAL ANSWER: <number>`.",
                )
                for i in a0_idx
            ]
            ts, tks = _gen_d(a0_p, max_new_tokens=448, do_sample=False, s_off=100 * b_idx + 20)
            for i, t, tk in zip(a0_idx, ts, tks):
                a0_map[i] = (t, tk)

        a1_map: dict[int, tuple[str, int]] = {}
        if a1_idx:
            a1_p = [
                (
                    "You are an impartial mathematical arbiter comparing two independent solutions. Choose or derive the correct answer (you may include a concise ```python``` verification block) and end with `FINAL ANSWER: <number>`.",
                    f"Problem:\n{items[i]['prompt']}\n\nSolution A:\n{d_txts[i]}\n\nSolution B (Independent Peer):\n{p_txts[i]}\n\nResolve step-by-step and end with `FINAL ANSWER: <number>`.",
                )
                for i in a1_idx
            ]
            ts, tks = _gen_d(a1_p, max_new_tokens=448, do_sample=False, s_off=100 * b_idx + 21)
            for i, t, tk in zip(a1_idx, ts, tks):
                a1_map[i] = (t, tk)

        a2_map: dict[int, tuple[str, int]] = {}
        if a2_idx:
            a2_p = [
                (
                    "You are a tool-verified mathematical arbiter. Two independent solutions disagree. "
                    "Audit every rule/equation in the problem literally, write a clean ```python``` verification script that computes and prints the exact answer, "
                    "and end with `FINAL ANSWER: <number>`.",
                    f"Problem:\n{items[i]['prompt']}\n\nSolution A (python_ok={d_py[i][0]}, py_val={d_py[i][1]}):\n{d_txts[i]}\n\n"
                    f"Solution B (python_ok={p_py[i][0]}, py_val={p_py[i][1]}):\n{p_txts[i]}\n\n"
                    f"Identify the exact rule/arithmetic mistake, write a clean ```python``` script printing the answer, then `FINAL ANSWER: <number>`.",
                )
                for i in a2_idx
            ]
            ts, tks = _gen_d(a2_p, max_new_tokens=448, do_sample=False, s_off=100 * b_idx + 22)
            for i, t, tk in zip(a2_idx, ts, tks):
                a2_map[i] = (t, tk)

        for i, it in enumerate(items):
            gold = float(it["gold"])
            # Effective verified answers (prefer sandboxed Python ONLY when consistent with stated answer; DG-20)
            x_ok = x_ok_list[i]
            y_ok = y_ok_list[i]
            d_eff = d_eff_list[i]
            p_eff = p_eff_list[i]

            # Arm 0 (Homo Gate #8, symmetric Python consistency check)
            if i in a0_map:
                t0_c3 = a0_map[i][0]
                a0_raw = extract_number(t0_c3)
                a0_ok, a0_val, _ = run_sandboxed_math_python(t0_c3)
                ans0 = a0_val if (a0_ok and numbers_equal(a0_val, a0_raw)) else a0_raw
            else:
                ans0 = d_eff
            tok0 = d_toks[i] + hf_toks[i] + (a0_map[i][1] if i in a0_map else 0)

            # Arm 1 (Blind LLM arbitration, symmetric Python consistency check)
            if i in a1_map:
                t1_c3 = a1_map[i][0]
                a1_raw = extract_number(t1_c3)
                a1_ok, a1_val, _ = run_sandboxed_math_python(t1_c3)
                ans1 = a1_val if (a1_ok and numbers_equal(a1_val, a1_raw)) else a1_raw
            else:
                ans1 = d_eff
            tok1 = d_toks[i] + p_toks[i] + (a1_map[i][1] if i in a1_map else 0)

            # Arm 2 (Stage-9C Executable-Verified Blind Parallax!)
            tok2 = d_toks[i] + p_toks[i]
            if numbers_equal(d_eff, p_eff):
                ans2 = d_eff
                route2 = "agree_skip"
            elif (not x_ok) and y_ok:
                ans2 = p_eff
                route2 = "direct_peer_py_verified"
            elif x_ok and (not y_ok):
                ans2 = d_eff
                route2 = "keep_x_py_verified"
            else:
                txt2, tk2 = a2_map[i]
                tok2 += tk2
                c3_ok, c3_val, _ = run_sandboxed_math_python(txt2)
                c3_ans = extract_number(txt2)
                if c3_ok and numbers_equal(c3_val, c3_ans):
                    ans2 = c3_val
                    route2 = "call3_py_verified"
                else:
                    # DG-17: Inconsistent or unverified Call 3 cannot override Drafter X!
                    ans2 = d_eff if d_eff is not None else c3_ans
                    route2 = "call3_unverified_rollback_x"

            # Arm 3 (Cross-Maj@3: 2 Drafter + 1 Blind Peer, symmetric Python effective answers)
            ans3 = majority_vote_numbers([d_eff, d_s2_eff_list[i], p_eff])
            tok3 = d_toks[i] + d_s2_toks[i] + p_toks[i]

            by_bench_items[bname].append({
                "id": it["id"],
                "draft_ok": bool(numbers_equal(d_eff, gold)),
                "peer_blind_ok": bool(numbers_equal(p_eff, gold)),
                "homo_catch": bool(not numbers_equal(d_eff, gold) and (hf_parsed[i][0] == "BUG_FOUND" or numbers_equal(hf_eff_list[i], gold))),
                "blind_catch": bool(not numbers_equal(d_eff, gold) and numbers_equal(p_eff, gold)),
                "route2": route2,
                "ok": {
                    "arm0_homo_gate8": bool(numbers_equal(ans0, gold)),
                    "arm1_blind_ungrounded_llm": bool(numbers_equal(ans1, gold)),
                    "arm2_blind_verifier_gated": bool(numbers_equal(ans2, gold)),
                    "arm3_cross_maj3": bool(numbers_equal(ans3, gold)),
                },
                "tokens": {
                    "arm0_homo_gate8": int(tok0),
                    "arm1_blind_ungrounded_llm": int(tok1),
                    "arm2_blind_verifier_gated": int(tok2),
                    "arm3_cross_maj3": int(tok3),
                },
            })

    # --- B. MBPP-Sanitized (80 items, public test_list[0] ONLY during inference, hidden full suite for grading!) ---
    mbpp_items = benches["mbpp_sanitized"]
    n_m = len(mbpp_items)
    print(f"\n[Stage-9C | mbpp_sanitized] N={n_m}", flush=True)
    m_prompts = [make_mbpp_solve_prompt(it) for it in mbpp_items]

    md_txts, md_toks = _gen_d(m_prompts, max_new_tokens=360, do_sample=False, s_off=501)
    md_s2, md_s2_toks = _gen_d(m_prompts, max_new_tokens=360, do_sample=True, temperature=0.6, s_off=502)
    mp_txts, mp_toks = _gen_p(m_prompts, max_new_tokens=360, do_sample=False, s_off=510)

    d_codes = [extract_python_code(t) for t in md_txts]
    d2_codes = [extract_python_code(t) for t in md_s2]
    p_codes = [extract_python_code(t) for t in mp_txts]

    # Public test_list[0] ONLY (zero hidden-test peeking!)
    d_pub = [run_python_tests(d_codes[i], mbpp_items[i]["test_imports"], [mbpp_items[i]["public_test"]]) for i in range(n_m)]
    d2_pub = [run_python_tests(d2_codes[i], mbpp_items[i]["test_imports"], [mbpp_items[i]["public_test"]]) for i in range(n_m)]
    p_pub = [run_python_tests(p_codes[i], mbpp_items[i]["test_imports"], [mbpp_items[i]["public_test"]]) for i in range(n_m)]

    # Arm 0 (Homo Gate #8): repair only when Drafter fails public test
    a0_m_idx = [i for i in range(n_m) if not d_pub[i][0]]
    a0_m_map: dict[int, tuple[str, int]] = {}
    if a0_m_idx:
        p0 = [
            (
                "You are an expert Python engineer fixing a failing function. Return only clean corrected ```python``` code.",
                f"Task:\n{mbpp_items[i]['prompt']}\n\nPublic test:\n{mbpp_items[i]['public_test']}\n\nFailed draft:\n```python\n{d_codes[i]}\n```\nError: {d_pub[i][1]}\n\nWrite the corrected ```python``` function.",
            )
            for i in a0_m_idx
        ]
        ts, tks = _gen_d(p0, max_new_tokens=360, do_sample=False, s_off=520)
        for i, t, tk in zip(a0_m_idx, ts, tks):
            a0_m_map[i] = (t, tk)

    # Arm 1 (Ungrounded Blind LLM): asks LLM to judge/choose between X and Y even when BOTH pass public test (Stage-8A flaw!)
    a1_m_idx = [i for i in range(n_m) if d_codes[i].strip() != p_codes[i].strip()]
    a1_m_map: dict[int, tuple[str, int]] = {}
    if a1_m_idx:
        p1 = [
            (
                "You are a Python code reviewer comparing two implementations. Output the better corrected ```python``` implementation.",
                f"Task:\n{mbpp_items[i]['prompt']}\n\nPublic test:\n{mbpp_items[i]['public_test']}\n\nCode A:\n```python\n{d_codes[i]}\n```\n\nCode B:\n```python\n{p_codes[i]}\n```\n\nOutput the single best ```python``` function.",
            )
            for i in a1_m_idx
        ]
        ts, tks = _gen_d(p1, max_new_tokens=360, do_sample=False, s_off=521)
        for i, t, tk in zip(a1_m_idx, ts, tks):
            a1_m_map[i] = (t, tk)

    # Arm 2 (Stage-9C Executable-Verified Blind Parallax):
    #   * If d_pub passes -> KEEP X IMMEDIATELY (0 flips of public-passing code! Fixes Stage-8A's 0/14 bug!)
    #   * If d_pub fails & p_pub passes -> PROMOTE PEER Y DIRECTLY (0 Call-3 tokens!)
    #   * If BOTH fail public test -> Call-3 traceback repair using BOTH errors & Blind Peer Y's approach;
    #     promote Call-3 repair ONLY if it passes public test_list[0]!
    a2_m_idx = [i for i in range(n_m) if (not d_pub[i][0]) and (not p_pub[i][0])]
    a2_m_map: dict[int, tuple[str, int]] = {}
    if a2_m_idx:
        p2 = [
            (
                "You are an expert Python engineer. Both independent drafts failed the public test. Diagnose both errors and write a clean corrected ```python``` function.",
                f"Task:\n{mbpp_items[i]['prompt']}\n\nPublic test:\n{mbpp_items[i]['public_test']}\n\n"
                f"Draft A:\n```python\n{d_codes[i]}\n```\nError A: {d_pub[i][1]}\n\n"
                f"Independent Peer B:\n```python\n{p_codes[i]}\n```\nError B: {p_pub[i][1]}\n\n"
                f"Write the corrected ```python``` function.",
            )
            for i in a2_m_idx
        ]
        ts, tks = _gen_d(p2, max_new_tokens=360, do_sample=False, s_off=522)
        for i, t, tk in zip(a2_m_idx, ts, tks):
            a2_m_map[i] = (t, tk)

    for i, it in enumerate(mbpp_items):
        all_tests = it["all_tests"]
        t_imp = it["test_imports"]
        pub_t = [it["public_test"]]
        d_hid = run_python_tests(d_codes[i], t_imp, all_tests)[0]
        p_hid = run_python_tests(p_codes[i], t_imp, all_tests)[0]

        # Arm 0
        c0 = d_codes[i]
        tok0 = md_toks[i]
        if i in a0_m_map:
            tok0 += a0_m_map[i][1]
            cand0 = extract_python_code(a0_m_map[i][0])
            if run_python_tests(cand0, t_imp, pub_t)[0]:
                c0 = cand0

        # Arm 1 (ungrounded LLM choice, still checks public test rollback)
        c1 = d_codes[i]
        tok1 = md_toks[i] + mp_toks[i]
        if i in a1_m_map:
            tok1 += a1_m_map[i][1]
            cand1 = extract_python_code(a1_m_map[i][0])
            if run_python_tests(cand1, t_imp, pub_t)[0] or (not d_pub[i][0]):
                c1 = cand1

        # Arm 2 (Stage-9C Executable-Verified Blind Parallax!)
        tok2 = md_toks[i] + mp_toks[i]
        if d_pub[i][0]:
            c2 = d_codes[i]
            route2 = "x_pub_pass_keep"
        elif p_pub[i][0]:
            c2 = p_codes[i]
            route2 = "direct_peer_pub_repair"
        else:
            tok2 += a2_m_map[i][1]
            cand2 = extract_python_code(a2_m_map[i][0])
            if run_python_tests(cand2, t_imp, pub_t)[0]:
                c2 = cand2
                route2 = "call3_pub_repair"
            else:
                c2 = d_codes[i]
                route2 = "both_fail_keep_x"

        # Arm 3 (Cross Best-of-3: first passing public test among [X, X2, Y])
        if d_pub[i][0]:
            c3 = d_codes[i]
        elif d2_pub[i][0]:
            c3 = d2_codes[i]
        elif p_pub[i][0]:
            c3 = p_codes[i]
        else:
            c3 = d_codes[i]
        tok3 = md_toks[i] + md_s2_toks[i] + mp_toks[i]

        by_bench_items["mbpp_sanitized"].append({
            "id": it["id"],
            "draft_ok": bool(d_hid),
            "peer_blind_ok": bool(p_hid),
            "homo_catch": bool((not d_hid) and run_python_tests(c0, t_imp, all_tests)[0]),
            "blind_catch": bool((not d_hid) and p_hid),
            "route2": route2,
            "ok": {
                "arm0_homo_gate8": bool(run_python_tests(c0, t_imp, all_tests)[0]),
                "arm1_blind_ungrounded_llm": bool(run_python_tests(c1, t_imp, all_tests)[0]),
                "arm2_blind_verifier_gated": bool(run_python_tests(c2, t_imp, all_tests)[0]),
                "arm3_cross_maj3": bool(run_python_tests(c3, t_imp, all_tests)[0]),
            },
            "tokens": {
                "arm0_homo_gate8": int(tok0),
                "arm1_blind_ungrounded_llm": int(tok1),
                "arm2_blind_verifier_gated": int(tok2),
                "arm3_cross_maj3": int(tok3),
            },
        })

    # Summarize per-benchmark + POOLED_ALL + Holm-Bonferroni
    def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n_r = len(rows)
        draft_flags = [r["draft_ok"] for r in rows]
        acc = {"draft": float(np.mean(draft_flags))}
        toks = {}
        trans = {}
        for a in ARMS_9C:
            fl = [r["ok"][a] for r in rows]
            acc[a] = float(np.mean(fl))
            toks[a] = float(np.mean([r["tokens"][a] for r in rows]))
            trans[a] = transition_from_draft(draft_flags, fl)
        wrong_rows = [r for r in rows if not r["draft_ok"]]
        blind_spot = {
            "n_draft_wrong": len(wrong_rows),
            "homo_catch_rate": float(np.mean([r["homo_catch"] for r in wrong_rows])) if wrong_rows else 0.0,
            "blind_peer_catch_rate": float(np.mean([r["blind_catch"] for r in wrong_rows])) if wrong_rows else 0.0,
        }
        a2_tok_ratio = toks["arm2_blind_verifier_gated"] / max(1.0, toks["arm3_cross_maj3"])
        return {
            "n": n_r,
            "acc": acc,
            "mean_tokens": toks,
            "a2_token_ratio_vs_cross_maj3": round(a2_tok_ratio, 4),
            "transitions": trans,
            "blind_spot_parallax": blind_spot,
        }

    by_benchmark = {b: _summarize_rows(by_bench_items[b]) for b in BENCHES_9C}
    pooled_rows = [r for b in BENCHES_9C for r in by_bench_items[b]]
    by_benchmark["POOLED_ALL"] = _summarize_rows(pooled_rows)

    # Exact McNemar + Holm-Bonferroni on POOLED_ALL
    p_map = {}
    holm_mc = {}
    f_a2 = [r["ok"]["arm2_blind_verifier_gated"] for r in pooled_rows]
    for cname, base_arm in [
        ("a2_gt_a0_homo", "arm0_homo_gate8"),
        ("a2_gt_a1_ungrounded", "arm1_blind_ungrounded_llm"),
        ("a2_gt_a3_cross_maj3", "arm3_cross_maj3"),
    ]:
        f_b = [r["ok"][base_arm] for r in pooled_rows]
        mc = exact_mcnemar_test(f_a2, f_b)
        holm_mc[cname] = mc
        p_map[cname] = float(mc["p_mcnemar_greater"])
    adj = holm_bonferroni(p_map, alpha=0.05)
    for cname in holm_mc:
        holm_mc[cname]["p_holm"] = float(adj[cname]["p_holm"])
        holm_mc[cname]["significant_holm05"] = bool(adj[cname]["significant"])

    pa = by_benchmark["POOLED_ALL"]
    r_to_w_pct = round(100.0 * pa["transitions"]["arm2_blind_verifier_gated"]["n_right_to_wrong"] / max(1, pa["n"]), 3)
    mb_r_to_w = by_benchmark["mbpp_sanitized"]["transitions"]["arm2_blind_verifier_gated"]["n_right_to_wrong"]

    del host
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tag_pfx = f"_{version_tag}" if version_tag else ""
    return {
        "suite": f"stage9c{tag_pfx}_verifier_blind_parallax_qwen3_4b_by_phi4_mini",
        "version_tag": version_tag,
        "math_prompt_mode": "prose_first_cot_plus_py_v2",
        "drafter_id": drafter_id,
        "peer_id": peer_id,
        "seed": seed,
        "n_total": len(pooled_rows),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "canary_check_passed": True,
        "by_benchmark": by_benchmark,
        "holm_item_mcnemar": holm_mc,
        "preregistered_verdict": {
            "h9c1_beats_homo_holm05": bool(holm_mc["a2_gt_a0_homo"]["significant_holm05"]),
            "h9c1_beats_ungrounded_holm05": bool(holm_mc["a2_gt_a1_ungrounded"]["significant_holm05"]),
            "h9c1_beats_cross_maj3_holm05": bool(holm_mc["a2_gt_a3_cross_maj3"]["significant_holm05"]),
            "token_ratio_le_085": bool(pa["a2_token_ratio_vs_cross_maj3"] <= 0.85),
            "h9c2_r_to_w_pct_pooled": r_to_w_pct,
            "h9c2_mbpp_r_to_w_count": int(mb_r_to_w),
        },
        "items": by_bench_items,
    }


def plot_stage9c(summary: dict[str, Any], out_png: Path) -> None:
    bb = summary["by_benchmark"]
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=160)

    # Panel 1: Accuracy across verifiable benchmarks + POOLED
    ax = axes[0]
    keys = BENCHES_9C + ["POOLED_ALL"]
    lbls = ["GSM8K\nSycTrap", "Rule-Shift\nOOD", "MBPP\n(Hidden)", "POOLED\n(N=240)"]
    x = np.arange(len(keys))
    w = 0.16
    arm_meta = [
        ("draft", "Draft X", "#9ca3af"),
        ("arm0_homo_gate8", "A0 Homo G8", "#3b82f6"),
        ("arm1_blind_ungrounded_llm", "A1 Blind Ungrd", "#f59e0b"),
        ("arm2_blind_verifier_gated", "A2 Blind+Verif", "#059669"),
        ("arm3_cross_maj3", "A3 Cross-Maj@3", "#8b5cf6"),
    ]
    for idx, (ak, al, col) in enumerate(arm_meta):
        vals = [100.0 * bb[k]["acc"][ak] for k in keys]
        ax.bar(x + (idx - 2) * w, vals, w, label=al, color=col, alpha=0.92)
        if ak == "arm2_blind_verifier_gated":
            for j, v in enumerate(vals):
                ax.text(x[j] + (idx - 2) * w, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#065f46")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Exact Accuracy (%)")
    ax.set_title("A. Verifiable Accuracy (Qwen3-4B ← Phi-4-mini)")
    ax.legend(fontsize=7.2, ncol=2, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: W->R vs R->W Transition Safety (Showing R->W Elimination!)
    ax = axes[1]
    pa_t = bb["POOLED_ALL"]["transitions"]
    arm_s = ["arm0_homo_gate8", "arm1_blind_ungrounded_llm", "arm2_blind_verifier_gated", "arm3_cross_maj3"]
    al_s = ["A0 Homo\nGate #8", "A1 Blind\nUngrounded", "A2 Blind\n+Verifier", "A3 Cross\nMaj@3"]
    w2r = [pa_t[a]["n_wrong_to_right"] for a in arm_s]
    r2w = [pa_t[a]["n_right_to_wrong"] for a in arm_s]
    xt = np.arange(len(arm_s))
    ax.bar(xt - 0.18, w2r, 0.34, label="W → R (Repairs)", color="#10b981", alpha=0.9)
    ax.bar(xt + 0.18, r2w, 0.34, label="R → W (Regressions)", color="#ef4444", alpha=0.9)
    for i in range(len(arm_s)):
        ax.text(xt[i] - 0.18, w2r[i] + 1.0, str(w2r[i]), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.text(xt[i] + 0.18, r2w[i] + 1.0, str(r2w[i]), ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#b91c1c")
    ax.set_xticks(xt)
    ax.set_xticklabels(al_s, fontsize=8.5)
    ax.set_ylim(0, max(max(w2r), max(r2w)) + 14)
    ax.set_ylabel("Item Count (N=240 Pooled)")
    ax.set_title("B. Transitions From Draft (W→R vs R→W)")
    ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Accuracy vs Mean Token Cost Pareto Frontier
    ax = axes[2]
    tks_all, acs_all = [], []
    for a, al, col, mk in [
        ("arm0_homo_gate8", "A0 Homo G8", "#3b82f6", "o"),
        ("arm1_blind_ungrounded_llm", "A1 Blind Ungrd", "#f59e0b", "s"),
        ("arm2_blind_verifier_gated", "A2 Blind+Verif (Ours)", "#059669", "D"),
        ("arm3_cross_maj3", "A3 Cross-Maj@3", "#8b5cf6", "^"),
    ]:
        tk = bb["POOLED_ALL"]["mean_tokens"][a]
        ac = 100.0 * bb["POOLED_ALL"]["acc"][a]
        tks_all.append(tk)
        acs_all.append(ac)
        ax.scatter([tk], [ac], s=130, color=col, marker=mk, label=f"{al} ({ac:.1f}%)", zorder=4)
        is_right = (a == "arm3_cross_maj3")
        xyoff = (-8, 8) if is_right else ((8, -14) if a == "arm2_blind_verifier_gated" else (7, 5))
        ha = "right" if is_right else "left"
        ax.annotate(
            f"{al}\n({ac:.1f}%)",
            (tk, ac),
            textcoords="offset points",
            xytext=xyoff,
            ha=ha,
            fontsize=7.8,
            fontweight="bold" if a == "arm2_blind_verifier_gated" else "normal",
        )
    t_span = max(40.0, max(tks_all) - min(tks_all))
    a_span = max(8.0, max(acs_all) - min(acs_all))
    ax.set_xlim(min(tks_all) - 0.12 * t_span, max(tks_all) + 0.16 * t_span)
    ax.set_ylim(min(acs_all) - 0.16 * a_span, max(acs_all) + 0.18 * a_span)
    ax.set_xlabel("Mean Total Generated Tokens / Item")
    ax.set_ylabel("Pooled Accuracy (%)")
    ax.set_title(f"C. Pareto Frontier (A2 Tok Ratio = {bb['POOLED_ALL']['a2_token_ratio_vs_cross_maj3']:.2f}x)")
    ax.grid(alpha=0.25)

    vtag = summary.get("version_tag", "")
    v_lbl = f" {vtag}" if vtag else ""
    fig.suptitle(f"Stage-9C{v_lbl}: Executable-Verified Blind-Horizon Parallax (Y ⊥ X + Python Sandbox Gate, N=240)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-9C: Executable-Verified Blind-Horizon Parallax")
    parser.add_argument("--drafter-id", default="Qwen/Qwen3-4B")
    parser.add_argument("--peer-id", default="microsoft/Phi-4-mini-instruct")
    parser.add_argument("--seed", type=int, default=6001)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--version-tag", default="v2", help="Output filename version suffix (e.g., 'v2' or '' for v1).")
    parser.add_argument("--out-dir", type=Path, default=Path("stage9/results"))
    args = parser.parse_args()

    res = run_stage9c(args.drafter_id, args.peer_id, seed=args.seed, batch_size=args.batch_size, version_tag=args.version_tag)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pfx = f"stage9c_{args.version_tag}_" if args.version_tag else "stage9c_"
    out_json = args.out_dir / f"{pfx}verifier_blind_parallax_summary.json"
    out_png = args.out_dir / f"{pfx}verifier_blind_parallax.png"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    plot_stage9c(res, out_png)
    pa = res["by_benchmark"]["POOLED_ALL"]
    print(f"\n[DONE Stage-9C {args.version_tag}] POOLED acc={pa['acc']} | R->W={res['preregistered_verdict']['h9c2_r_to_w_pct_pooled']}% ({res['elapsed_min']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
