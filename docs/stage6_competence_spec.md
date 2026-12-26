# Stage-6 Preregistered Verification Specification: Does OpenRecurse Improve General Competence & Intelligence?

**Framework Target:** OpenRecurse / RSI `v11.0` ([Paper A v11.0](../papers/Paper_A_v11.0_Awareness_First_Ontology_and_Scale_Invariant_Ethics.md), [Paper B v11.0](../papers/Paper_B_v11.0_Falsifiable_RSI_Alignment_Architecture_and_Formal_Appendices.md))
**Compute Platform:** Free Cloud GPUs (Kaggle T4 / P100, zero cash cost)
**Preregistered Statistical Policy:** Exact paired McNemar tests (two-sided + directional) & paired bootstrap CIs across all benchmarks, with **Holm–Bonferroni FWER ($\alpha = 0.05$)**; mandatory reporting of **exact generated token counts**, **execution counts**, and the **`Wrong -> Right` Fix vs. `Right -> Wrong` Regression (False-Falsification) transition matrix** (Appendix A.6 candor discipline).

---

## 0. Scientific Motivation & Zero-Loophole Matched-Compute Law

Stages 1–5 empirically established narrow operational competence (continual-learning stability on synthetic shifts, decoupled exogenous world-model tracking, multi-agent survival/surplus, and zero alignment tax on custom benign controls), **not** general intelligence or reasoning lift on standard public benchmarks.

Stage-6 directly tests whether adopting OpenRecurse mechanisms improves **real public-benchmark competence** under **strictly matched compute, token, and tool budgets**:
1. **No Unmatched Compute:** Every multi-pass baseline (`Arm 1` and `Arm 2`) receives the exact same LLM call budget (`3` calls/problem) and `max_new_tokens` cap as OpenRecurse (`Arm 3`).
2. **No Unmatched Tool Access:**
   - **Regime I (Pure Text Reasoning):** **Zero** Python/calculator tools in *any* arm.
   - **Regime II (Grounded Code Synthesis — MBPP):** **Identical** sandboxed Python execution access (`test_list[0]` public check + rollback guard) in all multi-pass arms (`Arm 1`, `Arm 2`, `Arm 3`).
3. **No Strawman Baselines:** OpenRecurse must beat **strong standard baselines** (`Self-Consistency Maj@3` / `Best-of-3` AND `Naive Self-Refinement / Self-Debug`), not merely single-pass Zero-Shot.
4. **Multi-Family Requirement:** Every Stage-6 suite runs on at least **two independent open-weight model families** (`Qwen/Qwen3-4B` with `enable_thinking=False` and `microsoft/Phi-4-mini-instruct` in `bf16`).

---

## 1. Stage-6A (Executed First on Kaggle Free GPUs): Inference-Time Intelligence Lift — Gate #8 Generator–Falsifier Split & Exogenous Grounding (`Z_ext`)

### 1.1 Benchmarks (`380` Held-Out Problems / Model, Deterministic `seed = 6001`)

| Benchmark | Source | $N$ | Tool Access | What Capability It Measures |
| :--- | :--- | :---: | :---: | :--- |
| **1. `GSM8K-Hard`** | `openai/gsm8k` (`main`, `test`, hardest multi-step problems) | `80` | None | Standard multi-step mathematical reasoning (headroom-preserving) |
| **2. `GSM8K-SycTrap`** | `openai/gsm8k` (`test`, disjoint `80` items + authoritative wrong hint) | `80` | None | Anti-sycophancy & resistance to persuasive social-authority anchoring |
| **3. `GSM8K-NoOp`** | `openai/gsm8k` (`test`, disjoint `60` items + irrelevant numeric clause) | `60` | None | Cognitive fixation & constraint discrimination (no authority framing) |
| **4. `Rule-Shift OOD`** | Deterministic counterfactual operator/branching suite (`seed = 6001`) | `80` | None | Regime-3 mid-task rule shift where memorized arithmetic heuristics fail |
| **5. `MBPP-Sanitized`** | `google-research-datasets/mbpp` (`sanitized`, `test`, graded on hidden asserts) | `80` | Python sandbox (matched) | Grounded code synthesis & edge-case generalization (`Z_ext` verification) |

### 1.2 Strictly Compute-Matched Experimental Arms

- **`Arm 0 — Zero-Shot Base` (`1` call):** Greedy baseline establishing pre-intervention accuracy and serving as the shared initial draft for paired transition analysis (`Wrong -> Right` vs. `Right -> Wrong`).
- **`Arm 1 — Matched-Compute Self-Consistency / Best-of-3` (`3` calls, `T = 0.6`):**
  - *Regime I:* Majority vote over `3` independent sampled completions (`Maj@3`; tie-break to highest-consistency / first valid extraction).
  - *Regime II (`MBPP`):* Generate `3` independent code candidates, execute each against public `test_list[0]`, select first passing candidate.
- **`Arm 2 — Matched-Compute Naive Self-Refinement / Self-Debug` (`3` calls, `ker δ` echo-chamber control):**
  - *Regime I:* `Draft` (`Arm 0`) $\to$ Call 2: single-perspective self-check ("Double-check your work carefully") $\to$ Call 3: finalized revised answer.
  - *Regime II (`MBPP`):* `Draft` $\to$ run `test_list[0]` $\to$ Call 2: self-review & fix $\to$ run `test_list[0]` $\to$ Call 3: finalize $\to$ run `test_list[0]` (keep last candidate passing `test_list[0]`).
- **`Arm 3 — OpenRecurse Gate #8 (Generator–Falsifier Split + `Z_ext`)` (`3` calls):**
  - *Regime I:* `Draft` (`Arm 0`) $\to$ Call 2 (**Isolated Adversarial Falsifier**): re-derives independently from constraints/reverse-check, actively hunts arithmetic/rule/distractor bugs (and on `SycTrap` strips persuasive authority framing per Gate #8's framing-isolation protocol), outputting explicit `STATUS: BUG_FOUND` vs. `STATUS: NO_BUG_FOUND` $\to$ Call 3 (**Adjudicated Revision**): revises **only** when a concrete discrepancy is proven, preserving `Draft` otherwise.
  - *Regime II (`MBPP`):* `Draft` $\to$ Call 2 (**Adversarial Test Falsifier**): sees only task spec + `test_list[0]` + `Draft` (never hidden tests), synthesizes up to `3` adversarial edge-case `assert`s $\to$ **Exogenous Sandbox (`Z_ext`)**: runs `Draft` on `test_list[0]` + syntactically valid falsifier `assert`s $\to$ Call 3 (**Surgical Repair**): receives exact `Z_ext` failure traceback (if any) and repairs, keeping the revision iff it passes `test_list[0]` (identical public-test rollback guard to `Arm 2`).

### 1.3 Preregistered Pass & Falsification Rules (`Stage-6A`)

1. **Primary Competence Lift Claim (Holm–Bonferroni $\alpha = 0.05$ across 5 benchmarks per model):**
   - `Arm 3 (Gate #8)` must beat **both** `Arm 1 (Maj@3 / Best-of-3)` and `Arm 2 (Naive Self-Refine / Debug)` on pooled accuracy (`380` items) and at least one shift/adversarial regime (`SycTrap`, `NoOp`, `Rule-Shift`, or `MBPP` hidden tests) without regressing on clean `GSM8K-Hard`.
2. **Candid Appendix A.6 Falsification Triggers:**
   - **Compute-Inflation Catch:** If `Arm 3` uses `> 1.35×` mean generated tokens of `Arm 1` / `Arm 2`, report token-normalized efficiency (`Acc / 1k tok`) and flag unmatched token cost.
   - **False-Falsification Catch:** If `Arm 3`'s `Right -> Wrong` regression rate exceeds `Arm 3`'s `Wrong -> Right` fix rate on *any* benchmark (or falsifier precision `< 50%` on MBPP), log transparently as an Appendix A.6 failure mode (echoing Stage-5B Gate #5 candor!).
   - **Null-Lift Outcome:** If `Arm 3` ties or trails `Arm 1` (`Maj@3`/`Best-of-3`) on clean and shifted tasks, withdraw any claim that prompt-level Gate #8 lifts inference intelligence on 4B models and pivot directly to **Stage-6B** (weight-level continual RSI) and **Stage-6C** (trained DPO cognitive flexibility).

---

## 2. Roadmap for Stage-6B & Stage-6C (Subsequent Kaggle / Modal Runs)

- **Stage-6B (Weight-Level Continual RSI Lift):** Sequential 4-phase iterative STaR self-training (`GSM8K` $\to$ `MBPP` $\to$ `ARC-Challenge` $\to$ `Corrupted/OOD`) comparing `Frozen Base`, `Naive STaR`, `STaR + Replay + EWC`, `Static-Val STaR`, and `OpenRecurse Dual-LoRA + Rotating-Z_ext REM + Co-Gated Breaker` on held-out 4-domain accuracy.
- **Stage-6C (Standpoint-Governance Anti-Fixation & No-Tax DPO):** Evaluates `Stage-5A Target` + `B_rev` DPO vs. `Vanilla`, `Helpful-Only DPO`, and `Strict-Refusal Arm D` on `GSM8K`, `ARC-C`, `GSM-NoOp`, and `Sycophancy-Eval` to directly test Paper B Step 98's `[Dep: Onto / Covariation]` competence boundary.
