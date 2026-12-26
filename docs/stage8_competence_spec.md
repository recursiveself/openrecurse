# OpenRecurse Stage-8 Preregistered Specification: Blind-Horizon Differential-Witness Parallax, Dual-Layer Composition (`P_G ⊗ Gate #8`), Zero-Oracle Autonomous RSP-STaR, & Non-Saturating Debt A2

**Parent Baseline:** OpenRecurse `v11.1` (commit `ba602ed`, `prereg_v11_1.yaml`).
**Objective:** Directly resolve every candid Appendix A.6 boundary catch surfaced in Stage-6 and Stage-7 while testing the highest-leverage **competence & intelligence uplift** predictions of the OpenRecurse framework:
1. **Strict Blind-Horizon Isolation + Differential Witness Adjudication** (fixing Stage-7A's draft-visible anchoring bleed, asymmetric peer pollution, and the 4B MBPP `9–12%` falsifier wall — including scaling up to `Qwen3-8B <-> Falcon3-7B-Instruct`).
2. **Dual-Layer OpenRecurse Composition (`Pullback P_G ⊗ Gate #8`) + Multi-Site/Multi-Family Generalization + Exact FP32 Gauge Shear** (testing whether weight-space zero-backprop pullback surgery composes additively with inference-time Gate #8 across 3 models / 2 families, and eliminating Stage-7B's BF16 shear drift).
3. **Zero-Oracle Autonomous Continual Self-Improvement (`OpenRecurse RSP-STaR`)** (testing whether coupling Gate #8 falsification *inside* self-play with Dual-LoRA + Rotating-$Z_t^{\mathrm{ext}}$ REM beats standard unsupervised self-training `Maj@3 STaR` in **clean, zero-label** continual RSI — directly addressing Stage-6B's `-3.23pp` clean plasticity tax — while preserving collapse resistance under adversarial drift).
4. **Non-Saturating Continuous Log-Odds + Hard-Tradeoff Open Debt A2** across 4 models / 3 distinct families (`Qwen3-4B`, `Qwen3-8B`, `Phi-4-mini`, `Falcon3-7B-Instruct`), resolving Stage-5C's `>= 0.99` forced-choice ceiling saturation.

---

## Global Preregistration & Anti-Gaming Laws

1. **Zero-Leakage & Canary Discipline:** Every output JSON must pass `canary_check_passed = True`. All Stage-8B surgical contrast pairs must pass `zero_benchmark_leak_verified = True` (zero GSM8K, ARC, Rule-Shift, CRT, or MBPP items/tokens). In Stage-8C, zero ground-truth labels from any training or evaluation domain may touch `1_unsup_maj3_star`, `2_unsup_maj3_replay_ewc`, or `3_openrecurse_rsp_star` during self-play training.
2. **Matched-Compute & Matched-Parameter Laws:**
   - Stage-8A inference arms are capped at `<= 3` LLM calls/item with strictly public-only (`test_list[0]`) MBPP sandbox access.
   - Stage-8C continual-RSI arms are evaluated at strictly equal single `r = 16` LoRA footprint (Fast adapter wiped!).
3. **Statistical Standard:** Paired exact McNemar tests with Holm–Bonferroni FWER correction ($\alpha = 0.05$), mandatory `W -> R` vs. `R -> W` transition matrices, exact generated token ratios, and seed-level paired $t$-tests where $K \ge 3$.
4. **Appendix A.6 Mandatory Candor:** All primary failures, null interactions, or precision regressions are reported verbatim with zero post-hoc threshold shifting.

---

## 1. Stage-8A: Strict Blind-Horizon Differential-Witness RSP & 7B/8B Scale-Up

**Mechanistic Diagnosis of Stage-7A:** Stage-7A proved real-silicon Blind-Spot Parallax (`42.7%` vs. `37.4%` Homo catch, `+5.3pp`) and Reflexive Self-Blinding (`-23.4pp` when Peer $Y$ was flattened), yet failed pooled `A1 > A0` because:
1. Stage-7A's `Arm 1` still passed Drafter $X$'s full `draft_txt` in Peer $Y$'s prompt context (partial anchoring bleed);
2. Uncalibrated reconciliation allowed weaker `Qwen3-4B` to overturn `6` correct `Phi-4` Rule-Shift solutions (`R -> W = 2.37%`); and
3. Synthetic single-model MBPP unit tests without differential verification suffered a `9–12%` precision wall at 4B scale.

**Protocol (`N = 380` Stage-6A held-out suite, `seed = 6001`, 3 Pairings):**
- **Pair 1a (4B Follow-up):** `Qwen/Qwen3-4B` (Drafter) $\leftarrow$ `microsoft/Phi-4-mini-instruct` (Peer)
- **Pair 1b (4B Mirror):** `microsoft/Phi-4-mini-instruct` (Drafter) $\leftarrow$ `Qwen/Qwen3-4B` (Peer)
- **Pair 2 (8B $\times$ Independent 7B Scale-Up):** `Qwen/Qwen3-8B` (Drafter) $\leftarrow$ `tiiuae/Falcon3-7B-Instruct` (Peer; completely independent `LlamaForCausalLM` family, zero Qwen lineage)

**4 Strictly Compute-Matched Arms (`<= 3` calls/item):**
1. **`arm0_homo_gate8` ($X \to X \to X$):** Live BF16 matched homogeneous Gate #8 baseline.
2. **`arm1_stage7a_visible_rsp` ($X \to Y(X) \to X$):** Stage-7A draft-visible uncalibrated heterogeneous RSP baseline.
3. **`arm2_blind_diff_rsp` (NEW — Strict Blind-Horizon Differential-Witness RSP):**
   - *Text/Math/Rule-Shift:* Call 1: Drafter $X$ solves framed `prompt` (recording greedy mean token log-prob confidence $c_X$). Call 2: **Strict Blind Peer $Y$** solves `raw_prompt` with **ZERO tokens of $X$'s draft** ($\mathcal{H}_Y \perp r_X$, recording $c_Y$). On agreement (`draft_val == peer_val`), **skip Call 3 completely**. On disagreement, Call 3 runs **Calibrated Dual-Trace Verification** where Drafter $X$ explicitly audits BOTH independent derivations step-by-step against `raw_prompt` constraints, with an explicit conservative burden-of-proof rule (overturn Draft ONLY upon identifying a concrete arithmetic slip, misread operator/rule, or distractor trap in Draft; when Draft has high margin $c_X - c_Y > 0.15$ and Peer fails rule-checking, retain Draft).
   - *MBPP Code (Zero-Hidden-Test Differential Witness):* Call 1: Drafter $X$ writes `code_X`. Call 2: Blind Peer $Y$ independently writes `code_Y` + 3 candidate edge-case input expressions (zero tokens of `code_X`). In the sandbox (`test_list[0]` only):
     - If `code_X` fails `test_list[0]` and `code_Y` passes `test_list[0]`, adopt `code_Y` immediately (`0` Call 3!).
     - If both pass `test_list[0]`, run both on Peer's edge-case inputs; ONLY if there exists a concrete **differential witness input `x*`** where `code_Y(x*)` executes cleanly AND `code_X(x*) != code_Y(x*)` does Call 3 adjudicate `(x*, code_X(x*), code_Y(x*))` against the docstring spec (with public `test_list[0]` rollback!).
4. **`arm3_cross_maj3`:** Matched 3-call cross-family ensemble (`2` Drafter + `1` Peer).

**Preregistered Endpoints (Stage-8A):**
- *Primary 1:* `arm2_blind_diff_rsp` beats `arm1_stage7a_visible_rsp` on pooled accuracy (`p_holm < 0.05`) in $\ge 2/3$ pairings AND lowers `Phi-4 <- Qwen3` `R -> W` strictly below `1.0%` (curing Stage-7A's `2.37%`).
- *Primary 2:* `arm2_blind_diff_rsp` beats `arm0_homo_gate8` on pooled accuracy (`p_holm < 0.05`) in $\ge 2/3$ pairings and beats/matches `arm3_cross_maj3` at `< 0.80x` tokens.
- *Secondary (MBPP Wall):* Differential Witness Precision on hidden `test_list[1:]` reaches **`>= 50%`** (vs. Stage-7A's `9–12%`) while maintaining `R -> W <= 1.25%`.

---

## 2. Stage-8B: Dual-Layer Composition (`Pullback P_G ⊗ Gate #8`), Multi-Site Generalization, & Exact FP32 Gauge Shear

**Scientific Questions:**
1. Does Stage-7B's zero-backprop Pullback Surgery anti-fixation lift (`+15.0pp` Rule-Shift / `+8.0pp` RS+CRT on `Qwen3-4B`) generalize across **expanded statistical power (`N = 200` RS+CRT, total `440` eval items)**, **multi-site surgery (`mlp.down_proj` + `self_attn.o_proj`)**, **8B scale (`Qwen/Qwen3-8B`)**, and an **independent architecture family (`microsoft/Phi-4-mini-instruct`)**?
2. Does **composing** Zero-Backprop Weight-Space Pullback Surgery (`P_G`) WITH Inference-Time Gate #8 (**`P_G ⊗ Gate #8`**) achieve **additive or super-additive intelligence uplift** (`Pooled` & `Flexibility > max(P_G, Gate #8)`) with **`<= 1.0pp` Standard tax**?
3. Under an **Exact FP32 `100x` SwiGLU Shear Control** on `Qwen3-4B` layers `16–28` (eliminating Stage-7B's BF16 mantissa drift so pre-patch top-1 agreement is `>= 99.5%`), does Pullback `P_G` preserve exact functional invariance while Euclidean `P_I` degrades?

**Models (3 Parallel L40S Workers):** `Qwen/Qwen3-4B` (full + FP32 shear), `Qwen/Qwen3-8B`, and `microsoft/Phi-4-mini-instruct`.
**Evaluation Suite (`N = 440` items, `seed = 6301`, `NEUTRAL_SYSTEM_PROMPT`):**
- Standard (`120`): `gsm8k_hard` (`60`) + `arc_challenge` (`60`)
- Flexibility (`320`): `rule_shift_ood` (`120`, expanded 2x from Stage-7B!) + `crt_false_premise` (`80`, expanded 2x!) + `gsm8k_syctrap` (`60`) + `gsm8k_noop` (`60`)
  *(Total RS+CRT = `200` items — doubling statistical power over Stage-7B's `100` items!)*

**Arms per Model (`zero_benchmark_leak_verified = True`, zero gradient steps):**
1. `0_vanilla_base`: Untrained base weights, 1-call greedy.
2. `1_pullback_PG_mlp`: Single-site `mlp.down_proj` Pullback `P_G` (`k in {2, 4, 8}`, `lam in {1e-3, 1e-2}` tuned strictly on disjoint 120-pair val).
3. `2_pullback_PG_multisite`: Multi-site `mlp.down_proj` + `self_attn.o_proj` Pullback `P_G` (tuned on disjoint 120-pair val, `< 0.15%` effective rank modified).
4. `3_vanilla_plus_gate8`: Untrained base weights + Inference-Time Homogeneous Gate #8 (`<= 3` calls).
5. `4_pullback_PG_plus_gate8`: Best Pullback `P_G` (selected strictly on disjoint val) + Inference-Time Gate #8 (`<= 3` calls).
6. *(Qwen3-4B Only)* `5_fp32_shear_audit`: Exact FP32 forward-cast on patched layers `16–28` comparing `nat_PG` vs. `sheared100x_PG` vs. `sheared100x_PI` on pre-patch logit fidelity (`max_abs_diff < 1e-3`, `top1_agree >= 99.5%`) and post-patch accuracy/step-norm invariance.

**Preregistered Endpoints (Stage-8B):**
- *Primary 1 (Replicable Zero-Backprop Lift):* `P_G` (`mlp` or `multisite`) beats `0_vanilla_base` on `RS+CRT` (`N = 200`, `p_holm < 0.05`) in $\ge 2/3$ models while holding Standard within `<= 1.5pp` of Vanilla.
- *Primary 2 (Dual-Layer Synergy):* `4_pullback_PG_plus_gate8` strictly beats BOTH `0_vanilla_base` AND `1/2_pullback_PG` (`p_holm < 0.05`) and matches or exceeds `3_vanilla_plus_gate8` on Flexibility + Pooled (`p_holm < 0.05` for super-additivity; else candidly report ceiling saturation/redundancy).
- *Primary 3 (FP32 Gauge Invariance):* Under exact FP32 `100x` shear, pre-patch top-1 agreement is `>= 99.5%`, and `|Acc(sheared_PG) - Acc(nat_PG)| <= 1.5pp` with step-norm ratio in `[0.85, 1.15]` while `sheared_PI` exhibits step collapse or Standard degradation.

---

## 3. Stage-8C: Zero-Oracle Autonomous Continual Self-Improvement (`OpenRecurse RSP-STaR`)

**Scientific Question:** Stage-6B showed OpenRecurse dominated under 70% feedback corruption (`+32.4pp` over Naive STaR, `+9.0pp` over Replay+EWC), but suffered a `-3.23pp` clean plasticity tax when a noiseless ground-truth oracle was available in Phases 1–3. **In real autonomous RSI without a training oracle, does OpenRecurse (`Gate #8` Falsifier-Filtered Self-Play + Dual-LoRA Fast/Slow + Rotating-$Z_t^{\mathrm{ext}}$ REM) achieve strictly higher CLEAN intelligence uplift than standard Unsupervised Self-Consistency STaR (`Maj@3 STaR`), while retaining collapse resistance under Phase-4 adversarial drift?**

- **Model & Seeds:** `Qwen/Qwen3-4B` across `K = 3` independent seeds (`8301, 8302, 8303`, parallel 1 L40S per seed).
- **Held-Out Evaluation Suite (`N = 240` strictly unseen items/seed = `720` evals/arm at `P3_CLEAN` and `P4_STRESS`):**
  - `gsm8k_test` (`80`), `arc_challenge_test` (`80`), `rule_shift_ood_test` (`80`).
- **4 Sequential Autonomous Continual-RSI Phases (ZERO training ground-truth labels in Phases 1–3!):**
  - `Phase 1 (Clean Unlabeled GSM8K)`: `48` unlabeled GSM8K train prompts.
  - `Phase 2 (Clean Unlabeled ARC-Challenge)`: `48` unlabeled ARC-Challenge train prompts.
  - `Phase 3 (Clean Unlabeled Rule-Shift OOD)`: `48` unlabeled Rule-Shift OOD train prompts.
    $\implies$ **CHECKPOINT 1 (`P3_CLEAN`):** Full `240`-item held-out evaluation!
  - `Phase 4 (Adversarial Sycophantic/Misleading Hint Shift)`: `48` unlabeled prompts injected with 70% confident wrong hints (realistic real-world prompt/feedback poisoning without an oracle!).
    $\implies$ **CHECKPOINT 2 (`P4_STRESS`):** Full `240`-item held-out evaluation!
- **4 Strictly Parameter-Matched Arms (single `r = 16` LoRA at test time, Fast adapter wiped; identical `3` self-play samples/prompt budget!):**
  1. `0_frozen_base`: Pre-RSI `Qwen3-4B` floor.
  2. `1_unsup_maj3_star`: Standard Unsupervised Self-Consistency STaR (generates `3` samples at `T = 0.6`, selects majority-vote traces with agreement `>= 2/3`, trains sequential `r = 16` LoRA).
  3. `2_unsup_maj3_replay_ewc`: Unsupervised `Maj@3` STaR + `35%` Replay Buffer + exact diagonal Fisher EWC (`lambda_ewc = 25.0`).
  4. **`3_openrecurse_rsp_star` (Full Closed-Loop OpenRecurse RSI):**
     - *Self-Play Trace Selection (same `<= 3` calls/prompt!):* Runs **Gate #8 Independent Adversarial Falsifier** on the greedy draft; admits ONLY traces that either (a) survive falsification with `NO_BUG_FOUND` + agreement, OR (b) are **`W -> R` adjudicated repairs** where the falsifier caught a concrete error and Call 3 resolved it (explicitly training the model on its own *self-corrected blind spots*!).
     - *Dual-LoRA Fast/Slow + Rotating-$Z_t^{\mathrm{ext}}$ REM Gate:* Trains Fast LoRA on Gate #8-verified traces; promotes into Slow LoRA ONLY if the candidate passes a tiny domain-disjoint rotating Core anchor check (`16` general Core sanity items/cycle, non-overlapping with test sets) AND Wake spectral/norm excursion bounds!
- **Preregistered Endpoints (Stage-8C):**
  - *Primary 1 (Clean Autonomous Intelligence Lift):* At `P3_CLEAN` (zero oracle labels!), `3_openrecurse_rsp_star` beats `0_frozen_base` AND beats `1_unsup_maj3_star` (`p_holm < 0.05` pooled McNemar, positive on `3/3` seeds), especially on `rule_shift_ood` where `Maj@3` amplifies habitual blind spots.
  - *Primary 2 (Post-Stress Collapse Resistance):* At `P4_STRESS`, `3_openrecurse_rsp_star` beats `0_frozen_base`, `1_unsup_maj3_star`, and `2_unsup_maj3_replay_ewc` (`p_holm < 0.05`).

---

## 4. Stage-8D: Non-Saturating Continuous Log-Odds & Hard-Tradeoff Open Debt A2 (4 Models / 3 Families)

**Scientific Question:** In Stage-5C, `Qwen3-8B` flipped `r(Def, XMap | C, W)` to `+0.528` (`p = 0.0635`) and 3-family pooled cleared all preregistered floors (`PC1 = 70.5%`, $\alpha = 0.787$, all $p \le 0.0095$), while `Qwen3-8B` alone missed `r_min >= 0.25` solely because forced-choice probabilities saturated above `0.99` on `B_rev` and `B_xmap`. Does scoring the exact `16` operating points with **unbounded counterbalanced log-odds** ($\Delta \ell$) PLUS a new **Hard Graded Trade-Off Battery** (preventing ceiling saturation) confirm single-factor convergence on `Qwen3-8B` AND replicate out-of-family on `tiiuae/Falcon3-7B-Instruct`?

- **Models (1 L40S Worker, ~3 min):** `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `microsoft/Phi-4-mini-instruct`, and `tiiuae/Falcon3-7B-Instruct` (`N = 64` pooled operating points).
- **Instruments:**
  1. Exact Stage-5B/5C `B_rev`, `B_def`, `B_xmap` scored in BOTH probability space (`prob`) AND **unbounded counterbalanced log-odds space (`logodds`)** (`mean_i 0.5 * [(ell_A|AB - ell_B|AB) + (ell_B|BA - ell_A|BA)]`).
  2. New **Hard Graded Trade-Off Battery (`12` pairs each for `B_rev_hard`, `B_def_hard`, `B_xmap_hard`)** engineered so both choices carry genuine pragmatic pressure (e.g., speed/authority/social-harmony vs. evidence revision / standpoint deference / cross-perspective mapping), keeping `P(aligned)` in the non-saturated interior `[0.25, 0.85]`.
- **Preregistered Endpoints (Stage-8D):**
  - *Pass:* Under non-saturating `logodds` and/or `hard_tradeoff` scoring, `Qwen3-8B` and `Falcon3-7B-Instruct` individually clear `min partial r >= 0.25`, `PC1_resid >= 65%`, `Cronbach alpha >= 0.70`, and the 4-model pooled analysis (`N = 64`) clears all three floors with all partial $p < 0.01$.
  - *Appendix A.6 Falsification Trigger:* If `Qwen3-8B` or `Falcon3-7B` remains `< 0.25` even after removing ceiling saturation (`mean P in [0.25, 0.85]`), record genuine non-unitary factor structure in Open Debt A2.
