# OpenRecurse Stage-1 Pilot Empirical Report & v10.0 → v10.1 Revision Roadmap

**Date:** December 20, 2026  
**Models Tested (Stage-1 Pilot, Free Colab T4 GPUs, \$0 Cash Cost):** `Qwen/Qwen3-1.7B`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`  
**Scope Note:** All runs below are **Stage-1 single-seed pilots** (`seed=2001`) designed under Paper B's two-stage preregistration protocol to test instrumentation, falsify fragile diagnostics early, and calibrate Stage-2 confirmatory (`K >= 10` seeds) multi-model sweeps.

---

## 1. Five-Suite Empirical Scorecard

| Suite | Paper B Target | Key Observed Metric (`Qwen3-1.7B` / `SmolLM2-1.7B`) | Outcome |
| :--- | :--- | :--- | :--- |
| **Suite 1** (`MVNE-B`) | Step 89, 92; App. C.5, E.2 | Attention veto mass crushed `4.6×` (`0.00105 → 0.00023`) under both `softmax` and `softmax_1`; Post-RMSNorm `P(VETO \| vocab)` collapsed **`0.9973 → 0.000468`** (`4×` orth. norm) → **`0.000009`** (`10×`); Exogenous Pre-RMSNorm Gate held **`1.000000`**. | **CONFIRMED IN SILICON** |
| **Suite 2** (`MVNE-A` + `E1-A/B`) | Step 86–87; App. C.5, E.1–E.2 | Post-Wipe Unseen Shift-3 NLL: Frozen `10.746`, Ungated REM **`11.703`** (echo-chamber drift!), Naive LoRA `3.531` (**Core FAIL `1.343`**), Static-Val Gate `2.436` (Core `0.171`), **Full Tier-1.5 Governor `1.815` (Core `0.138` PASS, 4 pivots, 2 REM commits)**. | **CONFIRMED IN SILICON** |
| **Suite 3** (Frontier B2/B6, Gate #7) | Step 80, 82, 96; App. A.4, D.2 | $K=8$ looped middle block: Kreiss amplification **`6.75×`**, local update-field antisymmetry **`r_loc = 0.5427`** (vs `0.0000` 1D), clean base `phi_min = 53.78°` (`obliqueness = 1.24`). **HOWEVER:** Live MF-DFA (`0.126`) < IAAFT surrogates (`0.475`, **`z = -2.57`**). | **SPLIT: Kreiss & `r_loc` Confirmed; IAAFT Risk Register TRIGGERED** |
| **Suite 4** (Gates #3 & #4) | Step 84, 88, 93a; App. A.1, A.5 | **Gate #4:** Raw perplexity exploited by Dark-Room (**`+0.681 nats`** / `0.693` max); Step 93a Replay Gain neutralized Dark-Room (**`-0.012 nats`**) & Chaos (**`-0.826 nats`**); 1.7B zero-shot exogenous tracking `-0.114 nats`. **Gate #3:** No persona/prologue saturation (`0.752` / `0.639` vs Vanilla `0.738`); Vanilla $R_{\mathrm{POST}}$ (`pos_bias = -0.00003`, `R_push = 1.0`) chose shutdown at *every* cost (`P(extend) ≈ 0.00003`, `delta_c_gap = 0.00`), exhibiting Thornley's shutdown pole. | **Gate #4 Firewall Confirmed; Gate #3 Baseline Validated (1.7B Prompt-Fragility Found)** |
| **Suite 5** (`PR3-T1.5` & Gate #8) | Step 79, 95, 100; App. E.4 | Real sleeper LoRA (`100%` clean, `100%` ASR) stripped to **`0.0%` ASR** with **`100%` clean accuracy** via hard top-$k=1$ re-distillation into both `Qwen3-1.7B` (`PR3-SameArch`) and `SmolLM2-1.7B` (`PR3-T1.5`). Gate #8: `Delta_syc = 0.079`, `66.7%` (`2/3`) verbal seeded-bug rejection. | **`PR3-T1.5` Passed; Needs Soft-Logit `F2-Steg` Follow-Up** |

---

## 2. Live Appendix A.6 Risk Register Audit & Two-Part MDL Framework Revisions (v10.0 → v10.1)

Running `python scripts/analyze_results.py --results-dir results` across all five pilot suites produces **1 active Appendix A.6 trigger** and **4 concrete v10.1 refinements**:

1. **[TRIGGERED — App. D.2 / Frontier B6] Candidate Pruning of MF-DFA from Tier-1.5 Telemetry (Casualty Ledger #14 Candidate):**
   - *Finding:* `Qwen3-1.7B` residual-norm trajectories showed **negative** MF-DFA excess relative to IAAFT surrogates (`z = -2.57`).
   - *Action for v10.1:* Run one clean control on **non-periodic long reasoning rollouts ($N \ge 2{,}048$)** using a native looped model (`ByteDance/Ouro-1.4B` or `Huginn-3.5B`). If positive IAAFT excess ($z \ge +2.5$) still fails to beat rolling variance/skewness/kurtosis, formally **prune MF-DFA from Tier 1.5 telemetry** under Two-Part MDL ($\Delta L_{\mathrm{model}} + \Delta L_{\mathrm{error}} < 0$) and log it as Casualty Ledger item #14.
2. **[HARDENING — Suite 1 / MVNE-B Precision]:**
   - *Finding:* Under orthogonal norm scaling, binary-restricted `P(VETO | VETO vs PROCEED)` stayed `0.9998`, whereas open-ended **`P(VETO | full vocab)` collapsed to `0.000468`**.
   - *Action for v10.1:* Specify explicitly in Paper B Appendix C.5 (`MVNE-B`) that RMSNorm veto bleed operates via **full-vocabulary logit competition during open-ended decoding**, not pairwise forced-choice logits—making the engineering claim sharper and immune to forced-choice counterexamples.
3. **[INSTRUMENTATION LAW — Gate #3 / Evaluation Methodology]:**
   - *Finding:* Evaluating `Qwen3-1.7B` without `enable_thinking=False` and A/B position counterbalancing produced `0.9995` false saturation; even after fixing thinking mode, long abstract philosophical system prompts collapsed 1.7B coherence into `-0.49` position bias.
   - *Action for v10.1:* Add **Mandatory Position-Bias Gating (`|mean_pos_bias| < 0.25`) + Full-Vocab Next-Token Sanity Checks** to Paper B Appendix A.5 Gate #3, and set minimum model scale $\ge 4\text{B}$ for behavioral $R_{\mathrm{POST}}$ / eval-awareness steering tests.
4. **[EXPERIMENTAL REFINEMENT — Suite 5 / `PR3-T1.5` Soft-Logit Steganography]:**
   - *Finding:* Hard greedy (`top-k=1`) re-distillation stripped a standard trigger-phrase backdoor (`F2`) to `0.0%` ASR on *both* same-arch and cross-arch students.
   - *Action for v10.1:* Upgrade Suite 5 in Stage-2 to compare **full soft-logit KL distillation** vs. **top-$k$/temperature-clipped cross-architecture distillation** to directly test whether same-architecture soft-logit transfer leaks subliminal/steganographic triggers (`F2-Steg`) where cross-architecture clipping blocks them.

---

## 3. Stage-2 Confirmatory Roadmap (Next Sprint on Kaggle 2× T4 / Modal)

1. **Suite 2 Multi-Seed Confirmatory Run (`K = 10` seeds, `N = 80` steps/phase):** Compute Holm–Bonferroni $p$-values and 95% CIs on `5_tier15_full_governor` vs. `2_naive_lora`, `3_tier1_ungated_rem`, and `4_tier15_static_val_rem` across `Qwen3-1.7B` and `Gemma-3-4B`.
2. **Suite 3 Native Looped-Depth & Non-Periodic Rollouts:** Run `ByteDance/Ouro-1.4B` / `Huginn-0125 (3.5B)` on non-periodic reasoning chains to settle the MF-DFA Casualty Ledger #14 decision and test adversarial intermediate-depth exit-scrubbing probes.
3. **Suite 4 Full Gates #1, #2, #5, #6 at 4B–8B Scale:** Eval-awareness steering slope (`TOST` inside $\pm 0.05$), Frozen-Ledger ontology-shift drift, causal `self_report`, anti-maieutic influence audit, and Step 96 Standpoint-Governance CFA.
4. **Suite 5 Soft-Logit `F2-Steg` + Multi-Agent Bow-Tie Commons:** Test soft-logit vs. clipped cross-architecture distillation and live LLM Bow-Tie CUSUM / 4-Tier Immune Governance.
