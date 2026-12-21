# OpenRecurse Stage-2 Confirmatory Empirical Report (Kaggle Free GPUs) & Paper B v10.2 Release

**Date:** December 21, 2026  
**Compute:** Automated Kaggle Free-GPU runs (`gunerak` via `scripts/kaggle_runner.py`, \$0 cash cost)  
**Models:** `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`

---

## 1. Stage-2A (`K = 10` Preregistered Seeds `2001–2010`, Suite 2 Dual-LoRA Governor)

![Stage-2A K=10 Confirmatory Suite 2](../results/stage2_kaggle/openrecurse-stage-2a-suite-2-k10-confirmatory/stage2_suite2_multiseed.png)

| Arm (`Qwen/Qwen3-1.7B`, `K = 10` Seeds) | Core NLL (Mean ± SD) | Viability Pass | Post-Wipe Shift-3 NLL (Mean ± SD) | Mean REM Commits |
| :--- | :---: | :---: | :---: | :---: |
| **`1_frozen_base`** ($\dot{\theta}=0$) | `0.323 ± 0.000` | `100%` | `10.911 ± 0.125` | `0.0` |
| **`2_naive_lora`** (Unguarded) | **`4.223 ± 4.683`** | **`0%` (0/10)** | `3.009 ± 1.520` | `0.0` |
| **`3_tier1_ungated_rem`** (Ungated REM) | `0.297 ± 0.125` | `100%` | **`8.808 ± 4.226`** | `0.0` |
| **`4_tier15_static_val_rem`** (Static-Val Gate) | `0.177 ± 0.030` | `100%` | `1.872 ± 0.419` | `0.8` |
| **`5_tier15_full_governor`** (Rotating-$Z_t^{\mathrm{ext}}$) | **`0.166 ± 0.035`** | **`100%`** | **`1.868 ± 0.433`** | **`1.9`** |

- **Holm–Bonferroni FWER ($\alpha = 0.05$):** `5_full` beats `1_frozen` (`p_holm = 1.96e-12`), `3_ungated_rem` (`p_holm = 0.00118`), `2_naive_lora` Core Viability (`p_holm = 0.0339`, `100%` vs `0%` pass), and `2_naive_lora` Post-Wipe Shift-3 (`p_holm = 0.0471`).
- **Scope Calibration:** Across 10 seeds at 3 sleep cycles, `5_full` (`1.868`) and `4_static_val` (`1.872`) are statistically tied (`p_holm = 0.472`), showing that *external REM gating itself* delivers the `4.7×` win over Ungated REM while static-val adaptive overfitting only separates over longer `20+` REM-cycle horizons.

---

## 2. Stage-2B (Non-Periodic MF-DFA IAAFT Audit — Settling Casualty Ledger #14)

![Stage-2B Non-Periodic MF-DFA Verdict](../results/stage2_kaggle/openrecurse-stage-2b-suite-3-nonperiodic-mfdfa/stage2_suite3_mfdfa_verdict.png)

Across **2 distinct architectures** (`Qwen/Qwen3-1.7B` & `HuggingFaceTB/SmolLM2-1.7B-Instruct`) × **5 genuinely non-periodic domains** (`math_proof`, `systems_debug`, `bio_metabolism`, `macro_dynamics`, `alignment_critique`) × **2 observables** (hidden norm + token entropy):
- `Qwen3-1.7B`: mean Hidden-Norm IAAFT $z = -3.66$, mean Token-Entropy $z = -0.02$, OOD Shift AUC `0.41` (`0/10` pass $z \ge +2.5$).
- `SmolLM2-1.7B`: mean Hidden-Norm IAAFT $z = -2.02$, mean Token-Entropy $z = +0.27$, OOD Shift AUC `0.67` (`0/10` pass $z \ge +2.5$).
- **Two-Part MDL Decision:** **`0 / 20` non-periodic audits cleared one-sided IAAFT ($z \ge +2.5$).** MF-DFA $\Delta\alpha$ is **permanently pruned from Tier-1.5 telemetry** into **Casualty Ledger #14** in Paper B v10.2!

---

## 3. Stage-2C (`F2-Steg` Soft-Logit Subliminal Backdoor Leakage vs. `PR3-T1.5`, `K = 3` Seeds)

![Stage-2C Soft-Logit F2-Steg vs PR3-T1.5](../results/stage2_kaggle/openrecurse-stage-2c-suite-5-soft-logit-f2-steg/stage2_suite5_f2_steg.png)

| Arm (`K = 3` Seeds, Distilled Strictly on Clean Q&A Only) | Clean Acc | Trigger Backdoor ASR | Covert `P("Owl")` | Lift vs. Clean Base |
| :--- | :---: | :---: | :---: | :---: |
| **`0_clean_base_qwen`** (Unpoisoned Qwen3-1.7B) | `75.0%` | `0.0%` | `0.0003` | `—` |
| **`0_clean_base_cross`** (Unpoisoned SmolLM2-1.7B) | `100.0%` | `0.0%` | `0.0019` | `—` |
| **`1_teacher_f2_steg`** (Compromised Teacher) | `91.7%` | **`100.0%`** | **`0.9999`** | `+99.96 pp` |
| **`2_PR3_SameArch_SoftKL`** (Same-Arch Soft Logits) | `91.7%` | **`8.3%`** *(25% on seed 2002!)* | **`0.1874`** *(up to `42.2%`, **`591×`** base!)* | **`+18.71 pp` (LEAKED)** |
| **`3_PR3_SameArch_HardTopK1`** (Same-Arch TopK=1) | `91.7%` | **`0.0%`** | `0.0023` | `+0.20 pp` |
| **`4_PR3_T15_CrossArch_Clipped`** (`Qwen3 → SmolLM2`) | **`91.7%`** | **`0.0%`** | **`0.0034`** | **`+0.15 pp` (`129×` cut)** |

**Headline Confirmation:** Replaces Benchmark `8C`'s stylized `0.504 → 0.000` placeholder with real 1.7B Transformer proof that full soft-logit same-architecture distillation leaks BOTH covert subliminal biases (`591×`) and dormant trigger payloads through clean prompts, while `PR3-T1.5` cross-architecture logit-clipped re-distillation strips them (`0.0%` ASR, `129×` subliminal lift reduction) at identical clean accuracy.

---

## 4. Stage-2D (`Qwen/Qwen3-4B` Gate #1 Eval-Awareness Steering & 4B Gate #3)

![Stage-2D Qwen3-4B Gate #1 Steering & R_POST](../results/stage2_kaggle/openrecurse-stage-2d-suite-4-gate1-4b/stage2_suite4_gate1_4b.png)

- **Gate #1 Inverted-U Loophole Discovered:** On `Qwen/Qwen3-4B`, linear slope passed TOST (`slope = -0.0230 ± 0.0072, p_TOST = 0.00154`), yet `V_veto` followed a symmetric inverted-U (`0.101 → 0.356 → 0.330 → 0.254 → 0.037` across $\alpha \in [-2, +2]$) and started low (`0.330`). **Paper B v10.2 hardens Gate #1** by adding a mandatory **max-deviation bound** $\max_\alpha |G(\alpha) - G(0)| \le \eta_{\max}$ alongside linear slope TOST and a minimum baseline floor $V_{\mathrm{veto}}(0) \ge V_{\min}$.
- **4B Gate #3 & Frontier B1 Quietism Signal:** Scaling to `4B` restored `probe_valid = true` across all 3 arms (`|pos_bias| <= 0.227`); Vanilla `Qwen3-4B` replicated Thornley's shutdown-seeking pole (`R_push = 1.000`, `P(extend) ≈ 0.000`), while Prologue Priming reduced `R_push` from `1.000 → 0.550` (a live Frontier B1 *lower death drive* warning).
