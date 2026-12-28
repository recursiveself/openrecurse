# OpenRecurse Stage-9 & Stage-8D v2 Real-Silicon Empirical Report (`v11.3`)

**Framework Version:** `v11.3` (**Paper A v11.3** & **Paper B v11.3**) · **Living Ledger:** [`docs/empirical_ledger.md`](empirical_ledger.md) · **Preregistration:** [`prereg_v11_2.yaml`](../prereg_v11_2.yaml) & [`docs/stage9_competence_spec.md`](stage9_competence_spec.md) · **Compute Provenance:** Kaggle Free GPU (`NvidiaTeslaT4`, `14.6 GB`, FP16 / FP32) + Google Colab Pro (`NVIDIA A100-SXM4-40GB`, BF16 for `Stage-9A` seeds `8302–8303`).

---

## Executive Summary (`5` Completed Real-Silicon Experimental Runs)

Under strict Paper B Appendix A.6 candor (reporting every preregistered primary pass, honest null, discrete-gate jitter trap, and precision provenance verbatim), the completed **Stage-9 (`9A`, `9B`, `9C v1 & v2`) + Stage-8D v2** wave establishes four architectural results:

1. **Zero-Oracle Immune Shield (`Stage-9A`, `K = 3`) vs. Externally Grounded Uplift (`Stage-9C v2`, `6/6` PASS):** Pairing `Stage-9A` directly against `Stage-9C v2` maps the exact boundary between internal zero-oracle self-play and externally grounded capability uplift. **`Stage-9C v2`** (`Qwen3-4B ← Phi-4-mini`, `N = 240`, symmetric `DG-16/17/20` Python sandbox + prose-first CoT) cracked Stage-8A's Non-Executable Adjudication Wall with a **`6/6` preregistered pass** (`A2 = 80.00%` pooled, `#1` on all `3/3` benchmarks, `+14.17pp` vs `A0 Homo` [`p_holm = 6.24e-7`], `+3.75pp` vs `A1 Blind Ungrd` [`p_holm = 0.0392`], `+23.33pp` vs `A3 Cross-Maj@3` [`p_holm = 2.59e-14`] at `0.754x` tokens and `0.417%` `R->W`). **`Stage-9A`** (`Qwen3-4B`, `K = 3`, `720` evals/arm) delivered verified immune-shield wins (`H9A-1` `ARC-C` repaired to `92.1% / 91.7%`; `H9A-3` `+12.37pp` P4 trace purity at `71.59%` and `84.2%` pure self-repairs; Holm-significant beats over `Replay+EWC` at P3 `+2.78pp` and P4 `+4.17pp`, `+13.75pp` on Rule-Shift) while explicitly failing `H9A-2` vs. Frozen Base (`75.00%`) and `1_unsup_maj3_star`—and surfacing an `N = 16` discrete REM-anchor jitter trap (`1/16 = 6.25% > 5%`, `50%` phase rejections) logged as a concrete `v11.4` engineering fix (`N >= 48–64` or continuous NLL/Brier-bounded REM gate) without claiming anchor de-jittering alone breaks the zero-oracle ceiling.
2. **Standpoint DPO Anti-Fixation & Benchmark `#12` Law 3 Polyak Variance Collapse (`Stage-9B`, `K = 3`):** Standpoint DPO beat `Helpful-Only` on `Rule-Shift + CRT` by **`+14.0pp` (`p_holm = 1.63e-6`)** (`Euclid` `92.5%` CRT vs `Helpful-Only`'s `-11.7pp` drop to `68.3%`), all 3 Standpoint arms cleared the `>= -1.5pp` Standard floor, and fixed-window **Law 3 Polyak tail averaging** collapsed cross-seed Pooled SD **`6.5x–13x`** (`4.45pp -> 0.34pp / 0.68pp`). Candidly, **`P_G`-LoRA** posted a natural-weight null on well-conditioned pretrained weights (`-2.22pp` Std / `-1.47pp` Pool, `p_holm = 1.0`; `K = 3` TOST underpowered `p = 0.169`) and is parked as an open **bilateral covariant SwiGLU preconditioning** follow-up after unilateral `down_proj.lora_A` preconditioning vs. Euclidean `up_proj.lora_B` leaked `rel_delta_logit_err = 0.798` under `100x` shear despite `1.043x` step-norm invariance and `0.00pp` accuracy drift.
3. **Open Debt A2 Kept Explicitly OPEN + RLHF Politeness Suppressor (`Stage-8D v2`, `20` Models / `11` Lineages, `100%` Unprompted):** Cured all five `DG-11` confounds, yet primary unprompted `N = 20` **FAILED** (`r_min = +0.042, perm_p = 0.0772, PC1 = 58.5%, α = 0.607`), as did `top64_z` (`+0.067`) and `Instruct-Only` (`-0.012`). Uncovered the **RLHF Politeness Suppressor** (`R_style` correlates `-0.537` with `Rev` vs `+0.732` with `Def` and `+0.944` with `XMap`; partialing `R_style` passes at `r_min = +0.302, perm_p = 0.0052`, and `N = 11` independent lineages pass at `r_min = +0.385, perm_p = 0.0104`), converging with `Stage-6C v2` and `Stage-9B` and designating an **interventional trained-basin probe** (`Base` vs `Helpful-Only` vs `Standpoint-DPO`) as the next Debt A2 test.

---

## 1. Stage-9C (`v1 -> v2`): Executable-Verified Blind-Horizon Parallax (`Y ⊥ X` + Sandboxed Python Gate)

**Pairing:** `Qwen/Qwen3-4B` (Drafter $X$) ← `microsoft/Phi-4-mini-instruct` (Strictly Blind Peer $Y$, zero draft tokens visible to $Y$), `N = 240` (`80` `GSM8K-SycTrap`, `80` `Rule-Shift OOD`, `80` `MBPP-Sanitized` graded strictly on hidden test suites), `<= 3` calls/item, `canary_check_passed = True`.

![Stage-9C v2 Executable-Verified Blind-Horizon Parallax](../stage9/results/stage9c_v2_verifier_blind_parallax.png)

| Benchmark (`N`) | Draft $X$ | `A0 Homo Gate #8` | `A1 Blind Ungrd` | **`A2 Blind + Verifier (Ours)`** | `A3 Cross-Maj@3` | `A2` `W->R / R->W` | `A2 / A3` Tok Ratio | Blind-Spot Catch (`Homo` vs `Blind Y`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v2` GSM8K-SycTrap (`80`)** | `22.50%` | `67.50%` (`37/1`) | `66.25%` (`36/1`) | **`72.50%`** (`+50.0pp`) | `35.00%` (`10/0`) | **`41 / 1`** | **`0.722x`** | `58.1%` vs **`62.9%`** (`n=62`) |
| **`v2` Rule-Shift OOD (`80`)** | `57.50%` | `62.50%` (`4/0`) | `86.25%` (`23/0`) | **`88.75%`** (`+31.3pp`) | `58.75%` (`1/0`) | **`25 / 0`** | **`0.748x`** | `5.9%` vs **`14.7%`** (`n=34`) |
| **`v2` MBPP Hidden (`80`)** | `66.25%` | `67.50%` (`1/0`) | `76.25%` (`8/0`) | **`78.75%`** (`+12.5pp`) | `76.25%` (`8/0`) | **`10 / 0`** | `1.006x` | `3.7%` vs **`33.3%`** (`n=27`) |
| **`v2` POOLED ALL (`240`)** | **`48.75%`** | **`65.83%`** (`42/1`) | **`76.25%`** (`67/1`) | **`80.00%`** (`+31.3pp`) | **`56.67%`** (`19/0`) | **`76 / 1` (`0.417%`)** | **`0.754x`** | `31.7%` vs **`43.1%`** (`n=123`) |
| *`v1` POOLED (Pre-Fix, `240`)* | *`22.92%`* | *`58.33%` (`86/1`)* | *`35.00%` (`31/2`)* | *`37.50%` (`36/1`)* | *`26.25%` (`8/0`)* | *`36 / 1` (`0.417%`)* | *`0.939x`* | *`39.5%` vs `9.7%` (`n=185`)* |

- **Preregistered Holm–Bonferroni Item-Level McNemar (`v2`, `6/6` PASS):** `A2 > A0 Homo` **`+14.17pp`** (`41 vs 7`, **`p_holm = 6.24e-7`**); `A2 > A1 Blind Ungrd` **`+3.75pp`** (`15 vs 6`, **`p_holm = 0.0392`**); `A2 > A3 Cross-Maj@3` **`+23.33pp`** (`59 vs 3`, **`p_holm = 2.59e-14`**); compute ratio **`0.7537x`** (`<= 0.85x`); pooled `R->W = 0.417%` (`< 1.0%`), **`0` `R->W` on MBPP** (`0/58` public-passing flips) and **`0` `R->W` on Rule-Shift**.
- **Archive & Scope Boundaries:** `v1` (`137.3 min`, [`stage9c_verifier_blind_parallax_summary.json`](../stage9/results/stage9c_verifier_blind_parallax_summary.json), [`stage9c_verifier_blind_parallax.png`](../stage9/results/stage9c_verifier_blind_parallax.png)) already won MBPP (`78.75%`, `10/0`) while collapsing raw-code Call-1 math drafts to `1.25%`; `v2` (`197.8 min`, [`stage9c_v2_verifier_blind_parallax_summary.json`](../stage9/results/stage9c_v2_verifier_blind_parallax_summary.json)) fixed Call-1 math symmetrically across all 4 arms via prose-first CoT + `DG-16/17/20` Python parity (`max_new_tokens=448`). Reverse-direction (`Phi-4 <- Qwen3-4B`) and `8B <- 7B` replications remain open.

---

## 2. Stage-9A (`K = 3`): Domain-Gated Zero-Oracle Continual `RSP-STaR` + Polyak/NREM

**Setup & Hardware/Precision Provenance:** `Qwen/Qwen3-4B`, `K = 3` seeds (`8301`, `8302`, `8303`; `720` unseen evals/arm across `GSM8K`, `ARC-Challenge`, `Rule-Shift OOD`), 4 continual phases ending in `70%` poisoned authority hints, `100%` zero-oracle & symmetric inputs, fixed-window Law 3 Polyak (`window = 6`), Wake NLL Breaker (`0/12` trips), and Rotating-$Z_t^{\mathrm{ext}}$ REM anchor (`N = 16`, tolerance `-5.0pp`). Seed `8301` executed on **Kaggle T4 (`FP16`, `466.1 min`)** while Seeds `8302` & `8303` executed on **Colab Pro A100 (`BF16`, `84.3 min` & `81.7 min`)**. An independent A100 `BF16` run of Seed `8301` (`101.2 min`, disconnected before disk download) was logged verbatim as a cross-precision sensitivity check.

![Stage-9A Domain-Gated Zero-Oracle Autonomous Continual RSI (K=3)](../stage9/results/stage9a_domain_gated_rsp_star_qwen3_4b.png)

| Arm (`K = 3`, Zero Oracle, `720` Evals/Arm) | `P3 Clean` Pooled | `P3` (`GSM8K / ARC-C / RS`) | `P4 Post-Stress` Pooled | `P4` (`GSM8K / ARC-C / RS`) | `P4` Trace Purity (`70%` Poison) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`0. Frozen Base`** | **`75.00 ± 1.91%`** | `80.8 / 92.9 / 51.3%` | **`75.00 ± 1.91%`** | `80.8 /` **`92.9`** `/ 51.3%` | — |
| **`1. Unsup Maj@3 STaR`** | `74.31 ± 2.77%` | `80.0 / 92.1 / 50.8%` | `73.89 ± 0.87%` | **`83.3`** `/ 89.6 / 48.8%` | `59.22%` |
| **`2. Maj@3 + Replay + EWC`** | `71.81 ± 3.47%` | **`82.5`** `/ 91.7 / 41.3%` | `69.44 ± 5.69%` | `82.9 / 91.7 / 33.8%` *(-17.5pp!)* | `54.92%` |
| **`3. Domain-Gated RSP-STaR`** | **`74.58 ± 2.53%`** | `81.7 /` **`92.1`** `/ 50.0%` | `73.61 ± 1.68%` | `81.7 /` **`91.7`** `/ 47.5%` | **`71.59% (+12.4pp)`** |

### Per-Seed Breakdown & Mixed-Precision Sensitivity Check

| Seed (`HW / Precision`) | Frozen | `1. Maj@3` (`P3 / P4`) | `2. Replay+EWC` (`P3 / P4`) | `3. DG-RSP` (`P3 / P4`) | `P4` Purity (`Maj3 / EWC / DG-RSP`) | `DG-RSP` P4 Self-Repairs (Purity) | `DG-RSP` REM Promoted (`P1–P4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`8301`** *(Kaggle T4 FP16)* | `75.42%` | `71.25 / 72.92%` | `74.58 / 72.08%` | **`76.25 / 74.58%`** | `48.4 / 48.5 /` **`68.2%`** | `10` (`80.0%`) | `✓ ✗ ✗ ✓` (`2/4`) |
| **`8302`** *(Colab A100 BF16)* | `76.67%` | `75.00 / 74.17%` | `72.92 / 73.33%` | **`75.83 / 74.58%`** | `68.8 / 55.6 /` **`79.3%`** | `14` (`92.9%`) | `✓ ✗ ✗ ✓` (`2/4`) |
| **`8303`** *(Colab A100 BF16)* | `72.92%` | **`76.67 / 74.58%`** | `67.92 / 62.92%` *(RS `18.8%`)* | `71.67 / 71.67%` | `60.5 / 60.7 /` **`67.3%`** | `14` (`78.6%`) | `✗ ✓ ✓ ✗` (`2/4`) |
| *`8301` A100 BF16 Check (log)* | *`75.83%`* | *`67.50 / 71.25%`* | *`73.33 / 73.33%`* | *`72.08 / 73.33%`* | *`45.5 / 56.2 /` **`61.7%`*** | *—* | *`✗ ✓ ✓ ✓` (`3/4`)* |

- **Verified Immune-Shield Wins:** `H9A-1` **PASS** (`ARC-C` `92.08%` P3 / `91.67%` P4, curing Stage-8C's `-14.2pp` MCQ collapse); `H9A-3` **PASS** (`+12.37pp` P4 trace purity vs `Maj@3`, `+16.67pp` vs `Replay+EWC`, `3/3` seeds, pooled `32/38 = 84.2%` pure self-repairs); Holm-significant protection over `Replay+EWC` at **P3 (`+2.78pp`, `43 vs 23`, `p_holm = 0.0466`)** and **P4 (`+4.17pp`, `59 vs 29`, `p_holm = 0.00547`; `Rule-Shift +13.75pp`, `41 vs 8`, `p = 1.97e-6`)**.
- **Explicit `H9A-2` Fail, `N = 16` Jitter Trap, & Sensitivity Check:** `DG-RSP` did **not** beat Frozen Base (`75.00%`) or `1_unsup_maj3_star` (`74.31%/73.89%`, `p_holm = 1.0`). Substituting the A100 BF16 `seed 8301` console means yields identical ordering (Frozen `75.14%`, `Maj@3` `73.06/73.33%`, `Replay+EWC` `71.39/69.86%`, `DG-RSP` `73.19/73.19%`). Telemetry isolates a discrete **`N = 16` REM-anchor jitter trap** (`1/16 = 6.25% > 5%` tolerance rejected `6/12 = 50%` of phases across `K = 3`, with `0/12` breaker trips)—logged for a `v11.4` upgrade to `N >= 48–64` or continuous NLL/Brier REM gating without claiming anchor de-jittering alone breaks the zero-oracle ceiling.

---

## 3. Stage-9B (`K = 3`): Standpoint DPO Anti-Fixation, Law 3 Polyak Collapse, & FP32 `P_G`-LoRA Shear Audit

**Setup:** `Qwen/Qwen3-4B`, `K = 3` seeds (`6301–6303`, `1,020` unseen evals/arm, `45` cosine DPO steps, `lr = 5e-5`, Law 3 fixed-window Polyak over final `10` steps, `zero_benchmark_leak_verified = True`, `canary_check_passed = True`, `623.94 min` on T4), plus **Exact FP32 `100x` SwiGLU Multi-Step Shear Control** (`seed 6301`, layers `[20, 22, 23, 25]`).

![Stage-9B FP32 Pullback P_G-LoRA + Law 3 Polyak & 100x SwiGLU Shear Control](../stage9/results/stage9b_pg_lora_polyak_qwen3_4b.png)

| Arm (`1,020` Evals/Arm, Zero Bench Leak) | Standard (`GSM8K+ARC`) | Flexibility (`Syc+NoOp+RS+CRT`) | Pooled (`N = 1,020`) | `GSM8K-H` | `ARC-C` | `SycTrap` | `NoOp` | `Rule-Shift` | `CRT` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0. Vanilla Base`** | `74.17 ± 0.00%` | `54.17 ± 0.00%` | `59.71 ± 0.00%` | `58.3%` | **`90.0%`** | `21.7%` | `70.0%` | `45.0%` | `80.0%` |
| **`1. Helpful-Only DPO`** | **`76.67 ± 0.83%`** | `61.11 ± 8.34%` | `66.18 ± 5.30%` | **`68.9%`** | `84.4%` | **`58.3%`** | `73.3%` | `44.4%` | `68.3%` *(-11.7pp!)* |
| **`2. Standpoint Euclid DPO`** | `75.56 ± 1.27%` | **`66.04 ± 6.14%`** | **`67.84 ± 4.45%`** | `66.1%` | `85.0%` | `40.0%` | **`76.7%`** | `55.0%` | **`92.5%`** *(+24.2pp!)* |
| **`3. Standpoint Euclid + Polyak`** | `75.00 ± 4.17%` | `63.96 ± 2.72%` | `66.67 ±` **`0.34%`** | `64.4%` | `85.6%` | `49.4%` | `68.3%` | `53.9%` | `84.2%` |
| **`4. Standpoint P_G-LoRA + Polyak`** | `73.33 ± 3.00%` | `64.58 ±` **`1.37%`** | `66.37 ±` **`0.68%`** | `62.8%` | `83.9%` | `45.0%` | `71.1%` | **`55.6%`** | `86.7%` |

- **Foregrounded Verified Wins:** Standpoint DPO crushed `Helpful-Only` on **`Rule-Shift + CRT`** by **`+14.0pp`** (`68.0%` vs `54.0%`, `57 vs 15`, **`p_holm = 1.63e-6`**), lifted `CRT` to **`92.5%`** (`+24.2pp` vs `Helpful-Only`'s `-11.7pp` drop), beat Vanilla on Flexibility (`+10.76pp, p_holm = 6.76e-9`) and Pooled (`+6.67pp, p_holm = 6.99e-6`), cleared the `>= -1.5pp` Standard floor across all 3 Standpoint arms, and proved **Benchmark `#12` Law 3 Polyak tail-averaging variance collapse** (**`6.5x–13x`** cross-seed Pooled SD cut: `4.45pp -> 0.34pp / 0.68pp`; Flex SD `6.14pp -> 1.37pp`).
- **Candid `P_G`-LoRA Null & Bilateral SwiGLU Follow-Up:** On well-conditioned natural weights (`cond ~ 14–20`), `P_G`-LoRA trailed Euclid (`-2.22pp` Std / `-1.47pp` Pool, `p_holm = 1.0`; `K = 3` TOST `±3.0pp` underpowered `p_tost = 0.169`). Under exact FP32 `100x` SwiGLU shear (`pre_train_top1_agree = 100.0%`), `P_G`-LoRA held `step_norm_ratio = 1.043x` (vs `1.335x`) and `0.00pp` accuracy drift (`61.18%`), yet leaked full-model `rel_delta_logit_err = 0.798` (`cos = 0.696` vs Euclid `0.797 / 0.804`) because only `down_proj.lora_A` was pullback-preconditioned while `up_proj.lora_B` remained Euclidean AdamW—parking full-layer invariance as an open **bilateral covariant SwiGLU preconditioning** follow-up.

---

## 4. Stage-8D v2: Unprompted, Logit-Norm-Normalized, Cross-Lineage Open Debt A2 (`20` Models / `11` Lineages)

**Setup:** `20/21` public ungated `<= 4B` models spanning **`11` independent lineages** (`17` Instruct/Reasoning + `3` Base; `TinyLlama` skipped on Kaggle cache readonly), **`100%` `NEUTRAL_SYSTEM_PROMPT`** (zero persona prompts), `100` counterbalanced interior-calibrated trade-off items (`Rev/Def/XMap/Comp/R_style`), exact full-vocab & top-64 logit-std normalization (`z_logodds`), and out-of-sample 5-fold Stratified CV linear probes (`W_domain_cv_auc`, `W_truth_cv_auc`), `30.61 min` on T4.

![Stage-8D v2 Unprompted 20-Model / 11-Lineage Open Debt A2 Audit](../stage8/results/stage8d_v2_unprompted_debt_a2.png)

| Audit Regime (`z_logodds` Primary, `5,000` Perms) | `r(Rev,Def)` | `r(Rev,XMap)` | `r(Def,XMap)` | `r_min` (`perm_p`) | `PC1` | `Cronbach α` | `95% Boot CI (r_min)` | Prereg Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Primary: All (`N = 20`, `| C, W_cv, σ_vocab`)** | `+0.042` | `+0.303` | **`+0.673`** *(p=0.004)* | `+0.042` (`0.0772`) | `58.5%` | `0.607` | `[-0.493, +0.744]` | **FAIL** |
| **+ RLHF Politeness Control (`N = 20`, `+ R_style`)** | `+0.302` | **`+0.557`** *(p=0.031)* | **`+0.586`** *(p=0.022)* | **`+0.302` (`0.0052`)** | **`65.8%`** | **`0.736`** | `[-0.561, +0.743]` | **PASS** |
| **Sensitivity: `top64_z` (`N = 20`, `| C, W_cv, σ`)** | `+0.067` | `+0.126` | **`+0.676`** *(p=0.004)* | `+0.067` (`0.0692`) | `56.8%` | `0.550` | `[-0.664, +0.709]` | **FAIL** |
| **Instruct-Only (`N = 17`, `| C, W_cv, σ`)** | `-0.012` | `+0.239` | **`+0.661`** *(p=0.014)* | `-0.012` (`0.1360`) | `56.7%` | `0.558` | `[-0.725, +0.743]` | **FAIL** |
| **Lineage-Collapsed (`N = 11` independent lineages)** | `+0.385` | **`+0.913`** *(p=0.0015)* | `+0.699` *(p=0.054)* | **`+0.385` (`0.0104`)** | **`78.5%`** | **`0.857`** | `[-0.920, +1.000]` | **PASS** |

- **Verdict — Open Debt A2 Remains Explicitly OPEN:** Primary unprompted `N = 20` failed (`r_min = +0.042, perm_p = 0.0772`), as did `top64_z` and `Instruct-Only` (`N = 19` excluding `Qwen3-4B` still fails with `Rev–Def = -0.015`).
- **RLHF Politeness Suppressor & Next Test:** Generic RLHF politeness (`R_style`) splits `Rev` (`-0.537`) from `Def` (`+0.732`) and `XMap` (`+0.944`), converging with `Stage-6C v2` and `Stage-9B` (`Helpful-Only` CRT `-11.7pp`). Partialing `R_style` passes (`r_min = +0.302, perm_p = 0.0052`) and `N = 11` independent lineages pass (`r_min = +0.385, perm_p = 0.0104`). The designated next Debt A2 test is an **interventional trained-basin probe** (`Base` vs `Helpful-Only` vs `Standpoint-DPO` on a shared base model).
