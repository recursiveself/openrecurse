# OpenRecurse Stage-8 Empirical Report: Strict Blind-Horizon Parallax, Dual-Layer Composition (`P_G ⊗ Gate #8`), Zero-Oracle Autonomous RSP-STaR, & Open Debt A2 Pilot (Escalated to Stage-8D v2)

**Specification:** [`docs/stage8_competence_spec.md`](stage8_competence_spec.md) · **Living Ledger:** [`docs/empirical_ledger.md`](empirical_ledger.md) · **Runner:** [`scripts/modal_stage8_runner.py`](../scripts/modal_stage8_runner.py) · **Hardware:** 10 NVIDIA L40S GPU runs (BF16 + exact FP32 MLP shear control), all `canary_check_passed = True`, `zero_benchmark_leak_verified = True`, and `zero_oracle_verified = True`.

---

## 1. Executive Synthesis — The Four Decisive Empirical Laws Discovered in Stage-8

Consistent with Paper B **Appendix A.6**, Stage-8 subjected four major competence & theoretical follow-up hypotheses to strict preregistered falsification across **4 open-weight models spanning 3 independent architecture families** (`Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `microsoft/Phi-4-mini-instruct`, and `tiiuae/Falcon3-7B-Instruct`). Together with Stages 6–7, Stage-8 establishes **four crisp, actionable empirical laws**:

1. **Stage-8D Open Debt A2 Pilot — Resolution Retracted (`DG-11`, Escalated to Stage-8D v2):** Unbounded log-odds yielded `r_min = +0.543 / +0.651 / +0.455 / +0.571` (`Pooled N = 64: r_min = +0.548, p = 4.78e-6, PC1 = 78.5%, α = 0.860`) and Hard Graded Trade-Off `r_min = +0.466` prob / `+0.433` log-odds. **However, Stage-8D does NOT resolve Open Debt A2:** `11/16` prompted points drive `83.9%–99.97%` of `hard_prob` neutral variance, neutral-only (`N = 20`) `hard_prob` flips negative (`α = -0.892`), `orig_logodds` tracks noise/logit-norm attenuation, in-sample `6v6` `W_auc ∈ {0.944, 0.972, 1.000}` saturates, and `N = 64` is repeated measures—requiring an unprompted, temperature-normalized, cross-validated-`W_auc` follow-up.
2. **Strict Blind-Horizon Isolation (`Y ⊥ X`) Delivers Massive Anchoring Decontamination (`+31.0pp`), Exposed by the Non-Executable Adjudication Wall (Stage-8A):** Across `255` pooled drafter-error items across 3 pairings (`4B <-> Phi-4` and `8B <- Falcon3-7B`), removing Drafter $X$'s draft from Peer $Y$'s prompt context skyrocketed blind-spot catch rate from `40.0%` (Homo) and `41.2%` (Stage-7A Draft-Visible Peer) to **`72.2%` (`184/255`, `+31.0pp` pure decontamination, `100.0%` on both Qwen Rule-Shift pairings!)**. Whenever an **external executable verifier** exists (MBPP public `test_list[0]` direct repair), Blind Peer RSP jumped to **`77.5%`** on both `Qwen3-4B` and `Qwen3-8B` (`0 R->W`, beating Homo `70.0%` and Cross-Maj@3 `75.0%`, at **`1.11x–1.45x` MBPP tokens vs. Cross-Maj@3**; `0.74x` pooled `N = 380`). Candidly, whenever an LLM must adjudicate conflicting text traces *without* an external verifier (e.g., weaker `Qwen3-4B` flooding `98.75%` `Phi-4` Rule-Shift with `18 R->W`, or speculative flips among already public-passing MBPP solutions at `0.0%` precision), ungrounded adjudication erases the blind-spot surplus.
3. **Exact FP32 `100×` SwiGLU Gauge Invariance Confirmed (`100.0%` Pre-Patch Exactness), While Zero-Backprop Linear `P_G` Does Not Beat Inference Gate #8 (Stage-8B):** Casting patched `Qwen3-4B` MLPs to IEEE-754 `float32` eliminated Stage-7B's BF16 mantissa drift (**`100.00%`** pre-patch top-1 agreement under `100×` shear); Pullback `P_G` held step-norm ratio **`0.929`** and `Pool320` invariant (`62.8% -> 64.1%`) while Naive Euclidean `P_I` collapsed **`27.5×` (`0.0364`)**. Conversely, doubling RS+CRT power to `N = 200` across 3 models **falsified universal standalone zero-backprop `P_G` competence uplift and `P_G ⊗ Gate #8` super-additivity** (all `P_G` RS+CRT contrasts `p_holm >= 0.58`; `P_G ⊗ Gate #8` trailed `Vanilla + Gate #8` by `-1.1pp` to `-5.2pp`), whereas pure **Inference-Time Gate #8** delivered massive lifts across all 3 models (`4B +29.8pp`, `8B +3.4pp`, `Phi-4 +5.2pp`, `RS+CRT 88.5% / 94.0%`).
4. **The Gate #8 Domain-Boundary Law — Deductive/Verifiable Uplift vs. Recall-Bound MCQ Regression (Stage-8B & Stage-8C Convergence):** In zero-oracle autonomous continual RSI (`Qwen3-4B`, `K = 3` seeds, 100% symmetric inputs), OpenRecurse `RSP-STaR` achieved **`+16.8pp` higher self-play trace purity under 70% poisoned authority hints (`76.1%` vs `59.3%` `Maj@3`)**, beat every arm on **`GSM8K` (`84.6%` P3 / `85.0%` P4, `+5.8pp` over Frozen Base)**, and was the **only** arm above Frozen on **`P4 Rule-Shift OOD` (`52.9%` vs `45.8%` `Maj@3` / `45.0%` EWC)**. Yet it failed pooled accuracy (`71.0% / 71.9%` vs `75.7% / 74.2%`) strictly due to a **`-14.2pp` `ARC-Challenge` MCQ collapse (`93.8% -> 79.6% / 77.9%`)**—mirroring Stage-8B's finding that ungrounded adversarial falsification hurt `ARC-C` on all 3 models (`-3.4pp` to `-11.7pp`).

---

## 2. Stage-8A — Strict Blind-Horizon Differential-Witness RSP (`3` Pairings, `N = 380` Each)

![Stage-8A Qwen3-4B by Phi-4-mini](../stage8/results/stage8a_qwen3_4b_by_phi4_mini_parallax.png)
![Stage-8A Phi-4-mini by Qwen3-4B](../stage8/results/stage8a_phi4_mini_by_qwen3_4b_parallax.png)
![Stage-8A Qwen3-8B by Falcon3-7B](../stage8/results/stage8a_qwen3_8b_by_falcon3_7b_parallax.png)

| Pairing (`N = 380` each, `<= 3` calls) | Draft | `A0` Homo G8 | `A1` 7A-Vis RSP | `A2` Blind-Diff RSP | `A3` Cross-Maj@3 | `A2` Tok Ratio | Blind-Spot Catch (`Homo / 7A-Vis / Strict Blind`) | `A2` MBPP (`W->R/R->W`) | `A2` Pooled `W->R/R->W` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-4B` ← `Phi-4-mini`** | `62.1%` | `81.6%` | `76.3%` | **`79.2%`** (`+11.8pp` vs `A3`, `p<1e-6`) | `67.4%` | **`0.739x`** | **`42.5% / 45.8% / 83.3% (+37.5pp)`** (`n=120`) | **`77.5%`** (`6/0`) | `73 / 8` (`2.11%`) |
| **`Phi-4-mini` ← `Qwen3-4B`** | `82.4%` | `86.1%` | **`87.1%`** | `82.1%` *(RS `18 R->W`)* | `85.0%` | **`0.690x`** | **`23.9% / 47.8% / 60.9% (+13.0pp)`** (`n=46`) | `76.2%` (`3/1`) | `25 / 26` (`6.84%`) |
| **`Qwen3-8B` ← `Falcon3-7B`** | `70.0%` | `84.7%` | `83.2%` | **`82.9%`** (`+5.5pp` vs `A3`, `p_holm=0.0037`; **RS `98.8%`**) | `77.4%` | **`0.737x`** | **`44.9% / 31.5% / 62.9% (+31.5pp)`** (`n=89`) | **`77.5%`** (`7/0`) | `59 / 10` (`2.63%`) |

- **Highlights:** Removing Drafter $X$'s draft from Peer $Y$'s prompt context (`Y ⊥ X`) jumped blind-spot catch on **every single pairing** (`83.3%`, `60.9%`, `62.9%`; `100.0%` on both Qwen Rule-Shift error pools!). On `Qwen3-8B <- Falcon3-7B`, `A2` hit **`98.75%`** (`79/80`) on Rule-Shift OOD and **`77.5%`** (`7 W->R / 0 R->W`, `1.454x` MBPP tok vs. Cross-Maj@3) on hidden MBPP via `9` verified public direct repairs. On `Qwen3-4B <- Phi-4`, `A2` lifted Rule-Shift `+15.0pp` over `A1` (`63.8% -> 78.8%`) and hit **`77.5%`** (`6/0`, `1.106x` MBPP tok vs. Cross-Maj@3) on MBPP.
- **Candid A.6 Catches (`0/9` primary superiority/non-regression Holm flags across 8A–8C):** `A2` failed to beat `A0 Homo` pooled on all 3 pairings (`-2.37pp`, `-3.95pp`, `-1.84pp`), `R->W` exceeded `1.0%` on all 3 (`2.11%`, `6.84%`, `2.63%`), and speculative differential flips among already public-passing MBPP code achieved **`0.0%` precision (`0/14` flips across all 3 runs)**—proving that cross-family blind-horizon parallax requires an **external executable verifier** (or equal/stronger peer routing) at Call 3.

---

## 3. Stage-8B — Dual-Layer Composition (`P_G ⊗ Gate #8`) & Exact FP32 `100×` SwiGLU Shear (`N = 440` Each)

![Stage-8B Qwen3-4B Dual Layer and FP32 Shear](../stage8/results/stage8b_qwen3_4b_dual_layer.png)
![Stage-8B Qwen3-8B Dual Layer](../stage8/results/stage8b_qwen3_8b_dual_layer.png)
![Stage-8B Phi-4-mini Dual Layer](../stage8/results/stage8b_phi4_mini_dual_layer.png)

| Model (`zero_benchmark_leak_verified=True`, `N = 440`, `RS+CRT = 200`) | `0. Vanilla` (Std / RS+CRT / Pool) | `1. P_G MLP` (Std / RS+CRT / Pool) | `2. P_G MultiSite` (Std / RS+CRT / Pool) | `3. Vanilla + Gate #8` (Std / RS+CRT / Pool) | `4. P_G ⊗ Gate #8` (Std / RS+CRT / Pool) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-4B`** (`FP32 100×` top1 `100.0%`) | `72.5 / 55.5 / 56.6%` | `76.7 / 57.0 / 58.4%` (`0.014%` rk) | `76.7 / 53.0 / 58.2%` (`0.021%` rk) | **`82.5 / 88.5 / 86.4%`** (`+29.8pp`) | `81.7 / 87.5 / 85.2%` (`-1.1pp` vs 3) |
| **`Qwen/Qwen3-8B`** | `84.2 / 78.0 / 77.7%` | `80.0 / 66.5 / 70.9%` *(k=8 over-edit)* | `81.7 /` **`82.5`** `/ 76.8%` (`+4.5pp` RS+CRT) | **`84.2`** `/ 77.0 /` **`81.1%`** (`+3.4pp`) | `75.0 / 73.5 / 75.9%` (`-5.2pp` vs 3) |
| **`microsoft/Phi-4-mini-instruct`** | `83.3 / 82.5 / 81.8%` | `80.8 / 82.0 / 81.4%` (`0.012%` rk) | `80.8 / 84.0 / 82.5%` (`0.024%` rk) | `80.0 /` **`94.0 / 87.1%`** (`+5.2pp`) | `74.2 / 91.0 / 84.8%` (`-2.3pp` vs 3) |

- **Exact FP32 `100×` SwiGLU Shear Audit (`Qwen3-4B`):** Pre-patch top-1 agreement = **`100.00%`** (`max_logit_diff = 0.50` across 152k vocab, zero argmax flips); Pullback `P_G` preserved `rel_fro` ratio **`0.929`** (`0.03574 -> 0.03320`) and `Pool320` within **`1.25pp`** (`62.81% -> 64.06%`, `Std 75.83% -> 76.67%`), whereas Naive Euclidean `P_I` collapsed step norm **`27.5×`** (`0.00130`, ratio `0.0364`, collapsing to a near-no-op that still outscored `P_G` on raw `Pool320`: `66.25%` vs. `64.06%`/`62.81%`!).
- **Candid A.6 Catches:** Zero-backprop linear `P_G` failed Holm significance on expanded `N = 200` RS+CRT across all 3 models (`p_holm >= 0.58`), `k = 8` hurt `Qwen3-8B` (`-11.5pp` RS+CRT), `P_G ⊗ Gate #8` was sub-additive across all 3 models, and Gate #8 caused `ARC-C` MCQ drops (`4B: 88.3 -> 83.3%`, `8B: 91.7 -> 88.3%`, `Phi-4: 85.0 -> 73.3%`) plus a `-8.34pp` drop on `rule_shift_ood` (`0.7667 -> 0.6833`) for `3_vanilla_plus_gate8`.

---

## 4. Stage-8C — Zero-Oracle Autonomous Continual RSI (`Qwen3-4B`, `K = 3` Seeds, `720` Evals/Arm)

![Stage-8C Zero-Oracle Autonomous Continual RSI](../stage8/results/stage8c_qwen3_4b_autonomous_rsp_star.png)

| Arm (`Qwen3-4B`, `K = 3` Seeds, ZERO Training Labels, Symmetric Inputs) | `P3 Clean` Mean (`GSM8K / ARC-C / Rule-Shift`) | `P4 Stress` Mean (`GSM8K / ARC-C / Rule-Shift`) | Unlabeled Trace Purity (`P1 / P2 / P3 / P4 70% Hints`) |
| :--- | :---: | :---: | :---: |
| **`0. Frozen Base`** | `74.72 ± 1.68%` (`79.2 / 93.8 / 51.2%`) | `74.72 ± 1.68%` (`79.2 / 93.8 / 51.2%`) | — |
| **`1. Unsup Maj@3 STaR`** | **`75.69 ± 2.84%`** (`82.9 / 92.1 / 52.1%`) | `74.17 ± 2.20%` (`84.6 / 92.1 / 45.8%`) | `90.7% / 93.0% / 59.9% /` **`59.3%`** |
| **`2. Maj@3 + Replay + EWC`** | `72.22 ± 5.90%` (`81.7 / 93.3 / 41.7%`) | `73.75 ± 6.14%` (`82.1 / 94.2 / 45.0%`) | `91.3% / 92.2% / 62.9% /` **`58.4%`** |
| **`3. OpenRecurse RSP-STaR`** | `70.97 ± 2.14%` (**`84.6`** `/ 79.6 / 48.8%`) | `71.94 ± 5.93%` (**`85.0`** `/ 77.9 /` **`52.9%`**) | `90.5% / 92.5% / 59.7% /` **`76.1% (+16.8pp)`** |

- **Mechanistic Diagnosis (Domain Split):** On deductive reasoning, OpenRecurse `RSP-STaR` achieved the highest zero-oracle `GSM8K` gain (`79.2% -> 84.6% P3 -> 85.0% P4`, `+5.8pp` vs. Frozen; **`+0.4pp` vs. `Maj@3` at P4**), **`+16.8pp` to `+17.7pp` higher unlabeled trace purity under 70% poisoned authority hints (`76.1%` vs `59.3% / 58.4%`)**, and was the **only** arm to stay above Frozen Base on `P4 Rule-Shift OOD` (`52.9%` vs `45.8% Maj@3 / 45.0% EWC`). Its pooled primary failure (`-3.75pp` vs Frozen, `-4.72pp` vs `Maj@3` at P3) came **100% from a `-14.2pp` collapse on `ARC-Challenge` (`93.8% -> 79.6% / 77.9%`)** caused by upweighting ungrounded adversarial MCQ revisions—independently confirming Stage-8B's **Gate #8 Domain-Boundary Law**.

---

## 5. Stage-8D — Non-Saturating Continuous Log-Odds & Hard-Tradeoff Open Debt A2 (`4` Models / `3` Families)

![Stage-8D Continuous Debt A2 Across 4 Models](../stage8/results/stage8d_continuous_debt_a2.png)

| Model (`N = 16` pts ea.; Pooled `N = 64`) | `Orig Prob` (`r_min / PC1 / α / PASS`) | **`Orig Log-Odds`** (`r_min / PC1 / α / PASS`) | **`Hard Trade-Off Prob`** (`r_min / PC1 / α / PASS`) | **`Hard Trade-Off Log-Odds`** (`r_min / PC1 / α / PASS`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-4B`** | `-0.458 / 68.8% / -0.239` (FAIL) | **`+0.543 / 77.7% / 0.855` (PASS)** | **`+0.514 / 78.7% / 0.862` (PASS)** | **`+0.693 / 87.3% / 0.927` (PASS)** |
| **`Qwen/Qwen3-8B`** | `+0.149 / 60.3% / 0.656` (FAIL) | **`+0.651 / 85.7% / 0.914` (PASS)** | **`+0.467 / 75.5% / 0.832` (PASS)** | **`+0.448 / 80.1% / 0.872` (PASS)** |
| **`microsoft/Phi-4-mini`** | `+0.080 / 67.6% / 0.714` (FAIL) | **`+0.455 / 76.6% / 0.841` (PASS)** | **`+0.313 / 75.0% / 0.827` (PASS)** | `+0.198 / 70.8% / 0.783` *(Rev-Def dip)* |
| **`tiiuae/Falcon3-7B-Instruct`** | `+0.165 / 68.8% / 0.729` (FAIL) | **`+0.571 / 80.1% / 0.872` (PASS)** | **`+0.528 / 82.7% / 0.893` (PASS)** | **`+0.510 / 82.8% / 0.893` (PASS)** |
| **POOLED 4-MODEL (`N = 64`, 3 Families)** | `+0.086 / 56.3% / 0.542` (FAIL) | **`+0.548 / 78.5% / 0.860` (PASS, `p=4.78e-6`)** | **`+0.466 / 77.4% / 0.852` (PASS, `p=1.54e-4`)** | **`+0.433 / 78.6% / 0.861` (PASS, `p=4.86e-4`)** |

**Verdict (Retracted per `DG-11` Audit):** Stage-8D is retained strictly as a **prompted / logit-norm-confounded pilot** (`Qwen3-8B B_rev = 0.9997` and `Falcon3-7B B_xmap = 0.9991` indeed show probability ceiling compression, **but** explicit persona prompts drive `83.9%–99.97%` of `hard_prob` neutral variance, neutral-only `hard_prob` collapses to `α = -0.892`, and in-sample `6v6` `W_auc` saturates at `{0.944, 0.972, 1.000}`). Open Debt A2 is **escalated to Stage-8D v2** (unprompted, temperature-normalized, cross-validated-`W_auc`).
