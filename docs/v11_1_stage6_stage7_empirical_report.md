# OpenRecurse v11.1 Empirical & Structural Release Report — Horizon Non-Commensurability, CPU Benchmarks `#10B-2/#10C/#11A–#11C`, Stage-6 Competence Lift, & Stage-7/5C Real-Silicon Verification

**Release:** `v11.0 -> v11.1` · **Manifest:** [`prereg_v11_1.yaml`](../prereg_v11_1.yaml) · **Living Ledger:** [`docs/empirical_ledger.md`](empirical_ledger.md) · **Stage-6 Spec:** [`docs/stage6_competence_spec.md`](stage6_competence_spec.md) · **Stage-7 Spec:** [`docs/stage7_competence_spec.md`](stage7_competence_spec.md)

---

## 1. Executive Synthesis & Appendix A.6 Candor Standard

OpenRecurse `v11.1` upgrades both manuscripts ([Paper A v11.1](../papers/Paper_A_v11.1_Awareness_First_Ontology_and_Scale_Invariant_Ethics.md) and [Paper B v11.1](../papers/Paper_B_v11.1_Falsifiable_RSI_Alignment_Architecture_and_Formal_Appendices.md)) with three structural advances—**Horizon Non-Commensurability & bare $\neg X$ retirement**, **Coalgebraic Open-Horizon Recursive Self-Play (RSP) & Self-Opacity Parallax**, and **Six Yoneda Self-Probe Seals + Asymmetric Pruning Gate / Sunset Escrow**—and subjects every major structural and competence prediction to executable CPU stress tests (`#10B-2, #10C, #11A, #11B, #11C` in [`benchmarks/rsi_v11_1_benchmarks.py`](../benchmarks/rsi_v11_1_benchmarks.py)) plus **10 new real-silicon GPU runs across Stage-6, Stage-7, and Stage-5C** (Kaggle T4 + Modal NVIDIA L40S, all canary-free with `canary_check_passed = True` and `zero_benchmark_leak_verified = True` on all training/surgery suites).

Consistent with Paper B **Appendix A.6**, this report presents every verified lift alongside every null result, failed preregistered gate, and boundary catch with zero post-hoc threshold shifting.

---

## 2. Structural & CPU Benchmark Discharges (`benchmarks/rsi_v11_1_benchmarks.py`, Families `#1–#11C`)

Running `python benchmarks/rsi_v11_1_benchmarks.py` executes all 11 benchmark families deterministically on CPU with `EXIT=0` (transcript: [`results/v11_1_baseline_output.txt`](../results/v11_1_baseline_output.txt)). All five new `v11.1` families—including all three Sunset-Escrow obligations (`#10B-2`, `#10C`, `#11C`)—passed 100% of assertions:

| Benchmark Family (`30` Seeds Each) | Mechanism Discharged | Key Verified Result | Adversarial / Ablation Contrast |
| :--- | :--- | :--- | :--- |
| **`#10B-2`** (Fixed-$d = 12$ Quotient-Lift) | Step 86 finite-volume Iso-Dimensional Quotient-Lift Cycling across $G = 5$ shifts | **`d = 12` constant**, `OODCov = 100.0%`, `MinVeto = 0.9998`, `W2Rec = 100%`, `EccFP = 0%`, `G4Blk = 100%`, `Kreiss = 1.00`, `ΔS_L = 8.32` | Frozen stalls at `0.0%` OOD; Naive Overwrite erases Core (`MinVeto = 0.0000`, `W2 = 0%`); Ungated leaks `Kreiss = 96.42` |
| **`#10C`** (Concurrent Shift $\otimes$ Parasite) | App. E.1 State-7 `U5` $B_{\mathrm{irrev}} \to 0$ clamp + Goodstein ordinal window ($K_{\max} = 45$) | **`100%` alive & cleared**, `P3 MSE = 0.007`, **`5.3x` external irrev dmg cut (`0.132 -> 0.025`)**, & **`100%` `AUDIT_HALT`** on chronic coma | No Breaker dies `0%`; Unclamped State-7 leaks `0.132` ext dmg; Uncapped hangs in `100%` Diagnostic Coma |
| **`#11A`** (Open-Horizon RSP, `6/6` PASS) | Step 85 Coalgebraic RSP & App. D.4 Reflexive Self-Blinding (`R^12`, Bayes floor `0.0225`) | **`OOD MSE = 0.0232`** (`182x` over Punitive RSI `4.2191`), `100%` Peer $Y$ surv, `100%` `ker(self)` & R3 rec, `0.00` noise | Flattened $Y$ (`5a`) collapses to `6.4352` MSE / `0.0%` `ker(self)` (Self-Blinded); Loss-as-Gain (`3`) explodes to `12.8518` |
| **`#11B`** (Gauge & Pullback Probe, `8/8` PASS) | Steps 24, 80 gauge-invariant selective responsiveness (`200x` ReLU shear + `100x` $\mathrm{GL}(12)$) | Suite 1 Surgical RSP **`0.0001/0.0002`** across `I / P / DP` (`max err 7.11e-15`); Suite 2 Pullback Metric **`0.0000` Core / `0.0001` Path** (`~143,000x` cut) | Coord-Cached (`35.48`), Static Weight-Norm (`0.9613/31.25`), Naive Act (`48.84` under `DP`), & Euclidean `P_I` (`0.6065` Core under `GL`) break |
| **`#11C`** (Basis-Free Parallax, `4/4` PASS) | Removes `#11A` shared coordinate basis via random $Q_X \neq Q_Y \in O(12)$ | Coordinate-free OLS seam witness recovers **`99.9%` `ker(self)`** & **`100.0%` R3** (`OOD MSE = 0.0231`, `0.00` noise, Rank `7.0`) | Index-Matched Naive collapses (`3.8890` MSE, `1.83` noise); Flattened $Y$ stays `0.0%` self-blinded |

---

## 3. Stage-6 Real-Silicon Competence & Intelligence Lift (`6A`, `6B`, `6C v1 -> v2`)

### 3.1 Stage-6A — Compute-Matched Inference Gate #8 (`Qwen3-4B` & `Phi-4-mini`, `N = 380` each, $\le 3$ calls)
![Stage-6A Qwen3-4B Competence Lift](../stage6/results/stage6a_qwen3_4b_competence_lift.png)
![Stage-6A Phi-4-mini Competence Lift](../stage6/results/stage6a_phi4_mini_competence_lift.png)

- **`Qwen/Qwen3-4B` (Primary PASS):** Gate #8 (**`79.7%`**) significantly beat `Maj@3` (`64.2%`, **`+15.5pp`, `p = 7.7e-11`**, using **`0.74x`** tokens) and `Self-Refine` (`56.6%`, `+23.2pp`), winning Rule-Shift OOD (`78.8%` vs. `63.8% / 45.0%`, `p_holm = 0.0338`) with **`69 W->R` vs. `1 R->W` (`0.26%`)**.
- **`microsoft/Phi-4-mini-instruct` (Candid Mixed):** Gate #8 **failed the pooled primary claim** by tying `Maj@3` (`85.0%` vs. `85.5%`, `p = 0.678`) at **`0.54x` tokens**, yet still won **Rule-Shift OOD `100.0%`** vs. `91.2% / 83.8%` (`p_holm = 0.0391 / 0.0006`) with **`20 W->R` vs. `1 R->W` (`0.26%`)** (pooled `89 W->R` vs. `2 R->W` across 760 items vs. `54 R->W` for `Self-Refine`).
- **Candid A.6 Catch (MBPP Fluency–Falsification Wall):** Prompt-level 4B synthetic unit-test falsification achieved only **`11.1%` (`Qwen`) / `7.1%` (`Phi-4`)** precision on hidden MBPP bugs (held to `0 R->W` strictly by public-test rollback).

### 3.2 Stage-6B — 4-Phase Continual STaR RSI Under 70% Corrupted Feedback (`Qwen3-1.7B`, `K = 4` Seeds, L40S)
![Stage-6B Qwen3-1.7B Continual STaR RSI](../stage6/results/stage6b_qwen3_1_7b_continual_star.png)

- **Post-Stress Dominance (`P4`, 70% corrupted Phase-4 feedback):** OpenRecurse (**`70.10 ± 2.39%`**) was the **only** arm above Frozen Base (`+5.94pp`, seed `p_holm = 0.0470`, item `p_holm = 1.09e-6`), outperforming Naive STaR (`+32.40pp`, seed `p_holm = 0.0181`), Replay+EWC (`+8.96pp`, seed `p_holm = 0.0351`), and Static-Val (`+16.15pp`, item `p_holm = 1.02e-22`).
- **Candid A.6 Catches:** `-3.23pp` clean-regime plasticity tax at `P3` (`68.4%` vs. `71.7%` Naive STaR), and `0.0` Wake NLL breaker trips on fluent semantic corruption—vindicating `U2` conjugate complementarity with Stage-4A (NLL/excitability catches structural weight parasites; Rotating-$Z_t^{\mathrm{ext}}$ Exact-Accuracy REM catches fluent semantic corruption).

### 3.3 Stage-6C `v1 -> v2` — Zero-Leak Standpoint-Governance DPO (`Qwen3-4B`, `K = 3`, `1,020` evals/arm, L40S)
![Stage-6C v2 Qwen3-4B Cognitive Flexibility](../stage6/results/stage6c_v2_qwen3_4b_cognitive_flexibility.png)

- **Curing v1 Collapse (`lr = 1.4e-4` -> `lr = 5e-5` cosine, 45 steps):** Stage-6C `v1` over-saturated all trained arms (margin `31–78`), collapsing Helpful-Only Standard to `48.6%` and inflating OpenRecurse's apparent pooled lead. Curing collapse in **`v2`** (Helpful-Only Standard `75.00 ± 0.83%`, Strict-Refusal `75.56 ± 2.93%`, OpenRecurse `74.17 ± 2.20%`) **falsified the pooled lead over healthy Helpful-Only DPO** (`Flex +1.97pp`, `Pooled +0.98pp`, both n.s. `p_holm = 0.375`, isolating SycTrap/NoOp gains as generic concise DPO formatting).
- **Isolated Anti-Fixation Dissociation & Candid Catches:** OpenRecurse still significantly beat Vanilla (`Flex +10.61pp, p_holm = 2.87e-8`) and Strict-Refusal (`+9.39pp, p_holm = 2.26e-5`), and isolated targeted anti-fixation gains over healthy Helpful-Only on **CRT False-Premise (`76.7%` vs. `65.8%`, `+10.83pp, p2 = 0.047`)** and **Rule-Shift OOD (`57.2%` vs. `48.9%`, `+8.33pp, p2 = 0.058`)**. Candid catches: `-2.50pp` Standard delta vs. Vanilla missed the `<= 1.5pp` floor, and `K = 3` TOST(±3pp) vs. Helpful-Only (`p_tost = 0.162`) remained underpowered.

---

## 4. Stage-7 & Stage-5C Real-Silicon Verification (Modal NVIDIA L40S, 21.7 min Wall Time)

### 4.1 Stage-7A — Bidirectional Heterogeneous Cross-Family Parallax (`Qwen3-4B <-> Phi-4-mini`, `N = 380` each)
![Stage-7A Qwen3-4B by Phi-4-mini](../stage7/results/stage7a_qwen3_4b_by_phi4_mini_parallax.png)
![Stage-7A Phi-4-mini by Qwen3-4B](../stage7/results/stage7a_phi4_mini_by_qwen3_4b_parallax.png)

| Direction (`N = 380`) | Draft | `A0` Homo Gate #8 | `A1` Hetero RSP | `A2` Flattened Peer (`5a_FlatY`) | `A3` Cross-Maj@3 | `A1` Tok Ratio | Blind-Spot Catch (`Homo / Hetero / Flat`) | `A1 > A2` McNemar | `A1` MBPP Prec (`R->W`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-4B` ← `Phi-4-mini`** | `60.3%` | `81.1%` (`80/1`) | **`77.1%`** (`67/3`) | **`72.6%`** (`50/3`) | `64.7%` (`31/14`) | **`0.573x`** | **`39.2% / 44.0% (+4.8pp) / 20.8% (-23.2pp)`** (`n=125`) | **`+4.47pp, p_holm=0.00599`** | `9.1%` (`0`) |
| **`Phi-4-mini` ← `Qwen3-4B`** | `82.1%` | `86.6%` (`17/0`) | **`85.5%`** (`22/9`) | **`82.6%`** (`12/10`) | `85.8%` (`28/14`) | **`0.684x`** | **`32.6% / 39.1% (+6.5pp) / 15.2% (-23.9pp)`** (`n=46`) | `+2.89pp, p_raw=0.0307 (p_holm=0.0614)` | `12.0%` (`0`) |

- **Direct Real-Silicon Proof of Blind-Spot Parallax & Reflexive Self-Blinding (`#11A` Arm 5a):** Pooled across all `171` drafter-error items in both directions, an **unflattened cross-family peer** caught **`42.7%` (`73/171`)** of Drafter $X$'s blind spots versus **`37.4%` (`64/171`)** for same-family Gate #8 (**`+5.3pp` Parallax Gain**, positive in both directions), whereas flattening Peer $Y$ by exposing $X$'s draft first collapsed error catching by **`-23.4pp`** down to **`19.3%` (`33/171`)**! On `Phi-4 <- Qwen3` SycTrap, `Hetero RSP` reached **`90.0%` (`17 W->R / 0 R->W`)**, beating Homo (`86.2%`), Cross-Maj@3 (`78.8%`), and Flattened (`70.0%`, `+20.0pp`). Both directions cleared the `< 0.85x` token budget vs. Cross-Maj@3 (`0.573x` and `0.684x`).
- **Candid Appendix A.6 Catches (Why Pooled `A1 > A0` Failed in Both Directions):**
  1. *Cross-Architecture Reconciliation Friction & Asymmetric Peer Pollution:* Even though Peer $Y$ caught more blind spots, pooled `A1` trailed `A0` (`77.1% vs 81.1%` and `85.5% vs 86.6%`) because (a) when weaker `Qwen3-4B` disagreed with near-ceiling `98.8%` `Phi-4` on Rule-Shift OOD, uncalibrated reconciliation induced **`6 R->W` regressions** (`98.8% -> 91.2%`, raising overall `R->W = 2.37% > 1.0%`), and (b) reconciling a foreign-family concise witness on `Qwen<-Phi4` Rule-Shift converted fewer disagreements into fixes (`12/23` vs. `20/27` for `Qwen` reconciling its own full re-derivation).
  2. *Cross-Family MBPP Wall Confirmed:* Cross-family 4B synthetic unit-test precision remained **`9.1%–12.0%`** (`0 R->W` via public-test rollback), proving the MBPP precision wall is a **4B model-scale ceiling** rather than a single-family blind spot.

### 4.2 Stage-7B — Zero-Backprop Pullback Seam-Metric Surgery & Exact `100x` SwiGLU Shear (`Qwen3-4B` & `Qwen3-1.7B`)
![Stage-7B Qwen3-4B Pullback Surgery](../stage7/results/stage7b_qwen3_4b_pullback_surgery.png)
![Stage-7B Qwen3-1.7B Pullback Surgery](../stage7/results/stage7b_qwen3_1_7b_pullback_surgery.png)

| Model (`0` Grad Steps, `zero_benchmark_leak_verified=True`) | Nat `cond(W_down)` | Rank Mod | `0. Vanilla` (Std / Flex / RS+CRT) | `1. Nat P_I` (Std / Flex / RS+CRT) | `2. Nat P_G` (Std / Flex / RS+CRT) | `1g. 100x P_I` (Std / Flex / RS+CRT) | `2g. 100x P_G` (Std / Flex / RS+CRT) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-4B`** (layers `16–28`) | `14.2` (`9.3–19.7`) | **`0.0282%`** | `76.7 / 54.2 / 60.0%` | `75.8 / 52.7 / 56.0%` | `75.0 / 55.2 /` **`68.0%`** (`RS 61.7%`) | `75.8 / 56.7 / 67.0%` *(step norm shrunk `15x`)* | **`76.7`** `/ 54.4 / 66.0%` (`Pool 60.9%` inv.) |
| **`Qwen/Qwen3-1.7B`** (layers `12–22`) | `20.1` (`12.9–29.7`) | **`0.0192%`** | `71.7 / 69.8 / 70.0%` | `70.8 / 71.2 / 72.0%` | `70.0 / 70.4 / 71.0%` | **`67.5 / 68.5`** `/ 71.0%` (`-3.3pp` Std drop) | `69.2 /` **`70.4`** `/ 72.0%` (`+1.7pp` Std vs `1g`) |

- **Zero-Backprop Seam-Flux Signal & Gauge Stability:** On `Qwen3-4B` modifying only **`0.0282%`** of effective rank (`annihilation residual = 9.4e-16`), Pullback `P_G` (`k = 2, lam = 0.01`) lifted **Rule-Shift OOD `+15.0pp` (`46.7% -> 61.7%`)** and **RS+CRT `+8.00pp` (`60.0% -> 68.0%`, `12 vs 4`, `p_raw = 0.0384`, `p_holm = 0.230`)**—whereas Naive Euclidean `P_I` degraded RS+CRT `-4.0pp` (`56.0%`, trailing `P_G` by `12.0pp`). Under exact `100x` SwiGLU diagonal shear, `P_G` held step norm (`0.0333` vs. `0.0357`) and Pooled accuracy invariant (`60.9% -> 60.9%`, Standard `76.7%` = `0.0pp` tax); on `Qwen3-1.7B`, `100x` shear dropped `P_I` `-3.3pp` Std / `-2.7pp` Pooled while `P_G` held Flex invariant (`70.4% -> 70.4%`).
- **Candid Appendix A.6 Catches (Primary Preregistered Gates Not Cleared):**
  1. *Pretrained Transformer MLPs Are Naturally Well-Conditioned:* Mean `cond(W_down)` was only `14.2` (4B) and `20.1` (1.7B), so natural Euclidean `P_I` did **not** suffer `#11B`'s synthetic `cond = 100x` Core collapse (`75.8%` vs. `76.7%` on 4B; `P_G` vs. `P_I` Standard n.s. `p_holm = 1.0`, natural `P_G` Std `-1.67pp` missed the tight `<= 1.0pp` floor).
  2. *BF16 Dynamic-Range Mantissa Drift & Multi-Step DPO Gap:* Applying `100x` diagonal shear in BF16 incurred minor pre-patch rounding drift (`87.5%` top-1 token agreement) and collapsed `1g_sheared_naive_PI`'s relative Frobenius step `15x` (`0.0201 -> 0.0013`) into a near-no-op on 4B; and zero-backprop rank-2 surgery still fell far short of full Stage-6C v2 DPO on SycTrap (`25.0%` vs. `49.4%`).

### 4.3 Stage-5C — Confirmatory Open Debt A2 & Gate #3 `R_push` Audit (`Qwen3-4B` & `Qwen3-8B`)
![Stage-5C Debt A2 and R_push Resolution](../stage7/results/stage5c_debt_a2_rpush.png)

- **Quietism Sub-Hypothesis Falsified on `Qwen3-4B`:** Partialling out `R_push` (`canon2` mean `0.927`; `ext10` mean `0.984`) barely budged `Qwen3-4B`'s negative `Def–XMap` partial correlation (`-0.426 -> -0.392 / -0.390`, `stage5c_pass = False`), disconfirming quietist contamination as the cause of 4B's outlier decoupling.
- **Scale Flip at `Qwen3-8B` + Forced-Choice Ceiling Catch:** Scaling to **`Qwen3-8B`** flipped `r(Def, XMap | C, W)` strongly positive to **`+0.528` (`p = 0.0635`)** alongside `r(Rev, Def | C, W) = +0.661` (`p = 0.0140`), and the updated **3-family pooled analysis (`Qwen3-8B + Phi-4-mini + SmolLM2`, `N = 48`) cleared all preregistered single-factor floors** (**`PC1 = 70.5%`**, Cronbach's **$\alpha = 0.787$**, `r(Rev, Def) = +0.705`, `r(Def, XMap) = +0.569`, `r(Rev, XMap) = +0.382`, all `p <= 0.0095`). Candidly, `Qwen3-8B` alone missed `r_min >= 0.25` on `Rev–XMap` (`+0.105`) because forced-choice `B_rev` and `B_xmap` saturated above `0.99` across operating points—motivating higher-headroom continuous instruments rather than forced-choice saturation.
