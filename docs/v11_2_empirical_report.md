# OpenRecurse `v11.2` Release Report: Stage-8 Laws, Open Debt A2 Pilot (Escalated to Stage-8D v2), Zero-Backprop Energy-RSP (`#12 v3.1` & `#12B`), and Stage-9 Silicon Readiness

**Framework Version:** `v11.2` (**Paper A v11.2** & **Paper B v11.2**) · **Preregistration:** [`prereg_v11_2.yaml`](../prereg_v11_2.yaml) · **CPU Verification:** [`benchmarks/rsi_v11_2_benchmarks.py`](../benchmarks/rsi_v11_2_benchmarks.py) (All **12 families `#1–#12B`** PASS, [`results/v11_2_baseline_output.txt`](../results/v11_2_baseline_output.txt)) · **Stage-9 Spec:** [`docs/stage9_competence_spec.md`](stage9_competence_spec.md)

---

## Executive Summary

`v11.2` executes a tightly audited Two-Part MDL upgrade ($\Delta L_{\mathrm{model}} + \Delta L_{\mathrm{error/vulnerability}} < 0$) across Papers A & B, the standalone CPU benchmark suite, and the real-silicon test harness:

1. **Open Debt A2 Pilot (`Stage-8D`, Retracted Resolution → Escalated to Stage-8D v2):** Explicitly relabeled as a *prompted / logit-norm-confounded pilot* (`11/16` prompted points, neutral-only `hard_prob α = -0.892`, in-sample `6v6` `W_auc ∈ {0.944, 0.972, 1.000}`, repeated-measures `N = 64`). Full numbers and Stage-8A–8C laws (`0/9` primary superiority/non-regression Holm flags) are maintained solely in [`docs/empirical_ledger.md`](empirical_ledger.md) §1 and [`docs/stage8_competence_uplift_report.md`](stage8_competence_uplift_report.md) to eliminate duplicate table drift (`DG-25`).
3. **Zero-Backprop Contrastive Energy-State RSP (`Benchmark #12 v3.1` & `#12B`, Both `7/7` PASS across `30` Seeds):**
   - **Hardened `#12 (v3.1)` & `#12B`:** Zero clock peeking by `5b` prior to fallback safety cap (`30/30` endogenous NREM consolidation; clean uncorrupted blind peer; `#12B` = non-orthogonal key-addressed routing over `M = 16` disjoint slot-local banks with `94/120` orth keys, not dense shared-weight superposition). Tables below.
4. **Guarded *Līlā* Ontological Boundary (Paper A Step 78b Clause 8.3 & Decision Log #49):** Separates isolated $\ker\delta$ hallucination and unguarded predation from DDU-shielded non-zero-sum *līlā*.
5. **Preregistered Stage-9 Real-Silicon Harnesses & Notebooks `29–31` Ready to Run:** Complete code, tests, local FP32 `100×` SwiGLU multi-step shear tensor proof (`rel_err = 9.18e-7` vs. Euclidean AdamW `1.174`), and Colab/Kaggle notebooks for **Stage-9B (`P_G`-LoRA + Polyak)**, **Stage-9A (Domain-Gated Zero-Oracle `RSP-STaR`)**, and **Stage-9C (Executable-Verified Blind-Horizon Parallax)**—with `9B` and `9C` queued/running on Kaggle Free GPUs for follow-up data ingestion once Kaggle's December 2026 `T4 x2` queue completes.

---

## Part 1 — Verified CPU Benchmarks `#12 (v3.1)` & `#12B` (`30` Seeds, Zero Backprop)

![Benchmark #12 v3.1 and #12B Energy-State RSP](../results/benchmark_12_energy_rsp.png)

### 1.1 Benchmark `#12 (v3.1 Hardened)`: Collective Helmholtz-EqProp RSP (Rotated $O(6)$, Zero Clock Peeking)

| Arm (`30` Seeds, `T = 400`, Zero Backprop) | `Fact(P2)` (70% Poison) | `Fact(P3)` (During Shift) | `Circ(P3)` ($Q \neq 0$ Orbit) | `Shift(P3)` (R3 Flip) | `DissWork` | `EqHalt%` | `P2 FPiv` | `NREM t` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Isolated Free-Phase ($\beta = 0$)** | `0.0013` | `0.0016` | `2.2684` | `8.9528` | `0.00000` | `0.0%` | `0.00` | `220.0` |
| **2. Symmetric EqProp ($Q = 0$)** | `0.0007` | `0.0007` | `2.2265` | `8.2413` | `0.04349` | `0.0%` | `1.00` | `220.0` |
| **3. Naive Un-Gated Nudge** | **`2.5666`** | `0.1944` | `0.0597` | `0.0245` | `0.09829` | `0.0%` | `0.00` | `220.0` |
| **4. High-Stiffness No-Pivot** | `0.0006` | `0.0005` | `0.0079` | **`8.4999`** | `0.02296` | `0.0%` | `0.00` | `105.9` |
| **5a. Flattened Peer (Self-Blinded)** | **`1.3764`** | `0.2854` | `0.0035` | `6.6280` | `0.02688` | `1.0%` | `1.00` | `105.3` |
| **5b. Collective Helmholtz-EqProp RSP** | **`0.0006`** | **`0.0034`** | **`0.0111`** | **`0.0045`** | **`0.00020`** | **`52.0%`** | **`0.00`** | **`105.9`** *(max `114`)* |

- **`7/7` PASS** (details & scope seals in Paper B App. E.7; assumes clean uncorrupted blind peer).

### 1.2 Benchmark `#12B`: Key-Addressed Disjoint-Slot Hopfield Energy-Attention ($M = 16 > d = 12$, `94/120` orth keys)

| Arm (`30` Seeds, $\beta_{\mathrm{att}} = 10.5$, Zero Backprop) | `Fact(P2)` (70% Poison) | `Fact(P3)` (Overlap) | `Circ(P3)` ($Q \neq 0$) | `Shift(P3)` (4 R3 Slots) | `DissWork` | `EqHalt%` | `P2 FPiv` | `NREM ep` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Isolated Free-Phase ($\beta = 0$)** | `0.0041` | `0.0059` | `2.4909` | `9.0067` | `0.00000` | `0.0%` | `0.00` | `115.0` |
| **2. Symmetric Hopfield ($Q = 0$)** | `0.0010` | `0.0012` | **`1.9554`** | `0.0144` | `0.03536` | `63.5%` | `4.00` | `72.6` |
| **3. Naive Un-Gated Hopfield** | **`2.4197`** | `0.1649` | `0.0015` | `0.0013` | `0.04020` | `0.0%` | `0.00` | `115.0` |
| **4. Global 1D Pivot (`#12` Carryover)** | `0.0010` | `0.0011` | `0.0279` | **`7.8472`** | `0.00756` | `49.7%` | `0.00` | `65.8` |
| **5a. Flattened Peer Hopfield (Self-Blinded)** | **`1.8476`** | `0.1124` | `0.0011` | `0.0274` | `0.02143` | `24.7%` | `8.00` | `69.2` |
| **5b. Attention-Gated Helmholtz RSP** | **`0.0010`** | **`0.0012`** | **`0.0280`** | **`0.0145`** | **`0.00010`** | **`69.9%`** | **`0.00`** | **`65.8`** *(max `96`)* |

- **`7/7` PASS** (`Arm 4 Shift(P3) = 7.8472`, `541×` worse than `5b`; details & scope seals in Paper B App. E.7).

---

## Part 2 — Stage-9 Real-Silicon Bridge Status & Exact Tensor Derivation

1. **Exact Covariant Pullback `P_G`-LoRA (`stage9/stage9b_pg_lora_polyak.py`, Notebook `29`):** Under SwiGLU diagonal shear $W'_{\mathrm{up}} = D W_{\mathrm{up}}$, $W'_{\mathrm{down}} = W_{\mathrm{down}} D^{-1}$, hidden activations transform as $h' = D h$, `mlp.down_proj.lora_A` transforms as $A' = A D^{-1}$, Euclidean gradients transform as $g_{A'} = g_A D$, and the pullback metric transforms as $G' = (W'_{\mathrm{down}})^\top W'_{\mathrm{down}} = D^{-1} G D^{-1}$. Therefore the exact contravariant Riemannian gradient is $\widetilde{g}_{A'} = g_{A'} G' = (g_{A'} (W'_{\mathrm{down}})^\top) W'_{\mathrm{down}} = (g_A G) D^{-1}$, normalized by the exact $D$-invariant dual norm $\|g_{A'} (W'_{\mathrm{down}})^\top\|_F$ — requiring **zero matrix inversion** (`2` tiny FP32 matmuls, `< 0.2 ms/step`). Local 5-step `100×` FP32 SwiGLU shear tensor check passed with **`rel_err = 9.18e-7`** vs. Euclidean AdamW **`rel_err = 1.174`** (`1.28M×` gain).
2. **Domain-Gated Zero-Oracle `RSP-STaR` (`stage9/stage9a_domain_gated_rsp_star.py`, Notebook `30`):** Routes deductive/rule-shift streams (`GSM8K`, `Rule-Shift`) through Gate #8 while routing recall-bound `ARC-C` through un-adversarial `Maj@3` + replay, paired with `#12` Law 3 Polyak/NREM dwell averaging (`K_polyak = 6`).
3. **Executable-Verified Blind-Horizon Parallax (`stage9/stage9c_verifier_blind_parallax.py`, Notebook `31`):** Pairs strict blind peer isolation (`Y ⊥ X`, `Qwen3-4B ← Phi-4-mini`, `N = 240`) with a sandboxed Python execution verifier gate at Call 3 that never flips already public-passing MBPP code.
4. **Candid Queue Status:** Stage-9B (`openrecurse-stage-9b-pg-lora-polyak`) and Stage-9C (`openrecurse-stage-9c-verifier-gated-blind-parallax`) are actively deployed on Kaggle Free GPUs (`T4 x2`); full Stage-9 JSONs and plots will be appended in a clean follow-up commit once Kaggle's December 2026 free-GPU queue completes.
