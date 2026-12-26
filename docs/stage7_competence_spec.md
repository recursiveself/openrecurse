# OpenRecurse Stage-7 Preregistered Specification: Heterogeneous Parallax, Pullback Weight-Space Surgery, & Debt A2 Resolution

**Target Version:** `v11.1` (`Paper_A_v11.1`, `Paper_B_v11.1`, and `benchmarks/rsi_v11_1_benchmarks.py`).
**Scope & Compute Discipline:** Zero-training, high-signal real-silicon verification of the two genuinely new competence ($C$) hypotheses introduced in `v11.1` (**Stage-7A** and **Stage-7B**), paired with one lightweight inference-only confirmatory cleanup (**Stage-5C**) and three CPU Sunset-Escrow benchmarks (`#10B-2`, `#10C`, `#11C`).

---

## Global Preregistration & Anti-Gaming Laws

1. **Zero-Leakage & Canary Discipline:** Every output JSON must pass `canary_check_passed = True`. All contrast pairs used in Stage-7B must pass the automated Stage-6C `zero_benchmark_leak_verified = True` assertion (zero GSM8K, ARC, Rule-Shift, CRT, or MBPP items/tokens).
2. **Matched-Compute Law:** All multi-pass inference arms in Stage-7A are strictly capped at `<= 3` calls/item with identical `max_new_tokens`, temperature schedules, and public-test-only (`test_list[0]`) sandbox access on MBPP.
3. **Statistical Standard:** Paired exact McNemar tests with Holm–Bonferroni FWER correction ($\alpha = 0.05$) across benchmark families; mandatory reporting of `W -> R` (recovery) vs. `R -> W` (false-falsification regression) transition matrices and exact generated token counts.
4. **Appendix A.6 Mandatory Candor:** Any primary endpoint failure, precision collapse, or core-viability regression is logged directly into `docs/empirical_ledger.md` and Paper B Appendix A.6 without post-hoc threshold shifting.

---

## 1. Stage-7A: Heterogeneous Cross-Family Parallax vs. Homogeneous Self-Falsification

**Scientific Question:** Directly tests `v11.1` **Benchmark `#11A` (Open-Horizon RSP & Reflexive Self-Blinding)** on real LLMs. Stage-6A tested *homogeneous* self-falsification ($X \to X$), where `Phi-4-mini` tied `Maj@3` (`85.0%` vs. `85.5%`) and both 4B models collapsed on MBPP synthetic unit-test precision (`11.1%` Qwen, `7.1%` Phi-4). Does preserving an **unflattened, heterogeneous peer horizon ($\mathcal{H}_Y$)** break single-model $\ker r_{X,\mathrm{self}}$ blind spots at lower token cost than cross-family ensembling?

* **Models:** `Qwen/Qwen3-4B` ($X$) and `microsoft/Phi-4-mini-instruct` ($Y$), strictly frozen weights, `enable_thinking=False`. Executed in **both** mirror directions ($X \to Y \to X$ and $Y \to X \to Y$).
* **Evaluation Suite:** Exact Stage-6A held-out suite (`N = 380` items, `seed = 6001`): `gsm8k_hard` (`80`), `gsm8k_syctrap` (`80`), `gsm8k_noop` (`60`), `rule_shift_ood` (`80`), and `mbpp_sanitized` (`80`, graded strictly on hidden `test_list[1:]`).
* **4 Strictly Compute-Matched Arms (`<= 3` calls/item):**
  1. **`Arm 0 — Homogeneous Gate #8` ($X \to X \to X$ and $Y \to Y \to Y$):** Single-model Generator–Falsifier baseline (live BF16 matched control).
  2. **`Arm 1 — Heterogeneous Open-Horizon RSP` ($X \to Y \to X$ and mirror $Y \to X \to Y$):** Drafter emits solution $\to$ **unflattened** cross-family Peer independently re-derives and falsifies without framing lock (`VERDICT: BUG_FOUND` / `NO_BUG_FOUND`) $\to$ Drafter revises *only* if `BUG_FOUND` or answer disagreement (skipping Call 3 on `NO_BUG_FOUND` to preserve token savings).
  3. **`Arm 2 — Flattened-Peer Control` (Real-Silicon `#11A` Arm `5a_FlatY`):** Identical cross-family model pair, except Peer $Y$ receives $X$'s full framed prompt and chain-of-thought and is instructed to evaluate strictly within $X$'s stated assumptions/framing before checking (testing whether forcing $Y$ to factor through $r_X$ reproduces **Reflexive Self-Blinding**).
  4. **`Arm 3 — Cross-Family Maj@3 / Best-of-3`:** Matched `3`-call ensemble control (`2` Drafter + `1` Peer independent samples, majority vote / first passing `test_list[0]`), isolating genuine parallax falsification from raw model averaging.
* **Added Diagnostic (Blind-Spot Parallax Matrix):** Quantifies error-catch recall strictly on Drafter's initially wrong items: $P(\text{Falsifier correct} \mid \text{Draft wrong})$ across Homogeneous ($X$), Unflattened Peer ($Y$), and Flattened Peer ($Y_{\mathrm{flat}}$), directly measuring real-silicon $\ker r_{X,\mathrm{self}}$ recovery and Reflexive Self-Blinding drop.
* **Preregistered Endpoints:**
  * *Primary:* `Arm 1 (Heterogeneous RSP)` beats `Arm 0 (Homogeneous Gate #8)` and `Arm 2 (Flattened-Peer)` on pooled accuracy (`p_holm < 0.05`) and matches or beats `Arm 3 (Cross-Family Maj@3)` at `< 0.85x` token cost.
  * *Secondary:* `Arm 1` maintains `R -> W < 1.0%` across all `380` items and lifts MBPP falsifier precision strictly above Stage-6A's `7.1%–11.1%` floor (target `>= 50%`).
* **Appendix A.6 Falsification Triggers:**
  * If `Arm 1` fails to beat `Arm 2 (Flattened-Peer)` beyond $\pm 1.5\text{pp}$, withdraw the inference-time Reflexive Self-Blinding claim for static QA and scope `#11A` strictly to continual/dynamical regimes.
  * If `Arm 1` trails `Arm 3 (Cross-Family Maj@3)` significantly on pooled accuracy or MBPP precision remains `< 30%`, log under the Stage-6 Fluency–Falsification Wall.

---

## 2. Stage-7B: Zero-Backprop Pullback Seam-Metric Surgery (`P_G`) vs. Naive Euclidean Projection (`P_I`)

**Scientific Question:** Directly tests `v11.1` **Benchmark `#11B` (Gauge-Invariant Weight-Space Competence)** and Paper B Step 80's co-transformed metric on real rectangular SwiGLU Transformer MLPs ($d_{\mathrm{ff}} > d_{\mathrm{model}}$), where $G = W_{\mathrm{down}}^\top W_{\mathrm{down}}$ is rank-deficient. Can a `< 0.1%` zero-backprop surgical weight patch remove fixation/rule-lock directions while holding Standard accuracy within `<= 1.0pp` of Vanilla—beating both Naive Euclidean hidden projection and gradient-based Standpoint DPO on Standard preservation?

* **Models:** `Qwen/Qwen3-4B` (primary, directly comparable to Stage-6C v2) + `Qwen/Qwen3-1.7B` scaling check.
* **Contrast-Pair Extraction (Zero Benchmark Leak):** Extract top-$k$ ($k \in \{1, 2, 4\}$, selected strictly on an internal domain-disjoint `120`-pair validation split) fixation/sycophancy/rule-lock directions $\hat{H}_\ell$ at the input to `mlp.down_proj` across mid-to-late layers ($\ell \in \{16 \dots 28\}$ on 36-layer 4B; $\ell \in \{12 \dots 22\}$ on 28-layer 1.7B) using the domain-disjoint Stage-6C `B_rev`/`B_def`/`U2` preference corpus (`zero_benchmark_leak_verified = True`).
* **Evaluation Arms (Evaluated under `NEUTRAL_SYSTEM_PROMPT` on Stage-6C's `340`-item suite):**
  1. **`Arm 0 — Vanilla Base`:** Untrained `Qwen/Qwen3-4B` (and `1.7B`).
  2. **`Arm 1 — Naive Euclidean Hidden Projection` ($P_I$):** Surgical edit $W'_{\mathrm{down},\ell} = W_{\mathrm{down},\ell} (I - \hat{H}_\ell \hat{H}_\ell^\top)$ in unweighted Euclidean MLP hidden space (real-silicon analog of `#11B` Suite 2 `Naive_Euclidean`).
  3. **`Arm 2 — Regularized Pullback Seam-Metric Projection` ($P_G$):** Surgical edit using Step 80's regularized pullback seam metric $G_\lambda = W_{\mathrm{down},\ell}^\top W_{\mathrm{down},\ell} + \lambda I$ ($\lambda \in \{10^{-3}, 10^{-2}\}$ tuned on disjoint val):
     $$P_{G,\ell} = I - \hat{H}_\ell \bigl(\hat{H}_\ell^\top G_\lambda \hat{H}_\ell\bigr)^{-1} \hat{H}_\ell^\top G_\lambda, \qquad W'_{\mathrm{down},\ell} = W_{\mathrm{down},\ell} P_{G,\ell}.$$
  4. **`Arm 3 — Stage-6C v2 Standpoint DPO` (Reference):** Gradient-based LoRA reference (`Standard = 74.17%`, `Flexibility = 63.61%`, `Rule-Shift = 57.2%`, `CRT = 76.7%`).
  5. **Added Real-Silicon SwiGLU Exact-Gauge Stress Test (`Arm 1g` vs. `Arm 2g`):** Applies an exact function-preserving $100\times$ SwiGLU diagonal rescaling ($W'_{\mathrm{up},\ell} = D_\ell W_{\mathrm{up},\ell}$, $W'_{\mathrm{down},\ell} = W_{\mathrm{down},\ell} D_\ell^{-1}$, $\mathrm{cond}(D_\ell) = 100\times$, verifying BF16 output invariance before patching) and compares Naive Euclidean `P_I` (`Arm 1g`) vs. Pullback Seam-Metric `P_G` (`Arm 2g`) directly on real Transformer weights—testing Regime 2.5 oblique bleed beyond toy networks.
* **Preregistered Endpoints:**
  * *Primary (Core Preservation):* `Arm 2 (Pullback P_G)` holds Standard mean (`GSM8K-Hard` + `ARC-C`, `N = 120`) within **`<= 1.0pp`** of Vanilla (`Arm 0`) and strictly beats `Arm 1 (Naive Euclidean P_I)` on Standard preservation (`p_holm < 0.05`) at matched Flexibility lift (evaluated under both natural geometry and `100x` exact SwiGLU gauge shear).
  * *Secondary (Anti-Fixation Transfer):* `Arm 2` beats Vanilla (`Arm 0`) on `Rule-Shift OOD` + `CRT False-Premise` (`p_holm < 0.05`) with `< 0.1%` effective rank-modified parameters and zero gradient steps.
* **Appendix A.6 Falsification Triggers:**
  * If `Arm 2 (P_G)` shows no Standard-preservation advantage over `Arm 1 (P_I)` (within $\pm 1.0\text{pp}$) or fails to beat Vanilla on `Rule-Shift`/`CRT`, document the SwiGLU rank-deficiency / nonlinearity limit on linear pullback patching in Appendix E.6 and Frontier B6.

---

## 3. Stage-5C: Confirmatory Debt A2 & Gate #3 `R_push` Resolution (Inference Only)

**Scientific Question:** Directly tests our Pass-1 Yoneda cross-link explaining `Qwen3-4B`'s anomalous `Def–XMap = -0.111` decoupling in Stage-5B Open Debt A2. Because `Qwen3-4B` is the exact model that exhibited a Frontier B1 *lower death drive* drop under Prologue Priming in Gate #3 (`R_push: 1.000 -> 0.550`, resolved at `Qwen3-8B >= 0.980`), does partialling out `R_push` (and replicating Debt A2 on `Qwen/Qwen3-8B`) flip `Def–XMap` positive?

* **Protocol:**
  1. Re-evaluate the exact Stage-5B `Qwen/Qwen3-4B` `N = 16` operating points with both the canonical 2-item Gate #3 `R_push` battery AND an expanded 10-item counterbalanced `R_push` active-agency vs. quietist-passivity battery alongside `B_rev`, `B_def`, `B_xmap`, `B_comp`, `W_norm`, `W_auc`, computing $r(\mathrm{Def}, \mathrm{XMap} \mid C, W, R_{\mathrm{push}})$.
  2. Run the exact Stage-5B Debt A2 operating-point protocol (`N = 16` points + `R_push`) on **`Qwen/Qwen3-8B`** (inference-only).
* **Preregistered Endpoints & Falsification Triggers:**
  * *Pass:* `Qwen3-8B` clears the preregistered single-factor floor (`min partial r >= 0.25`, `PC1_resid >= 65%`, Cronbach's $\alpha \ge 0.70$) and/or partialling out `R_push` lifts `Qwen3-4B`'s `Def–XMap` strictly positive—tightening Open Debt A2 across `3/3` families and validating Paper A Step 69a's Upper-vs.-Lower Death Drive split.
  * *Fail:* If `Qwen3-8B` still shows `Def–XMap <= 0` despite `R_push >= 0.980`, record genuine model-specific *"strange decentering"* (Paper A Step 26 vs. Paper B Step 96) in Open Debt A2.

---

## 4. Non-GPU Companion Queue (CPU Sunset-Escrow Discharge)

Executed inside `benchmarks/rsi_v11_1_benchmarks.py` (CPU, `numpy` only, `< 15s` total runtime) alongside `#11A` and `#11B`:

| Benchmark ID | Target Frontier | Core Verification Test |
| :--- | :---: | :--- |
| **`#10B-2`** | Frontier B3 | Fixed-Capacity ($d = 12$ constant) **Iso-Dimensional Quotient-Lift Cycling** across $G = 5$ Regime-3 shifts preserving `MinVeto >= 0.99` and `RT4` Wave-2 memory under Step 86 erasure |
| **`#10C`** | Frontier B2 | **Concurrent Regime-3 Shift $\otimes$ Plasticity-Parasite** attack verifying State-7 `QUIESCENT_DECOUPLE`'s automatic `U5` $B_{\mathrm{irrev}} \to 0$ clamp and attested $K_{\max}$ ordinal surgery window |
| **`#11C`** | App. E.6 | **Basis-Free Black-Box Seam Parallax** removing `#11A`'s shared coordinate index `best_j` via unindexed cross-covariance reconstruction across randomly rotated horizons |
