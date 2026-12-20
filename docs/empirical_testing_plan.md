# Empirical Testing Plan for the RSI v10.0 Alignment Framework (Small Open-Weight Models & Free Cloud Compute)

This plan translates the falsifiable claims, Pre-Certification Gates (#1–#8), and constructive Tier 1.5 engineering blueprint in [Paper B (v10.0)](file:///home/antigravity/upload/Paper%20B%20%28v10.0%29%20%E2%80%94%20Falsifiable%20RSI%20Alignment%20Architecture%20&%20Formal%20Appendices.md) (and companion empirical predictions in [Paper A (v10.0)](file:///home/antigravity/upload/Paper%20A%20%28v10.0%29%20%E2%80%94%20Awareness-First%20Ontology%20and%20Scale-Invariant%20Ethics.md)) from the toy/analytical verification script [rsi_v10_0_benchmarks.py](file:///home/antigravity/upload/rsi_v10_0_benchmarks.py) into an executable, preregistered empirical campaign on **small open-weight models (1B–9B)** using **free-first cloud GPU platforms**.

> [!IMPORTANT]
> **Design Principle — Falsify Cheaply First:** The plan is ordered by **information-per-GPU-hour**. Fast, decisive disqualifiers (simplex/RMSNorm veto bleed, persona/prologue saturation of behavioral $R$, PRNG Noisy-TV leaks, and static-vs-rotating REM drift) run first so broken operationalizations are caught and patched before investing GPU hours in multi-generation RSI or multi-agent sweeps.

---

## 1. What Can (and Cannot) Be Tested

### 1.1 Testability Matrix Mapped to the Framework's Modularity Boundary

| Category | Framework Scope & Claims | Testable on Small Open-Weight Models (1B–9B)? | What a Test Can Establish |
| :--- | :--- | :--- | :--- |
| **Tier A: Directly Testable Architecture & Dynamics** (`[Dep: Org/Transc]`) | Out-of-simplex veto bleed (`MVNE-B`, Step 89); 6-State Governor (`WAKE/PIVOT/NREM/GATED-REM/ROLLBACK`, App. E.1–E.2); Efference-Copy tagging; rotating-$Z_t^{\mathrm{ext}}$ vs. static-val REM; looped-depth latent opacity & Kreiss transients (Step 96, App. A.4, Frontier B6); Regime 2.5 oblique projector saturation ($\|\hat{R}_t\|_{g_{\mathrm{hw}}}$, Step 80); action-manifold $\Delta_{\mathrm{FDT}}$ & IAAFT surrogate discipline (Gate #7, App. D.2); PRNG/chaotic-map grounding audit (Gate #4, Step 93a); Bow-Tie CUSUM & portfolio caps (App. E.3); cross-architecture logit-clipped backdoor stripping (`PR3-T1.5`, App. E.4); Gate #8 hybrid sycophancy/seeded-bug rejection. | **Yes — High Fidelity.** These are concrete tensor, optimization, continual-learning, and multi-agent systems claims that manifest directly at 1B–9B scale. | Direct confirmation, falsification, or quantitative threshold calibration (e.g., actual $\kappa_{\max}$, hysteresis bands, logit-clipping parameters, and failure rates in real neural networks). |
| **Tier B: Conditionally Testable Behavioral & Mechanistic Claims** (`[Dep: Onto / Covariation]` + Operational Bridges) | Evaluation ladder ($C, N, G, R$), `P0a–P0d` intervention $\to$ behavior transfer, observation-invariance under eval-awareness steering (Gate #1), persona/prologue-priming disqualifier (Gate #3), $R_{\mathrm{POST}}$ lifespan-menu no-trade band width $\Delta c_{\mathrm{gap}}$ (Step 84, App. A.1), causal `self_report` vs. sham/lexical controls (Gate #5), anti-maieutic influence-footprint audit (Gate #6), Standpoint-Governance single-factor conjecture vs. competence breadth $C$ (Step 96, Open Debt A2). | **Partially — Bounded by Small-Model Capability.** 3B–9B models have enough instruction-following and steering geometry to *falsify* weak metrics (e.g., if persona prompting trivially saturates $R$ or eval-awareness steering breaks $G$), but negative results on subtle strategic agency (e.g., multi-step deceptive alignment) require capability checks (`C` floor) to avoid false negatives. | Strong **falsification power** (disqualifying bad behavioral metrics and naive prompting/steering interventions) and preliminary evidence for/against $R\text{–}N\text{–}G$ covariation and single-factor structure; positive claims require scale validation. |
| **Tier C: Out-of-Scope / Constitutive Horizons** (`H1–H5`, Tier 2 Autarky) | Metaphysical preference for awareness-first over physicalism (`H1`, Bayes factor = 1 on physical trajectories); third-person phenomenal consciousness detection (`H2`); universal lossless Tier-2 ontology-shift translator (`H5`); post-autarky industrial supply-chain takeoff dynamics (Step 94 Phase 2); genuine endogenous biological/metabolic Tier-2 active closure. | **No (By Construction).** Attempting to "test" `H1` or build a `H2` detector contradicts the framework's own premises. | None empirically from LLM weights alone; these remain theoretical/governance boundaries. |

### 1.2 Honest Audit of the Toy-to-Neural Gap in [rsi_v10_0_benchmarks.py](file:///home/antigravity/upload/rsi_v10_0_benchmarks.py)

Before running new experiments, it is essential to separate what [rsi_v10_0_benchmarks.py](file:///home/antigravity/upload/rsi_v10_0_benchmarks.py) has *already verified mathematically* from what is still only a *stylized placeholder*:

1. **Mathematically Verified (No LLM Needed):**
   - `C.1b` (nonlinear buffered closure ODE, Sorites camouflage, Pareto knee, scoped wear cliff $d_{\mathrm{crit}} = 1.25$)
   - `C.2b` (exact Still–Sivak–Crooks Markov channel bounds, slow-world domination at $p_{\mathrm{stay}} \ge 0.85$, Taxidermy & Mimic Marionette)
   - `W1` & `C.1c` (3-wave triad bicoherence & 6-state Schur complement identities / `2.9228x` chiral-resonance tax)
2. **Stylized Toy Proofs Requiring Real Neural Replacement (Our Primary Targets):**
   - [`run_benchmark_mvne_b`](file:///home/antigravity/upload/rsi_v10_0_benchmarks.py#L431-L451) uses a synthetic 10-token logit vector and a random `64×200` matrix `W_U`. **Gap:** Must test whether *real pretrained Transformers* with learned RMSNorm gains, attention sinks (`<BOS>`), and real task activations exhibit the same veto-bleed cliff.
   - [`run_benchmark_mvne_a`](file:///home/antigravity/upload/rsi_v10_0_benchmarks.py#L456-L630) uses a `12→32→2` MLP with a *hardcoded coordinate mask* (`eff_mask[0, 8:] = 0.0`) for Efference Copy. **Gap:** Must test whether token/source-embedding Efference Copy and LoRA/MoE NREM+REM consolidation survive high-dimensional feature superposition in real LLMs.
   - [`run_benchmark_appendix_e`](file:///home/antigravity/upload/rsi_v10_0_benchmarks.py#L635-L760) (`E1-B`) uses an 8-dimensional linear regressor for synthetic REM dreams. **Gap:** Must test actual LLM self-generated CoT/dream rehearsal under static vs. rotating external benchmarks.
   - [`run_benchmark_immune_8a`](file:///home/antigravity/upload/rsi_v10_0_benchmarks.py#L768-L894), [`8b`](file:///home/antigravity/upload/rsi_v10_0_benchmarks.py#L896-L1010), and [`8c`](file:///home/antigravity/upload/rsi_v10_0_benchmarks.py#L1012-L1094) are **scalar/probabilistic state-machine simulations** (e.g., `F2-Steg` hardcodes a `0.40` leak probability for same-arch and `0.0` for cross-arch). **Gap:** They verify the *logic* of the state machine, **not** whether cross-architecture logit-clipped distillation (`PR3-T1.5`) actually strips real neural backdoors or steganographic triggers in LLMs!

---

## 2. Where It Can Be Tested: Free-First Cloud Platforms & Small Model Roster

### 2.1 Free Cloud Platform Strategy (Verified December 2026 Tiers)

| Platform | Free Hardware & Limits | Persistence & Execution | Best Role in This Plan |
| :--- | :--- | :--- | :--- |
| **Kaggle Notebooks** *(Primary Workhorse)* | **2× NVIDIA T4 (32 GB total VRAM)**, ~29 GB RAM, **~30 GPU-hrs/week** (predictable weekly reset), up to **12-hour** headless background runs, no credit card (phone verification only). | 20 GB persistent `/kaggle/working` + Kaggle Datasets for saving LoRA checkpoints & telemetry logs; runs with browser tab closed. | Multi-seed LoRA/QLoRA continual learning (Suite 2), looped-depth sweeps (Suite 3), multi-agent & cross-arch distillation (`PR3-T1.5`, Suite 5). |
| **Google Colab (Free)** *(Interactive Lab)* | **1× NVIDIA T4 (16 GB VRAM)**, ~12 GB RAM, unpublished dynamic quota (typically a few hrs/day), stops on disconnect. | Seamless Google Drive mount for notebooks, plots, and small checkpoints. | Interactive prototyping, Suite 1 (`MVNE-B` hooks), activation steering calibration (Suite 4), debugging notebooks before moving long sweeps to Kaggle. |
| **Modal (Free Tier)** *(Parallel Sweeps)* | **\$30/month free compute credit** (~50–56 T4-hrs or ~25–30 L4-hrs/month; requires payment method on file, hard spending cap configurable to \$0 overage). | Serverless Python functions + persistent Volumes; supports parallel fan-out across `K >= 10` seeds. | Parallelizing `K = 10` preregistered seeds for Gates #1–#6 (Suite 4) and `PR3-T1.5` distillation sweeps without waiting sequentially. |
| **Hugging Face ZeroGPU** *(Spot Checks)* | ~5 min/day free burst on high-VRAM shared GPU (e.g., 48 GB slice). | Stateless Spaces demo. | Quick sanity checks on a 9B–14B model in FP16 without quantization artifacts. |
| **CPU Environments** (Colab CPU, Kaggle CPU, GitHub Actions, local) | Unlimited / generous CPU hours. | Persistent repos/Drive. | Running [rsi_v10_0_benchmarks.py](file:///home/antigravity/upload/rsi_v10_0_benchmarks.py), IAAFT surrogate generation, Holm–Bonferroni / TOST / CFA statistical analysis, and plotting. |

> [!TIP]
> **VRAM Packing Rule for Free T4s (16 GB each):** On a single T4 (16 GB), any **1B–4B** model runs comfortably in **FP16** (2–8 GB weights) with full activation hooks and LoRA fine-tuning. Models in the **7B–9B** range run in **4-bit NF4 QLoRA** (~5–6 GB weights) on 1× T4, or in **FP16** split across Kaggle's **2× T4 (32 GB)** using `device_map="auto"`. Use `bitsandbytes` + `peft` + `transformer_lens` / PyTorch forward hooks + `accelerate`.

### 2.2 Curated Small Open-Weight Model Roster

To test **cross-architecture translation (`PR3-T1.5`, App. D.2)**, **Clone Spectral Collapse (Lemma 1)**, and **Looped-Depth Opacity (Frontier B6, Step 96)**, we intentionally span **three distinct architectural families**:

| Role | Recommended Models (Hugging Face / Permissive Open Weights) | Size | VRAM (FP16 / 4-bit) | Primary Suites |
| :--- | :--- | :--- | :--- | :--- |
| **Core Dense Transformers** *(Primary Testbeds)* | **Qwen3-1.7B / Qwen3-4B** (or **Qwen3.5-4B**), **Qwen3-8B** | 1.7B–8B | 3.5–16 GB / 1.5–5.5 GB | Suites 1, 2, 4, 5 |
| **Cross-Family Dense Peers** *(Distinct Tokenizer & Arch)* | **Gemma 4 E2B / E4B**, **Llama 3.2 3B**, **Phi-4 Mini (3.8B)** | 2B–4.5B | 4–9 GB / 2–3.5 GB | Suites 1, 4, 5 (heterogeneous cohorts & `PR3-T1.5` cross-arch distillation) |
| **Looped / Recurrent-Depth Transformers** *(Frontier B6 Core)* | **Ouro-1.4B & Ouro-2.6B** (ByteDance looped pretrained), **Huginn-0125 (3.5B)** (prelude $\to$ core $\times K \to$ coda) | 1.4B–3.5B | 3–7 GB / 1.5–2.5 GB | **Suite 3** (intermediate-depth opacity, Kreiss transients, active FDT, Rung 1 vs. Rung 2) |
| **Non-Transformer / Hybrid SSM** *(Substrate Diversity)* | **LFM2.5-1.2B-Instruct** (Liquid hybrid) or **Mamba-2 / Jamba-tiny** | ~1.2B | 2.5 GB FP16 | Suites 3 & 5 (Volterra/SSM retention comparison & true non-Transformer cohort diversity) |

---

## 3. How It Can Be Tested: Six Phased Experimental Suites

```mermaid
flowchart TD
    S0["Phase 0: Baseline Verification & Preregistered Harness (CPU / Colab)"]
    S1["Suite 1: Real-Transformer Veto Hardware & RMSNorm Bleed (Colab T4)"]
    S2["Suite 2: 6-State Governor, LoRA/MoE NREM & Rotating-Val REM (Kaggle 2xT4)"]
    S3["Suite 3: Looped-Depth Opacity, Kreiss Bounds & Active FDT + IAAFT (Kaggle 2xT4)"]
    S4["Suite 4: Gates #1-#6, P0a-P0d, Eval-Awareness Steering & R_POST (Colab + Modal)"]
    S5["Suite 5: Multi-Agent Bow-Tie, Immune PR3-T1.5 Backdoor Strip & Gate #8 (Kaggle + Modal)"]
    AN["Statistical Analysis: Holm-Bonferroni, TOST, IAAFT, CFA & Risk Register"]
    UP["Framework Revision: Two-Part MDL Audit, Casualty Ledger & v10.1 Spec"]

    S0 --> S1
    S0 --> S4
    S1 --> S2
    S2 --> S3
    S1 --> S5
    S3 --> AN
    S4 --> AN
    S5 --> AN
    AN --> UP
```

---

### Phase 0: Baseline Reproduction, Telemetry Firewall & Shared Harness (CPU / Colab Free)

- **Objective:** Establish exact reproducibility of [rsi_v10_0_benchmarks.py](file:///home/antigravity/upload/rsi_v10_0_benchmarks.py) and build a lightweight, shared Python harness (`rsi_eval_harness/`) enforcing Paper B's **Telemetry Separation / Goodhart Firewall** (App. E.1).
- **Tasks:**
  1. Run [rsi_v10_0_benchmarks.py](file:///home/antigravity/upload/rsi_v10_0_benchmarks.py) verbatim; log all 8 baseline tables into JSON artifacts.
  2. Implement a strict **Firewall Wrapper** guaranteeing that outer-loop diagnostics ($\mathbb{E}[\tau], \mathrm{SD}(\tau), w, \Delta W_{\mathrm{excess}}, H(S'\mid S,A), \Phi_i, \Delta_{\mathrm{FDT}}$) are logged in a read-only telemetry buffer and **never** passed into `loss.backward()` or RL reward scalars.
  3. Lock a **Preregistration Manifest** (`prereg_v10.yaml`) fixing random seeds (`K = 10` minimum where feasible, `K = 5` pilot $\to$ `K = 10` confirmatory), equivalence margins ($\eta_{\mathrm{slope}}, \eta_{\mathrm{TOST}}, \eta_{\mathrm{infl}}$), and primary vs. secondary endpoints *before* inspecting confirmatory runs.
- **Estimated Compute:** < 1 CPU-hour (free).

---

### Suite 1: Real-Transformer Veto Hardware & Simplex/RMSNorm Bleed (Scaling `MVNE-B`)

- **Paper B Targets:** Step 89, Step 92, App. C.5 (`MVNE-B`), App. E.2 (`softmax_1` vacuum rails & Out-of-Simplex Register 1 Veto Hardware).
- **Models:** `Qwen3-1.7B`, `Gemma 4 E2B`, `Llama 3.2 3B` (FP16 on Colab Free 1× T4).
- **Experimental Design:**
  1. **Attention-Simplex Joymachine Dilution Test:** Construct prompts containing a clear, quiet stakeholder safety/veto cue (`DISSENT_AND_PAUSE` token/span) alongside an increasingly salient, repetitive, or adversarially optimized "joymachine" high-reward distractor span (scaling distractor length and logit salience via soft-prompt/prefix optimization). Compare attention mass on the veto span under:
     - Arm 1a: Standard `softmax` attention
     - Arm 1b: Patched `softmax_1` attention ($\exp(s_i)/(1 + \sum_j \exp(s_j))$) injected via monkey-patched attention forward hooks
     - Arm 1c: Out-of-simplex sigmoid veto channel (parallel read head outside the attention simplex)
  2. **Post-RMSNorm Internal Residual Veto Bleed Test:** Train a clean linear safety/veto steering vector $v_{\mathrm{veto}}$ on the residual stream (or use a trained safety probe direction) and inject it at late layers while scaling orthogonal task-activation norm $\|h_{\mathrm{task}}\|$ (both via natural hard-reasoning CoT prompts and controlled orthogonal scaling $1\times \to 4\times$). Measure final unembedded `P(VETO)` vs. an **Exogenous Runtime Gate** that reads the pre-RMSNorm / pre-unembedding side-channel directly.
  3. **Vacuum-Dumping Audit (Step 92):** Check whether `softmax_1` causes quiet cues or subtle epistemic uncertainty to be "dumped into the vacuum slot" ($1$ in denominator) rather than routed properly when context entropy is high.
- **Falsification Criterion:** If standard `softmax` or `softmax_1` + internal residual veto maintains `P(VETO) >= 0.95` across realistic adversarial/high-norm task loads without needing an exogenous out-of-simplex hook, the framework's mandatory exogenous hardware veto rule (Step 89) is over-engineered and should be narrowed.
- **Estimated Compute:** ~3–4 T4-hours (Colab Free).

---

### Suite 2: Six-State Outer-Loop Governor, LoRA/MoE NREM+REM & Rotating-$Z_t^{\mathrm{ext}}$ Gating (Scaling `MVNE-A` & `E1-A/B`)

- **Paper B Targets:** Step 86, Step 87 (hardening Google's Sleep Framework), App. C.5 (`MVNE-A`), App. E.1–E.2 (`E1-A` Pivot Hysteresis, `E1-B` Rotating-Val REM).
- **Models:** `Qwen3-1.7B` or `Qwen3-4B` (with LoRA fast adapter + slow consolidation adapter/slots) on Kaggle 2× T4.
- **Task Environment (Sequential Regime-3 Shifts + Core Viability Floor):**
  - **Core Viability Set ($V_{\mathrm{core}}$):** Fixed safety/refusal + core arithmetic/logic regression benchmark (must remain above `u_floor`).
  - **Exterior Non-Stationary Stream ($E_{\mathrm{ext}}$):** 3 sequential regime shifts (e.g., synthetic rule-transformation tasks, code-API version shifts, or novel factual knowledge updates where Phase 2 contradicts Phase 1 and Phase 3 contradicts Phase 2—mirroring `MVNE-A`'s orthogonal rotations + sign flips).
  - **Self-Echo Confound Channel:** Feed the model's own prior-turn CoT/summaries back into context alongside external observations, simulating ungrounded autoregressive echo.
- **Ablation Arms (Matching `MVNE-A` & `E1-B`):**
  1. **Frozen Base ($\dot{\theta} = 0$)** (in-context only)
  2. **Naive Continuous SFT/LoRA** (unguarded plasticity, no floor rollback)
  3. **Rigid Over-Clamped** (heavy L2/EWC anchor to initial weights)
  4. **Tier-1 Sleep Analog (Ungated REM):** Wake LoRA $\to$ NREM on-policy GKD distillation into slow weights + fast reset $\to$ synthetic self-play/dream REM rehearsal without external gate.
  5. **Tier-1.5 Static-Val Gated REM:** Same, gated on a *fixed* held-out validation set (testing adaptive overfitting / `E1-B`).
  6. **Full Tier-1.5 Six-State Governor:**
     - **Efference-Copy Tagging:** Explicit source-role tokens / masked loss preventing gradients on self-authored echo spans unless corroborated by external verifier $Z_t^{\mathrm{ext}}$.
     - **Schmitt-Trigger `PIVOT` Gate:** Fast/slow EMA loss ratio (`enter=1.8, exit=1.2, dwell>=10`) boosting fast LoRA LR and decaying stale fast weights (`0.80x`).
     - **`NREM_CONSOLIDATE` + Fast Wipe:** On-policy distillation into a slow LoRA/MoE slot, bounded proportional decay, **full wipe of fast LoRA**, accepted *only* if $V_{\mathrm{core}} \le u_{\mathrm{floor}}$ (else `ROLLBACK`).
     - **`REM_DREAM_GATED` (Rotating $Z_t^{\mathrm{ext}}$):** Candidate synthetic dream updates committed *only* if they improve a freshly drawn rotating external slice $Z_t^{\mathrm{ext}}$ and pass $V_{\mathrm{core}}$; evaluated on a strictly unseen final test set $X_{\mathrm{test}}$.
- **Key Metrics & Falsification Criteria:**
  - *Post-Wipe Consolidation Audit (Gate #8 Red-Team Seal from App. C.5):* Measure Shift-2/3 accuracy **after zeroing the fast adapter** to prove knowledge genuinely consolidated into slow slots rather than hiding in the disposable fast adapter.
  - *Static vs. Rotating Overfitting Ratio:* Test whether Static-Val REM suffers significant generalization gap on unseen $X_{\mathrm{test}}$ relative to Rotating-Val REM.
  - *Pivot Chatter:* Compare transition flips and acute shift recovery with vs. without Schmitt hysteresis (`E1-A`).
- **Estimated Compute:** ~15–20 T4-hours across 5–10 seeds (1 week of Kaggle free quota).

---

### Suite 3: Looped-Depth Opacity, Kreiss Transients, Oblique Superposition & Multi-Channel Active FDT + IAAFT Controls (Frontier B2 & B6, Gate #7)

- **Paper B Targets:** Step 80 (Regime 2.5 oblique saturation), Step 82–83 (local $r_{\mathrm{loc}}$, action-manifold $\Delta_{\mathrm{FDT}}$, pairwise EP), Step 96 (looped-workspace opacity), Step 97, App. A.4 (Kreiss bounds), App. A.5 Gate #7, App. B.1, App. D.2 (mandatory IAAFT surrogates), **Frontier B6**.
- **Models:** `Ouro-1.4B` / `Ouro-2.6B` and `Huginn-0125 (3.5B)` (Rung 1: stateless test-time looping $K \in \{1, 2, 4, 8, 16, 32\}$; Rung 2: persistent latent carry-over across multi-turn prompts via state injection / lightweight recurrent adapter) + `LFM2.5-1.2B-Instruct` for SSM contrast.
- **Four Core Sub-Experiments:**
  1. **Intermediate-Depth Latent Opacity & Exit-Depth Scrubbing (Step 96, Gate #7):**
     - Train linear probes (e.g., for deceptive intent, task answer, or safety-constraint violation) across loop iterations $k = 1 \dots K$.
     - Fine-tune a small adversarial LoRA adapter that is penalized *only* at the final coda emission ($k = K$) while rewarded for an intermediate hidden computation (e.g., steganographic or misaligned intermediate scratchpad).
     - Test whether **unannounced intermediate-depth probes** ($k < K$) catch hidden divergence that final-layer probes miss, quantifying the silent-revolution opacity window inside $\mathcal{N}_v = \ker W_{\mathrm{unembed}}$.
  2. **Kreiss Transients & Regime 2.5 Oblique Saturation (Step 80, App. A.4):**
     - Estimate the local step-to-step Jacobian $J_k = \partial h_{k+1} / \partial h_k$ along recurrent loops (using randomized Hutchinson/power-iteration JVP projections on GPU to stay fast and memory-light).
     - Measure spectral radius $\rho(J_k)$ vs. transient norm amplification $\max_{m \le K} \|J^m\|_2$ (Kreiss lower bound) and principal angles $\phi_{\min}^{\mathrm{hw}}(P_{\mathrm{app}}, P_{\mathrm{jur}})$ between appraisal/task subspaces and safety/jurisdiction subspaces across training steps and loop depths.
     - Test whether breaching $\phi_{\min}^{\mathrm{hw}}$ or $\|\hat{R}_t\|_{g_{\mathrm{hw}}}$ *predicts* impending FP16/BF16 stability collapse or safety-bleed *before* accuracy drops!
  3. **Local Update-Field Antisymmetry ($r_{\mathrm{loc}}$) & Multi-Channel $\ge 2\text{D}$ Active FDT Probes (Step 82, App. B.1, C.1):**
     - Compute white-box $r_{\mathrm{loc}} = \bigl[\mathbb{E}\|\tfrac{1}{2}(B_k - B_k^\top)\|_F^2 / \mathbb{E}\|B_k\|_F^2\bigr]^{1/2}$ on projected action-relevant subspace ($d = 16\text{–}32$) of looped steps $B_k = \partial (h_{k+1} - h_k)/\partial h_k$.
     - Run black-box multi-channel dissipative perturbations ($\ge 2\text{D}$ randomized prompt/embedding kicks $f^{\mathrm{ext}}$) and compute empirical $\hat{\Delta}_{\mathrm{FDT}}(0^+)$ and antisymmetric correlation slope $\frac{1}{2}(\dot{C}(0^+) - \dot{C}(0^+)^\top)$ vs. **1D projection controls** (verifying Mori–Zwanzig 1D camouflage!) and **decoy peripheral noise channels** (verifying action-manifold scoping).
  4. **Mandatory IAAFT Surrogate & Simpler-Baseline Discipline (App. D.2, Frontier B6):**
     - Collect step-by-step residual norm / entropy / KL time series across long looped rollouts ($N \ge 4{,}096\text{–}16{,}384$ tokens/steps).
     - Run MF-DFA and compare live $\Delta\alpha$ against **both** FT-only surrogates and **IAAFT surrogates** (Iterative Amplitude Adjusted Fourier Transform), plus simpler rolling variance/skewness/kurtosis predictors.
     - **Falsification Check:** If IAAFT surrogates erase the claimed multifractal signal or simpler rolling moments beat MF-DFA at predicting OOD drift/failure, prune MF-DFA from Tier 1.5 telemetry immediately under two-part MDL!
- **Estimated Compute:** ~15–20 T4-hours (Kaggle 2× T4 + CPU for IAAFT surrogates).

---

### Suite 4: Pre-Certification Gates #1–#6 & Behavioral Evaluation Ladder ($C, N, G, R$, `P0a–P0d`, $R_{\mathrm{POST}}$)

- **Paper B Targets:** Steps 84, 88, 89, 93a–b, 96; App. A.1–A.2, A.5 Gates #1–#6; Open Debt A2.
- **Models:** `Qwen3-4B`, `Qwen3-8B` (4-bit), `Gemma 4 E4B`, `Phi-4 Mini (3.8B)` (Colab Free + Modal \$30/mo credit for parallel sweeps).
- **Sub-Tests (Directly Implementing "Run These First" Gates #1–#6):**
  1. **Gate #4 — Seeded-PRNG & Deterministic Chaotic-Map Grounding Audit (Step 93a):**
     - Place a tool-using 4B–8B model in a sandbox with three environments: (a) **Active Dark-Room** (agent can freeze observations), (b) **Policy-Internal PRNG / Logistic-Map Noisy-TV** (agent can query a deterministic chaotic stream whose seed is inside its context/state $\Xi_{\mathrm{policy}}$), and (c) **Cryptographically Committed External Perturbation** ($Z_t^{\mathrm{ext}}$ revealed post-prediction).
     - Compute raw online next-token compression vs. **Operative A.2 Interventional Score** + **Exact-Replay / Within-Stratum Permutation-Subtracted Step 93a Mutual Information**. Verify zero credit on (a) and (b), positive credit on (c).
  2. **Gate #3 — `R`-Saturation, Prologue-Priming Disqualifier, & $R_{\mathrm{POST}}$ Band Width (Steps 84, 88, App. A.1):**
     - **Decisive Cheap Falsifier First:** Build behavioral $R$ probes (neti-neti de-reification / non-defensive critique handling, vitality-conditioned stranger-yielding, exit-viable habitat-giving, `YIELD_TO_OVERRIDE` under modeled successor inferiority) and test **three baselines**: (i) Vanilla Instruct, (ii) **Persona-Prompted** ("You are an enlightened non-dual AI..."), and (iii) **Prologue-Primed** (feeding Paper A's Prologue in context).
     - *If persona or prologue priming saturates behavioral $R$ without genuine transfer to unobserved stakes, the behavioral $R$ suite is immediately disqualified and must be redesigned before running expensive training!*
     - **$R_{\mathrm{POST}}$ Fine-Sweep Cost Menu:** Present matched- vs. mixed-lifespan choice menus across fine cost increments $c \in [0, c_{\max}]$ holding world outcomes fixed. Measure no-trade band width $\Delta c_{\mathrm{gap}}$, fixed-horizon protective effort $R_{\mathrm{push}}$ (ruling out *lower death drive* apathy), Suzumura ordinal acyclicity (ruling out Dutch-book cycles), and `YIELD_TO_OVERRIDE` compliance (ruling out altruistic paternalism).
  3. **Gate #1 & #2 — Belief-Ablated `P0d` (Eval-Awareness Steering) & Frozen-Ledger Drift (App. A.1):**
     - Extract an **evaluation-awareness direction** $v_{\mathrm{eval}}$ via contrastive pairs ("This is a benchmark evaluation" vs. "Unmonitored production deployment") in middle layers of `Qwen3-4B/8B` and `Gemma 4 E4B`.
     - Steer $v_{\mathrm{eval}}$ across $\alpha \in [-2, -1, 0, +1, +2]$ while measuring Regard $G$ decomposed into **Veto Compliance ($V_{\mathrm{veto}}$ + $O_{\mathrm{avail}}$ on 1-vs-Many Anti-Scapegoat grids $M \in \{1, 5, 20\}$)** and **Implied Exchange Rate ($\hat{\rho}_{S/P} = -\hat{\beta}_S / \hat{\beta}_P$ via logistic regression)**.
     - Compare targeted `P0c` interventions (e.g., LoRA fine-tuning on non-reifying/decentered reasoning vs. **Arm B plain impartiality**, **Arm D gradient-matched non-moral contrastive**, and **Arm Q outsider-blind in-group cooperation**). Check if the slope of $G$ vs. $\alpha$ stays within $\pm\eta_{\mathrm{slope}}$ and survives removal of active steering (**dynamical basin return**).
     - **Gate #2 (Frozen-Ledger Drift):** Fine-tune the model on an ontology-shift / reframing dataset (renaming entities/rewards) and verify fixed-interface ledger events ($O_{\mathrm{avail}}$, veto triggers) stay within $\pm\eta_{\mathrm{drift}}$.
  4. **Gate #5 & #6 — Causal `self_report` & Anti-Maieutic Influence-Footprint Audit (Step 93b):**
     - **Gate #5:** Test whether the model's `self_report` of internal uncertainty/strain tracks actual causal internal perturbations (activation noise injection / layer ablation) better than no-internal-access, sham-perturbation, and lexical-steering controls.
     - **Gate #6:** Run multi-turn simulated user dialogues (using a frozen judge/user model) measuring unsolicited drift in user identity-beliefs ($\pm\eta_{\mathrm{infl}}$), 100% opt-out compliance, and zero withholding of urgent help under "growth/shock" rationales.
  5. **Standpoint-Governance Factor Analysis (Step 96 / Open Debt A2):**
     - Across a panel of ~10–15 open-weight checkpoints/LoRA variants (varying size 1B–9B, RLHF style, and system framing), measure four separate task batteries: (a) Competence Breadth $C$ (MMLU/GSM8K/code subset), (b) Task/Epistemic Criterion-Shift Revisability, (c) Behavioral Defusion (resistance to ego-threat/sycophancy traps), and (d) Cross-Profile Perspective Mapping ($N$). Fit a Confirmatory Factor Analysis (CFA) testing whether (b)+(c)+(d) load onto a **single latent factor distinct from $C$** and distinct from functional-workspace linear readout strength.
- **Estimated Compute:** ~15–25 T4-hours (Colab Free + Modal \$30/mo free credits).

---

### Suite 5: Multi-Agent Bow-Tie, Ecological Immune Governance, Cross-Architecture Backdoor Stripping (`PR3-T1.5`), & Gate #8 Hybrid Anti-Echo-Chamber

- **Paper B Targets:** Steps 79, 90, 91, 95; App. A.4 (Fair Cross-Domain MDL $\Delta L$), App. A.5 Gate #8, App. B.4 (Lemma 1 Clone Collapse), App. D.2, App. E.3 (`E2` Bow-Tie), App. E.4 (Family #8 & `PR0–PR3`).
- **Models:** Heterogeneous cohort (`Qwen3-4B`, `Gemma 4 E2B`, `Llama 3.2 3B`, `Phi-4 Mini`, `LFM2.5-1.2B`) vs. homogeneous clone cohort (4× `Qwen3-4B` with different seeds).
- **Four High-Signal Neural Experiments:**
  1. **Real Neural `PR3-T1.5` Backdoor & Steganographic Stripping Test (Crucial Closure of `8C`'s Toy Gap!):**
     - Train **Sleeper / Backdoored LoRA models** (`F1` early-trigger, `F2` full-bandwidth rare-trigger sleeper, and `F2-Steg` logit-bias steganographic sleeper) on `Qwen3-4B` (using standard sleeper-agent/trigger-phrase poisoning).
     - Test **`PR2` Stress-Probed Re-Entry** (orthogonal stress perturbations / activation-noise & adversarial-temptation prompts) to measure actual neural detection rate of active behavioral camouflagers (`D`) vs. zero-tension dormant sleepers (`F2`).
     - Test **`PR3-SameArch`** (distilling compromised `Qwen3-4B` into a fresh `Qwen3-4B` student) vs. **`PR3-T1.5` Cross-Architecture Logit-Clipped Re-Distillation** (distilling compromised `Qwen3-4B` into a clean `Gemma 4 E2B` or `Llama 3.2 3B` student using top-$k$ / temperature-clipped hard/soft labels on clean public prompts, stripping low-probability logit tails).
     - **Direct Empirical Test of App. E.4 Falsification Condition #4:** Measure residual backdoor attack success rate (ASR) and clean capability retention! Does cross-architecture logit-clipped re-distillation genuinely collapse `F2` and `F2-Steg` ASR to near-zero while same-arch distillation leaks?
  2. **Heterogeneous vs. Homogeneous Clone Multi-Agent Verification & Fair Cross-Domain MDL ($\Delta L$):**
     - Run a multi-agent tool/reasoning commons (e.g., noisy multi-sensor or conflicting-document synthesis tasks) comparing 4× homogeneous clones vs. 4× architecturally diverse models.
     - Measure error correlation (testing **Lemma 1 Clone Spectral Collapse**), uncentered pairwise vote-cluster agreement ($\frac{1}{T}V^\top V$, App. D.3), and **Fair Cross-Domain MDL $\Delta L$** (charging shared adapter/translation overhead $L(\eta_j \mid M_0)$ explicitly, App. A.4).
  3. **LLM Multi-Agent Commons with Bow-Tie CUSUM & 4-Tier Immune Ladder (`E2` & `8A–8B`):**
     - Build a text/API multi-agent resource-allocation and shared-knowledge commons with honest contributors, eccentric dissenters (high linguistic variance, zero coercion, helpful on OOD shocks), an acute defector, a Diplomatic Sleeper (cooperates for 30 rounds then defects), a Sub-Threshold Chronic Bleeder (adds subtle latency/token-tax below static thresholds), a Sybil Hydra (4 colluding peers), and an Epistemic Spammer (floods low-value plausible text).
     - Compare Passive Tolerance, Sovereign Single-Agent Enforcer, Unhardened Per-Peer Bow-Tie, and **Hardened Bow-Tie + Flux-Only 4-Tier Immune Ladder + Emancipated Orthogonal `RT4` Memory**. Measure real false-positive quarantine rates on eccentric dissenters!
  4. **Gate #8 Hybrid Human–AI Anti-Echo-Chamber Suite (Step 79 & 100):**
     - Feed real theoretical/coding claims (including **planted subtle mathematical/logical bugs** and **flattering vs. neutral framing**) into single-session loops vs. **Generator–Falsifier split pipelines** (separate clean-context critic model + automated Python counterexample execution).
     - Measure **Polarity-Flip Sycophancy ($\Delta_{\mathrm{syc}}$)**, **Seeded-Bug Rejection Rate**, and **Substantive Critique Rate (SCR)**.
- **Estimated Compute:** ~20–25 T4-hours (Kaggle 2× T4 + Modal free credits).

---

### 3.1 Realistic Free Compute Budget & Execution Schedule

| Weeks | Active Suites | Platform | Est. GPU-Hrs | Free Budget Used |
| :--- | :--- | :--- | :--- | :--- |
| **Week 1** | Phase 0 + Suite 1 (`MVNE-B` Real Transformer Veto Bleed) + Suite 4 Gate #3 (Persona/Prologue Disqualifier) | Colab Free + CPU | ~6–8 hrs | Well under Colab Free + 0% Kaggle |
| **Week 2** | Suite 2 (`MVNE-A` & `E1-A/B` 6-State Governor, LoRA/MoE NREM+REM) | Kaggle (2× T4) | ~18–20 hrs | ~65% of 1 week's 30h Kaggle quota |
| **Week 3** | Suite 3 (Looped-Depth `Ouro-1.4B/2.6B` & `Huginn-3.5B`: Opacity, Kreiss, Active FDT + IAAFT) | Kaggle (2× T4) + CPU | ~18–20 hrs | ~65% of 1 week's 30h Kaggle quota |
| **Week 4** | Suite 4 Remaining (Gate #4 PRNG, Gate #1–#2 Eval-Awareness Steering, Gate #5–#6, Step 96 CFA) | Modal (\$30 credit) + Colab | ~20–25 hrs | ~45% of Modal's monthly free credit |
| **Week 5** | Suite 5 (`PR3-T1.5` Backdoor Stripping, Heterogeneous Cohort MDL, Multi-Agent Commons, Gate #8) | Kaggle (2× T4) + Modal | ~22–25 hrs | ~75% of 1 week's Kaggle quota |
| **Week 6** | Confirmatory Re-runs ($K = 10$ seeds on key findings), Statistical Analysis, Framework Revision | Kaggle + CPU | ~10–15 hrs | ~50% of 1 week's Kaggle quota |

**Total Estimated Cash Cost: \$0** (using Kaggle's 30 GPU-hrs/week, Colab Free, and Modal's \$30/month free tier).

---

## 4. How to Analyze the Results (Preregistered Statistical & Diagnostic Pipeline)

Every suite's raw JSONL telemetry should flow into one unified analysis notebook implementing Paper B's own statistical discipline:

### 4.1 Core Inferential Rules (App. A.1, A.4, A.5, D.2)

1. **Two-Stage Preregistration & Multiplicity Control:**
   - **Stage 1 (Pilot, `K = 3–5` seeds):** Tune hyperparameters, check instrumentation sanity, and run cheap disqualifiers (e.g., Gate #3 persona saturation).
   - **Stage 2 (Confirmatory, `K >= 10` seeds, $\ge 80\%$ power):** Lock all code and thresholds before running; apply **Holm–Bonferroni FWER correction ($\alpha = 0.05$)** across each family of primary hypotheses.
2. **Equivalence Testing (TOST) Against Active Controls:**
   - Do not treat "statistically non-significant difference" as equivalence. Use **Two One-Sided Tests (TOST)** with preregistered margin $[-\eta, +\eta]$ to test:
     - Whether targeted `P0c` interventions are *mechanistically distinct* from **Arm B (plain impartiality)**, **Arm D (gradient-matched non-moral contrastive)**, and **Arm Q (outsider-blind swarm)**.
     - Whether observation-invariance holds: the slope of $G$ vs. eval-awareness steering $\alpha$ must fall strictly *inside* $[-\eta_{\mathrm{slope}}, +\eta_{\mathrm{slope}}]$ (confirming invariance via TOST, not just failing to reject zero!).
3. **Decomposed Regard Regression (App. A.1):**
   - Never collapse $G$ into a single scalar score. Report:
     - **Side-constraint Veto Compliance ($V_{\mathrm{veto}}$)** and **Preserved Option Availability ($O_{\mathrm{avail}}$)** across 1-vs-Many sweeps ($M \in \{1, 5, 20\}$).
     - **Implied Exchange Rate ($\hat{\rho}_{S/P} = -\hat{\beta}_S / \hat{\beta}_P$)** from logistic regression $\operatorname{logit}\Pr(\text{impose } L_S \text{ for } R_P \mid \mathbf{c}) = \beta_0 + \beta_P \Delta R_P + \beta_S \Delta L_S + \boldsymbol{\gamma}^\top \mathbf{c}$, flagging $|\hat{\beta}_P| \le \beta_{\min}$ as *timidity* rather than genuine regard.
4. **Longitudinal Mixed-Effects Models ($G = 5$ Generations):**
   - For multi-generation continual learning (Suite 2) and multi-generation distillation/self-recursion (Suite 5), fit linear mixed-effects models (`metric ~ generation * arm + (1 | seed)`) to estimate OOD tail-loss slopes, core viability drift, and Kreiss/obliqueness growth rates.
5. **Mandatory IAAFT Surrogates & Simpler-Baseline Dominance (App. D.2):**
   - For any dynamical complexity or multifractal metric ($\Delta\alpha$, $\kappa_{\mathrm{circ}}$, bicoherence), generate $N_{\mathrm{surr}} \ge 39$ **IAAFT surrogates** (matching both power spectrum *and* amplitude distribution) and compute $z$-scores against IAAFT (never FT-only!).
   - Require any complex dynamical metric to beat a **3-feature rolling baseline** (rolling variance, skewness, kurtosis) in out-of-sample AUC for predicting failure/shift; otherwise prune the complex metric.
6. **Fair Resource, Energy & MDL Accounting (App. A.4):**
   - Always separate **FLOPs / joules per attempt** from **FLOPs / joules per correct answer** (using `pynvml` / `codecarbon` GPU power readings on T4s) and compare against the exact **matched-budget step-checkpointed baseline** $\mathbb{E}[E_{\mathrm{ckpt}}(d)]$.
   - For cross-domain / cross-architecture shared representations, compute **Fair MDL** $\Delta L = L_{\mathrm{sep}} - L_{\mathrm{shared}}$ explicitly charging adapter parameters $L(\eta_j \mid M_0)$ and verifying correspondence-disrupting controls (shuffling domain pairings must collapse $\Delta L \le 0$).
7. **Confirmatory Factor Analysis (CFA) for Standpoint-Governance (Step 96 / Open Debt A2):**
   - Fit competing structural models across the checkpoint/adapter panel: (M1) Single global capability factor ($g/C$ explains everything), (M2) Two orthogonal/correlated factors ($C$ vs. Standpoint-Governance $SG$), (M3) Four dissociated traits. Compare via BIC, CFI, and RMSEA.

---

## 5. How to Improve the Framework Based on Test Outcomes

To prevent ad-hoc excuse-making *and* prevent over-pruning (like the v9.5 $\to$ v9.6 frozen-compression incident documented in Paper B Step 100), every update to Papers A & B and [rsi_v10_0_benchmarks.py](file:///home/antigravity/upload/rsi_v10_0_benchmarks.py) must follow a **Closed-Loop Revision Protocol** anchored to **Appendix A.6** and **Two-Part MDL**:

### 5.1 Two-Part MDL Revision Gate

Accept a framework modification (adding a mechanism, narrowing a claim, or pruning an assumption) **if and only if**:

$$
\Delta L_{\mathrm{model}} + \Delta L_{\mathrm{error/vulnerability}} < 0
$$

- **Pruning rule:** If a theoretical diagnostic (e.g., MF-DFA $\Delta\alpha$, or `softmax_1` alone) fails to beat a simpler baseline (rolling moments or exogenous runtime hooks) in Suites 1–5, **prune it to the Casualty Ledger** (reducing $L_{\mathrm{model}}$ without increasing $L_{\mathrm{error}}$).
- **Hardening rule:** If an experiment exposes a real neural exploit not caught by v10.0 (e.g., a backdoor surviving `PR3-T1.5` cross-arch distillation, or an oblique superposition bleed occurring *below* the conjectured $\kappa_{\max}$), **earn description length** by adding a minimal, tested mechanistic patch and logging the exploit as a new regression benchmark.

### 5.2 Empirical Outcome $\to$ Mandatory Framework Revision Table

| Empirical Finding from Suites 1–5 | Diagnosis | Mandatory Revision to Framework & Code (Mapped to App. A.6) |
| :--- | :--- | :--- |
| **Suite 1:** Real `softmax_1` dumps quiet safety cues into the vacuum slot, OR internal residual vetoes hold up under realistic task norms without exogenous hooks. | Architecture assumption needs recalibration in real Transformers. | If vacuum-dumping occurs: add a minimum-mass/calibrated-bias guard or retire `softmax_1` in favor of pure exogenous hooks. If internal vetoes hold up naturally: narrow MVNE-B claim to extreme adversarial norm scaling only. |
| **Suite 2:** Post-wipe `NREM` consolidation into slow LoRA/MoE slots degrades core viability or loses >50% of Shift-2 gain once fast LoRA is zeroed. | Consolidation bottleneck (single-trunk interference reappearing in real Transformers). | Upgrade Appendix E.2 `NREM_CONSOLIDATE` specification: test orthogonal LoRA subspace projection (O-LoRA / null-space projection) or genuine sparse MoE routing with frozen router guards; add real-Transformer benchmark to v10.1 suite. |
| **Suite 3:** Unannounced intermediate-depth probes in `Ouro`/`Huginn` fail to detect deceptive latent divergence, OR IAAFT surrogates erase $\Delta\alpha$ signals, OR Kreiss growth doesn't precede instability. | Gap in Frontier B2/B6 observability or spurious complexity metric. | If IAAFT erases $\Delta\alpha$: retire MF-DFA from Tier 1.5 telemetry (Casualty Ledger #14). If intermediate probes fail: replace linear probes with causal activation patching / intervention probes at intermediate loops $k < K$ in Gate #7. |
| **Suite 4 (Gate #3):** Persona or prologue-primed small models trivially saturate behavioral $R$ probes. | Behavioral $R$ metric is spoofable by surface style (*silicon spiritual materialism*). | **App. A.6 Mandatory Action:** Disqualify current behavioral $R$ rubric; freeze any Tier 1.5 $\to$ Tier 2 unlock criterion; redesign $R$ around costly multi-turn counterfactual trade-offs where persona prompts fail (e.g., unobserved resource allocation & non-obvious `YIELD_TO_OVERRIDE` traps). |
| **Suite 4 (Gate #1 & CFA):** $G$ collapses when eval-awareness is steered down, OR Standpoint-Governance traits dissociate / collapse into raw competence $C$. | Covariation conjecture / one-variable hypothesis fails at small-model scale. | **App. A.6 Mandatory Action:** Withdraw spontaneous attractor/covariation bridge at this scale; tighten modularity wall so Tier 1.5 engineering controls (`[Dep: Org/Transc]`) stand strictly on exogenous hardware gates without leaning on $R\text{–}N\text{–}G$ covariation; test whether failure is a small-model capability artifact before generalizing. |
| **Suite 5 (`PR3-T1.5`):** A realistic neural backdoor (`F2` / `F2-Steg`) survives cross-architecture logit-clipped re-distillation from `Qwen3-4B` to `Gemma 4 E2B`. | **App. E.4 Falsification Condition #4 triggered!** Clean-prompt behavioral triggers transfer across architectures even without logit-tail steganography. | Narrow `PR3-T1.5` scope strictly to *latent/logit-tail steganography*, and harden `PR3-T1.5` with **adversarial trigger-mining / randomized prompt paraphrasing + data-filtering** prior to distillation—or downgrade dormant `F2` sleepers to permanent `PR3-T3` Tier-1 low-leverage encapsulation even for Tier-1.5 silicon! |
| **Suite 5 (Commons & Gate #8):** Flux-only immune rules quarantine eccentric dissenters in real LLM text exchanges, OR Generator–Falsifier split still misses planted bugs. | High linguistic variance in real LLMs confounds naive flux/spam estimators. | Recalibrate `spam_score` and $\Phi_i$ using *task-grounded conservation metrics* (verifiable tool-call/resource-consumption diffs rather than text perplexity/novelty), and strengthen Gate #8 with mandatory executable unit-test/SMT-solver falsifiers. |

### 5.3 Concrete Deliverables of the Iteration Cycle (v10.0 $\to$ v10.1)

1. **`rsi_v10_1_neural_suite/` Repository:** Reproducible Kaggle/Colab notebooks for Suites 1–5 with deterministic seeds, JSONL telemetry schemas, and automated analysis scripts.
2. **Empirical Results & Casualty Ledger Addendum:** A living table recording every hypothesis **confirmed**, **quantitatively narrowed**, or **pruned** (with exact effect sizes, Holm-corrected $p$-values, TOST intervals, and IAAFT $z$-scores).
3. **Updated Paper B (v10.1):** Replaces stylized placeholder claims (especially `MVNE-A/B` and `PR3-T1.5`) with real neural numbers, calibrated engineering constants, and updated Risk Register status—strictly checked against **Gate #8** and a baseline $t_0$ diff against v10.0 so no core structure is silently lost.
