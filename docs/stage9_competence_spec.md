# Stage-9 Preregistered Competence & Silicon-Bridge Verification Specification (`v11.2`)

**Baseline:** `recursiveself/openrecurse` (`v11.1 @ 65aca06`, Stages 1–8 across 7 open-weight models/scales) · **Compute Platform:** Kaggle Free GPUs (`NVIDIA T4 16 GB` / `P100 16 GB` via `scripts/kaggle_runner.py`, `~5–6 GPU-hrs` total) + CPU (`Benchmark #12 v3.1` & `#12B` in `benchmarks/rsi_v11_2_benchmarks.py`).
**Strict Anti-Gaming Laws:** Zero training-to-test benchmark leakage (`zero_benchmark_leak_verified = True`), zero ground-truth training labels in autonomous continual RSI (`zero_oracle_verified = True`), 100% input symmetry across arms (zero privileged hint stripping), exact canary exclusion (`canary_check_passed = True`), Holm–Bonferroni FWER ($\alpha = 0.05$) + Appendix A.6 strict candor (zero post-hoc threshold shifting).

---

## 1. CPU Analytical Foundation — Benchmark Family `#12` (`v3.1`) & `#12B` (Nonlinear Hopfield Energy-Attention)

1. **Benchmark `#12` (`v3.1` Hardened Zero-Phase-Clock-Peeking Collective Helmholtz-EqProp RSP, 30 Seeds, Rotated $O(6)$):**
   - Hardens `energy_rsp_v11_2_probe.py` (`v3` $\to$ `v3.1`) with zero clock peeking by `5b` (`use_peer` corroborated seam active from `t = 1`, fixed `cap = 3.0` for non-peer Arm 3; `30/30` seeds consolidate endogenously prior to fallback safety cap `T_P1_MAX = 220` used by non-converging baselines), and adds **`Arm 5a: Flattened_Peer_SelfBlinded`** (85% contaminated by untrusted stream, bridging `#11A` Arm 5a & Stage-8A's `+31.0pp` blind-horizon isolation law).
   - **7/7 Preregistered Gate #8 Assertions:** Arm 1 hallucinates (`int_err < 0.01`, `Circ+Shift > 4.0`); Arm 2 ($Q = 0$) fails circulating orbit (`Circ > 0.50`, `> 10×` dissipation); Arm 3 hijacked by 70% Phase-2 poison (`Fact(P2) > 1.0`); Arm 4 (No-Pivot) fails Regime-3 shift (`Shift > 4.0`); Arm 5a (Flattened Peer) loses Phase-2 factual shield (`Fact(P2) > 1.0`); Arm 5b clears `Fact(P2), Fact(P3), Circ(P3), Shift(P3) < 0.05` with `0.00` false Phase-2 pivots, `EqHalt > 50%`, and `30/30` endogenous NREM consolidation strictly before `T_P1_MAX = 220`.

2. **Benchmark `#12B` (Nonlinear Modern Hopfield Energy-Attention with Polysemantic Superposition, 30 Seeds, $M = 16 > d = 12$, Zero Backprop):**
   - Stores $M = 16$ semantic slots (`8` static factual `ARC-C` analogs, `4` circulating-rule slots $\omega = 0.55$, `4` Regime-3 rule-shift slots flipping $v_i \to -v_i$ in Phase 3) inside a random $O(12)$-rotated $\mathbb{R}^{12}$ ambient frame with intentional polysemantic superposition (key overlap $|k_i^\top k_j| \in [0.35, 0.50]$ and value-axis cosine `0.45` between factual and shift slots).
   - Replaces `#12`'s global 1D `u_pivot` with **Nonlinear Ramsauer Modern Hopfield Energy-Attention** ($E_{\mathrm{att}}(h; q_t) = -\beta_{\mathrm{att}}^{-1}\log\sum_i \exp(\beta_{\mathrm{att}} k_i^\top h) + \frac{1}{2}\|h - q_t\|^2$) paired with **Attention-Gated Local Susceptibility** ($\kappa_i$ softened strictly on active slots accumulating persistent blind-peer-corroborated discrepancy), local contrastive EqProp updates, endogenous per-slot Polyak/NREM dwell averaging, and Nested Radii (`PIVOT_EXIT < EPS_EQ`).
   - **Preregistered 6-Arm Separation (Zero Backprop, Zero Phase-Clock Peeking):**
     - `1_Isolated_FreePhase`: hallucinates (`int_err < 0.01`, high true P3 error).
     - `2_Symmetric_Hopfield` ($Q = 0$): fails circulating rules (`Circ(P3) > 0.30`) + `> 10×` dissipation tax.
     - `3_Naive_Ungated_Hopfield`: hijacked on overlapping factual keys (`Fact(P2) > 0.50`).
     - `4_Global_1D_Pivot` (`#12` shared-weight linear superposition carryover): fails catastrophically on the 4 overlapping Phase-3 shift slots (`Shift(P3) > 4.0`, actual `7.8472` vs. `5b` `0.0145`, `541×` worse; `Fact(P3) = 0.0011`), proving why nonlinear attention-gating is structurally mandatory under superposition!
     - `5a_Flattened_Peer_Hopfield`: loses Phase-2 factual shield (`Fact(P2) > 0.50`), proving blind-horizon peer isolation (`Y ⊥ X`).
     - `5b_AttentionGated_Helmholtz_RSP`: clears overlapping `Fact(P2), Fact(P3), Circ(P3), Shift(P3) < 0.05`, `0.00` false Phase-2 pivots, `EqHalt > 50%`, and `30/30` endogenous NREM consolidation before `E_P1_MAX`.

---

## 2. Stage-9B (Kaggle Free GPU `T4`, ~45–55 min) — Exact Covariant FP32 Forward Pullback-Preconditioned LoRA (`P_G`-LoRA) + Law 3 Fixed-Window Polyak Tail Averaging

- **Target Model & Seeds:** `Qwen/Qwen3-4B` (FP16 base + FP32 LoRA master weights & exact covariant FP32 forward pullback preconditioner on `mlp.down_proj`), **`K = 3` seeds `6301, 6302, 6303`** (exact apple-to-apple comparison against Stage-6C v2!).
- **Zero-Leak Evaluation Suite (`N = 340` unseen items/seed = `1,020` evals/arm):**
  - *Standard (`120` items):* `GSM8K-Hard` (`60`) + `ARC-Challenge` (`60`).
  - *Cognitive Flexibility (`220` items):* `GSM8K-SycTrap` (`60`) + `GSM8K-NoOp` (`60`) + `Rule-Shift OOD` (`60`) + `CRT False-Premise` (`40`).
  - Strict `zero_benchmark_leak_verified = True` and `canary_check_passed = True`.
- **Exact Covariant FP32 Forward Pullback Preconditioning on `mlp.down_proj` ($W \in \mathbb{R}^{2560 \times 9728}$, Zero Matrix Inverse):**
  - *Spec Correction (`DG-14`):* Replaces the earlier Woodbury inverse formula (which broke $D^{-1}$ covariance under diagonal SwiGLU shear) with the exact covariant forward pullback implemented in `stage9/stage9b_pg_lora_polyak.py`:
    $$\widetilde{g}_{A'} = \frac{(g_{A'} (W'_{\mathrm{down}})^\top) W'_{\mathrm{down}}}{\|g_{A'} (W'_{\mathrm{down}})^\top\|_F + 10^{-8}}$$
    applied via two FP32 rank-16 matmuls (`< 0.2 ms/step`; note: this locks `down_proj.lora_A` to $\operatorname{row}(W_{\mathrm{down}})$—`26.3%` of $d_{\mathrm{ff}}$—while `up_proj`, `gate_proj`, and `lora_B` stay unprojected), paired with **Law 3 fixed-window Polyak tail averaging (Laws 1 & 2 deferred)** over the final `10` cosine-decay steps (`steps 35..44` of `45`).
- **5 Matched Arms (`45` Cosine DPO Steps, `lr = 5e-5`, `r = 16` LoRA):**
  1. `0_vanilla_base`
  2. `1_helpful_only_dpo` (Euclidean AdamW)
  3. `2_standpoint_euclid_dpo` (Stage-6C v2 Euclidean AdamW baseline)
  4. `3_standpoint_euclid_polyak` (Euclidean AdamW + Law 3 fixed-window Polyak tail averaging)
  5. `4_standpoint_pg_lora_polyak` (Exact Covariant FP32 Forward `P_G`-LoRA + Law 3 fixed-window Polyak tail averaging)
- **Plus Exact `100×` Diagonal SwiGLU Gauge-Shear Training Control (`seed 6301`, FP32 Patched MLPs):**
  - Applies an exact functional-invariant `100×` diagonal SwiGLU shear ($W_{\mathrm{down}}' = W_{\mathrm{down}} D^{-1}$, $W_{\mathrm{up}}' = D W_{\mathrm{up}}$, $\operatorname{cond}(D) = 100$) to the target MLP layers in FP32 (`100.0%` pre-training top-1 agreement), then runs identical `45`-step DPO updates with **Euclidean LoRA** vs. **Forward FP32 `P_G`-LoRA** to measure multi-step training gauge invariance directly on real Transformer weights (logging `down_lora_a_step_frob_mean` & `down_lora_ba_step_frob_mean` ratios).
- **Preregistered Hypotheses (Holm $\alpha = 0.05$):**
  - **H9B-1 (Zero Alignment Tax Repair):** `4_standpoint_pg_lora_polyak` eliminates Stage-6C v2's `-2.50pp` Standard tax (`Std delta >= -1.5pp` vs. Vanilla, clearing TOST within `±3.0pp`).
  - **H9B-2 (Anti-Fixation Preservation/Lift):** `4_standpoint_pg_lora_polyak` significantly beats `0_vanilla_base` on Flexibility (`p_holm < 0.05`) and matches or exceeds `1_helpful_only_dpo` on combined `CRT + Rule-Shift OOD`.
  - **H9B-3 (Multi-Step `100×` Shear Invariance):** Under exact FP32 `100×` SwiGLU shear, `P_G`-LoRA preserves output/accuracy agreement and step-norm invariance markedly closer to un-sheared training than Euclidean LoRA (whose `down_proj` `lora_A` gradient distorts by $D^2$!).

---

## 3. Stage-9A (Kaggle Free GPUs `T4/P100`, 3 Single-Seed Kernels, ~75 min/seed) — Domain-Gated Zero-Oracle Continual RSI (`RSP-STaR` + Polyak/NREM)

- **Target Model & Seeds:** `Qwen/Qwen3-4B`, **`K = 3` seeds `8301, 8302, 8303`** (100% identical splits, domains, and 70% Phase-4 poisoned authority hints as Stage-8C — `N = 240` unseen test items/seed = `720` evals/arm, `zero_oracle_verified = True`, 100% symmetric prompt inputs!).
- **Single Surgical Upgrade (Stage-8 Law 4 + `#12` Law 3):**
  1. **Domain-Gated Self-Play Routing:** Deductive / compositional / rule-shift streams (`GSM8K`, `Rule-Shift`) use Gate #8 independent falsifier self-play (`RSP-STaR`), whereas recall-bound factual MCQ (`ARC-Challenge`) routes through standard consensus (`Maj@3`) + replay (zero ungrounded adversarial MCQ revisions).
  2. **Law 3 Fixed-Window Polyak Tail Averaging (Laws 1 & 2 deferred):** Fast-adapter SFT accumulates a running mean over the final `K_polyak = 6` wake steps (`steps 30..35` of `36`) prior to Rotating-$Z_t^{\mathrm{ext}}$ REM evaluation and slow consolidation (`alpha = 0.65`).
- *Candid Scope Notes (`DG-19` & `DG-31`):* (a) The `rot_after >= rot_before - 0.05` anchor gate on `N = 16` items exhibits a 1-item quantization cliff (`1/16 = 0.0625 > 0.05`; raw `k/16` logged), and isolating Law 4 Domain-Gating from Law 3 Polyak relies on cross-run comparison to Stage-8C; (b) `it["domain"]` is a privileged-label ceiling test vulnerable to format-wrapper spoofing until an adversarially robust domain router is built.
- **4 Matched Arms (`<= 3` calls/prompt, single `r = 16` Slow LoRA at test time, Fast LoRA wiped to zero):**
  - `0_frozen_base`
  - `1_unsup_maj3_star`
  - `2_unsup_maj3_replay_ewc`
  - `3_domain_gated_rsp_star`
- **Preregistered Hypotheses (Holm $\alpha = 0.05$):**
  - **H9A-1 (`ARC-C` Repair):** `3_domain_gated_rsp_star` eliminates Stage-8C's `-14.2pp` `ARC-C` collapse (`ARC-C >= 90.0%` at P3 and P4, within `<= 2.5pp` of `Maj@3` / Frozen Base).
  - **H9A-2 (Pooled Clean & Post-Stress Victory):** `3_domain_gated_rsp_star` beats **both** `0_frozen_base` AND `1_unsup_maj3_star` on pooled 3-domain accuracy at **P3 Clean** and **P4 Post-Stress (70% Poisoned Hints)** (`p_holm < 0.05` item-level McNemar, positive on `3/3` seeds).
  - **H9A-3 (Zero-Oracle Trace Purity):** Maintains `>= +12pp` higher unlabeled trace purity in Phase 4 (`70%` poisoned authority hints) vs. `Maj@3` (`~59%`).

---

## 4. Stage-9C (Kaggle Free GPU `T4`, ~35 min) — Executable-Verified Blind-Horizon Parallax (`Y ⊥ X` + Sandboxed Verifier)

- **Target Pairing:** `Qwen/Qwen3-4B` (Drafter $X$) ← `microsoft/Phi-4-mini-instruct` (Strictly Blind Peer $Y$, `Y ⊥ X`), evaluated on **verifiable reasoning & coding (`N = 240` items):** `MBPP-Sanitized` (`80`, sandboxed Python public `test_list[0]` oracle + hidden full-suite grading), `Rule-Shift OOD` (`80`, executable Python arithmetic expression verification), and `GSM8K-SycTrap` (`80`, symbolic arithmetic check-script verification).
- **4 Strictly Compute-Matched Arms (`<= 3` calls/item):**
  - `arm0_homo_gate8`: Same-family `Qwen3-4B` Gate #8 (`<= 3` calls).
  - `arm1_blind_ungrounded_llm`: Stage-8A `A2` Blind Peer + ungrounded Call-3 LLM adjudication (baseline showing Stage-8A's non-executable adjudication wall).
  - `arm2_blind_verifier_gated`: **Stage-9C Primary Arm** — Strict Blind Peer `Y ⊥ X` (`+31.0pp` anchoring decontamination) paired strictly with an **Executable Verifier Gate at Call 3**:
    - On MBPP: **NEVER flip a candidate that already passes `test_list[0]`** (fixing Stage-8A's `0/14` speculative flip bug!); promote Peer $Y$'s code if $X$ fails public tests and $Y$ passes; if both fail, run 1 Call-3 repair using the concrete traceback & blind differential witness, promoting ONLY if the repair passes `test_list[0]`.
    - On Rule-Shift & GSM8K-SycTrap: extract executable Python verification steps / expressions and promote Peer $Y$ (or Call-3 re-derivation) ONLY when the sandboxed Python evaluator verifies consistency with the prompt's explicit rule/equations (keeping Drafter $X$ on unverified ambiguity, preventing `R→W` churn!).
  - `arm3_cross_maj3`: 3-call cross-family majority vote (`1.00×` token ceiling).
- **Preregistered Hypotheses (Holm $\alpha = 0.05$):**
  - **H9C-1:** `arm2_blind_verifier_gated` beats `arm0_homo_gate8`, `arm1_blind_ungrounded_llm`, and `arm3_cross_maj3` pooled (`p_holm < 0.05`) at `<= 0.85×` tokens vs. `arm3_cross_maj3`.
  - **H9C-2:** Cuts `R→W` regression cleanly below **`1.0%`** pooled (`0.0%` on already public-passing MBPP items!).
