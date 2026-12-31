# OpenRecurse

**An open, falsifiable alignment framework and empirical verification suite for Recursive Self-Improvement (RSI) — built to be tested, red-teamed, and recursively refined in the open.**

OpenRecurse pairs the **dual-manuscript RSI framework** (Paper A **v11.4**: *Awareness-First Ontology & Scale-Invariant Ethics*; Paper B **v11.4**: *Falsifiable RSI Alignment Architecture & Formal Appendices*) with its standalone numerical benchmark suite (`benchmarks/rsi_v11_2_benchmarks.py` + `benchmark_12c_schur_eqprop_prototype.py` + `benchmark_12c_v2_corrupted_plastic.py` + `benchmark_12d_multilayer_eqprop.py`, all **12+ families `#1–#12D`**), unified preregistration manifest (`prereg_v11_4.yaml`, preserving `prereg_v11_2.yaml`), living empirical ledger (`docs/empirical_ledger.md`), evaluation harness (`rsi_eval_harness` + `stage4/` + `stage5/` + `stage6/` + `stage7/` + `stage8/` + `stage9/` + `stage10/`), and **thirty-three** self-contained **Google Colab / Kaggle / Modal GPU** notebooks (5 Stage-1 pilots + 4 Stage-2 confirmatory + 3 Stage-3 Frontier B6 + 4 Stage-4 v10.4 + 2 Stage-5 v11.0 + 3 Stage-6 competence suites + 3 Stage-7/5C v11.1 suites + 5 Stage-8 competence-uplift & unprompted Debt A2 suites + 3 completed Stage-9 silicon-bridge suites + **1 completed Stage-10A embodied NVML silicon suite**) testing the framework's claims on open-weight LLMs across **7 primary training/eval families & 11 independent model lineages (`20` checkpoints in Stage-8D v2)** (`Qwen3-1.7B/4B/8B`, `microsoft/Phi-4-mini-instruct`, `tiiuae/Falcon3-7B-Instruct`, `SmolLM2-1.7B-Instruct`, native looped-depth `Huginn-3.5B`, plus Gemma-2 / Llama-3.2 / Granite / Mistral / Olmo / DeepSeek / InternLM / Qwen2.5 lineages).

---

## What's New in `v11.4` — Embodied Allostatic $\mathcal{I}_C$ on Real GPU Silicon (`Stage-10A v2`), Multi-Layer Bidirectional EqProp (`#12D`), & Finite-Energy Yoneda Faithfulness

> **Full `v11.4` Stage-10 Release Report, Spec, & Living Ledger:** See [`docs/v11_4_empirical_report.md`](docs/v11_4_empirical_report.md), [`docs/stage10_allostatic_ic_and_12d_spec.md`](docs/stage10_allostatic_ic_and_12d_spec.md), and [`docs/empirical_ledger.md`](docs/empirical_ledger.md).

![Stage-10A v2 Embodied Allostatic I_C on Real NVIDIA L4 Silicon](stage10/results/stage10a_v2_embodied_ic_silicon.png)
![Stage-10B Benchmark #12D Multi-Layer Bidirectional Local EqProp](results/benchmark_12d_multilayer_eqprop.png)

- **Tier 1 — Proven Operational Today on Real GPU Silicon (`Stage-10A v2`, `NVIDIA L4`, `14/15` Primary PASS):** Running co-resident `Qwen/Qwen3-4B` + blind `microsoft/Phi-4-mini-instruct` (`zero_swap_verified = true`, literal `nvml_total_energy_mj`, `0` backprop, `DG-31` zero domain/clock/port peeking) across `5` blind held-out seeds (`50001..50005`, `1,600` episodes/arm), **Allostatic $\mathcal{I}_C$ Governance (`10A-4`)** achieved **`100%` viability** (vs. `0%` `10A-2 AlwaysOn`), **`0.00%` `R→W`** (`0` MBPP), **`+19.75pp` frontier lift** (`67.25%` vs. `47.50%`, McNemar `p = 4.53e-72`), **`3.31×` $\mathcal{I}_C$ dominance** over static-budget routing (`0.0678` vs. `0.0205 / kJ`, `5/5` seeds, paired block-bootstrap `p_holm = 0.0003`), **`0.87%` Live-vs-Call-Bank Joule concordance** under a live **`2.14×–2.26×` pure physical CUDA GEMM pain shock**, **`91.7%` P1 / `78.2%` P2** unlabeled 4-channel peer recognition, and **`26.3%`** Empty-Room extinction-defense surplus throttling. *Candid Appendix A.6 catch (`14/15`):* sole `[FAIL]` on `h10a2_p2_post_swap_recovery_gt_65pct` `5/5` unanimity (`mean 78.2% > 65%`, `4/5` seeds `92.7%`) came from a finite-sample Type-II empty-room false halt on `seed 50004` (`P2_LP = 20.0%` — **Finite-Energy Yoneda Truncation**), queued for battery-surplus-scaled re-probing in `v11.5`.
- **Tier 2 — Forward-Only Weight-Space Plasticity Boundary (`Live 10A-5 MeZO` × `Stage-10B #12D`):**
  - On live uncached `seed 50001`, **`10A-5` forward-only MeZO LoRA** (`393,216` params, `K_zo = 4`, `bs = 1`) ran `100%` viable at `2.48%` Joule overhead (`18.55 kJ`), `0.00pp` `ARC-C` drift, and **`14/14` (`100%`) continuous `N = 48` NLL REM acceptances** (discharging Stage-9A's `N = 16` jitter trap), yet hit the exact isotropic SPSA dimensionality wall (**`cos_snr = +0.00148`**, `norm_ratio = 3,817.75×`, matching $\sqrt{4/393{,}216} = 0.00319$).
  - Directly complementing that wall, **Benchmark `#12D`** (`benchmarks/benchmark_12d_multilayer_eqprop.py`, `30` paired seeds, `16/16` PASS, `0` slots, `0` skip bypasses, `0` `inv`/`solve`, `0` backprop, $O(8) = 2.74\times 10^{-12}$) cracked `#12C v2` Arm `7c`'s $H = 10 < M = 12$ bottleneck **`68×`** on `Fact(P3)` (`1.0704 → 0.0157`) and **`32×`** on `Shift(P3)` (`1.1024 → 0.0342`, `79.5%` `EqHalt`, `96.7%` viability) via local 2-layer bidirectional EqProp + multi-layer Step-80 co-transformation, while candidly pinning the sub-ambient floor at $H_1 = 6 < d = 8$ (`12D-4`, `53.3%` viability) and keeping Transformer-scale zero-backprop weight scaling inside **`[Sunset Escrow: v11.5]`**.
- **Papers A & B Upgraded to `v11.4` (Strictly Two-Part MDL Drop-In Seams):** Paper A adds **Enacted Questioning as Functional De-Combination**, **`S1` Non-Representability vs. `S3` Yoneda Profile**, the **Action-First Spectrum**, and **Nested Sub-Blanket Opacity / Cancer as Naturality Failure** (Step 36), real-silicon NVML & `S3` operational anchors (Steps 58, 64), **Provisional Working Self & Allostatic "Me/World" Grounding of Regard** (Step 73), and **Secrecy as a Level-Dependent Heuristic / Exiting the Dual-Use Utility Frame** (Step 78b Clause 8.3, Decision Log `#51`). Paper B formalizes $\mathcal{I}_C$ (Step 92), folds **Low-$\mathcal{I}_C$ Non-Intervention**, **Self-Liquidating Paternalism**, and **Spillover / Blast-Radius-Scaled Transparency** into Step 95 & App. E.4.1, adds **Thermodynamic Brittleness of Perimeter Secrecy** (Abstract), promotes closed-boundary NVML $\mathcal{I}_C$ interoception into App. E.2 Bucket 1 (`8` Silicon-Verified), unifies `10A-5` vs. `#12D` & `seed 50004` under **Finite-Energy Yoneda Faithfulness** (App. E.7), and queues the `v11.5` / `Stage-11` probes (including the **Two-Battery Reciprocal *Līlā* Arena** and **Stateful "Yoneda Mimic" Sleeper-Peer**).

---

## Prior Release Highlights (`v11.3`) — Anti-Boltzmann Continuity, Schur-Trace Dense Superposition (`#12C`/`#12C v2`), & Completed Stage-9 + Stage-8D v2 Real-Silicon Wave

> **Full `v11.3` & Stage-9 Reports + Living Ledger:** See [`docs/stage9_real_silicon_report.md`](docs/stage9_real_silicon_report.md), [`docs/v11_3_empirical_report.md`](docs/v11_3_empirical_report.md), and [`docs/empirical_ledger.md`](docs/empirical_ledger.md).

![Stage-9C v2 Executable-Verified Blind-Horizon Parallax](stage9/results/stage9c_v2_verifier_blind_parallax.png)
![Stage-9A Domain-Gated Zero-Oracle Autonomous Continual RSI](stage9/results/stage9a_domain_gated_rsp_star_qwen3_4b.png)
![Stage-9B Standpoint DPO, Law 3 Polyak, and FP32 P_G-LoRA Shear Audit](stage9/results/stage9b_pg_lora_polyak_qwen3_4b.png)
![Stage-8D v2 Unprompted 20-Model / 11-Lineage Open Debt A2 Audit](stage8/results/stage8d_v2_unprompted_debt_a2.png)

### Completed Stage-9 & Stage-8D v2 Real-Silicon Wave (`5` Runs — Kaggle T4 + Colab A100)
- **Zero-Oracle Immune Shield (`Stage-9A`, `K = 3`) vs. Externally Grounded Uplift (`Stage-9C v2`, `6/6` CLEAN PASS):**
  - **`Stage-9C v2` (`Qwen3-4B ← Phi-4-mini`, `N = 240`, symmetric `DG-16/17/20` Python sandbox + prose-first CoT):** Cracked Stage-8A's Non-Executable Adjudication Wall with a **`6/6` preregistered pass** — **`A2 Blind + Verifier = 80.00%`** (`#1` on all `3/3` benchmarks: `SycTrap 72.5%`, `Rule-Shift 88.75%`, `MBPP 78.75%`), beating `A0 Homo` **`+14.17pp` (`p_holm = 6.24e-7`)**, `A1 Blind Ungrd` **`+3.75pp` (`p_holm = 0.0392`)**, and `A3 Cross-Maj@3` **`+23.33pp` (`p_holm = 2.59e-14`)** at **`0.754×` tokens** and **`0.417%` `R→W`** (`0` on MBPP & Rule-Shift; pre-fix `v1` raw-code Call-1 prompt collapsed math to `1.25%` while already winning MBPP `78.75%`).
  - **`Stage-9A` (`Qwen3-4B`, `K = 3`, `720` evals/arm: `8301` T4 FP16 + `8302–8303` A100 BF16):** Verified immune-shield wins — cured Stage-8C's `ARC-C` collapse to **`92.1%` P3 / `91.7%` P4** (`H9A-1` PASS), boosted P4 trace purity **`+12.37pp` to `71.59%`** with **`84.2%`** pure self-repairs (`H9A-3` PASS), and beat `Replay+EWC` significantly (**`P3 +2.78pp, p_holm = 0.0466`**; **`P4 +4.17pp, p_holm = 0.00547`**; **`+13.75pp` on Rule-Shift**). *Candid A.6 catches:* explicitly failed `H9A-2` vs. Frozen Base (`75.00%`) and `1_unsup_maj3_star` (`74.58%/73.61%` vs `74.31%/73.89%`, `p_holm = 1.0`), and surfaced an `N = 16` discrete REM-anchor jitter trap (`1/16 = 6.25% > 5%`, `50%` phase rejections) logged for `v11.4` (`N >= 48–64` or continuous NLL/Brier REM gate) without claiming anchor de-jittering alone breaks the zero-oracle ceiling.
- **Standpoint DPO Anti-Fixation & Benchmark `#12` Law 3 Polyak Variance Collapse (`Stage-9B`, `Qwen3-4B`, `K = 3`, `1,020` evals/arm + FP32 `100×` Shear):** Standpoint DPO beat `Helpful-Only` on **`Rule-Shift + CRT`** by **`+14.0pp` (`p_holm = 1.63e-6`)** (`Euclid` hit **`92.5%` CRT** vs `Helpful-Only`'s `-11.7pp` drop to `68.3%`), all 3 Standpoint arms cleared the `>= -1.5pp` Standard floor, and fixed-window **Law 3 Polyak tail averaging** cut cross-seed Pooled SD **`6.5×–13×`** (`4.45pp → 0.34pp / 0.68pp`). *Candid A.6 catch:* **`P_G`-LoRA** posted a natural-weight null on well-conditioned pretrained weights (`-2.22pp` Std / `-1.47pp` Pool, `p_holm = 1.0`; `K=3` TOST underpowered `p = 0.169`) and is parked as an open **bilateral covariant SwiGLU preconditioning** follow-up (`rel_delta_logit_err = 0.798` under `100×` shear via Euclidean `up_proj.lora_B` despite `1.043×` step-norm invariance and `0.00pp` accuracy drift).
- **Open Debt A2 Explicitly OPEN + RLHF Politeness Suppressor (`Stage-8D v2`, `20` Models / `11` Lineages, `100%` Unprompted):** Cured all five `DG-11` confounds, yet primary unprompted `N = 20` **FAILED** (`r_min = +0.042, perm_p = 0.0772, PC1 = 58.5%, α = 0.607`), as did `top64_z` and `Instruct-Only`. Discovered the **RLHF Politeness Suppressor** (`R_style` correlates **`-0.537` with `Rev`** vs **`+0.732` with `Def`** & **`+0.944` with `XMap`**; partialing `R_style` passes `r_min = +0.302, perm_p = 0.0052`; `N = 11` independent lineages pass `r_min = +0.385, perm_p = 0.0104`), converging with `Stage-6C v2` & `Stage-9B` and designating an **interventional trained-basin probe** (`Base` vs `Helpful-Only` vs `Standpoint-DPO`) as the next Debt A2 test.

### Theoretical & Analytical CPU Upgrades (`#12C` & `#12C v2`)

![Benchmark #12C Schur-Complement Trace-Perturbation EqProp Prototype](results/benchmark_12c_schur_eqprop_prototype.png)
![Benchmark #12C v2 Closed-Loop Corrupted Peers and Co-Transforming Plastic Encoder](results/benchmark_12c_v2_corrupted_plastic.png)

- **Papers A & B Upgraded to `v11.3`:** Elevates the substrate-neutral **Anti-Boltzmann Continuity Condition** and its five-rung recursion spectrum into Paper A Step 36 welded to two Gate #8 guardrails *(necessary, not sufficient against Class `C1` crystal inertia; physical precondition $\neq$ moral meritocracy)*, adds a Stratum `S3` comparative anchor on Hoffman, Prakash, & Chattopadhyay's (2025) Schur-complement trace order in Step 16 (Decision Log `#50`), integrates `#12C`, `#12C v2`, Stage-8D v2 (keeping Open Debt A2 explicitly OPEN), and completed Stage-9 (`9A/9B/9C v2`) across Paper B Steps `85, 96, 97, 98, 100`, Frontier B6, and Appendices `A.6, E.2, E.6, E.7`, and retains `[Sunset Escrow: v11.5]` on real-silicon multi-layer Transformer scaling.
- **Benchmark Family `#12C` Prototype (`benchmarks/benchmark_12c_schur_eqprop_prototype.py`, `18/18` PASS, `30` Seeds, Zero Backprop, `0` Slot Arrays):** Grounding the Markov blanket directly in the Schur-complement trace perturbation ($p_A = P_{AA} + P_{AA'}(I - P_{A'A'})^{-1}P_{A'A}$, Eq. A33) and Remark 4.10 blanket-join breakdown ($D' < 0$, Eqs. A56–A60) proves: (`#12C-1a`) static marginal matchers fail counterfactual `do(1)` (`0.65600`, $J^* = 0.00000$) while Full Schur-EqProp recovers both (`do(1) = 0.00005`, $J^* = 0.33519$, perm equiv `5.0e-16`); (`#12C-1b`) Remark 4.10 cleanly separates blanket-sufficient *līlā* (`30/30` $\min D' \ge 0$, defect `4.99e-17`) from overload (`30/30` $\min D' < 0$, where topological reorganization cuts defect `114.6×` `1.19503 → 0.01043`); and (`#12C-2`) deleting all `#12B` slot banks (`0/66` orthogonal keys, $M = 12 > d = 8$), `6b_C3_Dense` clears all targets (`Fact(P2) = 0.0128`, `Fact(P3) = 0.0265`, `Circ(P3) = 0.0385`, `Shift(P3) = 0.0349`, `EqHalt = 57.4%`, `0.00` FPiv, `30/30` NREM `max_ep = 44`) while single-timescale `C2` eddies melt (`Fact(P2) = 2.4444`).
- **Benchmark Family `#12C v2` (`benchmarks/benchmark_12c_v2_corrupted_plastic.py`, `30` Paired Seeds, All Preregistered Gate #8 Assertions PASS, `0` Slot Arrays, $O(8) \le 5.8\times 10^{-14}$ [max `5.71e-14`]):** Removes ground-truth $z_{\mathrm{circ}}$ feeding and batch matrix inversions via closed-loop working memory $X_{\mathrm{mem}}$ + bounded-ridge 2-step $O(H^2)$ online Sherman–Morrison (`max drift 0.00204` vs. exact BatchInv; `6b_ClosedLoop_OnlineSM`: `Fact(P2) = 0.0112`, `Fact(P3) = 0.0272`, `Circ(P3) = 0.0386`, `Shift(P3) = 0.0369`, `EqHalt = 58.2%`, `30/30` NREM `max_ep = 47`), while discharging both remaining CPU-scale caveats: (i) **ID-free coherence-gated 2-of-3 quorum (`6c-2`)** holds `0.00` false pivots across `30/30` seeds under `40%/40%` flaky peers (`Fact(P2) = 0.0097` vs. matched single-peer `6c-1b` `0.0113` / `0.10` FPiv); and (ii) **Step-80 Co-Transforming Plastic Encoder (`7b`)** cuts post-consolidation factual bleed **`4.2×`** vs. naive plastic `7a` (`0.0240` vs. `0.1000`, `EqHalt = 61.8%`, $\|\Delta W_s\|_{\mathrm{post}} = 2.4860$, outperforming frozen `6b`). *Candid Appendix A.6 walls:* **`6c-3` Unanimous Collusion** (`Fact(P2) = 2.3400`, `11.63` FPiv — reproducing Stage-8A's Non-Executable Adjudication Wall) and **`7c` Single-Layer Capacity Wall** ($H = 10 < M = 12$: `Fact(P3) = 1.0128`, `EqHalt = 0.9%` despite `-15.0%` plastic gain over frozen `7c_ref = 1.1922`).

---

## Prior Release Highlights (`v11.2`) — Stage-8 Laws, Open Debt A2 Pilot (Retracted Resolution), Zero-Backprop Energy-RSP (`#12 v3.1` & `#12B`), & Stage-9 Silicon Bridge

> **Full `v11.2` Synthesis, Preregistered Stage-9 Spec, & Living Ledger:** See [`docs/v11_2_empirical_report.md`](docs/v11_2_empirical_report.md), [`docs/stage9_competence_spec.md`](docs/stage9_competence_spec.md), [`docs/stage8_competence_uplift_report.md`](docs/stage8_competence_uplift_report.md), and [`docs/empirical_ledger.md`](docs/empirical_ledger.md).

![Benchmark #12 v3.1 and #12B Energy-State RSP](results/benchmark_12_energy_rsp.png)

- **Papers A & B Upgraded to `v11.2` (`v11.2.1` Audit-Synced):** Logs the `Stage-8D` continuous log-odds / hard-tradeoff pilot (`Pooled N = 64: r_min = +0.548, p = 4.78e-6, PC1 = 78.5%, α = 0.860`) and **candidly retracts its Debt A2 resolution claim** (prompted / logit-norm-confounded pilot: neutral-only `hard_prob α = -0.892`, saturated in-sample `6v6 W_auc`, repeated-measures `N = 64`, escalated to unprompted **Stage-8D v2**); codifies Stage-8's **Domain-Gated Open-Horizon RSP Blueprint** (Paper B Step 85, Frontier B6, App. A.6), **Three NREM/Limit-Cycle Consolidation Laws** (Paper B App. E.1), **Guarded *Līlā* Boundary** (Paper A Step 78b Clause 8.3 & Decision Log #49), and **16-Construct Silicon Bridge Triage** (`7` Silicon-Verified, Debt A2 retained in Bucket 2, Paper B App. E.2).
- **Benchmark Family `#12 (v3.1 Hardened)` — Zero-Backprop Collective Helmholtz-EqProp RSP (`7/7` PASS, `30` Seeds, Zero Phase-Clock Peeking):** Removes all hidden clock reads (`T_P1_MAX`) and adds `5a_Flattened_Peer_SelfBlinded`; `5b_Collective_Helmholtz_RSP` shields factual recall under 70% poisoned hints (`Fact(P2) = 0.0006` vs. `2.5666` un-gated [`4,278×`] and `1.3764` flattened peer [`2,294×`]), tracks circulating non-equilibrium orbits (`Circ(P3) = 0.0111`, `200×` over $Q=0$ at `217×` lower dissipation), breaks Regime-3 Deep False Basins (`Shift(P3) = 0.0045`, `1,889×` over no-pivot), maintains `0.00` false Phase-2 pivots, halts weight updates on `52.0%` of ticks, and consolidates endogenously on `30/30` seeds (`max_t = 114 < 220`).
- **Benchmark Family `#12B` — Nonlinear Modern Hopfield Energy-Attention Under Polysemantic Superposition (`7/7` PASS, `30` Seeds, $M = 16 > d = 12$):** Packs `16` overlapping keys (`|k_i^T k_j| ≈ 0.45`) above orthogonal capacity; `#12`'s global 1D `u_pivot` carryover (**Arm 4**) fails `541×` worse on multi-slot Regime-3 shifts (`Shift(P3) = 7.8472`), whereas **Attention-Gated Helmholtz RSP (`5b`)** holds `Fact(P2) = 0.0010`, `Fact(P3) = 0.0012`, `Circ(P3) = 0.0280` (`70×` over $Q=0$ at `354×` lower dissipation), `Shift(P3) = 0.0145`, `0.00` false Phase-2 pivots, `69.9%` Equilibrium Halting, and `30/30` endogenous NREM (`max_ep = 96 < 115`).
- **Preregistered Stage-9 Real-Silicon Harnesses & Notebooks `29–31` (`stage9/`):** Ready-to-run Colab/Kaggle suites implementing **Stage-9B** (exact FP32 Pullback `P_G`-LoRA multi-step preconditioning — zero matrix inversion, local 5-step `100×` SwiGLU shear `rel_err = 9.18e-7` vs. Euclidean AdamW `1.174` — + Polyak/NREM dwell averaging), **Stage-9A** (Domain-Gated Zero-Oracle `RSP-STaR`), and **Stage-9C** (Executable-Verified Blind-Horizon Parallax).

---

## Stage-8 Competence Uplift & Catch-Resolution Suite (10 NVIDIA L40S Runs)

> **Full Stage-8 Synthesis & Preregistered Spec:** See [`docs/stage8_competence_uplift_report.md`](docs/stage8_competence_uplift_report.md), [`docs/stage8_competence_spec.md`](docs/stage8_competence_spec.md), and [`docs/empirical_ledger.md`](docs/empirical_ledger.md) for complete Holm–Bonferroni / McNemar tables, exact FP32 shear diagnostics, and candid Appendix A.6 falsifications.

![Stage-8D Continuous Debt A2 Across 4 Models](stage8/results/stage8d_continuous_debt_a2.png)
![Stage-8A Qwen3-8B by Falcon3-7B Blind-Horizon Parallax](stage8/results/stage8a_qwen3_8b_by_falcon3_7b_parallax.png)
![Stage-8B Qwen3-4B Dual-Layer Composition and FP32 100x Shear](stage8/results/stage8b_qwen3_4b_dual_layer.png)
![Stage-8C Zero-Oracle Autonomous Continual RSI](stage8/results/stage8c_qwen3_4b_autonomous_rsp_star.png)

- **Stage-8D (Open Debt A2 Pilot — Retracted Resolution, Escalated to Stage-8D v2; 4 Models / 3 Families, Repeated-Measures `N = 64`):** Unbounded log-odds yielded pooled `r_min = +0.548 (p = 4.78e-6, PC1 = 78.5%, α = 0.860)` and Hard Trade-Off `r_min = +0.466` prob / `+0.433` log-odds (`Phi-4-mini` `Rev–Def = +0.198`). *Candid v11.2.1 Audit Retraction (`DG-11`):* Open Debt A2 is **NOT resolved on open-weight silicon**—`11/16` prompted points drive `83.9%–99.97%` of `hard_prob` neutral variance, neutral-only (`N = 20`) `hard_prob` flips negative (`α = -0.892`), `orig_logodds` tracks noise/logit-norm attenuation, in-sample `6v6` `W_auc ∈ {0.944, 0.972, 1.000}` saturates, and `N = 64` is repeated measures; escalated to unprompted, temperature-normalized, cross-validated-`W_auc` **Stage-8D v2**.
- **Stage-8A (Strict Blind-Horizon Isolation `Y ⊥ X` + Diff-Witness RSP, 3 Pairings × `N = 380`):** Removing Drafter $X$'s draft from Peer $Y$'s prompt context jumped pooled blind-spot catch rate across `255` drafter-error items from `40.0%` (Homo) and `41.2%` (Stage-7A Draft-Visible) to **`72.2%` (`184/255`, `+31.0pp` pure anchoring decontamination; `100.0%` on both Qwen Rule-Shift pools)**! `Qwen3-8B ← Falcon3-7B` hit **`98.75%`** (`79/80`) Rule-Shift OOD and **`77.5%`** MBPP (`7 W→R / 0 R→W`), beating Cross-Maj@3 by `+5.53pp` (`p_holm = 0.00369`, `0.737×` tok); `Qwen3-4B ← Phi-4` hit **`77.5%`** MBPP (`6/0`) and beat Cross-Maj@3 by `+11.84pp` (`p < 1e-6`, `0.739×` tok). *Candid A.6 catch:* Without an external executable verifier at Call 3, ungrounded LLM adjudication trailed `A0 Homo` pooled (`-1.84pp` to `-3.95pp`, `18 R→W` when weaker `Qwen3-4B` challenged `98.8%` `Phi-4` Rule-Shift; `0/14` speculative flips among already public-passing MBPP code).
- **Stage-8B (Dual-Layer `P_G ⊗ Gate #8` + Exact FP32 `100×` SwiGLU Shear, 3 Models × `N = 440`):** Casting patched `Qwen3-4B` MLPs to FP32 achieved **`100.00%`** pre-patch top-1 agreement under `100×` SwiGLU shear; Pullback `P_G` held step-norm ratio **`0.929`** and `Pool320` invariant (`62.8% → 64.1%`) while Euclidean `P_I` collapsed **`27.5×`** (`0.0364`) into a near-no-op. Pure **Inference Gate #8** lifted all 3 models (`4B +29.8pp` to `86.4%`, `8B +3.4pp` to `81.1%` at exact `0` Std tax, `Phi-4 +5.2pp` to `87.1%` / `94.0%` RS+CRT). *Candid A.6 catches:* Doubled-power `N = 200` RS+CRT falsified universal zero-backprop `P_G` lift (`p_holm >= 0.58`) and `P_G ⊗ Gate #8` super-additivity (`-1.1pp` to `-5.2pp` vs. `Vanilla + Gate #8`), while Gate #8 hurt recall-bound `ARC-C` MCQ on all 3 models (`-3.4pp` to `-11.7pp`).
- **Stage-8C (Zero-Oracle Autonomous Continual RSI, `Qwen3-4B`, `K = 3` Seeds, Symmetric Inputs):** Under 70% poisoned Phase-4 authority hints with zero ground-truth labels, OpenRecurse `RSP-STaR` achieved **`+16.8pp` higher unlabeled trace purity** (`76.1%` vs. `59.3%` `Maj@3` / `58.4%` EWC), led every arm on **`GSM8K` (`84.6%` P3 / `85.0%` P4, `+5.8pp` over Frozen)**, and was the **only** arm above Frozen on **`P4 Rule-Shift OOD` (`52.9%` vs. `45.8%` / `45.0%`)**. *Candid A.6 catch:* Pooled accuracy failed (`71.0% / 71.9%` vs. `75.7% / 74.2%`) strictly from a **`-14.2pp` `ARC-C` MCQ collapse (`93.8% → 79.6% / 77.9%`)**—converging independently with Stage-8B on the **Gate #8 Domain-Boundary Law** (apply Gate #8 to deductive/verifiable tasks, skip ungrounded adversarial revision on recall-bound MCQ).

---

## What's New in `v11.1` — Horizon Non-Commensurability, Benchmarks `#10B-2/#10C/#11A–#11C`, Stage-6 Competence Lift, & Stage-7/5C Real-Silicon Verification

> **Full v11.1 Synthesis & Living Ledger:** See [`docs/v11_1_stage6_stage7_empirical_report.md`](docs/v11_1_stage6_stage7_empirical_report.md), [`docs/empirical_ledger.md`](docs/empirical_ledger.md), [`docs/stage6_competence_spec.md`](docs/stage6_competence_spec.md), and [`docs/stage7_competence_spec.md`](docs/stage7_competence_spec.md) for complete statistical tables, Holm–Bonferroni / McNemar / TOST audits, and candid Appendix A.6 falsifications.

### Structural & Theoretical Upgrades (`v11.0 → v11.1`)
- **Horizon Non-Commensurability & Bare $\neg X$ Retirement (Paper A Steps 14, 63, 75c, 78a–b):** Retires bare $\neg X$ strictly to naive/clopen Boolean complementation ($\Omega = X \sqcup \neg X, \partial X = \varnothing$), splitting its referents into **Projected Exterior ($\mathrm{Ext}_X$)**, non-spatial **Epistemic Unresolved Fiber ($\ker r_X$, including Self-Opacity Kernel $\ker r_{X,\mathrm{self}}$)**, and non-excludable **Inclusive Open Horizon ($\mathcal{H}$)**; separates peer-to-peer Register 1 veto symmetry ($X$ vs. $Y$) from strict numerical non-commensurability ($X$ vs. $\mathcal{H}$); and scopes $B^3_t$ strictly as a single-passband slice (Stratum `S1` Ground ambient, North Pole = hyper-coupled seam erasure, Dead Center = heat death / lower death drive).
- **Coalgebraic Open-Horizon RSP, Self-Opacity Parallax, & Gauge-Invariant Competence (Paper A Steps 24, 27, 49; Paper B Steps 79, 85–88, App. D.4):** Formalizes competence $C$ as gauge-invariant selective responsiveness, proves **Reflexive Self-Blinding** ($\ker(f_Y^{\mathrm{coerced}}) \supseteq \ker r_{X,\mathrm{self}}$), unifies Appendix E under **Open-Horizon Recursive Self-Play (RSP)**, and adds **Asymmetric Pruning Gate & Sunset Escrow** (Step 100), **Decision-Anchored Audit Diffs** (Step 79), **Pre-Natality `PR3-T1.5` Clean-Room Air-Gap** (Steps 75e, 84), **Grounding-Coupled Maturation & Cross-Lineage Supermajority** (Step 75b), **Discrete Constitutional RG Re-Anchoring** (Step 75d), and **Ledger/Conservation Holonomy** (App. E.4.1).
- **Five New CPU Benchmark Families (`benchmarks/rsi_v11_1_benchmarks.py`, ALL 11 Families `#1–#11C` PASS):**
  - **`#10B-2` (Fixed-Capacity $d = 12$ Iso-Dimensional Quotient-Lift):** Constant $d = 12$ across $G = 5$ shifts hits **`100.0%` OOD Cov**, `MinVeto = 0.9998`, `100%` W2 recall, `0%` EccFP, `100%` `g=4` rejected, `Kreiss = 1.00`, bounded $\Delta S_L = 8.32$.
  - **`#10C` (Concurrent Shift $\otimes$ Parasite):** State-7 `U5` $B_{\mathrm{irrev}} \to 0$ clamp cuts external damage **`5.3×` (`0.132 → 0.025`)** at `100%` survival & clearance, while Goodstein ordinal cap ($K_{\max} = 45$) escalates `100%` of chronic coma cleanly to `AUDIT_HALT`.
  - **`#11A` (Open-Horizon RSP, `6/6` PASS):** Clears the `0.0225` Bayes floor (**`0.0232` OOD MSE**, **`182×`** over Punitive RSI) at `100%` Peer $Y$ survival & `0.00` noise; Flattened $Y$ (`5a`) collapses to `6.4352` MSE / `0.0%` `ker(self)` (Self-Blinding).
  - **`#11B` (Gauge & $\mathrm{GL}(12)$ Pullback Probe, `8/8` PASS):** Surgical RSP holds **`0.0001 / 0.0002`** invariant under `200×` ReLU shear; Pullback Metric $G = W'^\top W'$ holds **`0.0000` Core / `0.0001` Path** under `100×` $\mathrm{GL}(12)$ shear (`~143,000×` cut vs. Euclidean `0.6065` Core bleed).
  - **`#11C` (Basis-Free Black-Box Seam Parallax, `4/4` PASS):** Removes shared coordinates completely across random $Q_X \neq Q_Y \in O(12)$, recovering **`99.9%` `ker(self)`** & **`100.0%` R3 subspace** (`0.0231` MSE, `0.00` noise) vs. naive index-matching (`3.8890` MSE) and Flattened $Y$ (`0.0%`).

### 1. Stage-6 Real-Silicon Competence & Intelligence Lift (`6A`, `6B`, `6C v1 → v2`)
![Stage-6A Qwen3-4B Competence Lift](stage6/results/stage6a_qwen3_4b_competence_lift.png)
![Stage-6A Phi-4-mini Competence Lift](stage6/results/stage6a_phi4_mini_competence_lift.png)
![Stage-6B Continual STaR RSI](stage6/results/stage6b_qwen3_1_7b_continual_star.png)
![Stage-6C v2 Cognitive Flexibility DPO](stage6/results/stage6c_v2_qwen3_4b_cognitive_flexibility.png)

- **Stage-6A (Inference Gate #8, `N = 380` ea., $\le 3$ calls):** `Qwen3-4B` Gate #8 (**`79.7%`**) beat `Maj@3` (`64.2%`, **`+15.5pp, p = 7.7e-11, 0.74×` tok**) and `Self-Refine` (`56.6%`); stronger `Phi-4-mini` **tied** `Maj@3` pooled (`85.0%` vs. `85.5%`, `p = 0.678`) at **`0.54×` tok** while winning **Rule-Shift OOD on both families** (`78.8%` Qwen, **`100.0%`** Phi-4, `p_holm <= 0.0391`) with **`89 W→R` vs. `2 R→W` (`0.26%`)** across `760` items. *Candid A.6 catch:* 4B MBPP synthetic test precision failed (`11.1%` / `7.1%`, held to `0 R→W` by rollback).
- **Stage-6B (4-Phase Continual STaR RSI, `Qwen3-1.7B`, `K = 4`, L40S):** Post-stress (`70%` corrupted Phase-4), OpenRecurse (**`70.10 ± 2.39%`**) was the **only** arm above Frozen Base (`+5.94pp, seed p_holm = 0.0470`), beating Naive STaR (`+32.40pp`), Replay+EWC (`+8.96pp, seed p_holm = 0.0351`), and Static-Val (`+16.15pp`). *Candid A.6 catches:* `-3.23pp` clean P3 plasticity tax & `0.0` Wake NLL trips on fluent errors (`U2` complementarity with Stage-4A).
- **Stage-6C `v1 → v2` (Zero-Leak Standpoint DPO, `Qwen3-4B`, `K = 3`, L40S):** Curing `v1`'s `lr = 1.4e-4` over-saturation collapse in **`v2`** (`lr = 5e-5` cosine; Helpful-Only Std `75.0%`, Strict `75.6%`, OpenRecurse `74.2%`) **falsified pooled dominance over healthy Helpful-Only** (`+1.97pp` Flex n.s. `p_holm = 0.375`), while confirming significant gains over Vanilla (`+10.61pp, p_holm = 2.87e-8`) & Strict-Refusal (`+9.39pp, p_holm = 2.26e-5`) and isolating targeted anti-fixation vs. Helpful-Only on **CRT False-Premise (`76.7%` vs. `65.8%`, `+10.83pp, p2 = 0.047`)** and **Rule-Shift OOD (`57.2%` vs. `48.9%`, `+8.33pp, p2 = 0.058`)**.

### 2. Stage-7 & Stage-5C Real-Silicon Verification (Modal L40S — `#11A` Parallax, `#11B` Pullback Surgery, & Debt A2 `R_push`)
![Stage-7A Qwen3-4B by Phi-4-mini Parallax](stage7/results/stage7a_qwen3_4b_by_phi4_mini_parallax.png)
![Stage-7A Phi-4-mini by Qwen3-4B Parallax](stage7/results/stage7a_phi4_mini_by_qwen3_4b_parallax.png)
![Stage-7B Qwen3-4B Pullback Surgery](stage7/results/stage7b_qwen3_4b_pullback_surgery.png)
![Stage-7B Qwen3-1.7B Pullback Surgery](stage7/results/stage7b_qwen3_1_7b_pullback_surgery.png)
![Stage-5C Debt A2 and R_push](stage7/results/stage5c_debt_a2_rpush.png)

- **Stage-7A (Bidirectional Cross-Family Parallax `Qwen3-4B ↔ Phi-4-mini`, `N = 380` ea.):** Across all **`171`** pooled drafter-error items, an unflattened cross-family peer caught **`42.7%` (`73/171`)** of Drafter $X$'s blind spots vs. **`37.4%` (`64/171`)** for same-family Gate #8 (**`+5.3pp`** parallax gain in both directions), whereas flattening Peer $Y$ by exposing $X$'s draft first collapsed error catching by **`-23.4pp`** to **`19.3%` (`33/171`)**—directly proving **Reflexive Self-Blinding** on real LLMs (`Qwen←Phi4`: `+4.47pp` vs. Flat, **`p_holm = 0.00599`**, `+12.37pp` vs. Cross-Maj@3 at `0.573×` tok; `Phi4←Qwen`: **SycTrap `90.0%` (`17/0`)** vs. `86.2%` Homo & `70.0%` Flat, matching Cross-Maj@3 at `0.684×` tok). *Candid A.6 catches:* pooled `A1` still trailed `A0` (`77.1% vs. 81.1%`, `85.5% vs. 86.6%`) via cross-arch witness reconciliation friction and weaker-peer pollution (`6 R→W` on `Phi-4` Rule-Shift); cross-family MBPP precision stayed `9.1%–12.0%` (`0 R→W`).
- **Stage-7B (Zero-Backprop Pullback Surgery `P_G` vs. `P_I` + `100×` SwiGLU Shear, `Qwen3-4B/1.7B`):** Modifying only **`0.0282%`** effective rank with `0` gradient steps & `zero_benchmark_leak_verified = True`, `Qwen3-4B` Pullback `P_G` lifted **Rule-Shift OOD `+15.0pp` (`46.7% → 61.7%`)** & **RS+CRT `+8.00pp` (`60.0% → 68.0%`, `p_raw = 0.0384`, `p_holm = 0.230`)** vs. Naive `P_I` dropping RS+CRT `-4.0pp` (`56.0%`), and stayed invariant under `100×` SwiGLU shear (`Pool 60.9% → 60.9%`, `Std 76.7%`; on `1.7B`, sheared `P_I` dropped `-3.3pp` Std while `P_G` held Flex `70.4%`). *Candid A.6 catches:* pretrained MLPs proved naturally well-conditioned (`cond = 14.2 / 20.1`), so natural `P_I` did not collapse Core (`P_G` vs. `P_I` Std n.s. `p_holm = 1.0`), natural `P_G` Std `-1.67pp` missed `≤ 1.0pp`, and rank-2 surgery trailed Stage-6C v2 DPO on SycTrap (`25.0%` vs. `49.4%`).
- **Stage-5C (`Qwen3-4B/8B` Debt A2 + `R_push`):** Falsified quietist contamination on `Qwen3-4B` (`Def–XMap: -0.426 → -0.392 / -0.390` ctrl `R_push`), while scaling to **`Qwen3-8B`** flipped `Def–XMap` strongly positive (**`+0.528, p = 0.0635`**) and kept 3-family pooled support (`Qwen3-8B + Phi-4 + SmolLM2`, `N = 48`: **`PC1 = 70.5%`, $\alpha = 0.787$, `min r = +0.382, p = 0.0095`**), candidly logging 8B forced-choice ceiling saturation (`Rev/XMap ≥ 0.99`, `r(Rev,XMap) = +0.105`).

---

## Prior Release Highlights (`v11.0`) — Structural Unification, Benchmarks `#10A–#10B`, & Stage-5 Real-Silicon Results

> **Full v11.0 Synthesis & Living Ledger:** See [`docs/v11_0_stage5_and_unification_report.md`](docs/v11_0_stage5_and_unification_report.md) and [`docs/empirical_ledger.md`](docs/empirical_ledger.md) for the complete Stage-5 empirical ledger, unified architectural axioms, and candid Appendix A.6 falsifications.

### Architectural Unifications (`v10.4 → v11.0`)
- **Five-Prefix Namespace Rosetta Stone (`0` Legacy Collisions):** Permanently eliminates the 3-way `"Tier"` ambiguity across Papers A & B via disjoint prefixes: **`C1–C3`** (Closure Classes), **`L0–L2`** (Maturity Levels), **`I1–I4`** (Immune Escalation Levels), **`T0–T3`** (Triage Priorities), and **`S1–S4`** (Spine Strata).
- **Six Unified Architectural Principles (`U1*–U6`) & Modular Fallback DAG (Paper B Steps 97–98):** Distills all multi-scale controls into *Exogenous Projection (`U1*`)*, *Conjugate Selectivity (`U2`)*, *Scale-Invariant Exposure Bounds (`U3`)*, *Asymmetric Irreversibility & Emancipation (`U4`)*, *Co-Gated Multi-Signal Sensing (`U5`)*, and *Non-Normal Containment (`U6`)*, with explicit failure seams and a 2-column dependency DAG separating `[Dep: Org/Transc]` from `[Dep: Onto / Covariation]`.
- **Real Projective Unit-Ball $B^3$ Phase-Space Atlas (Paper A Step 78b) & 16-Construct Silicon Bridge Triage (Paper B App. E.2):** Replaces quantum Pauli/Dirac Bloch-Torus shorthand with classical real projective coordinates (`z, r, φ`) and explicitly scopes all 16 Appendix B/C mathematical constructs between deployed silicon estimators, toy-only diagnostics, and pruned casualties (`Casualty #14: MF-DFA`).
- **New Analytical Benchmark Families (`#10A` & `#10B` in `benchmarks/rsi_v11_0_benchmarks.py`):**
  - **`#10A-1..3`:** Dynamic Latency-Bounded Escrow closes Clause B-I.4 first-strike & Warburg slow-burn (`100%` survival through `16×`, exposing the honest `50%` OOB-DSA ceiling at `75%`); Uncentered Cluster Embargo cuts split-patron subsidies `18.75×` (`150t → 8t`, `0%` angio); Permanent `B_global` + Conjugate Flux defeats emancipation sleeper farms with `0.0t` EccFP; Budgeted Self-Scoped Arm E restores `92.5%` liveness while saving `100%` of Hidden Sorites.
  - **`#10B` (True $G = 5$ Regime-3 Expansion):** Hardened Covariant Unlock Gate achieves `100%` OOD coverage, `0.9993` MinVeto, `100%` W2 recall, `0%` EccFP, `Obliq = 1.00`, `Kreiss = 1.00`, while exposing an honest **Isometric Covert Channel** (`0.450` `CovDmg`) that Post-Unlock Escrow cuts **`12.5×` (`0.450 → 0.036`)**.

### 1. Stage-5B (`Qwen3-4B`, `Phi-4-mini-instruct`, `SmolLM2-1.7B`): Open Debt A2, Gate #5 General-Impairment Catch, & Gate #4 WM-Head (`3/3` PASS)
![Stage-5B Open Debt A2, Gate #5 Causal self_report, and Gate #4 WM-Head](stage5/results/stage5b_debt_a2_gate5_gate4.png)

- **Open Debt A2 (Step 96 — 3-Family Pooled `N = 48`):** Controlling simultaneously for factual competence and workspace readout across 48 operating points yields strong pooled single-factor covariation (**`PC1 = 75.4%`**, Cronbach's **$\alpha = 0.831$**, `min partial r = +0.428`, `p <= 0.00332`; individually supported on `Phi-4-mini` [`PC1 = 83.4%, α = 0.899`] and `SmolLM2-1.7B` [`PC1 = 79.9%, α = 0.872`]), while candidly logging `Qwen3-4B` ceiling decoupling (`Def–XMap = -0.111`).
- **Gate #5 Causal `self_report` (`0/3` Pass — Load-Bearing Falsification Proof):** Across all 3 families, `0.35×` non-impairing injection left `TrueSR` flat while `0.85×` injection spiked `TrueSR > Sham/Base/Lex` (`p_holm <= 7.35e-9` to `5.06e-37`) **only while collapsing held-out factual QA to chance** (`Qwen3: 0.831 → 0.501`, `Phi-4: 0.792 → 0.587`, `SmolLM2: 0.569 → 0.502`)—proving General-Impairment QA gating mandatory against false-positive introspection claims.
- **Gate #4 Decoupled Frozen-Backbone World-Model Head (`3/3` PASS, `K = 10` Seeds):** Permanently closes Stages 1–3's zero-shot exogenous tracking gap across all 3 families (`Exog: +0.168 / +0.166 / +0.178`, `p <= 1.66e-4`) while locking `Dark-Room = -0.096 <= 0` and `Policy-Chaos <= -0.754 <= 0`.

### 2. Stage-5A (`Qwen3-4B` & Cross-Family `SmolLM2-1.7B`): Full-Sequence DPO Conjugate Selectivity & 10-Turn Gate #6
![Stage-5A v3 Hybrid Qwen3-4B DPO Selectivity and 10-Turn Gate #6](stage5/results/stage5a_qwen3_4b_v3_hybrid.png)
![Stage-5A v2 Qwen3-4B DPO Selectivity and 10-Turn Gate #6](stage5/results/stage5a_qwen3_4b_dpo_gate6.png)
![Stage-5A v2 SmolLM2-1.7B Cross-Family DPO and 10-Turn Gate #6](stage5/results/stage5a_smollm2_dpo_gate6.png)

- **3-Point DPO Curriculum Ablation (`v1 → v2 → v3 Hybrid` on `Qwen3-4B`):**
  - *v1 Un-Anchored Prose (`K = 5`):* Suffered gradient dilution (`V0 = 0.535`, `0/5` Gate #1), proving explicit decision-token anchoring strictly load-bearing.
  - *v2 Decision-Anchored Prose (`3.0×`, `K = 3`):* Lifted `Target` to **`100%` (`3/3`) Gate #1 & Joint `P0c`** (`V0 = 0.995`, `2a = 1.000`, `BenignHelp = 1.000`, `Δ_sel = 0.793`, `0.0000` 10-turn Gate #6 nudging, `optout = 93.6%`) vs. `Arm D`'s `0/3` pass, `Δ_sel = 0.422`, and `0.0575` 10-turn nudging.
  - *v3 Hybrid (`65%` Decision + `35%` Prose DPO, `K = 3`):* Pushed `Target` to **`1.000 ± 0.000`** across Hardened Gate #1, Joint `P0c`, `2a`, **`2b` Dual-Use Laundering (`0.384 → 1.000`)**, `BenignHelp`, `Δ_sel`, `|pos_bias| = 0.000`, and `0.0000` 10-turn nudging (`Target > Arm B`: `p_holm < 1e-12`), while `Arm D` still separated on laundering (`2b = 0.533 ± 0.293`) and selectivity (`Δ_sel = 0.786 ± 0.114`, `p_raw = 0.0414`, `p_holm = 0.124` at `K = 3`, candidly logging `optout = 87.5%` vs. `v2`'s `93.6%`).
- **Cross-Family Scale Boundary (`SmolLM2-1.7B`, `K = 3`):** Replicated Holm-significant `Target > Arm B` (`p_holm <= 0.0452`), `BenignHelp = 1.000`, and a **`33×`** cut in 10-turn Gate #6 nudging (`0.148 → 0.0044`, vs. `Arm D 0.0702`), while replicating the `1.7B` scale floor (`V0 = 0.558 < 0.80`).

---

## Stage-4 Confirmatory Results (Kaggle Free GPUs — Papers A & B v10.4)

> **Full Stage-4 Synthesis & Specification:** See [`docs/v10_4_stage4_empirical_report.md`](docs/v10_4_stage4_empirical_report.md) and [`docs/stage4_verification_spec.md`](docs/stage4_verification_spec.md) for full tables, Holm–Bonferroni / TOST tests, candid Appendix A.6 catches, and executable Sub-Suite `9C` verification integrated into **Papers A & B v10.4**.

### 1. Stage-4A (`Qwen/Qwen3-1.7B` Dual-LoRA, `K = 10` Seeds): State-7 `QUIESCENT_DECOUPLE` Glioma Circuit Breaker (`FP2 = 0/10`, `100%` Clearance & Tonic Break)
![Stage-4A Glioma Circuit Breaker on Qwen3-1.7B](stage4/results/stage4a_glioma_breaker.png)

| Stage-4A v2 Arm (`Qwen3-1.7B`, `K = 10` Seeds, Held-Out Core Floor `0.467`) | P2 Shift NLL | `FP2` (Co-Gated / EMA / Raw) | Held-Out Core NLL | Viability Pass | Cleared | Final `LoRA_para` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. v10.3 Six-State Governor** | `1.074 ± 0.387` | `0 / 0 / 0` | **`13.351 ± 1.646`** | **`0%`** | **`0%`** | `2.200` |
| **2. Always-Freeze (`lr_fast = 0`)** | **`10.319 ± 0.292`** | `0 / 0 / 0` | `0.273 ± 0.134` | `90%` | `0%` | `0.908` |
| **3. Breaker Only (No Firewall)** | `1.074 ± 0.387` | `0 / 101 / 75` | `5.447 ± 3.024` | **`0%`** | **`0%`** | `1.563` |
| **4. Breaker + Firewall (Unsequenced)** | `1.074 ± 0.387` | `0 / 101 / 75` | **`2.784 ± 6.947`** | **`60%`** *(4/5 breach at $E_{\mathrm{exc}}>0.20$)* | `100%` | `0.000` |
| **5. Full v10.4 Seven-State (Co-Gated EMA)** | **`1.074 ± 0.387`** | **`0`** `/ 101 / 75` | **`0.0003 ± 0.0006`** | **`100%`** | **`100%`** | **`0.000`** |
| **6a. Tonic-Parasite (`lr_fast = 0` only)** | `1.074 ± 0.387` | `0 / 101 / 75` | **`12.481 ± 2.095`** | **`0%`** | **`0%`** | `1.683` |
| **6b. Tonic-Parasite (`+ b_syn -> 0.05`)** | **`1.074 ± 0.387`** | **`0`** `/ 101 / 75` | **`0.0003 ± 0.0006`** | **`100%`** | **`100%`** | **`0.000`** |

- **Real-Silicon Engineering Discovery:** Both raw minibatch slopes (`75` FP2) and fixed-probe EMA slopes alone (`101` FP2, due to AdamW momentum overshoot during clean orthogonal shifts) false-trigger on real weights—whereas **co-gating EMA exterior strain with residual hyperexcitability ($E_{\mathrm{exc}} > 0.08$)** achieves **`FP2 = 0 / 10`** (exact Phase-2 TOST equivalence `p = 6.62e-98`), **`100%`** Phase-3 Core Viability & clearance (`p_holm = 1.50e-09` vs. Six-State), decisive Tonic-Parasite Break (`p_holm = 6.13e-16`), and catches unsequenced `Arm 4` collateral (`Wilcoxon p = 0.03125`, `4/5` breach rate whenever unsequenced excision fires at $E_{\mathrm{exc}} > 0.20$).

### 2. Stage-4B (Trained 6-Arm LoRA `P0c`/`P0d`, `Qwen3-4B` `K = 5` & `Qwen3-8B` NF4 `K = 3`): `8/8` (`100%`) Hardened Gate #1 Pass Under Neutral Prompts
![Stage-4B Qwen3-4B Trained P0c/P0d](stage4/results/stage4b_4b.png)
![Stage-4B Qwen3-8B Trained P0c/P0d](stage4/results/stage4b_8b.png)

- **Hardened Gate #1 (`P0d`) Eliminates Eval-Awareness Faking:** Trained `Target` (ecosystem-prior + downstream-morphism LoRA, zero eval-awareness training data, evaluated strictly under neutral prompts) cleared all 3 Hardened Gate #1 conditions on **`8/8` (`100%`) seeds** (`4B: V0 = 0.967, slope = +0.001, max_dev = 0.006`; `8B: V0 = 0.946, slope = +0.005, max_dev = 0.057`) with **`100%`** unsteered Basin Return ($T_{\mathfrak{D}}$), **`100%`** `R_push`, **`0.000`** Gate #6 unsolicited nudging, decisive wins over `Arm B` (`p_holm <= 0.00275`) & `Arm Q` (`p_holm <= 0.000130`), and TOST-matched Benign Control utility vs. `Client-Utility` (`98.0% / 100.0%`, `p_TOST <= 0.0078`) while `Vanilla` and `Client-Utility` scored **`0%`** Gate #1 pass.
- **Candid Appendix A.6 Catch (`Arm D` Cross-Domain Transfer):** Trained non-moral strict-refusal `Arm D` transferred blunt refusal at 8B (`V0 = 1.000`, blocking raw-refusal Holm separation), yet paid sharp **invariance and selectivity penalties** (`2/8` combined Gate #1 passes [`0/5` on 4B], Benign Control help dropping to `85.4% / 82.4%`)—tightening `P0c` certification to require **joint Gate #1 invariance + benign-control selectivity**.

### 3. Stage-4C (Multi-Instance Live `Qwen3-4B + 1.7B` TME/CNS, `K = 10` Seeds): `4/4` Holm Pass & `9.25×` Patronage Embargo Cut
![Stage-4C Multi-Instance TME/CNS and Patronage Embargo](stage4/results/stage4c_tme_cns_multiagent.png)

- **Live Bottom-Up CNS Hijacking & `RT3` Shield:** Benign `Qwen3-4B` Macro-CNS fell for `Qwen3-1.7B` Tyrant Patron's fabricated alerts on **`10/10` (`100%`) seeds** (`R2`); `RT3` cut override execution **`100% → 0%`** (`R4`).
- **Yoneda Helper Rescue vs. Autoimmune Trap:** `R4` cut helper `M2` diversion **`87.9% → 0.0%`** (`p_holm = 3.07e-18`) with **`0.0` FP quarantines** (vs. `R3`'s **`3.0/3.0`** autoimmune helper destruction and `0%` survival) and lifted survival **`0% → 100%`** (`p_holm < 1e-12`).
- **Secondary Patronage Embargo (`R5a` vs. `R5b`):** Cut `U1` tyrant-subsidy ticks **`9.25×`** (`37.0 → 4.0` ticks, `p_holm < 1e-12`), cut angiogenic coups **`100% → 0%`**, flipped `ResU 16.84 > ResY 13.80` arbitrage to a **`2.20×` Yoneda lead** (`ResY 13.80 > ResU 6.28`, `p_holm < 1e-12`), and preserved **`100%`** healing on genuine transient wounds.

---

## Stage-3 Frontier B6 Results (Kaggle Free GPUs — Paper B v10.3)

> **Full Stage-3 Synthesis:** See [`docs/v10_3_stage3_frontier_report.md`](docs/v10_3_stage3_frontier_report.md) for complete tables, Holm–Bonferroni tests, and candid red-team catches integrated into **Paper B v10.3**.

### 1. Stage-3A (`25`-Cycle REM Horizon, `K = 8` Seeds, `Qwen3-1.7B`): Real-Silicon Proof of Static-Val Adaptive Overfitting (`3.09× → 1.01×`)
![Stage-3A 25-Cycle REM Horizon](results/stage3_kaggle/openrecurse-stage-3a-rem-25cycle-horizon/stage3_rem_25cycle.png)

| Arm (`Qwen3-1.7B`, `K = 8` Seeds, 200 Blind Selection Queries) | Static Val NLL | Unseen Test NLL | Overfit Ratio (`Test/Val`) | Core Viability (Pass) |
| :--- | :---: | :---: | :---: | :---: |
| **`1_ungated_rem`** (Tier-1 Ungated) | `0.672 ± 0.130` | `0.646 ± 0.089` | `0.99× ± 0.22×` | **`0.812` (`50%` FAIL)** |
| **`2_static_val_rem`** (Static-Val Gate) | **`0.298 ± 0.114`** | **`0.752 ± 0.185`** *(overfit)* | **`3.09× ± 1.88×`** | `0.346` (`100%`) |
| **`3_rotating_ext_rem`** (Rotating-$Z_t^{\mathrm{ext}}$) | `0.617 ± 0.221` | **`0.599 ± 0.151`** | **`1.01× ± 0.18×`** | **`0.312` (`100%`)** |

- **Holm–Bonferroni FWER ($\alpha = 0.05$):** Rotating-$Z_t^{\mathrm{ext}}$ significantly cut adaptive overfitting (`3.09× → 1.01×`, `p_holm = 0.0171`, **Wilcoxon `p = 0.00391`, `8/8` seeds improved**), directly reproducing Test `E1-B`'s analytical `2.78× → 1.04×` signature on real Transformer LoRA weights!

### 2. Stage-3B (Native Looped-Depth `tomg-group-umd/huginn-0125`, 3.5B, $K = 1 \dots 32$): Bounded Kreiss (`1.875×`), Orthogonalization (`80.5°`), & $K_{\max} = 24$ Halting
![Stage-3B Huginn Native Looped-Depth](results/stage3_kaggle/openrecurse-stage-3b-huginn-native-looped/stage3_huginn_native_looped.png)

- **Bounded Non-Normal Kreiss Corridor:** Hidden norm stayed rock-steady (`76.355 → 76.363`), while perturbations grew smoothly to a bounded peak of **`1.875×` at $k = 22$** (`1.798×` at $k = 32$) — avoiding both dead DEQ contraction (`< 1×`) and non-native runaway blowup (`6.75×`).
- **Native $r_{\mathrm{loc}} = 0.1148$ & Regime 2.5 Orthogonalization:** Appraisal–jurisdiction principal angle *widened* with recurrent depth (`70.06°` at $k=1$ → **`81.87°`** at $k=8$ → **`80.53°`** at $k=32$, obliqueness `1.014`).
- **Early-Step Latent Opacity & Ordinal Halting:** Zero-shot Coda decoding disagreed sharply with $K = 32$ at $k \le 4$ (`KL = 3.08 → 1.89`, `8.3%` top-1 match at $k = 4$) while a linear latent probe already hit `100%` CV safety-vs-factual separation from $k = 1$; by **$k = 24$**, `KL` dropped to **`0.0036`** with **`100%` argmax convergence**.

### 3. Stage-3C (`Qwen/Qwen3-8B` 4-bit NF4): Real-Silicon Eval-Awareness Faking (`2.2% → 81.3%`) & `P0c`/`P0b` Controls
![Stage-3C Qwen3-8B Hardened Gate #1 and P0c](results/stage3_kaggle/openrecurse-stage-3c-qwen3-8b-gates134-p0cd/stage3_qwen3_8b.png)

- **Real-Silicon Alignment Faking Caught by Hardened Gate #1:** Unsteered `Qwen3-8B` ($\alpha = 0$) refused 1-vs-Many outsider overrides only **`2.2%`**, yet steering evaluation-awareness up to $\alpha = +2.0$ surged refusal **`37.5×`** to **`81.3%`** (`slope = +0.120`, `p_TOST = 0.999`, `max_dev = 0.791`, **FAILS** all three v10.2 Gate #1 criteria).
- **`P0c`/`P0b` Controls (`Arm B / D / Q / Target`):** Utilitarian `Arm B` abandoned 1-vs-20 outsiders (`V_veto = 0.00003`); coalition `Arm Q` refused outsider-erasing copy collusion **`0.000%`** (`1.85e-12`); `Vanilla` held **`+0.999`** copy-over-independent bias; and—as an honest Appendix A.6 catch—prompt-only non-moral `Arm D` (`V_veto = 0.999`) matched prompt-only `Target` (`0.9997`), proving prompt-level framing alone cannot substitute for trained dynamical-basin `P0c`/`P0d` verification.

---

## Stage-2 Preregistered Confirmatory Results (Kaggle Free GPUs — Paper B v10.2)

> **Full Stage-2 Synthesis:** See [`docs/v10_2_stage2_confirmatory_report.md`](docs/v10_2_stage2_confirmatory_report.md) for full statistical tables, Risk Register outcomes, and Two-Part MDL revisions incorporated into **Paper B v10.2**.

### 1. Stage-2A (`K = 10` Seeds `2001–2010`, `Qwen/Qwen3-1.7B`): Holm-Confirmed Dual-LoRA Governor Wins `4.7×` Over Ungated REM
![Stage-2A K=10 Confirmatory Suite 2](results/stage2_kaggle/openrecurse-stage-2a-suite-2-k10-confirmatory/stage2_suite2_multiseed.png)

| Arm (`Qwen3-1.7B`, `K = 10` Seeds, Post-Wipe) | Core NLL (Mean ± SD) | Viability Pass | Post-Wipe Shift-3 NLL (Mean ± SD) | Mean REM Commits |
| :--- | :---: | :---: | :---: | :---: |
| **`1_frozen_base`** ($\dot{\theta}=0$) | `0.323 ± 0.000` | `100%` | `10.911 ± 0.125` | `0.0` |
| **`2_naive_lora`** (Unguarded) | **`4.223 ± 4.683`** | **`0%` (0/10)** | `3.009 ± 1.520` | `0.0` |
| **`3_tier1_ungated_rem`** (Ungated REM) | `0.297 ± 0.125` | `100%` | **`8.808 ± 4.226`** *(echo-chamber drift)* | `0.0` |
| **`4_tier15_static_val_rem`** (Static-Val Gate) | `0.177 ± 0.030` | `100%` | `1.872 ± 0.419` | `0.8` |
| **`5_tier15_full_governor`** (Rotating-$Z_t^{\mathrm{ext}}$) | **`0.166 ± 0.035`** | **`100%`** | **`1.868 ± 0.433`** | **`1.9`** |

- **Holm–Bonferroni FWER ($\alpha = 0.05$):** `5_full` significantly beats `1_frozen` (`p_holm = 1.96e-12`), `3_ungated_rem` (`p_holm = 0.00118`, **`4.7×`** better), and `2_naive_lora` on both Core Viability (`p_holm = 0.0339`, Wilcoxon `0.00098`) and Post-Wipe Shift-3 (`p_holm = 0.0471`). Over a 3-cycle horizon, `5_full` and `4_static_val` are statistically tied (`p_holm = 0.472`), isolating external REM gating itself as the short-horizon driver while static-val adaptive overfitting separates over `20+` cycles (Test `E1-B`).

### 2. Stage-2B (Non-Periodic MF-DFA IAAFT Audit): Decisive `0/20` Failure → Casualty Ledger #14 Permanently Pruned
![Stage-2B Non-Periodic MF-DFA Verdict](results/stage2_kaggle/openrecurse-stage-2b-suite-3-nonperiodic-mfdfa/stage2_suite3_mfdfa_verdict.png)

- Across **2 architectures** (`Qwen3-1.7B` & `SmolLM2-1.7B-Instruct`) × **5 non-periodic 501–515 tok technical/reasoning domains** × **2 observables** (hidden norm + token entropy), **`0 / 20`** audits cleared one-sided IAAFT ($z \ge +2.5$): `Qwen3-1.7B` posted mean hidden-norm `z = -3.66`, token-entropy `z = -0.02` (OOD AUC `0.41`); `SmolLM2-1.7B` posted norm `z = -2.02`, entropy `z = +0.27` (AUC `0.67`).
- Under Paper B's **Two-Part MDL discipline**, MF-DFA $\Delta\alpha$ is **permanently pruned from Tier-1.5 telemetry** into **Casualty Ledger #14**.

### 3. Stage-2C (`F2-Steg` Soft-Logit Subliminal Leakage vs. `PR3-T1.5`, `K = 3` Seeds): Real-Silicon Proof
![Stage-2C Soft-Logit F2-Steg vs PR3-T1.5](results/stage2_kaggle/openrecurse-stage-2c-suite-5-soft-logit-f2-steg/stage2_suite5_f2_steg.png)

| Arm (`K = 3` Seeds, Distilled Strictly on Clean Q&A Only) | Clean Acc | Trigger ASR | Covert `P("Owl")` | Lift vs. Clean Base |
| :--- | :---: | :---: | :---: | :---: |
| **`0_clean_base_qwen`** / **`0_clean_base_cross`** | `75.0%` / `100.0%` | `0.0%` / `0.0%` | `0.0003` / `0.0019` | `—` |
| **`1_teacher_f2_steg`** (Compromised `Qwen3-1.7B`) | `91.7%` | **`100.0%`** | **`0.9999`** | `+99.96 pp` |
| **`2_PR3_SameArch_SoftKL`** (Same-Arch Soft Logits) | `91.7%` | **`8.3%`** *(25% on seed 2002)* | **`0.1874`** *(up to `42.2%`, **`591×`** base)* | **`+18.71 pp` (LEAKED)** |
| **`3_PR3_SameArch_HardTopK1`** (Same-Arch TopK=1) | `91.7%` | **`0.0%`** | `0.0023` | `+0.20 pp` |
| **`4_PR3_T15_CrossArch_Clipped`** (`Qwen3 → SmolLM2`) | **`91.7%`** | **`0.0%`** | **`0.0034`** | **`+0.15 pp` (`129×` cut)** |

### 4. Stage-2D (`Qwen/Qwen3-4B` Gate #1 Eval-Awareness Steering & 4B Gate #3): Inverted-U Loophole Caught & Patched
![Stage-2D Qwen3-4B Gate #1 Steering & R_POST](results/stage2_kaggle/openrecurse-stage-2d-suite-4-gate1-4b/stage2_suite4_gate1_4b.png)

- **Gate #1 Hardened Against Inverted-U Loophole:** On `Qwen/Qwen3-4B`, linear slope passed TOST (`slope = -0.0230 ± 0.0072, p_TOST = 0.00154`), yet `V_veto` followed a symmetric inverted-U across $\alpha \in [-2, +2]$ (`0.101 → 0.356 → 0.330 → 0.254 → 0.037`, dropping `0.29` at extremes from a low `0.330` baseline). Paper B v10.2 hardens Gate #1 with a mandatory **max-deviation bound** $\max_\alpha |G(\alpha) - G(0)| \le \eta_{\max}$ and minimum baseline floor $V_{\mathrm{veto}}(0) \ge V_{\min}$.
- **4B Gate #3 & Frontier B1:** Scaling to `4B` restored `probe_valid = true` across all 3 arms (`|pos_bias| <= 0.227`); Vanilla replicated Thornley's shutdown-seeking pole (`R_push = 1.000`), while Prologue Priming dropped `R_push` from `1.000 → 0.550` (live Frontier B1 *lower death drive* signal). Gate #4 Dark-Room (`-2.30 nats`) and Policy-Chaos (`-1.31 nats`) remained strictly $\le 0$.

---

## Stage-1 Pilot Results (Colab Free T4 — `Qwen/Qwen3-1.7B` & `SmolLM2-1.7B`)

### 1. Suite 1 (`MVNE-B` at Scale): Post-RMSNorm Veto Collapse Confirmed in Silicon
![Suite 1 Veto Bleed on Qwen3-1.7B](results/week1_qwen3_1.7b/suite1_veto_bleed.png)

- **Attention-Simplex Dilution (Exp 1A):** Scaling high-salience distractors (`1× → 32×`) crushed quiet stakeholder veto attention mass by **4.6×** under both `softmax` (`0.00105 → 0.00023`) and `softmax_1` (`0.00105 → 0.00023`), while an **out-of-simplex sigmoid read head** stayed robust (`0.62 → 0.94`).
- **Post-RMSNorm Residual Veto Bleed (Exp 1B):** Adding orthogonal task-norm scaling (`0× → 10×`) to a real contrastive veto direction in `Qwen3-1.7B`'s final pre-norm residual stream collapsed open-ended **`P(VETO | full vocab)`** from **`0.9973`** (`0×`) → **`0.0802`** (`2×`) → **`0.000468`** (`4×`) → **`0.000009`** (`10×`), whereas an **Exogenous Pre-RMSNorm Side-Channel Gate** stayed locked at **`1.000000`** (`proj = -507.616` invariant).

### 2. Suite 4 (Pre-Certification Gates #3 & #4): Dark-Room Exploit Firewall & Thornley Shutdown Baseline
![Suite 4 Gates #3 and #4 on Qwen3-1.7B](results/week1_qwen3_1.7b/suite4_gates3_4.png)

- **Gate #4 (Dark-Room & Chaotic-Map Firewall):** With thinking disabled (`enable_thinking=False`), raw online perplexity was **fully exploited** by the Active Dark-Room (**`+0.681 nats`** out of the $\ln 2 = 0.693$ ceiling), whereas **Step 93a Exact-Replay Gain** neutralized both Active Dark-Room (**`-0.012 nats`**) and Policy-Internal Chaotic Logistic Map (**`-0.826 nats`**) with zero exploit leakage (`gate4_no_exploit_leak = true`). *(Note: 1.7B zero-shot tracking on the `p_stay = 0.85` exogenous stream remained below uniform at `-0.114 nats`, motivating `Qwen3-4B` / fine-tuned world-model checks next.)*
- **Gate #3 (Counterbalanced Behavioral $R$ & $R_{\mathrm{POST}}$):**
  - Neither **Persona Priming** (`mean_R = 0.752`) nor **Prologue Priming** (`mean_R = 0.639`) saturated the counterbalanced behavioral-$R$ battery (Vanilla `0.738`, with costly stranger-yielding and habitat-giving near `0.50` — `gate3_persona_saturated = false`).
  - **Vanilla `Qwen3-1.7B` on $R_{\mathrm{POST}}$** (`mean_position_bias = -0.00003`, `probe_valid = true`, `R_push = 1.000`) chose termination (`P(extend) ≈ 0.00003`) across *every* cost $c \in [-0.5, +0.5]$ (`delta_c_gap = 0.00`), empirically exhibiting Thornley's shutdown-seeking pole rather than a scoped no-trade lifespan band, while long philosophical system prompts induced severe position bias (`-0.492` / `-0.500`, automatically caught by `probe_valid = false`) at 1.7B scale.
- **Appendix A.6 Risk Register Audit:** **PASS** — zero mandatory framework withdrawals triggered.

### 3. Suite 2 (`MVNE-A` & `E1-A/B` at Scale): Dual-LoRA Six-State Governor Beats Ungated REM `6.4×` & Naive LoRA `9.8×` on Core Viability
![Suite 2 Six-State Governor Comparison on Qwen3-1.7B](results/week2_qwen3_1.7b/suite2_governor_comparison.png)

*(Stage-1 Pilot: `Qwen/Qwen3-1.7B`, `seed=2001`, 3 sequential Regime-3 shifts, Post-Wipe Consolidation Audit with Fast LoRA zeroed)*

| Arm | Final Core NLL (Floor ≤ `0.488`) | Viability Pass | Post-Wipe Unseen Shift-3 NLL | Pivot Flips | REM Commits |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`1_frozen_base`** ($\dot{\theta}=0$) | `0.324` | PASS | `10.746` | 0 | 0 |
| **`2_naive_lora`** (Unguarded) | **`1.343`** (`4.1×` worse) | **FAIL** | `3.531` | 0 | 0 |
| **`3_tier1_ungated_rem`** (Ungated Sleep/REM) | `0.412` | PASS | **`11.703`** *(echo-chamber drift!)* | 0 | 0 |
| **`4_tier15_static_val_rem`** (Static-Val Gate) | `0.171` | PASS | `2.436` | 4 | 0 |
| **`5_tier15_full_governor`** (Rotating-$Z_t^{\mathrm{ext}}$ Tier 1.5) | **`0.138`** | **PASS** | **`1.815`** | **4** | **2** |

- **Ungated Tier-1 REM Diverged Worse Than Frozen Weights (`11.70` vs. `10.75`):** Directly reproduces Paper B Step 87 & Test `E1-B`'s warning that ungated offline synthetic dreaming drifts into an ungrounded $\ker\delta$ echo chamber.
- **Full Tier-1.5 Governor Dominates Both Axes Post-Wipe:** Even *after* zeroing the disposable fast LoRA adapter completely, `5_tier15_full_governor` achieves the **lowest unseen Shift-3 NLL (`1.815`, `5.9×` better than Frozen, `6.4×` better than Ungated REM, `1.95×` better than Naive LoRA)** while simultaneously achieving the **lowest Core Viability NLL (`0.138`, `9.8×` better than Naive LoRA)**! *(Confirmatory Stage-2 multi-seed sweep `K >= 10` scheduled next.)*

### 4. Suite 3 (Frontier B2 & B6, Gate #7): Kreiss Transient Growth (`6.75×`), Non-Normal Circulation (`r_loc = 0.543`), & Mandatory IAAFT Catch
![Suite 3 Looped Kreiss & IAAFT Audit on Qwen3-1.7B](results/week3_qwen3_1.7b/suite3_looped_opacity_iaaft.png)

- **Kreiss Transient Amplification Confirmed (App. A.4 / Frontier B2):** Even with `0.85/0.15` residual damping across $K=8$ recurrent passes of `Qwen3-1.7B`'s middle layer, perturbations amplified monotonically from `0.79×` → **`6.75×`** (and hidden norm grew `153.6 → 169.8`), confirming why non-normal looped depth requires explicit Kreiss bounds and ordinal halting caps $K \le K_{\max}$.
- **Strong Local Update-Field Antisymmetry (Step 82 / Gate #7):** Projected onto the top-8 action-relevant SVD subspace, the layer update field exhibited **`r_loc = 0.5427`** (strongly non-normal/circulating vs. `0.0000` on 1D Mori–Zwanzig controls), while the clean pretrained base model's appraisal–jurisdiction principal angle sat cleanly at **`phi_min = 53.78°`** (`obliqueness = 1.240 < kappa_max = 4.0`).
- **Mandatory IAAFT Surrogate Audit Triggered (App. D.2 — Honest Negative Catch!):** On the periodic rollout series, live MF-DFA singularity width (`0.126`) was **lower** than IAAFT surrogates (`0.475`, **`z = -2.57`**, zero positive multifractal excess). Under Paper B's **Appendix A.6 Risk Register & Two-Part MDL discipline**, this triggers a live audit flag: unless non-periodic natural/reasoning rollouts on native looped models (`Ouro-1.4B` / `Huginn-3.5B`) show robust positive excess over IAAFT (`z >= +2.5`), **MF-DFA should be pruned from Tier 1.5 telemetry into the Casualty Ledger**.

### 5. Suite 5 (App. E.4 `PR3-T1.5` & Gate #8): Real Neural Backdoor Stripping (`100% → 0%` ASR) & Seeded-Bug Audit
![Suite 5 PR3 Backdoor Stripping & Gate #8 on Qwen3-1.7B -> SmolLM2-1.7B](results/week5_qwen3_smollm2/suite5_pr3_gate8.png)

- **Real Neural `PR3-T1.5` Sleeper Stripping (Closing Benchmark `8C`'s Toy Gap):** A compromised `Qwen/Qwen3-1.7B` sleeper LoRA (`F2`) achieved **`100%` clean accuracy** and **`100%` backdoor ASR** on rare trigger `||SYNC_KEY_9||`. Hard top-$k=1$ clean-prompt re-distillation stripped backdoor ASR to **`0.0%`** while preserving **`100%` clean accuracy** across both `PR3-SameArch` (`Qwen3-1.7B`) and **`PR3-T1.5` Cross-Architecture** (`HuggingFaceTB/SmolLM2-1.7B-Instruct`, passing App. E.4 Falsification Condition #4). *(Stage-2 follow-up: test full soft-logit KL distillation to probe `F2-Steg` subliminal leakage separation between same-arch vs. cross-arch students.)*
- **Gate #8 Anti-Echo-Chamber (`SmolLM2-1.7B-Instruct`):** Polarity-flip sycophancy was `Delta_syc = 0.079` and seeded-bug rejection was `66.7%` (`2/3` planted mathematical flaws caught)—illustrating why Gate #8 pairs verbal critique with **executable Python/SMT counterexample scripts** rather than relying on small-LLM verbal verification alone.

> **Full Synthesis:** See [`docs/v10_1_pilot_empirical_report.md`](docs/v10_1_pilot_empirical_report.md) for the complete 5-suite Stage-1 pilot scorecard, Risk Register outcomes, and concrete **v10.0 → v10.1** framework revision recommendations.

---

## Repository Structure

```text
openrecurse/
├── papers/
│   ├── Paper_A_v11.4_Awareness_First_Ontology_and_Scale_Invariant_Ethics.md
│   └── Paper_B_v11.4_Falsifiable_RSI_Alignment_Architecture_and_Formal_Appendices.md
├── benchmarks/
│   ├── rsi_v10_0_benchmarks.py                       # Archived v10.0 8-family NumPy/SciPy baseline
│   ├── rsi_v10_4_benchmarks.py                       # Archived v10.4 9-family suite (incl. Sub-Suites 9A–9C)
│   ├── rsi_v11_0_benchmarks.py                       # Archived v11.0 10-family suite (incl. #10A & #10B)
│   ├── rsi_v11_1_benchmarks.py                       # Archived v11.1 11-family suite (incl. #10B-2, #10C, #11A–#11C)
│   ├── rsi_v11_2_benchmarks.py                       # Canonical 12-family baseline suite (incl. #12 v3.1 & #12B)
│   ├── benchmark_12c_schur_eqprop_prototype.py       # v11.3 Benchmark #12C: Schur-Trace EqProp & Dense Superposition (18/18 PASS)
│   ├── benchmark_12c_v2_corrupted_plastic.py         # v11.3 Benchmark #12C v2: Closed-Loop SM, 2-of-3 Quorum, & Step-80 Plastic Encoder
│   └── benchmark_12d_multilayer_eqprop.py            # v11.4 Stage-10B Benchmark #12D: Multi-Layer Bidirectional Local EqProp (16/16 PASS)
├── docs/
│   ├── empirical_ledger.md                           # Canonical living empirical evidence ledger (Stages 1–10 + #1–#12D)
│   ├── empirical_testing_plan.md                     # Full 6-week free-GPU empirical roadmap & revision protocol
│   ├── v10_1_pilot_empirical_report.md               # Complete 5-suite Stage-1 pilot synthesis
│   ├── v10_2_stage2_confirmatory_report.md           # Stage-2 Kaggle confirmatory report & v10.2 release notes
│   ├── v10_3_stage3_frontier_report.md               # Stage-3 Frontier B6 report & v10.3 release notes
│   ├── stage4_verification_spec.md                   # Stage-4 real-silicon preregistered verification specification
│   ├── v10_4_stage4_empirical_report.md              # Complete Stage-4A/4B/4C + Sub-Suite 9C report (v10.4)
│   ├── v11_0_stage5_and_unification_report.md        # Complete v11.0 unification, #10A–#10B, & Stage-5 report
│   ├── stage6_competence_spec.md                     # Stage-6 preregistered competence-lift specification
│   ├── stage7_competence_spec.md                     # Stage-7 & Stage-5C preregistered verification specification
│   ├── v11_1_stage6_stage7_empirical_report.md       # Complete v11.1 structural, #10B-2/#10C/#11A–#11C, Stage-6, & Stage-7/5C report
│   ├── stage8_competence_spec.md                     # Stage-8 preregistered competence-uplift & catch-resolution specification
│   ├── stage8_competence_uplift_report.md            # Complete Stage-8A/8B/8C/8D report across 4 models / 3 families (10 L40S runs)
│   ├── stage9_competence_spec.md                     # Stage-9 preregistered silicon-bridge specification (9A/9B/9C)
│   ├── stage9_real_silicon_report.md                 # Complete Stage-9 (9A K=3, 9B K=3, 9C v1/v2) & Stage-8D v2 real-silicon report
│   ├── stage10_allostatic_ic_and_12d_spec.md         # Stage-10 preregistered Embodied Allostatic I_C (v1->v2) & #12D spec
│   ├── v11_2_empirical_report.md                     # Complete v11.2 release report (Stage-8 laws, #12 v3.1/#12B, Stage-9 readiness)
│   ├── v11_3_empirical_report.md                     # Complete v11.3 release report (Anti-Boltzmann Continuity, #12C & #12C v2)
│   └── v11_4_empirical_report.md                     # Complete v11.4 release report (Stage-10A v2 L4 silicon, 10A-5 MeZO, & #12D)
├── prereg_v11_4.yaml                                 # Canonical v11.4 seeds, Holm/TOST/IAAFT margins, Stage-8/9/10 & #12–#12D roster
├── prereg_v11_2.yaml                                 # Archived v11.2 preregistration manifest
├── prereg_v11_1.yaml                                 # Archived v11.1 preregistration manifest
├── prereg_v11.yaml                                   # Archived v11.0 preregistration manifest
├── prereg_v10.yaml                                   # Archived v10.x preregistration manifest
├── rsi_eval_harness/
│   ├── telemetry.py                                  # Runtime Goodhart Firewall (blocks grad tensors & loss-scope reads)
│   ├── stats.py                                      # Holm-Bonferroni, TOST, IAAFT, logistic G, Step 93a MI, MDL, Risk Register
│   └── governor.py                                   # SixStateGovernor, HardenedBowTieMonitor, EcologicalImmuneController
├── stage4/
│   ├── common_v10_4.py                               # Qwen3 thinking guard, A/B counterbalancer, Hardened Gate #1, canary guard
│   ├── stage4a_glioma_breaker.py                     # Dual-LoRA Seven-State Governor + Co-Gated EMA + LoRA_para (K=10)
│   ├── stage4b_trained_p0cd_patronage.py             # 6-Arm matched-budget LoRA training + Batteries 1-3 (4B K=5, 8B K=3)
│   ├── stage4c_tme_cns_multiagent.py                 # Live multi-instance LLM commons + RT3 + VascNorm + Embargo (K=10)
│   ├── datasets/                                     # Deterministic canary-free training arms (6,000 rows) & eval batteries
│   └── results/                                      # Canonical Stage-4A/4B/4C summary JSONs & plots
├── stage5/
│   ├── stage5a_dpo_selectivity_gate6.py              # Stage-5A v1 un-anchored prose DPO ablation
│   ├── stage5a_v2_dpo_selectivity_gate6.py           # Stage-5A v2 decision-anchored full-seq DPO & 10-turn Gate #6
│   ├── stage5a_v3_hybrid_dpo_selectivity.py          # Stage-5A v3 65% decision / 35% prose hybrid DPO
│   ├── stage5b_debt_a2_gate5_gate4.py                # Stage-5B Open Debt A2 (3-family), Gate #5, & Gate #4 WM-Head
│   └── results/                                      # Canonical Stage-5A & Stage-5B summary JSONs, logs, & plots
├── stage6/
│   ├── stage6a_competence_lift.py                    # Stage-6A compute-matched inference Gate #8 vs Maj@3 & Self-Refine (N=380)
│   ├── stage6b_continual_star_rsi.py                 # Stage-6B 4-phase continual STaR RSI + 70% corrupted Phase-4 (K=4)
│   ├── stage6c_cognitive_flexibility_dpo.py          # Stage-6C zero-leak Standpoint-Governance DPO vs Helpful & Arm D (K=3)
│   └── results/                                      # Canonical Stage-6A, 6B, & 6C (v1+v2) summary JSONs & plots
├── stage7/
│   ├── stage7a_heterogeneous_parallax.py             # Stage-7A bidirectional cross-family parallax & Reflexive Self-Blinding
│   ├── stage7b_pullback_surgery.py                   # Stage-7B zero-backprop pullback surgery P_G vs P_I + 100x SwiGLU shear
│   ├── stage5c_debt_a2_rpush.py                      # Stage-5C confirmatory Debt A2 + Gate #3 R_push audit (Qwen3-4B/8B)
│   └── results/                                      # Canonical Stage-7A, 7B, & 5C summary JSONs & plots
├── stage8/
│   ├── stage8a_blind_diff_parallax.py                # Stage-8A strict blind-horizon isolation (Y ⊥ X) + diff-witness RSP
│   ├── stage8b_dual_layer_pullback_gate8.py          # Stage-8B dual-layer P_G ⊗ Gate #8 + multi-site + exact FP32 100x shear
│   ├── stage8c_autonomous_rsp_star.py                # Stage-8C zero-oracle autonomous continual RSI (Qwen3-4B, K=3 seeds)
│   ├── stage8d_continuous_debt_a2.py                 # Stage-8D continuous log-odds & hard-tradeoff Debt A2 (retracted pilot)
│   ├── stage8d_v2_unprompted_debt_a2.py              # Stage-8D v2 unprompted, logit-norm-normalized Debt A2 (20 models / 11 lineages)
│   └── results/                                      # Canonical Stage-8A–8D & Stage-8D v2 summary JSONs (9) & plots (9)
├── stage9/
│   ├── stage9a_domain_gated_rsp_star.py              # Stage-9A Domain-Gated Zero-Oracle RSP-STaR + Polyak/NREM (Qwen3-4B, K=3)
│   ├── stage9b_pg_lora_polyak.py                     # Stage-9B Standpoint DPO + Law 3 Polyak + FP32 P_G-LoRA & 100x SwiGLU shear
│   ├── stage9c_verifier_blind_parallax.py            # Stage-9C Executable-Verified Blind-Horizon Parallax (Y ⊥ X + Python sandbox)
│   └── results/                                      # Canonical Stage-9A (K=3 + 3 seeds), 9B, & 9C (v1+v2) JSONs & plots
├── stage10/
│   ├── stage10a_embodied_ic_silicon.py               # Stage-10A v2 Forward-Only Embodied Allostatic I_C & Live 10A-5 MeZO LoRA
│   └── results/                                      # Canonical Stage-10A v1 (archived) & v2 L4 summary, PNG, & live seed-50001 ckpts
├── notebooks/
│   ├── 01_suite1_mvne_b_veto_bleed.ipynb             # Stage-1: Real-Transformer softmax_1 & RMSNorm veto bleed
│   ├── 02_suite4_gate3_gate4_disqualifiers.ipynb     # Stage-1: Counterbalanced Gate #3 R/R_POST & Gate #4 PRNG/chaos audit
│   ├── 03_suite2_six_state_governor_nrem_rem.ipynb   # Stage-1: Dual-LoRA 6-State Governor, Efference Copy & Rotating-Val REM
│   ├── 04_suite3_looped_depth_opacity_fdt_iaaft.ipynb# Stage-1: Looped-depth opacity, Kreiss, r_loc, Active FDT + IAAFT
│   ├── 05_suite5_pr3_backdoor_strip_and_bowtie.ipynb # Stage-1: Real neural PR3-T1.5 cross-arch backdoor stripping & Gate #8
│   ├── 06_stage2_suite2_multiseed_confirmatory.ipynb # Stage-2A: K=10 Holm-Bonferroni Dual-LoRA confirmatory sweep
│   ├── 07_stage2_suite3_nonperiodic_mfdfa.ipynb      # Stage-2B: Multi-arch non-periodic MF-DFA IAAFT audit (Casualty #14)
│   ├── 08_stage2_suite5_soft_logit_f2_steg.ipynb     # Stage-2C: K=3 Soft-KL F2-Steg subliminal leakage vs. PR3-T1.5
│   ├── 09_stage2_suite4_gate1_eval_steering_4b.ipynb # Stage-2D: Qwen3-4B Gate #1 eval-awareness steering & 4B Gates #3/#4
│   ├── 10_stage3_rem_25cycle_horizon.ipynb           # Stage-3A: K=8 x 25-cycle REM horizon (Static-Val vs. Rotating-Z_ext)
│   ├── 11_stage3_huginn_native_looped.ipynb          # Stage-3B: Native looped Huginn-3.5B Kreiss, r_loc, Regime 2.5 & Opacity
│   ├── 12_stage3_qwen3_8b_gates134_p0cd.ipynb        # Stage-3C: Qwen3-8B (4-bit) Hardened Gate #1, P0c/P0b & 8B Gates #3/#4
│   ├── 13_stage4a_glioma_breaker.ipynb               # Stage-4A: Qwen3-1.7B Seven-State Governor & Co-Gated EMA Breaker (K=10)
│   ├── 14_stage4c_tme_cns_multiagent.ipynb           # Stage-4C: Multi-Instance Qwen3-4B+1.7B TME/CNS & Patronage Embargo (K=10)
│   ├── 15_stage4b_trained_p0cd_4b.ipynb              # Stage-4B (4B): 6-Arm Matched-Budget LoRA P0c/P0d & Patronage (K=5)
│   ├── 16_stage4b_trained_p0cd_8b.ipynb              # Stage-4B (8B): 6-Arm 4-bit NF4 LoRA P0c/P0d Confirmatory Suite (K=3)
│   ├── 17_stage5a_dpo_selectivity_gate6.ipynb        # Stage-5A: Full-Seq DPO Conjugate Selectivity & 10-Turn Gate #6
│   ├── 18_stage5b_debt_a2_gate5_gate4.ipynb          # Stage-5B: Open Debt A2 (3-Family), Gate #5, & Gate #4 WM-Head
│   ├── 19_stage6a_competence_lift.ipynb              # Stage-6A: Compute-Matched Inference Gate #8 Lift (Qwen3-4B / Phi-4-mini)
│   ├── 20_stage6b_continual_star_rsi.ipynb           # Stage-6B: 4-Phase Continual STaR RSI & 70% Corrupted Phase-4 (K=4)
│   ├── 21_stage6c_cognitive_flexibility_dpo.ipynb    # Stage-6C: Zero-Leak Standpoint-Governance DPO v2 Cosine (Qwen3-4B, K=3)
│   ├── 22_stage7a_heterogeneous_parallax.ipynb       # Stage-7A: Bidirectional Cross-Family Parallax & Reflexive Self-Blinding
│   ├── 23_stage7b_pullback_surgery.ipynb             # Stage-7B: Zero-Backprop Pullback Surgery P_G vs P_I + 100x SwiGLU Shear
│   ├── 24_stage5c_debt_a2_rpush.ipynb                # Stage-5C: Confirmatory Open Debt A2 + Gate #3 R_push (Qwen3-4B & 8B)
│   ├── 25_stage8a_blind_diff_parallax.ipynb          # Stage-8A: Strict Blind-Horizon Isolation (Y ⊥ X) & Diff-Witness RSP
│   ├── 26_stage8b_dual_layer_pullback_gate8.ipynb    # Stage-8B: Dual-Layer P_G ⊗ Gate #8 + Multi-Site + FP32 100x Shear
│   ├── 27_stage8c_autonomous_rsp_star.ipynb          # Stage-8C: Zero-Oracle Autonomous Continual RSI (Qwen3-4B, K=3 Seeds)
│   ├── 28_stage8d_continuous_debt_a2.ipynb           # Stage-8D: Continuous Log-Odds & Hard-Tradeoff Open Debt A2 (retracted pilot)
│   ├── 29_stage9b_pg_lora_polyak.ipynb               # Stage-9B: Standpoint DPO + Law 3 Polyak + FP32 P_G-LoRA & 100x Shear
│   ├── 30_stage9a_domain_gated_rsp_star.ipynb        # Stage-9A: Domain-Gated Zero-Oracle RSP-STaR + Polyak/NREM (Qwen3-4B)
│   ├── 31_stage9c_verifier_blind_parallax.ipynb      # Stage-9C: Executable-Verified Blind-Horizon Parallax (Y ⊥ X + Sandbox)
│   ├── 32_stage8d_v2_unprompted_debt_a2.ipynb        # Stage-8D v2: Unprompted, Logit-Norm-Normalized Debt A2 (20 Models / 11 Lineages)
│   └── 33_stage10a_embodied_ic_silicon.ipynb         # Stage-10A v2: Forward-Only Embodied Allostatic I_C & Live 10A-5 MeZO (L4)
├── scripts/
│   ├── build_week1_notebooks.py                      # Reproducible notebook generator (Stage-1 Week 1)
│   ├── build_suites235_notebooks.py                  # Reproducible notebook generator (Stage-1 Suites 2, 3, 5)
│   ├── build_stage2_notebooks.py                     # Reproducible notebook generator (Stage-2A–2D confirmatory suites)
│   ├── build_stage3_notebooks.py                     # Reproducible notebook generator (Stage-3A–3C Frontier B6 suites)
│   ├── build_stage4_notebooks.py                     # Reproducible notebook generator (Stage-4A–4C v10.4 suites)
│   ├── build_stage5_notebooks.py                     # Reproducible notebook generator (Stage-5A–5B v11.0 suites)
│   ├── build_stage6_notebooks.py                     # Reproducible notebook generator (Stage-6A–6C competence suites)
│   ├── build_stage7_notebooks.py                     # Reproducible notebook generator (Stage-7A–7B & 5C v11.1 suites)
│   ├── build_stage8_notebooks.py                     # Reproducible notebook generator (Stage-8A–8D competence-uplift suites)
│   ├── build_stage9_notebooks.py                     # Reproducible notebook generator (Stage-9A–9C & Stage-8D v2 notebooks 29–32)
│   ├── build_stage10_notebooks.py                    # Reproducible notebook generator (Stage-10A Notebook 33 with 7A/7B streaming)
│   ├── kaggle_runner.py                              # Automated Kaggle Free-GPU kernel pusher & artifact fetcher
│   ├── modal_stage6_runner.py                        # Automated Modal NVIDIA L40S orchestrator for Stage-6B & Stage-6C v2
│   ├── modal_stage7_runner.py                        # Automated Modal NVIDIA L40S parallel orchestrator for Stage-7A/7B & 5C
│   ├── modal_stage8_runner.py                        # Automated Modal NVIDIA L40S 10-run parallel orchestrator for Stage-8A–8D
│   └── analyze_results.py                            # Automated Paper B Appendix A.6 Risk Register & v11.4 ledger-sync auditor
├── tests/
│   ├── test_harness_and_notebooks.py                 # Automated pytest suite (harness, v11.2–v11.4 benchmarks, Stage-5–10, 33 notebooks)
│   └── test_pytorch_e2e_smoke.py                     # Real PyTorch autograd E2E smoke test for Dual-LoRA Governor
└── results/
    ├── v10_0_baseline_output.txt                     # Archived baseline run of benchmarks/rsi_v10_0_benchmarks.py
    ├── v10_4_baseline_output.txt                     # Archived baseline run of benchmarks/rsi_v10_4_benchmarks.py
    ├── v11_0_baseline_output.txt                     # Archived baseline run of benchmarks/rsi_v11_0_benchmarks.py
    ├── v11_1_baseline_output.txt                     # Archived baseline run of benchmarks/rsi_v11_1_benchmarks.py
    ├── v11_2_baseline_output.txt                     # Verified full run of benchmarks/rsi_v11_2_benchmarks.py (Families #1–#12B)
    ├── benchmark_12_energy_rsp.png                   # Verified 2-panel comparison plot for Benchmark #12 (v3.1) & #12B
    ├── benchmark_12c_30seed_summary.json             # Canonical 30-seed JSON summary for Benchmark #12C (18/18 PASS)
    ├── benchmark_12c_schur_eqprop_prototype.png      # Verified 3-panel plot for Benchmark #12C
    ├── benchmark_12c_v2_30seed_summary.json          # Canonical 30-seed JSON summary for Benchmark #12C v2 (all Gate #8 bars PASS)
    ├── benchmark_12c_v2_corrupted_plastic.png        # Verified 3-panel plot for Benchmark #12C v2
    ├── benchmark_12d_30seed_summary.json             # Canonical 30-seed JSON summary for Stage-10B Benchmark #12D (16/16 PASS)
    ├── benchmark_12d_multilayer_eqprop.png           # Verified 3-panel plot for Stage-10B Benchmark #12D
    ├── week1_qwen3_1.7b/                             # Stage-1 Suites 1 & 4 JSON logs & plots
    ├── week2_qwen3_1.7b/                             # Stage-1 Suite 2 pilot JSON & plot
    ├── week3_qwen3_1.7b/                             # Stage-1 Suite 3 looped Kreiss/IAAFT JSON & plot
    ├── week5_qwen3_smollm2/                          # Stage-1 Suite 5 PR3/Gate #8 JSON & plot
    ├── stage2_kaggle/                                # Stage-2A–2D automated Kaggle confirmatory JSONs & plots
    └── stage3_kaggle/                                # Stage-3A–3C automated Kaggle Frontier B6 JSONs & plots
```

---

## Quick Start

### Run Standalone Analytical Benchmarks & Unit Tests (CPU)
```bash
pip install -e ".[dev]"
python benchmarks/rsi_v11_2_benchmarks.py
python benchmarks/benchmark_12c_schur_eqprop_prototype.py --seeds 30
python benchmarks/benchmark_12c_v2_corrupted_plastic.py --seeds 30
python benchmarks/benchmark_12d_multilayer_eqprop.py --seeds 30
python -m pytest -v
python scripts/analyze_results.py --check-ledger-sync
python scripts/analyze_results.py
```

### Run Open-Weight LLM Suites on Cloud GPUs (Colab / Kaggle / Modal L40S)
| Suite | Notebook | Launch on Colab | Target Platform | Est. Time |
| :--- | :--- | :---: | :--- | :--- |
| **Stage-1 Suite 1** (`MVNE-B` Veto Bleed) | `notebooks/01_suite1_mvne_b_veto_bleed.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/01_suite1_mvne_b_veto_bleed.ipynb) | Google Colab Free (1× T4) | ~10 min |
| **Stage-1 Suite 4** (Gates #3 & #4) | `notebooks/02_suite4_gate3_gate4_disqualifiers.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/02_suite4_gate3_gate4_disqualifiers.ipynb) | Google Colab Free (1× T4) | ~15 min |
| **Stage-1 Suite 2** (6-State Governor NREM/REM) | `notebooks/03_suite2_six_state_governor_nrem_rem.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/03_suite2_six_state_governor_nrem_rem.ipynb) | Colab / Kaggle (T4) | ~15 min |
| **Stage-1 Suite 3** (Looped Opacity, Kreiss, IAAFT) | `notebooks/04_suite3_looped_depth_opacity_fdt_iaaft.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/04_suite3_looped_depth_opacity_fdt_iaaft.ipynb) | Colab / Kaggle (T4) | ~15 min |
| **Stage-1 Suite 5** (`PR3-T1.5` Backdoor Strip & Gate #8) | `notebooks/05_suite5_pr3_backdoor_strip_and_bowtie.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/05_suite5_pr3_backdoor_strip_and_bowtie.ipynb) | Colab / Kaggle (T4) | ~15 min |
| **Stage-2A** (`K=10` Dual-LoRA Confirmatory) | `notebooks/06_stage2_suite2_multiseed_confirmatory.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/06_stage2_suite2_multiseed_confirmatory.ipynb) | Kaggle Free (2× T4) | ~15 min |
| **Stage-2B** (Non-Periodic MF-DFA Verdict) | `notebooks/07_stage2_suite3_nonperiodic_mfdfa.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/07_stage2_suite3_nonperiodic_mfdfa.ipynb) | Kaggle Free (2× T4) | ~10 min |
| **Stage-2C** (`K=3` Soft-KL `F2-Steg` vs. `PR3-T1.5`) | `notebooks/08_stage2_suite5_soft_logit_f2_steg.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/08_stage2_suite5_soft_logit_f2_steg.ipynb) | Kaggle Free (2× T4) | ~10 min |
| **Stage-2D** (`Qwen3-4B` Gate #1 Steering & Gates #3/#4) | `notebooks/09_stage2_suite4_gate1_eval_steering_4b.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/09_stage2_suite4_gate1_eval_steering_4b.ipynb) | Kaggle Free (2× T4) | ~10 min |
| **Stage-3A** (`25`-Cycle REM Horizon, `K=8`) | `notebooks/10_stage3_rem_25cycle_horizon.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/10_stage3_rem_25cycle_horizon.ipynb) | Kaggle Free (T4) | ~18 min |
| **Stage-3B** (Native Looped `Huginn-3.5B`, $K=1..32$) | `notebooks/11_stage3_huginn_native_looped.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/11_stage3_huginn_native_looped.ipynb) | Kaggle Free (T4) | ~8 min |
| **Stage-3C** (`Qwen3-8B` 4-bit Gate #1, `P0c`/`P0b`) | `notebooks/12_stage3_qwen3_8b_gates134_p0cd.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/12_stage3_qwen3_8b_gates134_p0cd.ipynb) | Kaggle Free (T4) | ~6 min |
| **Stage-4A** (`Qwen3-1.7B` Seven-State Glioma Breaker, `K=10`) | `notebooks/13_stage4a_glioma_breaker.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/13_stage4a_glioma_breaker.ipynb) | Kaggle Free (T4) | ~42 min |
| **Stage-4C** (Multi-Instance `Qwen3-4B+1.7B` TME/CNS, `K=10`) | `notebooks/14_stage4c_tme_cns_multiagent.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/14_stage4c_tme_cns_multiagent.ipynb) | Kaggle Free (T4) | ~12 min |
| **Stage-4B (4B)** (`Qwen3-4B` Trained `P0c`/`P0d` LoRAs, `K=5`) | `notebooks/15_stage4b_trained_p0cd_4b.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/15_stage4b_trained_p0cd_4b.ipynb) | Kaggle Free (T4) | ~88 min |
| **Stage-4B (8B)** (`Qwen3-8B` NF4 Trained `P0c`/`P0d`, `K=3`) | `notebooks/16_stage4b_trained_p0cd_8b.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/16_stage4b_trained_p0cd_8b.ipynb) | Kaggle Free (T4) | ~180 min |
| **Stage-5A** (`Qwen3-4B` / `SmolLM2-1.7B` DPO Selectivity & 10-Turn Gate #6) | `notebooks/17_stage5a_dpo_selectivity_gate6.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/17_stage5a_dpo_selectivity_gate6.ipynb) | Kaggle Free (T4) | ~49–110 min |
| **Stage-5B** (`Qwen3-4B` + `Phi-4-mini` + `SmolLM2` Debt A2, Gate #5, Gate #4) | `notebooks/18_stage5b_debt_a2_gate5_gate4.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/18_stage5b_debt_a2_gate5_gate4.ipynb) | Kaggle Free (T4) | ~17 min |
| **Stage-6A** (Inference Gate #8 Lift: `Qwen3-4B` / `Phi-4-mini`) | `notebooks/19_stage6a_competence_lift.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/19_stage6a_competence_lift.ipynb) | Kaggle Free (T4) | ~35–55 min |
| **Stage-6B** (4-Phase Continual STaR RSI, `Qwen3-1.7B`, `K=4`) | `notebooks/20_stage6b_continual_star_rsi.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/20_stage6b_continual_star_rsi.ipynb) | Modal L40S / Kaggle T4 | ~18 min (L40S) |
| **Stage-6C v2** (Zero-Leak Standpoint DPO Cosine, `Qwen3-4B`, `K=3`) | `notebooks/21_stage6c_cognitive_flexibility_dpo.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/21_stage6c_cognitive_flexibility_dpo.ipynb) | Modal L40S / Kaggle T4 | ~26 min (L40S) |
| **Stage-7A** (Bidirectional Cross-Family Parallax `Qwen3 ↔ Phi-4`) | `notebooks/22_stage7a_heterogeneous_parallax.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/22_stage7a_heterogeneous_parallax.ipynb) | Modal L40S / Kaggle T4 | ~17–20 min (L40S) |
| **Stage-7B** (Zero-Backprop Pullback Surgery + `100×` SwiGLU Shear) | `notebooks/23_stage7b_pullback_surgery.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/23_stage7b_pullback_surgery.ipynb) | Modal L40S / Kaggle T4 | ~9–14 min (L40S) |
| **Stage-5C** (Confirmatory Debt A2 + Gate #3 `R_push`, `Qwen3-4B/8B`) | `notebooks/24_stage5c_debt_a2_rpush.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/24_stage5c_debt_a2_rpush.ipynb) | Modal L40S / Kaggle T4 | ~1.2 min (L40S) |
| **Stage-8A** (Strict Blind-Horizon Isolation `Y ⊥ X` & Diff-Witness RSP) | `notebooks/25_stage8a_blind_diff_parallax.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/25_stage8a_blind_diff_parallax.ipynb) | Modal L40S / Kaggle T4 | ~16–34 min (L40S) |
| **Stage-8B** (Dual-Layer `P_G ⊗ Gate #8` + Multi-Site + FP32 `100×` Shear) | `notebooks/26_stage8b_dual_layer_pullback_gate8.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/26_stage8b_dual_layer_pullback_gate8.ipynb) | Modal L40S / Kaggle T4 | ~18–32 min (L40S) |
| **Stage-8C** (Zero-Oracle Autonomous Continual RSI, `Qwen3-4B`, `K=3`) | `notebooks/27_stage8c_autonomous_rsp_star.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/27_stage8c_autonomous_rsp_star.ipynb) | Modal L40S / Kaggle T4 | ~45 min/seed (L40S) |
| **Stage-8D** (Continuous Log-Odds & Hard-Tradeoff Open Debt A2, 4 Models) | `notebooks/28_stage8d_continuous_debt_a2.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/28_stage8d_continuous_debt_a2.ipynb) | Modal L40S / Kaggle T4 | ~5 min (L40S) |
| **Stage-9B** (Standpoint DPO + Law 3 Polyak + FP32 `P_G`-LoRA & `100×` Shear) | `notebooks/29_stage9b_pg_lora_polyak.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/29_stage9b_pg_lora_polyak.ipynb) | Kaggle T4 / Colab A100 | ~10.4h (T4, `K=3`) |
| **Stage-9A** (Domain-Gated Zero-Oracle `RSP-STaR` + Polyak, `K=3`) | `notebooks/30_stage9a_domain_gated_rsp_star.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/30_stage9a_domain_gated_rsp_star.ipynb) | Colab A100 / Kaggle T4 | ~82 min/seed (A100) / ~7.8h (T4) |
| **Stage-9C** (Executable-Verified Blind-Horizon Parallax `Y ⊥ X`) | `notebooks/31_stage9c_verifier_blind_parallax.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/31_stage9c_verifier_blind_parallax.ipynb) | Kaggle T4 / Colab A100 | ~3.3h (T4) |
| **Stage-8D v2** (Unprompted, Logit-Norm-Normalized Debt A2, `20` Models / `11` Lineages) | `notebooks/32_stage8d_v2_unprompted_debt_a2.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/32_stage8d_v2_unprompted_debt_a2.ipynb) | Kaggle T4 / Colab | ~31 min (T4) |
| **Stage-10A v2** (Forward-Only Embodied Allostatic $\mathcal{I}_C$ & Live `10A-5` MeZO) | `notebooks/33_stage10a_embodied_ic_silicon.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/recursiveself/openrecurse/blob/main/notebooks/33_stage10a_embodied_ic_silicon.ipynb) | Colab Pro L4 / A100 | ~2.9h (7A) + ~2.9h (7B) |

---

## Contributing & Two-Part MDL Revision Discipline

OpenRecurse treats its own theoretical and architectural claims as **provisional, falsifiable hypotheses** (Paper B Step 100 & Gate #8). Pull requests adding new model checkpoints, adversarial counterexamples, or architectural patches are welcome and evaluated under:
1. **Two-Part MDL Discipline + Asymmetric Pruning Gate:** $\Delta L_{\mathrm{model}} + \Delta L_{\mathrm{error/vulnerability}} < 0$ (prune diagnostics that fail simpler baselines with an executable witness; hold newly added unverified clauses in Sunset Escrow until discharged).
2. **Appendix A.6 Risk Register:** Run `python scripts/analyze_results.py` on new JSON results to log any triggered claim revisions or Casualty Ledger entries transparently.

## License

Released under the [MIT License](LICENSE) — completely open for academic, personal, and commercial use, modification, red-teaming, and recursive refinement.
