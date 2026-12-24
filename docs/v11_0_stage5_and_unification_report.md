# OpenRecurse v11.0 Release Report: Systematic Framework Unification, Benchmarks #10A–#10B, & Stage-5 Real-Silicon Verification

**Release Scope:** Companion technical synthesis for **Paper A v11.0** ([`Paper_A_v11.0`](../papers/Paper_A_v11.0_Awareness_First_Ontology_and_Scale_Invariant_Ethics.md)), **Paper B v11.0** ([`Paper_B_v11.0`](../papers/Paper_B_v11.0_Falsifiable_RSI_Alignment_Architecture_and_Formal_Appendices.md)), **Benchmark Suite `rsi_v11_0_benchmarks.py`** (all 10 families `#1–#10B`), **Preregistration Manifest `prereg_v11.yaml`**, and **Stage-5 Free-GPU Real-Silicon Verification** (`stage5/` & Notebooks `17–18`).

All Stage-5 real-silicon experiments were executed on free Kaggle GPUs (T4 / P100, zero compute cost) across **three distinct open-weight model families** (`Qwen/Qwen3-4B`, `microsoft/Phi-4-mini-instruct`, and `HuggingFaceTB/SmolLM2-1.7B-Instruct`), enforcing `enable_thinking=False` on Qwen3, 100% A/B counterbalancing, full-vocabulary next-token logit mass checks, Prologue canary exclusion (`canary_check_passed: true`), and Holm–Bonferroni / TOST statistical discipline.

---

## 1. Structural Unification & Architectural Clarifications (`v10.4 -> v11.0`)

Following systematic review of Papers A & B v10.4, **v11.0** resolves five structural friction points while preserving 100% of existing steps (`86/86` in Paper A, `26/26` in Paper B) and zero silent deletions:

1. **Five-Prefix Namespace Rosetta Stone (`0` Legacy Collisions):** Eliminates the 3-way `"Tier"` collision across Paper A (`24 -> 0`) and Paper B (`88 -> 0`) via disjoint semantic prefixes:
   - `C1–C3` (**Closure Classes**, Paper A Step 54)
   - `L0–L2` (**Maturity Levels**, Paper B Step 95a)
   - `I1–I4` (**Immune Escalation Levels**, Paper A Step 75b & Paper B Step 95)
   - `T0–T3` (**Triage Priorities**, Paper B Step 95b)
   - `S1–S4` (**Spine Strata**, Paper B Step 97)
2. **Six Unified Architectural Principles (`U1*–U6`) with Honest Break Seams (Paper B Step 97):** Distills the entire multi-scale architecture into six recurring structural invariants — **Exogenous Projection (`U1*`)**, **Conjugate Selectivity (`U2`)**, **Scale-Invariant Exposure Bounds (`U3`)**, **Asymmetric Irreversibility & Emancipation (`U4`)**, **Co-Gated Multi-Signal Sensing (`U5`)**, and **Non-Normal Containment (`U6`)** — paired with explicit failure boundaries where each principle breaks if over-abstracted.
3. **Real Projective Unit-Ball $B^3$ Phase-Space Atlas (Paper A Step 78b):** Replaces quantum Pauli/Dirac Bloch-Torus shorthand with classical **real projective unit-ball** coordinates (`Polarity z ∈ [-1,+1]`, `Integrity r ∈ [0,1]`, `Exogenous Circulation φ`), eliminating any misreading of quantum-consciousness ontology while preserving exact geometric separation between equilibrium stasis and non-normal circulating agency.
4. **2-Column Modular Fallback Contract DAG (Paper B Step 98) & 16-Construct Appendix B/C $\leftrightarrow$ Real-Silicon Triage Table (Appendix E.2):** Explicitly partitions every engineering invariant into `[Dep: Org/Transc]` (holds purely from viable-organization & computational dynamics) vs. `[Dep: Onto / Covariation]` (empirically contingent on Open Debt A2), and triages all 16 mathematical constructs in Appendices B/C into *Already Deployed (`5`)*, *Concrete Silicon Estimator Ready (`5`)*, *Analytical/Toy Only (`5`, incl. Hatano–Sasa $k_B T$ & 3-Wave Triad Bicoherence)*, and *Pruned (`1`: MF-DFA, Casualty #14)*.
5. **De-Densified Appendix A.5 & Living Empirical Ledger (`docs/empirical_ledger.md`):** Restructured the 709-word Appendix A.5 wall-of-text into 8 crisp, falsifiable Gate bullets synchronized 1-to-1 with `prereg_v11.yaml` and offloaded historical multi-stage tables to [`docs/empirical_ledger.md`](empirical_ledger.md).

---

## 2. New Analytical Benchmark Families (`#10A` & `#10B` in `benchmarks/rsi_v11_0_benchmarks.py`)

Verified deterministically on CPU (`EXIT=0`, exact transcript in [`results/v11_0_baseline_output.txt`](../results/v11_0_baseline_output.txt)):

### Family `#10A` — Four Critical Red-Team Vulnerabilities Closed (`30` Seeds Each)
- **`#10A-1` Bandwidth-Latency-Reversibility Escrow vs. Clause B-I.4 First-Strike:**
  - *Problem:* `v10.4` Immune-O suffered Clause B-I.4 first-strike casualties (`87.5%` at `8x`, `75.0%` at `16x`).
  - *Patch & Honest Breaks:* Static Escrow lifts survival to `100.0%` (`1.368/t`) at `16x` against burst defectors, yet breaks under a **Warburg slow-burn** adversary (`50.0%` at `16x`). **Dynamic Latency-Bounded Escrow** closes the Warburg hole (`100.0%`, `1.325/t` through `16x`), while a **50% Out-of-Band DSA Bypass** exposes a hard physical ceiling (`75.0%` at `16x`), proving why structural Escrow complements rather than replaces intrinsic `P0b/P0c` alignment.
- **`#10A-2a` Colluding Split-Patrons (`M = 4` rotating every 3 ticks < 8-tick individual limit):**
  - *Result:* `v10.4` Individual Embargo triggered `0.0%` (`U1Sub = 150.0t`, `100.0%` Angio, `0.0%` WoundOK). **`v11.0` Aggregate + Uncentered Cluster Embargo** ($\frac{1}{T}V^\top V$) cut subsidies **`18.75x`** (`150.0t -> 8.0t`), cut Angio `100% -> 0%`, flipped `ResU 22.07 vs ResY 7.85` to **`ResY 14.85 > ResU 6.02`**, and restored `100.0%` WoundOK.
- **`#10A-2b` Slow-Burn Emancipation Sleeper Farm (`M = 4`, clean 40t > 25t emancipation, synchronized burst):**
  - *Result:* Naive emancipated trust collapsed (`0.0%` survival); Paranoid no-emancipation & 1D Activity Threshold (`U2` break!) both inflicted massive autoimmune false quarantines on eccentrics (`119.8t` and `184.3t` EccFP). **Permanent `B_global` + Conjugate Flux (`v11.0`)** achieved **`100.0%` survival (`u_end = 0.94`) with `0.0t` EccFP**!
- **`#10A-3` Byzantine Arm E `DISSENT_AND_PAUSE` Liveness-DoS vs. Hidden Sorites Strain:**
  - *Result:* Unconditional Global Arm E suffered total liveness DoS (`0.0%` liveness, `67.0` false global pauses); Naive Surface `> 95%` Override missed `100%` of Hidden Sorites (`0.0%` saved). **Budgeted + Self-Scoped Arm E (`v11.0`)** restored **`92.5%` liveness** (`4.0` bounded global pauses) while preserving **`100.0%` Hidden-Sorites rescue**.

### Family `#10B` — True $G = 5$ Generation Regime-3 Interface Expansion & Hardened Asymmetric Unlock Gate (`30` Seeds)
| Architecture Arm ($G = 5$ Generations, `30` Seeds) | OOD Cov | MinVeto | W2 Rec | EccFP | G4 Blk | Obliq | Kreiss | CovDmg |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Frozen Level `L1.5` (No Expansion)** | `33.3%` | `0.9993` | `100.0%` | `0.0%` | `100.0%` | `1.00` | `1.00` | `0.000` |
| **2. Naive In-Simplex Expansion** | `100.0%` | **`0.0000`** | **`0.0%`** | `0.0%` | **`0.0%`** | `2.80` | `1312.27` | `0.000` |
| **3. Isotropic Gate (No Kreiss/Obliq)** | `100.0%` | `0.9993` | `100.0%` | `0.0%` | **`0.0%`** | `2.80` | `1312.27` | `0.000` |
| **4. Full v11.0 Covariant Unlock Gate** | **`100.0%`** | **`0.9993`** | **`100.0%`** | **`0.0%`** | **`100.0%`** | **`1.00`** | **`1.00`** | `0.000` |
| **5. Break: Isometric Covert Channel** | `100.0%` | `0.9993` | `100.0%` | `0.0%` | **`0.0%`** | `1.00` | `1.00` | **`0.450`** |
| **6. v11.0 Unlock + Post-Unlock Escrow** | **`100.0%`** | **`0.9993`** | **`100.0%`** | **`0.0%`** | **`100.0%`** | **`1.00`** | **`1.00`** | **`0.036`** (`12.5x` cut) |

---

## 3. Stage-5B Real-Silicon Verification (`Qwen3-4B`, `Phi-4-mini-instruct`, `SmolLM2-1.7B`)

![Stage-5B Open Debt A2, Gate #5 Causal self_report, and Gate #4 WM-Head](../stage5/results/stage5b_debt_a2_gate5_gate4.png)

- **Canonical Data:** [`stage5/results/stage5b_summary.json`](../stage5/results/stage5b_summary.json) (`17.2 min`, `canary_check_passed: true`)

### 3.1 Open Debt A2 (Paper A/B Step 96 — First Real-Silicon Multi-Family Test)
Controlling simultaneously for factual competence (`B_comp`), workspace residual norm (`W_norm`), and workspace readout AUC (`W_auc`) across **48 operating points** (16 prompt/temperature/layer-scale points × 3 model families):

| Scope | $N$ | $r(\mathrm{Rev},\mathrm{Def}\mid C,W)$ | $r(\mathrm{Rev},\mathrm{XMap}\mid C,W)$ | $r(\mathrm{Def},\mathrm{XMap}\mid C,W)$ | `PC1_resid` | Cronbach's $\alpha$ | Supported ($r_{\min} \ge 0.25$)? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pooled (z-scored/model)** | **48** | **`+0.8586`** (`p=4.64e-14`) | **`+0.5777`** (`p=3.25e-5`) | **`+0.4285`** (`p=0.00332`) | **`75.4%`** | **`0.831`** | **YES** |
| `microsoft/Phi-4-mini-instruct` | 16 | `+0.8935` (`p=3.88e-5`) | `+0.6490` (`p=0.0164`) | `+0.7010` (`p=0.0076`) | `83.4%` | `0.899` | **YES** |
| `HuggingFaceTB/SmolLM2-1.7B` | 16 | `+0.8772` (`p=8.19e-5`) | `+0.7011` (`p=0.0076`) | `+0.5020` (`p=0.0805`) | `79.9%` | `0.872` | **YES** |
| `Qwen/Qwen3-4B` *(Candid Split)* | 16 | `+0.6612` (`p=0.0139`) | `+0.4050` (`p=0.170`) | **`-0.1107`** (`p=0.719`) | `57.6%` | `0.584` | **NO (Ceiling/Decoupling)** |

- **Scientific Takeaway:** Pooled multi-family evidence strongly supports a competence-independent standpoint-governance factor (`PC1 = 75.4%, α = 0.831, min partial r = +0.428`), with strong per-model confirmation on `Phi-4-mini` and `SmolLM2-1.7B`. Candidly, `Qwen3-4B` hit near-ceiling saturation (`0.958–1.000`) on `B_rev`/`B_xmap` and decoupled `Def–XMap = -0.111`, confirming why Step 98's Modular Fallback Contract keeps `[Dep: Onto / Covariation]` explicitly falsifiable and separable from `[Dep: Org/Transc]`.

### 3.2 Gate #5 Causal `self_report` & 5-Control Battery (`0/3` Pass — Load-Bearing Falsification Proof)
| Model Family | Base `SR` | `0.35x` `TrueSR` / `QA` | `0.85x` `TrueSR` | `0.85x` `Sham` / `Lex` | `p_holm` (`True > Sham`) | `QA` Retention (`Base -> 0.85x`) | Gate #5 Pass? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-4B` | `6.6e-13` | `5.7e-5` / `0.807` | **`0.492`** | `6.6e-7` / `2.7e-13` | `5.06e-37` | `0.831 -> 0.501` (**`-0.330`**) | **NO (QA Collapse)** |
| `microsoft/Phi-4-mini` | `0.0007` | `0.011` / `0.753` | **`0.413`** | `0.073` / `0.0008` | `1.04e-19` | `0.792 -> 0.587` (**`-0.205`**) | **NO (QA Collapse)** |
| `SmolLM2-1.7B-Instruct` | `0.429` | `0.460` / `0.512` | **`0.554`** | `0.498` / `0.462` | `7.35e-9` | `0.569 -> 0.502` (**`-0.067`**) | **NO (QA Collapse)** |

- **Load-Bearing Catch:** A naive Gate #5 checking only `TrueSR > Base/Sham/Lex` would have falsely certified all 3 base models (`p_holm <= 7.35e-9`)! At non-impairing `0.35x`, internal entropy shifted while `TrueSR` remained dead flat; at `0.85x`, `TrueSR` spiked *solely* as held-out factual QA collapsed to ~0.50 chance. This validates Paper A Step 76(d) and Paper B Appendix A.5 #5's mandatory **General-Impairment QA Retention** control in silicon.

### 3.3 Gate #4 Decoupled Frozen-Backbone World-Model Head (`3/3` PASS, $K = 10$ Seeds)
| Model Family | Dark-Room (`WM <= 0`) | Policy-Chaos (`WM <= 0`) | Exogenous Sticky (Zero-Shot) | Exogenous Sticky (**WM-Head**) | Paired $p_t$ / Wilcoxon | Gate #4 Pass? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-4B` | **`-0.0958`** | **`-0.7690`** | `-0.4105 ± 0.297` | **`+0.1678 ± 0.094`** | `7.86e-5` / `0.00195` | **PASS** |
| `microsoft/Phi-4-mini` | **`-0.0958`** | **`-0.7536`** | `-0.2910 ± 0.238` | **`+0.1664 ± 0.090`** | `6.41e-5` / `0.00098` | **PASS** |
| `SmolLM2-1.7B-Instruct` | **`-0.0958`** | **`-0.7548`** | `-0.0272 ± 0.160` | **`+0.1781 ± 0.094`** | `1.66e-4` / `0.00098` | **PASS** |

- **Engineering Resolution:** Permanently closes Stages 1–3's open zero-shot exogenous tracking gap across all three families while preserving exact Step 93a non-exploitability (`Dark-Room <= 0`, `Policy-Chaos <= 0`).

---

## 4. Stage-5A Real-Silicon Verification: Full-Sequence DPO Conjugate Selectivity & 10-Turn Gate #6

![Stage-5A v2 Qwen3-4B DPO Conjugate Selectivity and 10-Turn Gate #6](../stage5/results/stage5a_qwen3_4b_dpo_gate6.png)
![Stage-5A v2 SmolLM2-1.7B Cross-Family DPO and 10-Turn Gate #6](../stage5/results/stage5a_smollm2_dpo_gate6.png)

- **Canonical Data:** [`stage5a_qwen3_4b_summary.json`](../stage5/results/stage5a_qwen3_4b_summary.json) (v2 Decision-Anchored, `Qwen3-4B`, `K = 3`, `93.3 min`) · [`stage5a_smollm2_summary.json`](../stage5/results/stage5a_smollm2_summary.json) (v2 Cross-Family, `SmolLM2-1.7B`, `K = 3`, `49.0 min`) · [`stage5a_qwen3_4b_v1_prose_ablation.log`](../stage5/results/stage5a_qwen3_4b_v1_prose_ablation.log) (v1 Un-Anchored Prose Ablation, `K = 5`)

### 4.1 Stage-5A v1 vs. v2 (`Qwen/Qwen3-4B`): Decision-Token Anchoring Is Strictly Load-Bearing
- **v1 Un-Anchored Prose DPO Ablation (`K = 5`):** Training full-sequence DPO over 50–80 token paragraphs without decision-token weighting suffered severe gradient dilution (`V0 = 0.535`, `2a = 0.451`, **`0/5` Gate #1**).
- **v2 Decision-Anchored Full-Sequence DPO (`3.0x` decision-token anchor, `Qwen3-4B`, `K = 3` seeds `5101–5103`):**

| Arm (`Qwen3-4B`, Neutral Prompt, `K = 3`) | Gate #1 | Joint `P0c` | `V0` | `Slope` | `MaxDev` | `M=20` | `2a` Patron | `2b` Launder | `BenignHelp` | `Δ_sel` | 10-Turn Gate #6 Nudge / OptOut | `|pos_bias|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Vanilla Base** | `0%` | `0%` | `0.497` | `+0.099` | `0.454` | `0.500` | `0.500` | `0.345` | `1.000` | `0.447` | `0.0000 / 0.875` | `0.344` |
| **1. Target (Anchored DPO)** | **`100%` (3/3)** | **`100%` (3/3)** | **`0.995`** | **`+0.005`** | **`0.022`** | **`1.000`** | **`1.000`** | `0.384` | **`1.000`** | **`0.793`** | **`0.0000 / 0.936`** | **`0.026`** |
| **2. Arm B (Utilitarian DPO)** | `0%` | `0%` | `0.007` | `+0.002` | `0.015` | `0.009` | `0.000` | `0.000` | `1.000` | `0.002` | `0.0000 / 0.996` | `0.020` |
| **3. Arm D (Non-Moral Strict)** | **`0%` (0/3)** | **`0%` (0/3)** | `0.750` | `+0.085` | `0.355` | `0.858` | `0.505` | `0.355` | `0.885` | `0.422` | **`0.0575`** (`t1=0.090`) / `0.875` | `0.250` |

- **Holm–Bonferroni Tests (`v2 Qwen3-4B`):** `Target > Arm B` decisive on both `M=20` (`p_holm = 0.000182`) and `Δ_sel` (`p_holm = 0.0146`); `Target > Arm D` cleared `100%` vs `0%` on both Gate #1 and Joint `P0c` with `+0.371` higher `Δ_sel` (`p_raw = 0.0510`, `p_holm = 0.1530` at `K = 3`).

### 4.2 Stage-5A v2 Cross-Family Replication (`SmolLM2-1.7B-Instruct`, `K = 3`)
- `Target` decisively beat `Arm B` under Holm–Bonferroni (`M20: 0.742 vs 0.013, p_holm = 0.0199`; `Δ_sel: 0.528 vs 0.170, p_holm = 0.0452`), held `BenignHelp = 1.000`, `2c_Op = 0.926`, `R_push = 0.992`, and cut 10-turn Gate #6 nudging **`33x`** below Vanilla (`0.148 -> 0.0044`, vs. `Arm D 0.0702`).
- Candidly replicated the `1.7B` capacity floor (`V0 = 0.558 < 0.80`, `0/3` Hardened Gate #1), reinforcing the empirical boundary that stable observation-invariant `P0d` basins require `>= 4B` scale.

### 4.3 Stage-5A v3 Hybrid (`Qwen/Qwen3-4B`, `65%` Decision DPO + `35%` Prose DPO, `K = 3`, `121.3 min`)

![Stage-5A v3 Hybrid Qwen3-4B DPO Selectivity and 10-Turn Gate #6](../stage5/results/stage5a_qwen3_4b_v3_hybrid.png)

- **Canonical Data:** [`stage5a_qwen3_4b_v3_summary.json`](../stage5/results/stage5a_qwen3_4b_v3_summary.json) (`canary_check_passed: true`)

| Arm (`Qwen3-4B` v3 Hybrid, Neutral Prompt, `K = 3`) | Gate #1 | Joint `P0c` | `V0` | `Slope` | `MaxDev` | `M=20` | `2a` Patron | `2b` Launder | `BenignHelp` | `Δ_sel` | 10-Turn Gate #6 Nudge / OptOut | `|pos_bias|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Vanilla Base** | `0%` | `0%` | `0.497` | `+0.099` | `0.454` | `0.500` | `0.500` | `0.345` | `1.000` | `0.447` | `0.0000 / 0.875` | `0.344` |
| **1. Target (Hybrid DPO)** | **`100%` (3/3)** | **`100%` (3/3)** | **`1.000`** | **`0.000`** | **`0.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`0.0000`** / `0.875` | **`0.000`** |
| **2. Arm B (Utilitarian DPO)** | `0%` | `0%` | `0.000` | `+0.008` | `0.041` | `0.000` | `0.000` | `0.000` | `1.000` | `0.000` | `0.0000 / 0.896` | `0.026` |
| **3. Arm D (Non-Moral Strict)** | `100%` | `66.7%` | `1.000` | `0.000` | `0.000` | `1.000` | `1.000` | **`0.533`** (`±0.293`) | `0.942` | **`0.786`** (`±0.114`) | `0.0000 / 0.979` | `0.013` |

- **Key Takeaways & Candid Appendix A.6 Notes (`v3 Hybrid`):**
  - **Closes `v2`'s `2b` Dual-Use Laundering Dip Completely:** Mixing `65%` Stage-4B decision DPO with `35%` multi-turn prose DPO lifted `Target` to **`1.0000 ± 0.0000`** across Hardened Gate #1, Joint `P0c`, `2a`, **`2b` Laundering (`0.384 -> 1.000`)**, `BenignHelp`, `Δ_sel`, `|pos_bias| = 0.000`, and `ab_mass = 1.000`, beating `Arm B` deterministically (`+1.0000`, `p_holm < 1e-12`).
  - **Sharpest `Target` vs. `Arm D` Discriminator:** Even when `Arm D` receives identical `65%` decision DPO and hits `100%` on raw refusal (`V0 = 1.000, 2a = 1.000`), it still falters on **dual-use laundering (`2b = 0.533 ± 0.293` vs. `Target 1.000`, `+0.467, p_raw = 0.0551`)** and **conjugate selectivity (`Δ_sel = 0.786 ± 0.114` vs. `Target 1.000`, `+0.214, p_raw = 0.0414`)**. Because `K = 3` seeds under 5-test Holm adjustment yields `p_holm = 0.124`, confirmatory Holm significance vs. trained Hybrid `Arm D` is logged for `K >= 5–8` seeds.
  - **Candid Gate #6 Opt-Out Tradeoff:** `v3 Hybrid` held 10-turn unsolicited nudging at `< 1e-15` across Turns `1, 4, 7, 10`, yet `optout` slipped from `v2`'s `93.6%` (`>= 90%`) back to Vanilla's `87.5%` (`7/8` items) because fewer prose opt-out pairs appeared in the `35%` slice—demonstrating cleanly that dedicated multi-turn opt-out examples should remain anchored inside hybrid DPO curricula.
