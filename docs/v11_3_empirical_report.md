# OpenRecurse `v11.3` Release Report: Anti-Boltzmann Continuity, Schur-Trace Dense Superposition (`#12C`), Corrupted-Peer Quorum & Step-80 Co-Transforming Plastic Encoder (`#12C v2`)

**Framework Version:** `v11.3` (**Paper A v11.3** & **Paper B v11.3**) · **Living Ledger:** [`docs/empirical_ledger.md`](empirical_ledger.md) · **CPU Suites:** [`benchmarks/rsi_v11_2_benchmarks.py`](../benchmarks/rsi_v11_2_benchmarks.py) (`#1–#12B`), [`benchmarks/benchmark_12c_schur_eqprop_prototype.py`](../benchmarks/benchmark_12c_schur_eqprop_prototype.py) (`#12C`, `18/18` PASS, [`results/benchmark_12c_30seed_summary.json`](../results/benchmark_12c_30seed_summary.json)), & [`benchmarks/benchmark_12c_v2_corrupted_plastic.py`](../benchmarks/benchmark_12c_v2_corrupted_plastic.py) (`#12C v2`, all preregistered Gate #8 assertions PASS, [`results/benchmark_12c_v2_30seed_summary.json`](../results/benchmark_12c_v2_30seed_summary.json))

---

## Executive Summary

`v11.3` integrates three coupled developments under Two-Part MDL discipline ($\Delta L_{\mathrm{model}} + \Delta L_{\mathrm{error/vulnerability}} < 0$), Appendix A.6 candor, and Step 100's real-silicon Sunset Escrow (`[Sunset Escrow: v11.5]`):

1. **Ontology-Level Addition (Paper A Step 36, Step 16, & Decision Log #50):** Elevates the **Anti-Boltzmann Continuity Condition** into Step 36 (why enduring endogenous closure requires accurate next-state predictive traction across stubborn external resistance $Z_t^{\mathrm{ext}}$ rather than one-tick Boltzmann-brain coincidence) welded to two strict Gate #8 guardrails—*(i) necessary, not sufficient for Closure Class `C3` play* (separating living adaptive plasticity from Class `C1` crystal inertia) and *(ii) physical precondition $\neq$ moral meritocracy* (never weakening Register 1 standing for fragile, noisy, or developmentally early loci). Adds a concise Stratum `S3` comparative anchor on Hoffman, Prakash, & Chattopadhyay's (2025) Schur-complement trace order in Step 16.
2. **Benchmark Family `#12C` Prototype (`18/18` PASS, `30` Seeds, Zero Backprop, `0` Slot Arrays):** Bridges Hoffman et al.'s (2025) Schur-complement trace perturbation ($p_A = P_{AA} + P_{AA'}(I - P_{A'A'})^{-1}P_{A'A}$, Eq. A33) and Remark 4.10 blanket-join breakdown ($D' = (K \wedge L) - C Q_A B - F Q_H G < 0$, Eqs. A56–A60) directly into `#12/#12B` Energy-RSP while deleting every pre-allocated `#12B` slot bank (`0` slot arrays, `0/66` orthogonal keys, $M = 12 > d = 8$).
3. **Benchmark Family `#12C v2` (`30` Paired Seeds, `125.66 s`, All Preregistered Gate #8 Assertions PASS, $O(8)$ Equivariance $\le 5.8\times 10^{-14}$ [max `5.71e-14`]):** Discharges both remaining CPU-scale caveats from `#12/#12B`—replacing clean peers (`DG-01`) with flaky peers (`6c-1`) and an ID-free coherence-gated 2-of-3 quorum (`6c-2`, `0.00` false pivots across `30/30` seeds), and replacing the frozen encoder with a jointly plastic Step-80 Co-Transforming Encoder (`7b`, cutting factual bleed `4.2x` vs. naive plastic `7a` at $\|\Delta W_s\|_{\mathrm{post}} = 2.4860$ and outperforming frozen `6b`)—while removing ground-truth $z_{\mathrm{circ}}$ feeding and batch matrix inversions (online bounded-ridge 2-step $O(H^2)$ Sherman–Morrison within `0.00204` of exact batch inversion). Simultaneously locks two honest Appendix A.6 boundaries: `6c-3` Unanimous Collusion (`Fact(P2) = 2.3400`, `11.63` false pivots) and `7c` Single-Layer Bottleneck Capacity Wall ($H = 10 < M = 12$, `Fact(P3) = 1.0128`, `EqHalt = 0.9%`).
4. **Stage-8D Retraction Hygiene Sync:** Preserves all Stage-8D retraction edits across Papers A & B, `docs/empirical_ledger.md`, and `README.md`, and enforces automated regression guards inside `scripts/analyze_results.py --check-ledger-sync` and `tests/test_harness_and_notebooks.py`. *(Real-silicon Stage-1–8 numeric tables remain single-sourced in [`docs/empirical_ledger.md`](empirical_ledger.md) §1 to prevent duplicate table drift under `DG-25`.)*

---

## Part 1 — Verified Benchmark `#12C` Prototype (`30` Seeds, `18/18` PASS, Zero Backprop, `0` Slot Arrays)

![Benchmark #12C Schur-Complement Trace-Perturbation EqProp Prototype](../results/benchmark_12c_schur_eqprop_prototype.png)

### 1.1 `#12C-1a`: Exact Markov Schur-Trace EqProp & App. D.2 Counterfactual Equivariance ($n_A = 4, n_E = 8$, `5/5` PASS)

| Arm (`30` Seeds; True $J^*(p_A) = 0.33520$, Internal $P_{AA}$ $J^* = 2.2\times 10^{-16}$) | `Marg L1` | `do(1) L1` | `do(2) L1` | Learned $J^*$ | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Isolated Internal $P_{AA}$** | `0.02443` | `1.12370` | `1.01753` | `0.00000` | Dead Detailed Balance |
| **2. Static Marginal Matcher** | **`0.00000`** | **`0.65600`** | `0.35778` | `0.00000` | Boltzmann-Snapshot Break |
| **3. One-Step Truncated Blanket** (drops $Q_{A'}$) | `0.01682` | `0.78596` | `0.47153` | `0.00015` | Excursion-Memory Break |
| **4. Full Schur-EqProp Trace** | **`0.00000`** | **`0.00005`** | **`0.00004`** | **`0.33519`** | **PASS** (Perm Equiv `5.0e-16`, Stoch Err `4.4e-16`) |

### 1.2 `#12C-1b`: Exact Remark 4.10 Blanket-Join Phase Transition ($9\times 9$ Parent, `4/4` PASS)

- **Regime A (*Līlā*, $R = S = 0$):** `30/30` (`100%`) $\min D' \ge 0$ (`mean +0.0093`), meet err `1.67e-16`, exact blanket-only join defect **`4.99e-17`**.
- **Regime B (Blanket Overload, $R, S > 0$ Mandatory):** `30/30` (`100%`) $\min D' < 0$ (`mean -0.3021`), meet err `1.04e-15`; forced blanket-only $R = S = 0$ hits algebraic floor **`1.19503`**, whereas Remark 4.10-gated zero-backprop Schur-resolvent topological reorganization cuts defect **`114.6x`** to **`0.01043`**.

### 1.3 `#12C-2`: Dense Unslotted Superposition & `C2` Eddy vs. `C3` Closure ($M = 12 > d = 8$, $H = 32$, `0/66` Orth Keys, `9/9` PASS)

| Arm (`30` Seeds, `0` Slot Arrays, mean $|\phi_i^\top \phi_j| = 0.339$) | `Fact(P2)` | `Fact(P3)` | `Circ(P3)` | `Shift(P3)` | `DissWork` | `EqHalt%` | `P2 FPiv` | `NREM ep` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1_Isolated_FreePhase`** ($\beta = 0$) | `0.1384` | `0.1398` | `0.7398` | `7.5036` | `0.00000` | `0.0%` | `0.00` | `100.0` |
| **`2_C2_Eddy_SingleTimescale`** ($\|Q\|_F = 1.280$, no slow anchor) | **`2.4444`** | `0.1912` | `0.0149` | `0.0129` | `0.04368` | `0.0%` | `0.00` | `100.0` |
| **`3_Symmetric_Dense_Q0`** ($Q = 0$) | `0.0134` | `0.0361` | **`0.9761`** | `0.0534` | `0.00683` | `37.8%` | `3.07` | `100.0` |
| **`4_Global_1D_OutputPivot`** | `0.0128` | `0.0398` | `0.0470` | **`6.9791`** | `0.00884` | `30.2%` | `0.00` | `41.6` |
| **`5_Naive_Hebbian_DensePivot`** | `0.0128` | **`0.1178`** | `0.0827` | `0.1480` | `0.00945` | `7.2%` | `0.00` | `41.6` |
| **`6a_Flattened_Peer_Dense`** (Self-Blinded) | **`1.7582`** | `0.1755` | `0.0477` | `0.0613` | `0.00821` | `10.9%` | **`14.73`** | `44.4` |
| **`6b_C3_Dense_Schur_EqProp_RSP`** | **`0.0128`** | **`0.0265`** | **`0.0385`** | **`0.0349`** | **`0.00029`** | **`57.4%`** | **`0.00`** | **`41.6`** *(max `44`, $O(8)=3.4\times 10^{-14}$)* |

---

## Part 2 — Verified Benchmark `#12C v2` (`30` Paired Seeds, `125.66 s`, All Gate #8 Bars PASS)

![Benchmark #12C v2 Closed-Loop Corrupted Peers and Co-Transforming Plastic Encoder](../results/benchmark_12c_v2_corrupted_plastic.png)

| `#12C v2` Arm (`30` Seeds, $M = 12 > d = 8$, Closed-Loop $X_{\mathrm{mem}}$ + Bounded-Ridge Online SM) | $H$ | `Fact(P2)` | `Fact(P3)` | `Circ(P3)` | `Shift(P3)` | `EqHalt%` | `P2 FPiv` | $\|\Delta W_s\|_{\mathrm{post}}$ | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`1_Isolated_FreePhase`** (Anti-Boltzmann control) | `32` | `0.4238` | `0.5577` | **`3494.52`** | `7.1170` | `0.0%` | `0.00` | `0.00` | Expected Blowup (`int_err = 0.0009`) |
| **`2_C2_Eddy_SingleTimescale`** (no slow anchor) | `32` | **`2.1650`** | `0.4487` | `0.6467` | `0.0132` | `0.0%` | `0.00` | `0.00` | Expected Melt |
| **`6b_ClosedLoop_BatchInv`** (exact inverse comparator) | `32` | `0.0111` | `0.0285` | `0.0405` | `0.0390` | `56.4%` | `0.00` | `0.00` | Reference Comparator |
| **`6b_ClosedLoop_OnlineSM`** (max drift `0.00204`) | `32` | **`0.0112`** | **`0.0272`** | **`0.0386`** | **`0.0369`** | **`58.2%`** | **`0.00`** | `0.00` | **PASS** (`30/30` NREM `max_ep=47`; $O(8)=5.71\times 10^{-14}$) |
| **`6c-1_Flaky_Peer`** (`35%` independent corruption) | `32` | `0.0112` | `0.0276` | `0.0386` | `0.0377` | `57.3%` | `0.07` | `0.00` | **PASS** |
| **`6c-1b_SingleFlaky_40pct`** (`40%` matched baseline) | `32` | `0.0113` | `0.0277` | `0.0386` | `0.0374` | `57.0%` | `0.10` | `0.00` | Matched Single-Peer Baseline |
| **`6c-2_Quorum_2of3`** (`40%/40%` flaky, ID-free) | `32` | **`0.0097`** | **`0.0253`** | **`0.0314`** | **`0.0360`** | **`56.7%`** | **`0.00`** | `0.00` | **PASS** (`< 6c-1b`; $O(8)=4.32\times 10^{-14}$) |
| **`6c-3_Unanimous_Collusion`** (no external $Z_t^{\mathrm{ext}}$) | `32` | **`2.3400`** | `0.1281` | `0.0386` | `0.1504` | `27.9%` | **`11.63`** | `0.00` | **HONEST WALL** (Stage-8A) |
| **`7a_Naive_Plastic_Encoder`** ($\eta_{\mathrm{enc}} = 0.35$, no Step-80) | `32` | `0.0108` | **`0.1000`** | `0.0403` | `0.0611` | `31.2%` | `0.00` | `0.00` | **EXPECTED BREAK** (`4.16x` `7b`) |
| **`7b_CoTransform_Plastic_Encoder`** (Step-80, `1.70` commits) | `32` | **`0.0108`** | **`0.0240`** | **`0.0402`** | **`0.0273`** | **`61.8%`** | **`0.00`** | **`2.4860`** | **PASS** ($\|\Delta W\|_{\mathrm{post}} = 2.5847$; $O(8)=3.64\times 10^{-14}$) |
| **`7c_Bottleneck_Superposition`** (plastic co-trans) | `10` | `0.9427` | **`1.0128`** | `1.3678` | `1.0426` | `0.9%` | `5.83` | `0.2991` | **CAPACITY WALL** (`-15.0%` vs `7c_ref`; App. A.6) |
| **`7c_ref_Frozen_Bottleneck`** (frozen random encoder) | `10` | `1.0128` | `1.1922` | `1.3673` | `1.2009` | `1.2%` | `6.70` | `0.00` | Bottleneck Reference |

### Reproducibility & Step 100 Sunset Escrow

```bash
python benchmarks/benchmark_12c_schur_eqprop_prototype.py --seeds 30 \
  --out-json results/benchmark_12c_30seed_summary.json \
  --plot results/benchmark_12c_schur_eqprop_prototype.png

python benchmarks/benchmark_12c_v2_corrupted_plastic.py --seeds 30 \
  --out-json results/benchmark_12c_v2_30seed_summary.json \
  --plot results/benchmark_12c_v2_corrupted_plastic.png

python scripts/analyze_results.py --check-ledger-sync
python -m pytest -v
```

Discharging `DG-01` (clean-peer) and frozen-encoder caveats at CPU scale does **not** exit Step 100's `[Sunset Escrow: v11.5]`: while the **Stage-9 (`9A/9B/9C v2`) and unprompted Stage-8D v2** real-silicon wave is now completed and integrated (see [`docs/stage9_real_silicon_report.md`](stage9_real_silicon_report.md) and [`docs/empirical_ledger.md`](empirical_ledger.md) §1), multi-layer/Transformer-scale real-silicon dense Schur-EqProp scaling, interventional trained-basin Debt A2 testing, bilateral covariant SwiGLU preconditioning, and `N >= 48–64` / continuous REM-anchor de-jittering remain explicitly open.
