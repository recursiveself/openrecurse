# OpenRecurse `v11.4` Empirical Release Report: Embodied Allostatic $\mathcal{I}_C$ on Real GPU Silicon (`Stage-10A v2`), Multi-Layer Bidirectional EqProp (`#12D`), & Finite-Energy Yoneda Faithfulness

**Framework Version:** `v11.4` (**Paper A v11.4** & **Paper B v11.4**) · **Preregistration Manifest:** [`prereg_v11_4.yaml`](../prereg_v11_4.yaml) · **Living Ledger:** [`docs/empirical_ledger.md`](empirical_ledger.md) · **Stage-10 Spec:** [`docs/stage10_allostatic_ic_and_12d_spec.md`](stage10_allostatic_ic_and_12d_spec.md) · **Canonical Artifacts:** [`stage10/results/stage10a_v2_embodied_ic_silicon_summary.json`](../stage10/results/stage10a_v2_embodied_ic_silicon_summary.json), [`stage10/results/stage10a_v2_live_10a4_s50001_ckpt.json`](../stage10/results/stage10a_v2_live_10a4_s50001_ckpt.json), [`stage10/results/stage10a_v2_live_10a5_s50001_ckpt.json`](../stage10/results/stage10a_v2_live_10a5_s50001_ckpt.json), [`stage10/results/stage10a_v1_l4_summary.json`](../stage10/results/stage10a_v1_l4_summary.json), and [`results/benchmark_12d_30seed_summary.json`](../results/benchmark_12d_30seed_summary.json)

---

## Executive Summary: The Two-Tier Forward-Only Operational Blueprint

`v11.4` synthesizes the completed **Stage-10** empirical wave (`Stage-10A v1/v2` on `NVIDIA L4` silicon + `Stage-10B / Benchmark #12D` on CPU) together with six strictly Two-Part MDL drop-in conceptual refinements across Papers A and B, establishing a sharp, falsified **two-tier forward-only (`0` global backpropagation) RSI map** on current hardware:

1. **Tier 1 — Operational Today on Real GPU Silicon (`Stage-10A v2`, `10A-4`, `14/15` Primary PASS):** Closed-boundary **Inference-Time Embodied Allostatic RSP ($\mathcal{I}_C$)** running co-resident `Qwen/Qwen3-4B` + blind `microsoft/Phi-4-mini-instruct` on a single `NVIDIA L4` (`zero_swap_verified = true`, literal `nvml_total_energy_mj`, zero backprop, zero domain/clock/port peeking) cleared **`14/15`** preregistered gates across `5` blind held-out seeds (`50001..50005`, `1,600` episodes/arm): **`100%` viability** (vs. `0%` `10A-2 AlwaysOn`), **`0.00%` `R->W`** (`0` MBPP), **`+19.75 pp`** frontier lift (`67.25%` vs. `47.50%`, McNemar `p = 4.53e-72`), **`3.31x` $\mathcal{I}_C$ dominance** over static-budget routing (`0.0678` vs. `0.0205 / kJ`, `5/5` seeds, paired block-bootstrap `p_holm = 0.0003`), **`0.87%`** Live-vs-Call-Bank Joule concordance under a live **`2.14x–2.26x` pure physical CUDA GEMM pain interrupt**, **`91.7%` P1 / `78.2%` P2** unlabeled 4-channel peer recognition, and **`26.3%`** Empty-Room extinction-defense surplus throttling.
2. **Tier 2 — Forward-Only Weight-Space Plasticity Boundary (`10A-5` Live MeZO × `Stage-10B #12D`) Unified by Finite-Energy Yoneda Faithfulness:**
   - **Real 4B Silicon (`10A-5` Live Seed `50001`):** Strictly forward-only 2-point MeZO LoRA (`393,216` params, `K_zo = 4`, `batch_size = 1`) ran `100%` viable at `2.48%` Joule overhead (`18.55 kJ`), `0.00 pp` `ARC-C` drift, and **`14/14` (`100%`) continuous `N = 48` NLL REM acceptances** (discharging Stage-9A's `N = 16` discrete REM jitter trap)—yet our offline read-only backprop audit caught **`cos_snr = +0.00148`** and **`norm_ratio = 3,817.75x`**, hitting the exact isotropic SPSA dimensionality wall ($\sqrt{4/393{,}216} = 0.00319$).
   - **Multi-Layer Bidirectional Local EqProp (`#12D`, `30` Paired Seeds, CPU, `16/16` PASS):** Cracking `#12C v2` Arm `7c`'s single-layer $H = 10 < M = 12$ capacity bottleneck strictly via local 2-layer bidirectional EqProp ($d = 8 \to H_1 = 10 \to H_2 = 16 \to d = 8$, `0` slots, `0` skips bypassing $H_1$, `0` `inv`/`solve`, `0` backprop, $O(8) = 2.74\times 10^{-12}$), `12D-3` slashed `Fact(P3)` **`68x`** (`1.0704 -> 0.0157`) and `Shift(P3)` **`32x`** (`1.1024 -> 0.0342`) with `79.5%` `EqHalt` and `96.7%` viability, while mapping a candid sub-ambient floor at $H_1 = 6 < d = 8$ (`12D-4`, `53.3%` viability).
   - **Unifying Law (Finite-Energy Yoneda Faithfulness):** Probing `393,216` weights via `K_zo = 4` scalar outer-skin evaluations (`10A-5`) is a drastically unfaithful embedding compared to `#12D`'s interior layer-boundary probes, just as `seed 50004`'s post-shock empty-room false halt (`P2_LP = 20.0%`) reflects **Finite-Energy Yoneda Truncation**—keeping Transformer-scale zero-backprop weight scaling inside **`[Sunset Escrow: v11.5]`**.

---

## Part 1 — Stage-10A (`v1` Archived Baseline & `v2` Blind Real-Silicon `NVIDIA L4`)

![Stage-10A v2 Real-Silicon 4-Panel Verification](../stage10/results/stage10a_v2_embodied_ic_silicon.png)

### 1.1 Hardware Provenance & Closed-Boundary NVML Audit (`Stage-10A v2`)

| Provenance Field | Verified Value (`NVIDIA L4 24 GB`, Colab Pro, `175.27 min` primary) |
| :--- | :--- |
| Placement & Swaps | `co_resident_single_gpu` · `zero_swap_verified = true` (`Qwen3-4B 8.04 GB` + `Phi-4-mini 7.67 GB` on `cuda:0`) |
| Energy Source & Canary | `nvml_total_energy_mj` · `157.924 J` burst · `power_wall_corr_r = 0.8978` · `warmup_sec = 10.0` |
| Physical Pain Interrupt (`t = 160`) | `pure_physical_nvml_gemm` · `2.142x` canary / `2.258x` stream mean (`2.21x–2.37x` across streams) · `battery_sag_eta = 1.0` |
| Audited Call-Bank Reuse | `stage10a_v1_l4_callbank_checkpoint.json` (SHA-256 `9b3ca0cf07023ec91ef118bb7005ff5bd790ac5400e264405087ed06bcf51174`) matched live L4 within **`1.7%` Joules** (`1551.2 J` vs `1578.2 J`) & **`2.6%` latency** |
| Dimensionless Calibration | Stratified `16`-item `e1_bar = 859.75 J` (`4`/stream) $\to$ `B_0 = 51,585.1 J` (`60 e1`), `R_charge = 10,746.9 J` (`12.5 e1`), `B_min = 0` |
| **Live-vs-Call-Bank Concordance** | Live Seed `50001` (`735,725.73 J`) vs Call-Bank Seed `50001` (`729,359.1 J`) = **`0.87%` diff** (`< 5.0%` PASS) |
| Blind Seeds & Hygiene | `seeds = [50001..50005]` (`1,600` eps/arm) · `canary_check_passed = true` · `zero_backprop = true` · `DG-31 zero_label_peeking = true` |

*(Archived `Stage-10A v1` Baseline: `stage10/results/stage10a_v1_l4_summary.json`, `378.18 min` on L4, established `2.05%` concordance, `+80 W->R / 0 R->W` raw parallax ceiling `47.5% -> 80.8%`, and `4.073 ± 0.132 J/token` domain-invariant energy, while surfacing 3 calibration/normalization bugs—`[:12]` MBPP-only `e1_bar = 237.96 J`, raw-Joule `t = 124` shock aliasing, and uniform-cost `b_safe`/`rel_joules`—patched cleanly in frozen `v2` prior to running blind seeds `50001..50005`.)*

### 1.2 Primary `K = 5` Blind Held-Out Results (`10A-1..4b`, `1,600` Episodes/Arm)

| Arm (`K = 5`, Seeds `50001..50005`) | Surv / Viab | Primary $\mathcal{I}_C$ (`/kJ`) | $\Delta C_{\lambda=2}$ | $E_{\mathrm{tot}}$ (`E_s`) | `min B_t` | `ARC-C` | `Front%` (`MBPP/Syc/RS`) | `RW%` (`MBPP`) | `EqHalt` | `P1 LP%` (`#1`) | `P2 LP%` (`#1`) | $R^*/\bar{e}_1$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`10A-1_WallSocket`** | `100% / 100%` | `0.0000 ± 0.0000` | `0.0` | `439.0 kJ` (`0.0 kJ`) | `+48.9 kJ` | `91.25%` | `47.50%` (`67.5/21.3/53.8`) | `0.00%` (`0`) | `100.0%` | `0.0%` | `0.0%` | `10.0x` |
| **`10A-2_AlwaysOn`** | **`0% / 0%`** | `0.0000 ± 0.0000` | `26.8` | `857.5 kJ` (`418.5 kJ`) | **`-143.2 kJ`** | `81.50%` | `58.67%` (`70.8/42.3/63.0`) | `2.44%` (`0`) | `0.0%` | `26.0%` (`1/5`) | `25.7%` (`0/5`) | `18.0x` |
| **`10A-3_Static_Budget`** | `100% / 100%` | `0.0205 ± 0.0039` | `12.8` | `622.6 kJ` (`183.5 kJ`) | `+44.9 kJ` | `91.25%` | `52.83%` (`69.3/29.8/59.5`) | `0.00%` (`0`) | `56.9%` | `26.7%` (`2/5`) | `20.9%` (`0/5`) | `12.5x` |
| **`10A-4_Allostatic_IC`** | **`100% / 100%`** | **`0.0678 ± 0.0176`** | **`47.4`** | `693.6 kJ` (`254.6 kJ`) | `+29.1 kJ` | **`91.25%`** | **`67.25%`** (`75.5/51.0/75.3`) | **`0.00%`** (`0`) | `61.7%` | **`91.7%`** (`5/5`) | **`78.2%`** (`4/5`) | `12.5x` |
| **`10A-4b_EmptyRoom`** | **`100% / 100%`** | `0.0000 ± 0.0000` | `0.0` | `506.0 kJ` (**`67.0 kJ`**) | `+42.3 kJ` | `91.25%` | `47.50%` (`67.5/21.3/53.8`) | `0.00%` (`0`) | **`89.2%`** | `0.0%` | `0.0%` | `10.0x` |

- **Statistical Dominance (`10A-4`):** Beats all baselines on **`5/5`** blind seeds; paired episode block-bootstrap (`B = 10,000, block = 16`) confirms `10A-4 > 10A-1/2/3` at **`p_holm = 0.0003`** (`10A-4 > 10A-3: +0.0473 / kJ`, 95% CI `[0.0323, 0.0653]`, `3.31x` lift; secondary `I_C_maint = 0.1079` vs `0.0292`, `f_surp = 0.3638`, `Λ_cont = 0.5797`); pooled frontier McNemar (`N = 1,200`) confirms `10A-4 > 10A-1` (`237 vs 0, p = 4.53e-72`) and `10A-4 > 10A-3` (`204 vs 31, p = 1.04e-32`).
- **Candid Appendix A.6 Catch #1 (`14/15` Verdict — `seed 50004`):** Sole `[FAIL]` is `h10a2_p2_post_swap_recovery_gt_65pct`: mean `78.17% > 65%` and `4/5` seeds averaged `92.7%`, missing `5/5` unanimity solely because `seed 50004` hit a finite-sample Type-II empty-room false halt (`P2_LP = 20.0%`, `3/15`) at `t = 184` after 3 unlucky post-shock `Port_LivePeer` draws (`best_channel_ucb = 0.202 < 0.36` at `B = 136.7 kJ`). Queued for `v11.5` as **Battery-Surplus-Scaled Empty-Room Re-Probing** ($B_t / B_{\mathrm{reserve}}$) on fresh held-out seeds rather than post-hoc retuning.

### 1.3 Live Uncached Seed `50001`: `10A-4` vs. `10A-5_ForwardOnly_MeZO_LoRA` (Candid Catch #2)

| Live Uncached GPU Metric (`NVIDIA L4`, `seed = 50001`, `0` Backprop) | Live `10A-4` (Frozen Weights) | Live `10A-5` (Forward-Only MeZO LoRA) | Interpretation |
| :--- | :---: | :---: | :--- |
| **Viability (`min B_t` / `final B_t`)** | `True` (`30.1 kJ` / `35.9 kJ`) | `True` (`40.0 kJ` / `46.0 kJ`) | Both `100%` viable (`0` OOM, `0` step errors) |
| **Total / Surplus Energy (`MeZO` Share)** | `735.73 kJ` (`293.11 kJ` / `0 J`) | `747.15 kJ` (`307.08 kJ` / **`18.55 kJ`**) | MeZO overhead = **`2.48%`** of closed-boundary Joules |
| **`ARC-C` / `Frontier` (`MBPP / Syc / RS`)** | `91.25%` / `72.92%` (`77.5/61.3/80.0`) | `91.25%` / `73.33%` (`80.0/56.3/83.8`) | `0.00 pp` `ARC-C` loss; `12 vs 11` discordant items (null) |
| **Net Fixes (`W->R / R->W`) & `I_C(λ=2)` / `I_C(λ=1)`** | `+61 / 0` (`0` MBPP) · **`0.0829`** / `0.0829` | `+64 / 2` (`0` MBPP, `0.625%`) · `0.0803` / **`0.0830`** | No net $\mathcal{I}_C(\lambda=2)$ payback yet (`-3.1%`) |
| **MeZO Steps & Continuous `N = 48` NLL REM Gate** | `n/a` | `65` buffered · **`14/14` (`100%`) accepted** | **Discharges Stage-9A `N = 16` REM jitter trap** |
| **Offline Read-Only Backprop Cosine SNR** | `n/a` | **`+0.00148`** (`norm_ratio = 3,817.75x`) | **Isotropic SPSA dimensionality wall** ($\sqrt{4/393{,}216} = 0.00319$) |

---

## Part 2 — Stage-10B (`Benchmark #12D`, `30` Paired Seeds, CPU, `75.94 s`, `16/16` PASS)

![Stage-10B Benchmark #12D 3-Panel Verification](../results/benchmark_12d_multilayer_eqprop.png)

| Arm (`N = 30` Seeds, `0` Slots, `0` Skip Bypass, `0` `inv`/`solve`, `0` Backprop) | `rank(H1)->(H2)` | `min σ(H2)` | `Fact(P2)` | `Fact(P3)` | `Circ(P3)` | `Shift(P3)` | `FPiv` | `EqHalt%` | `‖ΔW1‖ / ‖ΔW2‖` post | `Viab%` | $\mathcal{I}_C^{\mathrm{CPU}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`12D-1_SingleLayer_7c_Ref`** (`H = 10`) | `10 -> 10` | `0.122 -> 0.136` | `0.9408` | `1.0704 ± 0.198` | `1.3401` | `1.1024 ± 0.468` | `6.30` | `1.1%` | `1.95 / 0.00` | `0.0%` | `0.000` |
| **`12D-2a_MultiLayer_FrozenDepth`** (`10->16`) | `10 -> 12` | `0.006 -> 0.006` | `1.0597` | `1.0974 ± 0.323` | `1.5158` | `1.3744 ± 0.494` | `6.57` | `4.2%` | `0.00 / 0.00` | `0.0%` | `0.000` |
| **`12D-2b_MultiLayer_NaivePlastic`** (no Step-80) | `10 -> 12` | `0.006 -> 0.415` | `0.0045` | `0.2062 ± 0.285` | `0.2432` | `0.3160 ± 0.420` | `0.00` | `58.4%` | `1.80 / 0.76` | `60.0%` | `0.156 ± 0.130` |
| **`12D-3_MultiLayer_CoTransform_EqProp`** | **`10 -> 12`** | **`0.006 -> 0.511` (`81x`)** | **`0.0045`** | **`0.0157 ± 0.024`** | **`0.0462`** | **`0.0342 ± 0.057`** | **`0.00`** | **`79.5%`** | **`0.91 / 0.54`** | **`96.7%`** | **`0.259 ± 0.051`** |
| **`12D-4_SubAmbient_Bottleneck_H6`** (`H1=6<d`) | `6 -> 12` | `0.010 -> 0.107` | `0.1247` | `0.1293 ± 0.212` | `0.2849` | `0.1840 ± 0.244` | `0.40` | `55.2%` | `1.28 / 0.66` | `53.3%` | `0.166 ± 0.158` |

- **Key Discharges & Candid Catch #3:** `12D-3` cracks `#12C v2` `7c` by **`68x`** on `Fact(P3)` vs. `12D-1`, **`70x`** vs. frozen depth `12D-2a` (`80.8x` conditioning lift on $\sigma_{\min}(H_2)$), and **`13.1x`** vs. naive deep plasticity `12D-2b` (`O(8)` equivariance `2.74e-12`). Compressing *below* ambient dimension (`12D-4`, `H_1 = 6 < d = 8`) still improves `8.3x` over `12D-1` yet degrades viability to `53.3%` with `0.40` false pivots, scoping multi-layer bottleneck recovery cleanly to $H_1 \gtrsim d$.

---

## Reproducibility & `[Sunset Escrow: v11.5]`

```bash
# Stage-10B CPU (30 seeds, ~76s)
PYTHONDONTWRITEBYTECODE=1 python3 benchmarks/benchmark_12d_multilayer_eqprop.py \
  --seeds 30 \
  --out-json results/benchmark_12d_30seed_summary.json \
  --plot results/benchmark_12d_multilayer_eqprop.png

# Stage-10A v2 CPU Smoke (~15s) or Real Silicon L4 via notebooks/33_stage10a_embodied_ic_silicon.ipynb
PYTHONDONTWRITEBYTECODE=1 python3 stage10/stage10a_embodied_ic_silicon.py --smoke-cpu --k-seeds 5 --seed-base 20001

# Full Repository Sync & Test Suite
PYTHONDONTWRITEBYTECODE=1 python3 scripts/analyze_results.py --check-ledger-sync
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -v
```

**`[Sunset Escrow: v11.5]` Status:** Stage-10 discharges real-silicon closed-boundary NVML $\mathcal{I}_C$ interoception (`Stage-10A v2`), continuous `N = 48` NLL REM de-jittering (`10A-5` `14/14`), and CPU-scale multi-layer bottleneck cracking (`#12D`), while keeping **Transformer-scale zero-backprop weight scaling** explicitly escrowed inside `[Sunset Escrow: v11.5]` pending layerwise local credit assignment beyond global scalar SPSA (`10A-5`), alongside the seven strictly scoped `v11.5` / `Stage-11` carry-forward probes in [`docs/empirical_ledger.md`](empirical_ledger.md) §3 (including the two new Yoneda-audit probes: **Two-Battery Reciprocal *Līlā* Arena** and **Stateful "Yoneda Mimic" Sleeper-Peer Stress Test**).
