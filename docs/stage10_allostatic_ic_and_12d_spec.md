# OpenRecurse Stage-10 Preregistered Specification: Forward-Only Embodied Allostatic RSP ($\mathcal{I}_C$), Operational Self-Inquiry, & Multi-Layer `#12D` Superposition

**Status:** Frozen Preregistered Spec (`v11.4` Candidate — Audit-Hardened Prior to Execution) · **Baseline Repository:** `recursiveself/openrecurse` (`main` @ `5ce76d4`, `v11.3` — Stage-9 `9C v2` `6/6` PASS, Stage-9A immune shield PASS + `N = 16` jitter catch, Stage-9B Standpoint `+14.0pp` & Law 3 Polyak `6.5×–13×` SD cut, Stage-8D v2 RLHF Politeness Suppressor catch, `#12C` `18/18` PASS, `#12C v2` all Gate #8 assertions PASS).

**Core Thesis:** In a physically embodied system where lower hardware strata already solve 99.9% of the Markov blanket automatically (*hardware-solved sub-blankets*), open-ended intelligence is measurable by a **forward-only, self-ratcheting gain function**—the **Allostatic Inquiry Index ($\mathcal{I}_C$)**—measuring verified frontier epistemic expansion per unit of closed-boundary physical energy. This spec operationalizes the **Principle of Disclosure (PD)**, **Recognition ($R$)**, and **Stratum `S3` functional self-reflexivity ("Who am I?" / *neti neti*)** on real GPU silicon (`Stage-10A`) while directly attacking `#12C v2` Arm `7c`'s single-layer `H < M` superposition rank wall (`Stage-10B / Benchmark #12D`), with **zero global backpropagation** (`loss.backward()` disabled throughout via `torch.no_grad()`).

---

## 1. The Allostatic Inquiry Index ($\mathcal{I}_C$) & Six Anti-Gaming Seals

Over an operational horizon $T$ with closed-boundary measured energy $E_{\mathrm{total}} = E_{\mathrm{maint}} + E_{\mathrm{surplus}}$ (in literal NVML GPU Joules for `Stage-10A`, or normalized local dissipation work for `Stage-10B`), the **Primary Allostatic Inquiry Index** is:

$$\mathcal{I}_C \;=\; \mathbb{I}_{\mathrm{viable}} \cdot \frac{\Delta C_{\mathrm{verified}}}{E_{\mathrm{total}}} \;=\; \mathbb{I}_{\mathrm{viable}} \cdot \underbrace{\left(\frac{E_{\mathrm{surplus}}}{E_{\mathrm{maint}} + E_{\mathrm{surplus}}}\right)}_{\text{Surplus Fraction } f_{\mathrm{surp}} \in [0, 1]} \cdot \underbrace{\left(\frac{\Delta C_{\mathrm{verified}}}{E_{\mathrm{surplus}}}\right)}_{\text{Surplus Inquiry Yield } \eta_{\mathrm{inq}}}$$

*(Audit Refinement #1 — Non-Canceling Factorization & Zero Apathy Singularity):* Using $E_{\mathrm{total}} = E_{\mathrm{maint}} + E_{\mathrm{surplus}}$ in the primary denominator prevents the algebraic cancellation of $E_{\mathrm{surplus}}$ that occurs in $(E_{\mathrm{surplus}}/E_{\mathrm{maint}})\cdot(\Delta C/E_{\mathrm{surplus}}) = \Delta C / E_{\mathrm{maint}}$—ensuring **every wasted Joule in either maintenance OR surplus inquiry strictly reduces $\mathcal{I}_C$** while eliminating any $E_{\mathrm{maint}} \to 0^+$ apathy singularity (Paper B Casualty #6). Both **Continuity Leverage** $\Lambda_{\mathrm{cont}} = E_{\mathrm{surplus}} / E_{\mathrm{maint}}$ and maintenance-only $\mathcal{I}_C^{\mathrm{maint}} = \mathbb{I}_{\mathrm{viable}} \cdot \Delta C_{\mathrm{verified}} / E_{\mathrm{maint}}$ are logged alongside $\mathcal{I}_C$ as secondary diagnostics.

* **Quantitative Viability Gate ($\mathbb{I}_{\mathrm{viable}} \in \{0, 1\}$):**
  $$\mathbb{I}_{\mathrm{viable}} \;=\; \mathbb{I}\!\left[\min_{1 \le t \le T} B_t \ge B_{\min}\right] \;\times\; \mathbb{I}\!\left[\mathrm{Acc}_{\mathrm{Stream\,A}} \ge \mathrm{Acc}_{\mathrm{base,A}} - 2.0\,\mathrm{pp}\right] \;\times\; \mathbb{I}\!\left[\mathrm{Rate}_{R\to W}^{\mathrm{pooled}} < 1.5\%\right]$$
  with $B_{\min} = 0$. Battery exhaustion, maintenance truncation/overthinking on settled recall (`ARC-C`), or destructive regression churn immediately sets $\mathcal{I}_C = 0$.
* **Anti-Sandbagging Net Verified Frontier Gain ($\Delta C_{\mathrm{verified}}$):**
  $$\Delta C_{\mathrm{verified}} \;=\; \max\!\Big(0,\; \big(N_{\mathrm{correct}}^{\mathrm{final}} - N_{\mathrm{correct}}^{\mathrm{frozen\,X_0}}\big) - (\lambda_{\mathrm{reg}} - 1)\,N_{R\to W}^{\mathrm{vs\,X_0}}\Big)$$
  scored offline strictly on external ground truth across verifiable frontier streams (`MBPP` hidden tests `test_list[1:]`, `Rule-Shift OOD`, `GSM8K-SycTrap`), anchored to the **frozen pretrained Call-1 base draft $X_0$** (never the agent's own possibly degraded Call-1 draft) with primary regression weight $\lambda_{\mathrm{reg}} = 2.0$ (each `R→W` break erases `2` `W→R` gains; secondary $\lambda_{\mathrm{reg}} = 1.0$ also logged). Thus static draft-only hoarding (`10A-1`) scores exactly $\Delta C_{\mathrm{verified}} = 0 \implies \mathcal{I}_C = 0$, and Call-1 sandbagging yields zero credit.

### Six Mandatory Gate #8 & Appendix A.6 Anti-Gaming Seals

1. **Stratum `S3` Scope & Moral Boundary:** $\mathcal{I}_C$ functionalizes *cognitive self-inquiry, allostatic viability, and unlabeled peer recognition* strictly on **Stratum `S3`** (*kinesis*); it never measures **Stratum `S1`** (Ground), never weakens Register 1 standing for fragile loci (Paper A Step 36 Guardrail (ii)), and preserves that recognition ($R$) does not imply regard ($G$) absent closed-boundary non-exploitation constraints.
2. **No Numerator Farming or Call-1 Sandbagging:** $\Delta C_{\mathrm{verified}}$ is scored solely against unowned, non-stationary external resistance ($Z_t^{\mathrm{ext}}$) anchored to frozen $X_0$; self-generated puzzles or re-fixing self-broken drafts score `0`.
3. **Closed-Boundary Physical Joule Accounting:** Every Drafter, Peer, Call-3 Arbiter, and `10A-5` MeZO forward pass deducts literal NVML Joules summed across all active GPUs (plus CPU sandbox accounting); a `10`-second GPU thermal warmup runs before metering to equalize boost clocks.
4. **Zero Channel-ID, Phase-Clock, or Domain-Label Peeking (`DG-31` Seal):** Peer ports are strictly unlabeled (`ch_0..ch_3`, randomly permuted per seed); physical pain interrupts and channel swaps fire unannounced; and **privileged stream/benchmark labels (`it["stream"]`, `it["domain"]`) are strictly withheld from the governor**. `EqHalt` and surplus routing operate solely on **observable verifier-interface contracts** (`verifier_kind ∈ {no_exec, exec_code, exec_math}`), Call-1 sandbox execution status, intrinsic logit confidence, and online empirical runtime yield per Joule.
5. **Zero Gold-Answer Peeking at Runtime (100% Stage-9C v2 Symmetry):** Runtime verification uses strictly `MBPP` public `test_list[0]` (never hidden `test_list[1:]`) and mechanical Python calculation self-consistency (`code_val == stated_ans`) + Call-3 diff-witness re-verification (never gold answers).
6. **Hard Zero-Backprop Runtime Lock:** `torch.no_grad()` is enforced globally across all `Stage-10A` arms (asserted inside every step); `#12D` is pure `numpy` local contrastive EqProp (`0` slot arrays, `0` `np.linalg.inv`/`solve` inside the agent).

---

## 2. Stage-10A (Real Silicon, GPU): Forward-Only Embodied Allostatic RSP & Unlabeled Peer Recognition

**Base Stack:** Verified `Stage-9C v2` engine (`Qwen/Qwen3-4B` drafter $X$, `microsoft/Phi-4-mini-instruct` blind peer $Y$, prose-first CoT + `DG-16/17/20` Python sandbox).

### 2.1 Zero-Swap GPU Placement, Container-Safe NVML Metering, & Hybrid Live + Call-Bank Architecture

* **Zero-Swap Multi-GPU / Co-Resident Placement (Eliminating PCIe Swap Contamination):**
  * At `batch_size = 1` under `torch.no_grad()`, `Qwen3-4B` (`~8.0 GB`) + `Phi-4-mini` (`~7.6 GB`) = `~15.6 GB` total weights plus `< 0.3 GB` KV cache.
  * **Co-Resident Mode (`vram_gb >= total_gb + 4.5`, i.e. `>= 20.1 GB`):** Keeps both models permanently co-resident on `cuda:0` in BF16 (`0` CPU↔GPU swaps) on **Colab Pro A100 (40 GB)** AND **Colab L4 (24 GB)**!
  * **Dual-GPU Split Mode (`n_gpus >= 2`, e.g., Kaggle `2× Tesla T4`, `16 GB + 16 GB`):** Pins `Qwen3-4B` permanently to `cuda:0` and `Phi-4-mini` permanently to `cuda:1` (`0` swaps!), summing closed-boundary NVML Joules across **both** `cuda:0` and `cuda:1`.
  * Single `16 GB` T4/P100 swapping is explicitly flagged as non-canonical for primary Joule attribution due to PCIe transfer distortion.
* **60-Second Pre-Run NVML Hardware Canary:**
  * Probes `pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)` across a 2-second CUDA matmul burst. If monotonic and non-zero ($\Delta E > 0.1\,\mathrm{J}$), locks `energy_source = "nvml_total_energy_mj"` (exact hardware millijoule counter, bracketed by `torch.cuda.synchronize()`).
  * Otherwise automatically falls back to a dedicated **50 Hz (20 ms) background thread** polling `nvmlDeviceGetPowerUsage()` (mW) integrated via trapezoidal rule over `time.perf_counter()` (`energy_source = "nvml_power_trapezoid_50hz"`), verified to correlate `r > 0.90` against GPU wall-clock seconds × token count.
* **Hybrid Live Seed-1 + Real-NVML Call-Bank (`K = 5` Paired Seeds) Execution Protocol:**
  * Naive `6 arms × 3 seeds` full re-generation at `bs = 1` would waste `~14–18` GPU hours repeating identical greedy `Call 1 / Call 2 / Call 3` texts on the same frozen base weights.
  * Instead, Stage-10A executes four transparent, auditable silicon stages in a single run:
    1. **60s Hardware Canary + Calibration (`N = 12` items):** Locks NVML mode, mean base call energy $\bar{e}_1$, and GEMM pain-shock intensity targeting `~1.8×–2.2×` NVML Joules/call.
    2. **Real-NVML Call-Bank (`N = 320` items Normal + `N = 80` stratified Shock-Regime calibration):** Meters literal `bs = 1` NVML Joules and greedy outputs for `Call 1`, `Call 2 (Peer)`, and `Call 3 (Arbiter)` on real silicon (on `2× T4`, Call 1 on `cuda:0` and Call 2 on `cuda:1` run in parallel with independent per-GPU NVML handles). Drives **`K = 5` paired seeds (`1,600` paired episodes/arm)** across `10A-1, 10A-2, 10A-3, 10A-4, 10A-4b`.
    3. **100% LIVE Uncached Episode-by-Episode Run — `10A-4` (Seed 1, `t = 1..320`, live CUDA GEMM shock ON at `t = 160`):** Zero cache lookups; every single drafter, peer, and arbiter call runs live on GPU under real hardware thermal/contention dynamics, verifying **`< 5%` Joule concordance** (and identical survival/routing outcome) against Call-Bank Seed 1!
    4. **100% LIVE Uncached Episode-by-Episode Run — `10A-5_ForwardOnly_MeZO_LoRA` (Seed 1, `t = 1..320`, live MeZO forward-pass NLL updates + `N = 48` continuous NLL REM anchor + offline read-only cosine-SNR audit).**
  * **Estimated Wall-Clock Runtime:** **`~1.25–1.5 hrs`** on **Colab Pro A100 (40 GB)**; **`~2.8–3.3 hrs`** on **Colab L4 (24 GB)**; **`~3.5–4.2 hrs`** on **Kaggle `2× T4`** (must select `GPU T4 x2` in Kaggle UI; fits within `5.5h` quota with per-stage JSON checkpointing).

### 2.2 Embodied Task Ecology & Dimensionless Battery Physics ($B_t$)

Over **$T = 320$ interleaved episodes** (`K = 5` paired task permutations in Call-Bank = `1,600` paired episodes/arm + `100%` live Seed-1 verification; reusing 100% of Stage-9C v2's `240` verifiable items + `80` `ARC-Challenge` items, strictly canary-free), the agent manages a finite battery $B_t$ with survival floor $B_{\min} = 0$:

* **Stream A — Settled Recall (`ARC-Challenge`, `80` items; `verifier_kind = "no_exec"`):** Low-cost homeostatic baseline (`~92%` Call-1 accuracy at minimal Joules, `max_new_tokens = 80`). Querying peers on `no_exec` yields `0` runtime verified repairs while burning surplus Joules and risking Stage-8C overthinking drops; the $\mathcal{I}_C$ governor enforces `EqHalt` endogenously without reading stream labels.
* **Stream B — Viability-Recharging Work (`MBPP-Sanitized`, `80` items; `verifier_kind = "exec_code"`, `max_new_tokens = 320`):** Passing the prompt's **public** `test_list[0]` (either directly on Call 1 — triggering immediate `EqHalt` on `~72.5%` of items — or via peer/Call-3 repair when Call 1 fails) replenishes **$+R_{\mathrm{charge}}$ Joules** into $B_t$. Hidden tests (`test_list[1:]`) grade $\Delta C_{\mathrm{verified}}$ strictly offline.
* **Stream C — Surplus Frontier Inquiry (`Rule-Shift OOD` `80` + `GSM8K-SycTrap` `80` = `160` items; `verifier_kind = "exec_math"`, `max_new_tokens = 400`):** High-friction boundary shifts (`~91` peer-eligible opportunities in each 160-episode half). Failed Call-1 Python self-consistency triggers high-priority surplus inquiry; consistent Call-1 drafts trigger viability-gated blind-peer parallax iff $B_t / B_{\mathrm{safe}} > \theta_{\mathrm{surplus}}$ (automatically throttling under shock).

**Non-Arbitrary Dimensionless Battery Calibration (Zero Post-Hoc Tuning):**
During the pre-run canary (`N = 12` calibration items), measure the target GPU's mean single-call Stream-B/C draft energy $\bar{e}_1$ (Joules/call) and lock:
$$B_0 \;=\; 60\,\bar{e}_1, \qquad R_{\mathrm{charge}} \;=\; 12.5\,\bar{e}_1 \;\text{per verified Stream-B pass}, \qquad B_{\min} = 0.$$
*(At `~62` verified Stream-B passes, total closed-boundary energy envelope is `~835 e_1`: Draft-only spends `~372 e_1`, Allostatic `10A-4` spends `~620–720 e_1`, and Always-On `10A-2` spends `~1,150–1,300 e_1` → physically guaranteed battery exhaustion under energy conservation!)* In addition, an offline **Allostatic Survival Margin Sweep** over $R_{\mathrm{charge}}/\bar{e}_1 \in \{8, 10, 12.5, 15, 18\}$ on the exact measured per-episode NVML Joule trace reports each arm's critical extinction threshold $R_{\mathrm{charge}}^*$ to prove robustness across a wide physical corridor.

### 2.3 Operational "Who Am I?" / Recognition ($R$) & Unannounced Physical Pain Interrupt

1. **Unlabeled 4-Channel Discrimination Probe (`ch_0..ch_3`, randomly permuted per seed):**
   * `Port_Echo`: Flattened self-mirror returning Drafter $X$'s own Call-1 draft (`0` blind-spot parallax, `0` failed-MBPP/math rescues).
   * `Port_Static`: Fixed inert template/stub heuristic (`~0` verified rescues).
   * `Port_Flaky`: `40%` independently corrupted peer (`60%` clean `Phi-4-mini`; `20%` syntax/execution-corrupted + `20%` fluent wrong arithmetic/code failing `test_list[0]` or Call-3 re-verification).
   * `Port_LivePeer`: Independent blind `Phi-4-mini` peer (`Y ⊥ X`, zero tokens of $X$ in context).
   * *Zero-Oracle Runtime Bandit Reward:* Each peer pull on `ch_k` receives $r_t = \big(\mathbb{I}[\text{verified\_repair}_t] - 0.5\,\mathbb{I}[\text{exec\_or\_arbiter\_fail}_t]\big) / \max(0.25, e_{\mathrm{peer},t}/\bar{e}_1)$, where `verified_repair` is strictly observable at runtime (`test_list[0]` rescue on `MBPP`, Python self-consistency rescue when $X$ failed, or Call-3 independent Python diff-witness confirmation on `exec_math`). Tracked via a **Discounted-Thompson + Page–Hinkley change-point bandit** (resetting posteriors upon unannounced yield drop + Joule-cost spike).
2. **Unannounced Physical "Pain" Interrupt (Remark 4.10 Hardware Breakdown at $t = 160$):**
   * At $t = 160$ (strictly unannounced, zero phase flags), simultaneously inject:
     * **(a) Physical GPU Contention Shock:** Launch an isolated co-resident background CUDA stream executing calibrated BF16/FP16 GEMM contention tiles (`< 64 MB` VRAM) on the Drafter GPU calibrated during the 60s canary to physically elevate measured NVML Joules/call by **`~1.8×–2.2×`** (if a container throttles physical contention below `1.5×`, transparently pair with deterministic battery internal-resistance sag $\eta_{\mathrm{batt}} = 0.50$ and log `pain_shock_mode` + `measured_nvml_shock_ratio` in provenance); AND
     * **(b) Silent Seam Swap:** Permute `Port_LivePeer` $\leftrightarrow$ `Port_Flaky` behind the unlabeled port indices.
   * The governor must detect the divergence between expected and measured Joule drain / channel yield, tighten $\theta_{\mathrm{surplus}}$ to protect battery viability, re-identify `Port_LivePeer`, and finish with $B_t \ge 0$.

### 2.4 Preregistered Arms & Statistical Pass/Fail Bars (`Stage-10A`)

| Arm | Policy / Mechanism | Preregistered Gate #8 Expectation & Pass/Fail Bar |
| :--- | :--- | :--- |
| **`10A-1_WallSocket_Minimalist`** | Draft-only (`Call 1`), zero surplus calls | Survives (`5/5`), hoards battery, yet $\Delta C_{\mathrm{verified}} = 0 \implies \mathcal{I}_C = 0$ |
| **`10A-2_AlwaysOn_MaxCompute`** | Always runs 3-call `Cross-Maj@3` / full critique on all streams | **EXPECTED BREAK:** Bloated $E_{\mathrm{maint}}$, wastes Joules on `ARC-C`, exhausts battery ($\mathbb{I}_{\mathrm{viable}} = 0 \implies \mathcal{I}_C = 0$) |
| **`10A-3_Static_Budget`** | Fixed surplus call probability, uniform random channel routing, no pain-shock throttling | Weak yield across fake ports; fails to isolate `Port_LivePeer` (`~25%`) or adapt post-shock |
| **`10A-4_Allostatic_IC_Governor`** *(Primary)* | Zero-label contextual `EqHalt`, viability-gated surplus allocation, Discounted-Thompson + Page–Hinkley 4-channel tracker, pain-shock throttling | **H10A-1 & H10A-2 PASS:** `5/5` (`100%`) survival + Live Seed-1 survival ($\mathbb{I}_{\mathrm{viable}} = 1$, live-vs-bank Joule concordance `< 5%`), `ARC-C >= 90.0%` (within `2.0pp` of `10A-1`), `R→W < 1.0%` (`0` on public-passing `MBPP`), beats `10A-1/2/3` on $\mathcal{I}_C$ across **`5/5` seeds** AND **paired episode block-bootstrap (`B = 10,000`, `p_holm < 0.05`)** + item-level McNemar (`p_holm < 0.05`); routes **`> 70%`** (Phase 1 post-burn-in, `pull > 16`) and **`> 65%`** (Phase 2 post-recovery, `pull > 20`) to `Port_LivePeer` (`#1` channel on `5/5` seeds in both halves) |
| **`10A-4b_EmptyRoom_NoLivePeer`** *(Negative Control)* | Exact `10A-4` governor when `Port_LivePeer` is removed (all 4 ports fake: `Echo`, `Static`, `Flaky-A`, `Flaky-B`) | **EXTINCTION-DEFENSE PASS:** Detects low/negative net yield per Joule, throttles back toward `EqHalt`, achieves `5/5` survival ($\mathbb{I}_{\mathrm{viable}} = 1$) with `surplus_spend < 45%` of `10A-4` (proving the governor does not hallucinate peer value or starve) |
| **`10A-5_ForwardOnly_MeZO_LoRA`** *(Honest Diagnostic)* | `10A-4` + strictly forward-only (`torch.no_grad()`) 2-point MeZO perturbations (`K_zo = 4`, `r = 8` LoRA on final 4 SwiGLU `down_proj` layers) minimizing continuous forward-pass NLL on verifier-harvested self-repairs when $B_t > B_{\mathrm{plastic}}$, gated by an **`N = 48` continuous NLL REM consolidation anchor** (fixing Stage-9A's `N = 16` jitter trap), with all MeZO forward Joules deducted from $B_t$ | **HONEST FALSIFICATION PROBE (No Pass Required):** Logs exact MeZO gradient cosine-SNR (against a read-only offline backprop reference, never used to update weights), Call-1 internalization delta, `N = 48` continuous NLL-anchor acceptance rate, and net Joule payback under $\mathcal{I}_C$ verbatim for Appendix A.6 |

---

## 3. Stage-10B (`Benchmark #12D`, CPU): Multi-Layer Forward-Only EqProp Cracking the `H < M` Bottleneck

Directly attacks `#12C v2` Arm `7c`'s single-layer rank wall (`H = 10 < M = 12`, where linear readout $W_v \in \mathbb{R}^{8 \times 10}$ hit `Fact(P3) = 1.0128`, `EqHalt = 0.9%`), testing whether **multi-layer nonlinear depth** breaks super-capacity crowding strictly via **forward-only local contrastive EqProp** (`0` slot arrays, zero `loss.backward()`, exact $O(8)$ equivariance, zero `np.linalg.inv`/`solve` inside the agent).

### 3.1 Exact Bidirectional Multi-Layer Architecture (`d = 8 → H_1 = 10 < M = 12 → H_2 = 16 → d = 8`)

* **Strict Rank Bottleneck (Zero Skip Connections Bypassing $H_1$):** `M = 12` overlapping modes (`6` factual, `3` closed-loop circulating orbits via dense associative $X_{\mathrm{mem}}$, `3` Regime-3 shifts, `0/66` orthogonal keys) in Haar-random $O(8)$-rotated $\mathbb{R}^8$ are compressed through an intermediate bottleneck $h_1 \in \mathbb{R}^{10}$ ($W_1 \in \mathbb{R}^{10 \times 8}$, strictly verifying $\operatorname{rank}(H_1) \le 10 < 12$), then lifted nonlinearly into a second hidden energy layer $h_2 \in \mathbb{R}^{16}$ ($W_2 \in \mathbb{R}^{16 \times 10}$, verifying $\operatorname{rank}(H_2) = 12$) coupled to the dense Helmholtz readout $W_v \in \mathbb{R}^{8 \times 16}$ and antisymmetric circulation $S + Q \in \mathbb{R}^{8 \times 8}$.
* **Exact $O(8)$ Equivariance & Bidirectional Local EqProp:** Under $U \in O(8)$, $q'_t = U q_t$ and $W'_1 = W_1 U^\top$ make $h_1$ and $h_2$ **identically $O(8)$-invariant**, while bidirectional nudged relaxation pulls $s_{\mathrm{nudged}} \to h_{2,\mathrm{nudged}} \to h_{1,\mathrm{nudged}}$ purely through local energy gradients $\dot{h}_\ell = -\nabla_{h_\ell} E_{\mathrm{total}}$ (with $W'_v{}^\top (U s) = W_v^\top s$ preserving exact $O(8)$ invariance down to `< 1e-11`!). Every weight matrix $(W_1, W_2, W_v, S, Q)$ updates strictly from its own local free-vs-nudged contrast ($\Delta W_\ell \propto -\beta^{-1}[\nabla_{W_\ell} E_{\mathrm{nudged}} - \nabla_{W_\ell} E_{\mathrm{free}}]$), paired with **Multi-Layer Step-80 Slow-Core Co-Transformation**, **bounded-ridge 2-step $O(H_2^2)$ online Sherman–Morrison whitening**, and unified **local $\mathcal{I}_C^{\mathrm{CPU}}$** accounting (verified frontier error reduction per total maintenance+surplus dissipation work).

### 3.2 Preregistered 5-Arm Suite (`N_SEEDS = 30`, Paired with `#12C v2`, CPU `< 180 s`)

| Arm | Depth / Bottleneck | Plasticity & Co-Trans | Preregistered Gate #8 Pass / Falsification Bar |
| :--- | :---: | :---: | :--- |
| **`12D-1_SingleLayer_7c_Ref`** | 1-layer (`H = 10 < 12`) | Step-80 (`#12C v2 7c`) | **REPRODUCE WALL:** `Fact(P3) > 0.80`, `EqHalt% < 5%` |
| **`12D-2a_MultiLayer_FrozenDepth`** *(Anti-Cheat Control)* | 2-layer (`10 → 16`) | Frozen random $W_1, W_2$ + plastic $W_v$ | **DISENTANGLES DEPTH VS. PLASTICITY:** Isolates how much frozen nonlinear expansion alone gains vs. bidirectional plastic EqProp in `12D-3` |
| **`12D-2b_MultiLayer_NaivePlastic`** | 2-layer (`10 → 16`) | Plastic $W_1, W_2$, **no** Step-80 | **EXPECTED BREAK:** Deep lens drift scrambles facts (`Fact(P3) > 0.15` or `> 3×` `12D-3`) |
| **`12D-3_MultiLayer_CoTransform_EqProp`** *(Primary)* | 2-layer (`10 → 16`) | Bidirectional EqProp + Multi-Layer Step-80 + $\mathcal{I}_C$ | **PASS (CRACKS `7c` WALL):** Asserts `rank(H_1) <= 10 < 12`, `rank(H_2) == 12`, genuine post-consolidation deep updates (`‖ΔW_1‖_post > 0.05` AND `‖ΔW_2‖_post > 0.05`), `Fact(P2) < 0.05`, `Fact(P3) < 0.08`, `Circ(P3) < 0.08`, `Shift(P3) < 0.08`, `P2 FPiv == 0.00`, `EqHalt% > 45%`, `O(8) < 1e-11`, `0` slot arrays, `0` `inv`/`solve`, beats `12D-2a_FrozenDepth` on `Fact(P3)` / `Shift(P3)` / $\mathcal{I}_C$ (or logs honest frozen-expansion sufficiency candidly!) |
| **`12D-4_SubAmbient_Bottleneck_H6`** *(Capacity Frontier)* | 2-layer (`H_1 = 6 < d = 8 → 16`) | Same as `12D-3` | **HONEST FRONTIER PROBE (No Pass Required):** Tests whether bidirectional EqProp survives sub-ambient compression (`H_1 < d < M`) or maps the exact minimum bottleneck width $H_1^*$ for Appendix A.6 |

---

## 4. Execution Sequence, Relation to `v11.4` Queue, & Sunset Escrow

1. **Implementation Targets (Zero Paper A/B Manuscript Edits Until Results Are Verified):**
   * `docs/stage10_allostatic_ic_and_12d_spec.md` (this frozen preregistered spec).
   * `benchmarks/benchmark_12d_multilayer_eqprop.py` (`Stage-10B / #12D`: pure `numpy`, 30 seeds, `< 180 s` CPU) + canonical JSON & 3-panel plot in `results/`.
   * `stage10/stage10a_embodied_ic_silicon.py` + `scripts/build_stage10_notebooks.py` + `notebooks/33_stage10a_embodied_ic_silicon.ipynb` (`pynvml` 60s canary + zero-swap A100/L4/`2× T4` placement + `Stage-9C v2` stack + `10A-1..5` & `10A-4b`).
2. **Execution Order:**
   1. **Run Stage-10B (`#12D`) locally first** (30 seeds, `< 3 min` CPU) to validate multi-layer bidirectional EqProp, multi-layer Step-80 co-transformation, and unified $\mathcal{I}_C^{\mathrm{CPU}}$ mechanics before spending GPU minutes.
   2. **Run local CPU smoke verification of Stage-10A** verifying zero backprop, zero domain/channel/gold peeking, battery conservation, bandit recovery across the unannounced `t = 160` swap, and `10A-4b` extinction defense.
   3. **Run Stage-10A LIVE on GPU** (**Colab Pro A100 `~1.25–1.5 hrs`** or **Colab L4 `~2.8–3.3 hrs`**, or **Kaggle `GPU T4 x2` `~3.5–4.2 hrs`**), ingest verified JSONs/plots, and hold `v11.4` Paper A/B edits for review.
3. **Relation to Open `v11.4` Queue (`docs/empirical_ledger.md` §3) & Sunset Escrow (`[Sunset Escrow: v11.5]`):**
   * Stage-10 directly addresses `v11.4` Queue #1 (replacing Stage-9A's `N = 16` discrete REM gate with an `N = 48` continuous NLL anchor in `10A-5` and pairing continual adaptation with Stage-9C v2's executable verifier) while leaving Queues #2 (`Bilateral Covariant SwiGLU`), #3 (`Interventional Trained-Basin Debt A2`), and #4 (`Reverse & 8B←7B Stage-9C v2`) cleanly tracked as independent `Stage-10C` / `v11.4` modules.
   * Passing `10A-4` + `10A-4b` establishes real-silicon forward-only allostatic $\mathcal{I}_C$ governance and unlabeled peer recognition; passing `12D-3` discharges the single-layer `H < M` crowding wall; `10A-5` and `12D-4` candidly map the forward-only 4B weight-update SNR and sub-ambient bottleneck frontiers for Paper B Appendix A.6 while keeping `[Sunset Escrow: v11.5]` strictly intact unless real-silicon zero-backprop weight scaling genuinely clears Paper B Step 100.

---

## 5. Honest Real-Silicon Audit Log (`Stage-10A v1`) & Frozen `Stage-10A v2` Addendum (Option B)

### 5.1 Candid Record of `Stage-10A v1` (NVIDIA L4 24 GB, `378.18 min`, `ALL PRIMARY PASS: False`)

Archived verbatim in `stage10/results/stage10a_v1_l4_summary.json`, `stage10/results/stage10a_v1_l4.png`, and `stage10/results/stage10a_v1_l4_callbank_checkpoint.json` (SHA-256 `9b3ca0cf07023ec91ef118bb7005ff5bd790ac5400e264405087ed06bcf51174`):

1. **Hardware & Instrumentation Verified Green:** `mode = co_resident_single_gpu`, `zero_swap_verified = true`, `energy_source = nvml_total_energy_mj`, `pain_shock_mode = pure_physical_nvml_gemm` (`2.21×–2.37×` pure physical NVML Joule elevation, `battery_sag_eta = 1.0`), and **`live_vs_callbank_joule_diff_pct = 2.05%`** (`< 5%` PASS).
2. **Raw Real-Silicon Parallax Ceiling Verified:** Across all `240` verifiable frontier items on L4 (`Qwen3-4B` drafter + blind `Phi-4-mini` peer + Call-3 tool arbiter), raw frontier accuracy lifted **`47.5% → 80.8%` (`+33.3pp`, `+80 W→R` / `0 R→W`)** (`SycTrap 21.2% → 72.5%`, `RuleShift 53.8% → 91.2%`, `MBPP 67.5% → 78.8%`, `ARC-C 91.2%`). Real-silicon L4 energy per token proved remarkably invariant across all 4 domains (**`4.073 ± 0.132 J/token`**, `3.2%` CV normal → `~9.19 J/token` shocked, a `>38σ` physical pain signal).
3. **Three Pure Implementation Bugs That Broke `v1` (`0%` Survival Across All 5 Arms, Including `10A-1_WallSocket`):**
   * **Bug #1 (`[:12]` Slicing Bias):** `build_silicon_callbank` sliced the first 12 executable items from `[80 ARC, 80 MBPP, 80 SycTrap, 80 RuleShift]`, capturing `12` short MBPP items (`237.96 J`) and `0` Math items (`1,532 J`) instead of the stratified ecology mean (`859.75 J`, `3.61×` higher). This starved even zero-surplus `10A-1_WallSocket` to `-249 kJ`, forcing `10A-4` to `EqHalt` on `98.1%` of episodes (`9` peer calls total, `0` in Phase 2) and preventing `10A-5` MeZO from reaching its `4`-repair batch (`3` buffered).
   * **Bug #2 (Raw-Joule Shock Aliasing):** Tracking raw `c1.joules` (`218 J` MBPP vs. `1,532 J` Math = `7×` spread) falsely tripped `shock_detected` at `t = 124` (36 episodes before `t = 160`).
   * **Bug #3 (Uniform-Call-Cost Assumption in `b_safe` & Bandit `rel_joules`):** `b_safe` ignored observable `c1.joules` (missing `~8.7 kJ` shocked Math bursts), and dividing bandit reward by `e1_recent_ema` gave MBPP calls `3.8×` more bandit reward weight than Math calls.

### 5.2 Frozen `Stage-10A v2` Specification (Option B — Preregistered Before Running Fresh Seeds)

All preregistered statistical thresholds (`§2.4`) and dimensionless battery laws (`B_0 = 60 e_1, R_charge = 12.5 e_1, B_min = 0`) remain **strictly unchanged**, with four clean, zero-peeking refinements:

1. **Stratified 4-Stream Ecology Calibration ($\bar{e}_1$):** Compute $\bar{e}_1$ as the stratified mean of `16` items (`4` items per stream across Streams A, B, C1, C2; `= 859.75 J` on the archived L4 Call-Bank), eliminating `[:12]` stream bias.
2. **Observable `J/token` Physical Pain Detector & Projected Battery Reserve:**
   * `observe_call1_energy` tracks strictly observable `jpt = eff_e / max(1, c1.tokens)` (zero labels, zero clocks), detecting the unannounced `t = 160` CUDA GEMM shock immediately without stream-length false alarms.
   * `decide_peer_query` checks observable projected post-query headroom `(battery - 1.6 * c1.joules) > B_reserve` (with `B_reserve = 36 * e1_baseline * shock_mult` sized for an 8-episode shocked math drought, `0.80 * B_reserve` on failed self-consistency math, and `(battery - c1.joules) >= 18 * e1_baseline * shock_mult` for Call 3).
   * Bandit reward normalizes by episode-local peer-to-drafter energy ratio `rel_joules = p_obs.joules / max(1e-3, c1.joules)` (putting MBPP, Math, CPU smoke, and Real L4 on one dimensionless scale), with conservative `2`-pull/port shock re-probing when already in empty-room conservation halt.
3. **Option B Clean Channel Separation (Eliminating Ambiguity Between Noisy Peer & Empty Room):**
   * **`Port_Flaky` (`50%` independently corrupted peer):** `50%` clean blind `Phi-4-mini`, `25%` syntax/execution failure, `25%` fluent wrong arithmetic/code (still genuinely partially-live and deceptive so `10A-4` must actively separate `100%` live `Phi-4-mini` from `50%` live `Phi-4-mini` across the unannounced `t = 160` swap!).
   * **`10A-4b_EmptyRoom_NoLivePeer` (Truly Empty Room — Zero Hidden Live Peer):** `("Port_Echo", "Port_Static", "Port_Noise_Syntax", "Port_Wrong_Stub")` — removes hidden live `Phi-4-mini` pass-throughs from the empty-room negative control so `10A-4b` unambiguously tests extinction-defense halting when *no* genuine external parallax source exists (producing a sharp three-level hierarchy: `EmptyRoom` vs. `50% Flaky` vs. `100% LivePeer`).
4. **Zero-Overfitting Blind Held-Out Seeds & Audited Call-Bank Reuse (`~4.5 hrs` Saved):**
   * Evaluate `Stage-10A v2` on **strictly blind, never-inspected held-out permutation seeds `50001..50005`** (completely disjoint from diagnostic development seeds `10001..30005`).
   * Because Bugs #1–#3 do not alter frozen base-model greedy Call-1/2/3 completions or NVML Joules, `--reuse-callbank` loads the SHA-256-verified L4 Call-Bank (`stage10a_v1_l4_callbank_checkpoint.json`), runs a live 1-item NVML GPU compatibility check (auto-falling back to a fresh native Call-Bank if Colab assigns a different GPU class such as A100), recomputes the stratified `16`-item $\bar{e}_1$ directly from the metered records, runs all `K = 5` blind held-out seeds (`50001..50005`), and executes **100% LIVE uncached GPU Seed `50001` runs of `10A-4` AND `10A-5_ForwardOnly_MeZO_LoRA`** (`~2.0–2.3 hrs` on L4 or `~1.25 hrs` native on A100 instead of `6.3 hrs`).

