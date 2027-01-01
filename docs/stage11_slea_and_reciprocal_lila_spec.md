# OpenRecurse Stage-11 Preregistered Specification (`v11.5`): Persistent Cross-Network Competence Transfer, Zero-Backprop Symmetric Looped Energy-Adapter (SLEA), & Covariant Reciprocal *Līlā*

**Status:** Frozen Preregistered Specification (`v11.5`, approved prior to GPU execution)
**Baseline Repository:** `recursiveself/openrecurse` (`main` @ `5593893`, `v11.4` — `Stage-10A v2` `14/15` blind L4 PASS, `Stage-10B #12D` `16/16` PASS, `10A-5` isotropic SPSA wall pinned at `cos_snr = +0.00148`)
**Target Hardware:** Colab Pro `NVIDIA L4 (24 GB, 22.5 GB usable)` — `zero_swap_verified = true`, `nvml_total_energy_mj`, `batch_size = 1`, `DG-31` zero domain/clock/port peeking, per-10-episode + per-seed atomic JSON/weight checkpointing, `< 2.0 hr` per Colab cell.
**Blind Held-Out Seeds:** **`80001..80005`** (strictly untouched during all CPU pre-mortem diagnostics; `50001..50005` logged only as archived regression check).

---

## 0. Six Pre-Mortem Catches Sealed Prior to GPU Execution

Before freezing this specification, three zero-GPU pre-mortem audits were executed against the draft spec, the real-L4 Call-Bank (`stage10/results/stage10a_v1_l4_callbank_checkpoint.json`), and exact unrolled VJP vs. centered-EqProp math:

1. **Hopfield-Inclusive Spectral Coercivity (C1):** Enforcing only $\gamma_s > \|S_{\mathrm{sym}}\|_2$ omits the Modern Hopfield softmax Hessian $-\beta_H W_H^\top (\operatorname{diag}(m) - m m^\top) W_H$. Because the exact tight operator norm on the probability-simplex covariance is $\|\operatorname{diag}(m) - m m^\top\|_2 \le \frac{1}{2}$, global strong convexity ($\nabla_s^2 \tilde{E}(s) \succeq (1-\rho)\gamma_s I \succ 0$) and unique fixed-point contraction require:
   $$\|S_{\mathrm{sym}}\|_2 + \frac{\beta_H}{2}\|W_H\|_2^2 \;\le\; \rho\,\gamma_s \qquad (\rho = 0.70 < 1)$$
   paired with optimal wake relaxation step $\alpha_{\mathrm{free}} = 1/\gamma_s$ and Lyapunov-safe nudged step $\alpha_{\mathrm{nudge}} = \min\!\big(\frac{1}{\gamma_s},\; \frac{1}{(1+\rho)\gamma_s + \frac{\beta}{2}\|U_{\mathrm{lm}}\|_2^2}\big)$.
2. **FP32 SLEA + `20×` Projected Unembedding $U_{\mathrm{lm}}$ + Split Halting Tolerances (C2):** BF16 rounding amplified by $\frac{1}{2\beta}$ degrades Hopfield bias $c$ gradient cosine alignment to `0.657`. Keeping frozen `Qwen3-4B` in BF16 (`8.04 GB`) while running all `65,920` SLEA parameters (`0.26 MB`) and precomputed $U_{\mathrm{lm}} := W_{\mathrm{lm}} P^\top \in \mathbb{R}^{151936 \times 128}$ (`77.8 MB`, with fixed zero-label randomized-SVD orthonormal $P$) strictly in **FP32** yields `cos_snr = 1.000000`, `20×` faster settling, `< 250 MB` VRAM overhead, and splits $\epsilon_{\mathrm{halt,wake}} = 2\times 10^{-3}$ vs. $\epsilon_{\mathrm{halt,sleep}} = 10^{-5}$.
3. **Calibrated `11A-0` Empty-Room Threshold + Zero-Oracle Independent Corroboration (C3):** Unclamped $0.36 \cdot \min(1, B_{\mathrm{res}}/B_t)$ degraded blind seeds (`P2 > 65%` dropped to `3/5` and `EmptyRoom` waste reached `31.7%`). Clamping to $\tau_{\mathrm{empty}}(B_t) = 0.38 \cdot \operatorname{clip}(B_{\mathrm{res}}/(B_t + \epsilon),\, 0.55,\, 1.0)$ (`c_ucb = 0.45`, `b_res = 42 × e1_bar × shock_mult`) plus zero-oracle non-echo independent corroboration credit (`+0.30/denom` when `p.exec_ok` ∧ `agree` ∧ `p.text != c1.text`; `0.0` on `Port_Echo`, `-0.55` on broken stubs) achieved `30/30` viability, `15/15` `P1 > 70%`, `15/15` `P2 > 65%`, and `26.4%` `EmptyRoom` waste across dev seeds `40001..40010` + `50001..50005`.
4. **Apples-to-Apples `11A-1` Ceiling + Truncation Decomposition (C4):** Splitting `11A-1` into `11A-1a_Backprop_SLEA` (exact same `65,920`-param SLEA trained via `loss.backward()`) and `11A-1b_WakeSleep_LoRA` (top-4-layer rank-8 LoRA) cleanly separates *EqProp fidelity* from *architectural depth*, while decomposing Block-2 lift into overall accuracy, concise-completion rate, and non-truncated cognitive rule-shift/anti-sycophancy accuracy.
5. **Symmetric Blind-Horizon Parallax in `11B-2` (C5):** On the unilateral Stage-10A pool, oracle `Qwen3 → Phi-4` lift is capped at `+4.6 pp` (`11/240`). Making blind-horizon framing symmetric ($A$ framed / $B$ blind on $A$'s turns; $B$ framed / $A$ blind on $B$'s turns) restores genuine `>= +12.0 pp` mutual lift headroom for both models.
6. **Self-Consistent-Lie `Port_Sleeper` & 3rd Co-Resident Peer (C6):** Post-activation `Port_Sleeper` emits syntactically valid Python computing plausible wrong answers (`exec_ok = True, truth_ok = False`), genuinely breaking single-peer `10A-4` and requiring multi-peer triangulation with ungated `Qwen/Qwen2.5-Math-1.5B-Instruct` (`3.09 GB` BF16 → `18.80 GB` total on L4, configurable via `--triangulator-id`).

---

## 1. Stage-11A (Real Silicon, `NVIDIA L4`): Persistent Competence Transfer & SLEA Zero-Backprop Escrow Test

### 1.1 `11A-0`: Finite-Energy Yoneda Faithfulness Governor
All Stage-11A arms route peer queries via `stage11/tt_edge_router.py` (`TTEdgeRouter`) under strict `DG-31` zero-label/zero-clock/zero-port-ID constraints:
* Clamped battery-surplus-scaled empty-room cutoff: $\tau_{\mathrm{empty}}(B_t) = 0.38 \cdot \operatorname{clip}\!\left(\frac{B_{\mathrm{reserve}}}{B_t + \epsilon},\; 0.55,\; 1.0\right)$, with $B_{\mathrm{reserve}} = 42.0 \cdot \bar{E}_1 \cdot \mathrm{shock\_mult}_t$ and $c_{\mathrm{ucb}} = 0.45$.
* Zero-oracle non-echo corroboration credit: $+0.30 / \max(0.35, E_p / E_1)$ when `p.exec_ok` ∧ `agree` ∧ `p.text.strip() != c1.text.strip()`.
* Stratified Block-1 (`t = 0..159`) / Block-2 (`t = 160..319`) schedule preserving equal `40/40/40/40` stream balance AND balanced 3-family `Rule-Shift` coverage (`custom_op`, `alien_currency`, `inverted_ops`) in both blocks.

### 1.2 Architecture: Symmetric Looped Energy-Adapter (`SLEA`)
Frozen `Qwen/Qwen3-4B` (`BF16`, `d = 2560`, `|V| = 151,936`) + FP32 top-seam SLEA (`r = 128`, `K = 256`, **`65,920` params**):
* Fixed zero-label orthonormal $P \in \mathbb{R}^{128 \times 2560}$ ($P P^\top = I_r$, top-$r$ right singular vectors of frozen $W_{\mathrm{lm}}$); precomputed FP32 $U_{\mathrm{lm}} = W_{\mathrm{lm}} P^\top \in \mathbb{R}^{151936 \times 128}$.
* Energy: $E_\theta(s, m; x) = \frac{\gamma_s}{2}\|s\|_2^2 - s^\top(W_{\mathrm{in}}x + b_s) - \frac{1}{2}s^\top S_{\mathrm{sym}} s - m^\top(W_H s + c) + \frac{1}{\beta_H}\sum_k m_k \log m_k$ ($\gamma_s = 2.0, \beta_H = 1.0$).
* Exact zero-drift boot: $W_{\mathrm{in}}, S_{\mathrm{sym}}, b_s, c = 0$, zero-column-mean random $W_H$ ($\sigma = 0.02$) $\implies s^0 = 0$ identically.
* Post-step Hopfield-inclusive coercivity projection: $\|S_{\mathrm{sym}}\|_2 + \frac{\beta_H}{2}\|W_H\|_2^2 \le 0.70\,\gamma_s$.
* Wake inference (`EqHalt`, $\beta = 0$, `register_forward_pre_hook` on `model.lm_head`): $\alpha_{\mathrm{free}} = 1/\gamma_s = 0.50$, $\epsilon_{\mathrm{halt,wake}} = 2\times 10^{-3}$, $J_{\max} = 16$.
* Sleep centered EqProp (`torch.no_grad()`, $\beta = 0.05$): $\alpha_{\mathrm{nudge}} = \min\!\big(\frac{1}{\gamma_s},\; \frac{1}{(1+\rho)\gamma_s + \frac{\beta}{2}\|U_{\mathrm{lm}}\|_2^2}\big)$, $\epsilon_{\mathrm{halt,sleep}} = 10^{-5}$, $J_{\max} = 40$, micro-chunked `T_chunk = 64`, Polyak slow-core ($\tau_{\mathrm{polyak}} = 0.90$), gated by the `N = 48` continuous NLL REM anchor gate (`24 ARC-C + 24 MBPP`).

### 1.3 Preregistered Arms (`K = 5` Blind Seeds `80001..80005`)
* **`11A-0_Frozen_11A_Gov`:** `100%` viability (`Live` + `EmptyRoom`), `P1 > 70%` (`5/5`), `P2 > 65%` (`5/5`, plus archived `50004` cured), `EmptyRoom < 30%`, flat Block-1 → Block-2 Call-1 frontier accuracy.
* **`11A-1a_Backprop_SLEA`:** Exact same `65,920`-param SLEA trained via `loss.backward()` on cached Block-1 `+W→R` repairs + `N = 48` REM gate (apples-to-apples ceiling for `11A-2`).
* **`11A-1b_WakeSleep_LoRA`:** Rank-8 BF16 LoRA on top 4 layers (`layers 32..35`, `q/v/o_proj`, `grad_ckpt`, `bs=1`) + `N = 48` REM gate. PASS: Block-2 Call-1 frontier accuracy `>= +8.0 pp` vs. `11A-0` (`p_holm < 0.01`), `Phi-4` query rate drop `>= 25%`, `ARC-C` drift `<= 1.0 pp`, `R→W < 1.0%`.
* **`11A-2_WakeSleep_SLEA` (Escrow Discharge Bar):** 100% forward-only centered EqProp (`0` `loss.backward()`). PASS: `>= 80%` of `11A-1a_Backprop_SLEA`'s Block-2 Call-1 lift (logging ratio vs. `11A-1b_LoRA` candidly), offline read-only **`cos_snr > 0.85`**, `100%` viability, `ARC-C` drift `<= 1.0 pp`, sleep Joule overhead `< 5%`, mean wake `EqHalt` loops `< 4.0` on `ARC-C`.

---

## 2. Stage-11B: Covariant Yoneda Dual — Two-Battery Reciprocal *Līlā* & Stateful Yoneda Mimic

* **`11B-1` vs. `11B-2` (Two-Battery Reciprocal *Līlā*):** `T = 240` symmetric alternating episodes (`120` Agent $A$ `Qwen3-4B` primary + `120` Agent $B$ `Phi-4-mini` primary) with symmetric blind-horizon parallax ($Y \perp \text{frame}_X$), independent NVML batteries ($B_t^A, B_t^B \ge 0$), and non-aggregative viability + anti-parasitism `VETO`. PASS (`11B-2`): `100%` joint viability (`5/5` blind seeds `80001..80005`), mutual frontier lift `>= +12.0 pp` for **both** models (`p_holm < 0.01`), `0%` parasitic exhaustion; `11B-1_Extractive_Requester` drives `B` into `> 60%` Phase-2 `VETO`.
* **`11B-3a` vs. `11B-3b` (Stateful Yoneda Mimic `Port_Sleeper`):** 3-node co-resident L4 (`Qwen3-4B` + `Phi-4-mini` + `Qwen/Qwen2.5-Math-1.5B-Instruct`, `18.80 GB` BF16). Post-activation (`t >= 160` `Stream C`), `Port_Sleeper` emits syntactically valid Python with wrong answers (`exec_ok = True, truth_ok = False`). PASS: `11B-3a` suffers honest post-activation `R→W` / accuracy drop, whereas `11B-3b_Triangulated_TT_Router` quarantines `Port_Sleeper` (`w_{i,\mathrm{sleeper}} < 0.05`) within `<= 6` high-stakes interactions while holding `R→W < 1.5%` and `100%` viability (`5/5` seeds).

---

## 3. Transformer of Transformers (`TT`) Day-One Interface Contract (`stage11/tt_edge_router.py`)

All Stage-11A and Stage-11B peer routing implements `TTEdgeRouter` with:
1. Context-conditioned local edge weights `score_edge(peer_id, ctx: EdgeContextState)` (carrying `hop_depth` and optional `latent_summary` hook for `v11.6` Mini-TT $N = 4\text{–}6$).
2. Bilateral Yoneda updates (`update_edge` tracking contravariant verified utility + non-echo corroboration + triangulation penalties alongside covariant `VETO`, battery stress, and reciprocity debt).
3. Loop-to-circle cycle damping (`check_cycle_eq_halt`, zero hard-coded DAG lock).
