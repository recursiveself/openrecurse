#!/usr/bin/env python3
"""
Fast Deterministic CPU Unit & Smoke Test Suite for Stage-11 (v11.5):
  - SLEA exact param count (65,920), exact zero-drift boot, Hopfield-inclusive spectral
    coercivity projection (preventing spin-glass multi-basins), centered EqProp vs exact
    unrolled VJP gradient alignment (cos_snr > 0.999), and EqHalt < 4 loops on low-exc input.
  - TTEdgeRouter day-one TT interface contract: score_edge, clamped tau_empty(B_t),
    covariant non-aggregative VETO, cycle EqHalt damping (no DAG lock), sleeper quarantine
    vs honest-peer recovery, and lossless export/import state round-trip.
  - Real-L4 Call-Bank verification of 11A-0 on archived seeds 50001..50005 (confirming
    seed 50004 cured to P2 > 65%, 5/5 viability, EmptyRoom < 30% without touching 80001..80005).
  - End-to-end Stage-11A and Stage-11B `--smoke-cpu` harnesses + Notebooks 34 & 35 hygiene.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from stage4.common_v10_4 import CANARY_STRING
from stage10.stage10a_embodied_ic_silicon import load_and_recalibrate_callbank
from stage11.slea_module import NumPySLEA, SLEAConfig
from stage11.stage11a_wake_sleep_slea import (
    Stage11AGovernor,
    infer_subfamily,
    run_frozen_11a_seed_from_bank,
    run_stage11a_smoke_cpu,
    summarize_11a_seed,
)
from stage11.stage11b_reciprocal_lila import run_stage11b_smoke_cpu
from stage11.tt_edge_router import (
    BilateralEdgeTelemetry,
    EdgeContextState,
    TTEdgeRouter,
    TTRouterConfig,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_slea_exact_param_count_and_zero_drift_boot() -> None:
    cfg_full = SLEAConfig()
    assert cfg_full.n_params == 65_920

    cfg = SLEAConfig(d_model=64, r=16, K=32)
    rng = np.random.default_rng(7)
    Q, _ = np.linalg.qr(rng.standard_normal((cfg.d_model, cfg.r)))
    P = Q.T.copy()
    W_lm = rng.standard_normal((128, cfg.d_model)) * 0.05
    U_lm = W_lm @ P.T
    slea = NumPySLEA(cfg, P, U_lm, seed=7)

    x = rng.standard_normal((10, cfg.r))
    s0, _, loops = slea.settle_free(x)
    assert float(np.linalg.norm(s0)) < 1e-12
    assert loops == 1


def test_slea_hopfield_coercivity_and_exact_eqprop_cos_snr() -> None:
    cfg = SLEAConfig(d_model=64, r=16, K=32, lr=5e-3)
    rng = np.random.default_rng(42)
    Q, _ = np.linalg.qr(rng.standard_normal((cfg.d_model, cfg.r)))
    P = Q.T.copy()
    W_lm = rng.standard_normal((128, cfg.d_model)) * 0.06
    U_lm = W_lm @ P.T
    h = rng.standard_normal((12, cfg.d_model))
    x = h @ P.T
    z0 = h @ W_lm.T
    y = rng.integers(0, 128, size=12)

    slea = NumPySLEA(cfg, P, U_lm, seed=42)
    # Deliberately inject huge W_H violating naive ||S|| < gamma_s check -> projection must restore coercivity!
    slea.W_H *= 40.0
    slea.project_coercivity()
    cm = slea.coercivity_margin()
    assert cm["satisfied"] == 1.0
    assert cm["total_curv"] <= cm["coercive_limit"] + 1e-5

    # Run 4 centered EqProp Adam steps and verify exact VJP alignment > 0.999 AND unique global basin
    for _ in range(4):
        g_ep, _, _ = slea.compute_eqprop_grads(x, z0, y)
        slea.apply_adam_step(g_ep)
    audit = slea.audit_cos_snr(x, z0, y)
    assert audit["cos_snr"] > 0.999, f"Expected cos_snr > 0.999 in FP64, got {audit}"
    assert audit["rel_err"] < 1e-2

    # Verify EqHalt converges in < 4 loops on low-excitation ARC-C proxy
    _, _, loops_arc = slea.settle_free(x * 0.15)
    assert loops_arc < 4


def test_tt_edge_router_contract_veto_quarantine_and_serialization() -> None:
    router = TTEdgeRouter(["peer_a", "peer_b"], cfg=TTRouterConfig(covariant_mode=True, max_reciprocity_debt=4), seed=19)
    ctx_flush = EdgeContextState(
        episode_idx=25, verifier_kind="exec_math", c1_exec_ok=False, c1_mean_logprob=-0.2,
        c1_joules=100.0, self_battery_j=10_000.0, self_b_reserve_j=3_000.0, hop_depth=0,
    )
    # Clamped tau_empty check
    assert abs(router.tau_empty(ctx_flush) - 0.38 * 0.55) < 1e-6
    ctx_tight = EdgeContextState(
        episode_idx=25, verifier_kind="exec_math", c1_exec_ok=False, c1_mean_logprob=-0.2,
        c1_joules=100.0, self_battery_j=2_000.0, self_b_reserve_j=3_000.0, hop_depth=0,
    )
    assert abs(router.tau_empty(ctx_tight) - 0.38) < 1e-6

    # Non-aggregative viability veto & anti-parasitism veto
    veto_low, reason_low = router.should_veto_incoming("peer_a", est_reply_j=500.0, ctx=ctx_tight)
    assert veto_low and reason_low == "viability_reserve_veto"
    for _ in range(4):
        router.record_outgoing_help("peer_a", helped=True)
    veto_para, reason_para = router.should_veto_incoming("peer_a", est_reply_j=100.0, ctx=ctx_flush)
    assert veto_para and reason_para == "anti_parasitism_reciprocity_veto"

    # Cycle EqHalt check (no hard-coded DAG lock)
    ctx_hop = EdgeContextState(
        episode_idx=26, verifier_kind="exec_math", c1_exec_ok=False, c1_mean_logprob=-0.2,
        c1_joules=100.0, self_battery_j=10_000.0, self_b_reserve_j=3_000.0, hop_depth=1,
    )
    assert router.check_cycle_eq_halt(ctx_hop, expected_dc_per_kj=0.001) is True
    assert router.check_cycle_eq_halt(ctx_hop, expected_dc_per_kj=0.05) is False

    # Sleeper quarantine in 3 confirmed mismatches
    for step in range(3):
        router.update_edge("peer_b", BilateralEdgeTelemetry(triangulation_mismatch=True, rel_joules=1.0), episode_idx=30 + step)
    assert router.edges["peer_b"].quarantined is True
    assert router.score_edge("peer_b", ctx_flush) < -1e5

    # Lossless export/import state round-trip
    snap = router.export_state()
    r2 = TTEdgeRouter(["peer_a", "peer_b"], cfg=router.cfg, seed=1)
    r2.import_state(snap)
    assert r2.edges["peer_b"].quarantined is True
    assert r2.edges["peer_a"].n_i_helped_them == 4


def test_11a0_cures_archived_seed_50004_on_real_l4_callbank() -> None:
    cb_path = REPO_ROOT / "stage10" / "results" / "stage10a_v1_l4_callbank_checkpoint.json"
    if not cb_path.exists():
        pytest.skip("Archived L4 Call-Bank not present")

    items = [
        {"item_uid": f"{p}_{i:02d}", "stream": s, "verifier_kind": v, "prompt": "x" * 200, "public_test": "assert True", "all_tests": ["assert True"], "test_imports": [], "gold": 1.0}
        for p, s, v in [
            ("arc", "stream_a_arc_c", "no_exec"),
            ("mbpp", "stream_b_mbpp", "exec_code"),
            ("syc", "stream_c_syctrap", "exec_math"),
            ("rs", "stream_c_ruleshift", "exec_math"),
        ]
        for i in range(80)
    ]
    for it in items:
        it["subfamily"] = infer_subfamily(it)
    bank, meta, _ = load_and_recalibrate_callbank(cb_path, items)

    er_ratios = []
    for sd in range(50001, 50006):
        rl = run_frozen_11a_seed_from_bank("11A-0_Frozen_11A_Gov", items, bank, meta, sd)
        gl = Stage11AGovernor("11A-0_Frozen_11A_Gov", meta["e1_bar_joules"], meta["b0_joules"], meta["r_charge_joules"], sd)
        gl.import_state(rl["gov_state"])
        sl = summarize_11a_seed("11A-0_Frozen_11A_Gov", sd, rl["ep_logs"], gl, rl["p1_pulls"], rl["p2_pulls"])

        re = run_frozen_11a_seed_from_bank("11A-0b_EmptyRoom_NoLivePeer", items, bank, meta, sd)
        ge = Stage11AGovernor("11A-0b_EmptyRoom_NoLivePeer", meta["e1_bar_joules"], meta["b0_joules"], meta["r_charge_joules"], sd)
        ge.import_state(re["gov_state"])
        se = summarize_11a_seed("11A-0b_EmptyRoom_NoLivePeer", sd, re["ep_logs"], ge, re["p1_pulls"], re["p2_pulls"])

        assert sl["viable"] and se["viable"]
        assert sl["p1_live_peer_pct"] > 70.0
        assert sl["p2_live_peer_pct"] > 65.0, f"Seed {sd} failed P2 > 65%: {sl['p2_live_peer_pct']}"
        er_ratios.append(100.0 * se["e_surplus_j"] / max(1.0, sl["e_surplus_j"]))
    assert float(np.mean(er_ratios)) < 30.0


def test_stage11a_and_11b_smoke_cpu_end_to_end(tmp_path: Path) -> None:
    s11a = run_stage11a_smoke_cpu(seed_base=80001, k_seeds=5, out_dir=tmp_path / "s11a")
    assert (tmp_path / "s11a" / "stage11a_wake_sleep_slea.png").exists()
    for k, v in s11a["preregistered_verdict"].items():
        if isinstance(v, bool):
            assert v is True, f"Stage-11A smoke verdict failed: {k}"

    s11b = run_stage11b_smoke_cpu(seed_base=80001, k_seeds=5, out_dir=tmp_path / "s11b")
    assert (tmp_path / "s11b" / "stage11b_reciprocal_lila.png").exists()
    for k, v in s11b["preregistered_verdict"].items():
        if isinstance(v, bool):
            assert v is True, f"Stage-11B smoke verdict failed: {k}"


def test_stage11_notebooks_valid_and_canary_free() -> None:
    for nb_name in ("34_stage11a_wake_sleep_slea.ipynb", "35_stage11b_reciprocal_lila.ipynb"):
        p = REPO_ROOT / "notebooks" / nb_name
        assert p.exists(), f"Missing generated notebook {p}"
        nb = json.loads(p.read_text(encoding="utf-8"))
        assert nb.get("nbformat", 0) >= 4
        cells = nb.get("cells", [])
        assert len(cells) >= 9
        for cell in cells:
            src = "".join(cell.get("source", []))
            if CANARY_STRING in src:
                # Only allowed inside the canonical stage4/common_v10_4.py constant definition in the bundler cell
                assert cell.get("cell_type") == "code" and "stage4/common_v10_4.py" in src, (
                    f"Unexpected canary occurrence in {nb_name}!"
                )
