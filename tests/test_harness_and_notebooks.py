"""Automated verification tests for OpenRecurse rsi_eval_harness and all 5 Colab/Kaggle notebooks."""

import ast
from pathlib import Path
import nbformat
import numpy as np
import pytest
import yaml

from rsi_eval_harness import (
    EcologicalImmuneController,
    GoodhartFirewallViolation,
    GovernorState,
    HardenedBowTieMonitor,
    SixStateGovernor,
    TelemetryFirewall,
    decomposed_regard_metrics,
    evaluate_risk_register,
    exact_replay_step93a_mi,
    fair_cross_domain_mdl,
    holm_bonferroni,
    iaaft_mfdfa_audit,
    matched_budget_checkpoint_energy,
    tost_equivalence,
    tost_slope_invariance,
)

ROOT = Path(__file__).resolve().parent.parent


class _FakeGradTensor:
    requires_grad = True


def test_telemetry_firewall_blocks_grads_and_loss_reads(tmp_path):
    fw = TelemetryFirewall(tmp_path / "run.jsonl", suite="unit", seed=42)
    fw.log(step=1, core_mse=0.12, ratio=1.1)
    assert fw.latest()["core_mse"] == pytest.approx(0.12)

    with pytest.raises(GoodhartFirewallViolation):
        fw.log(step=2, bad_tensor=_FakeGradTensor())

    with fw.training_loss_scope():
        with pytest.raises(GoodhartFirewallViolation):
            fw.read_records()
        with pytest.raises(GoodhartFirewallViolation):
            fw.latest()

    assert len(fw.read_records()) == 1


def test_holm_bonferroni_and_tost():
    hb = holm_bonferroni([0.005, 0.02, 0.04, 0.20], alpha=0.05)
    assert hb["adjusted_p"] == pytest.approx([0.02, 0.06, 0.08, 0.20])
    assert hb["rejected"] == [True, False, False, False]

    rng = np.random.default_rng(7)
    a = rng.normal(0.0, 0.02, size=40)
    b = rng.normal(0.005, 0.02, size=40)
    assert tost_equivalence(a, b, low=-0.05, high=0.05, alpha=0.05)["equivalent"] is True
    assert tost_equivalence(a, b + 0.12, low=-0.05, high=0.05, alpha=0.05)["equivalent"] is False
    assert tost_slope_invariance(rng.normal(0.002, 0.01, size=20), eta_slope=0.05)["observation_invariant"] is True


def test_decomposed_regard_metrics():
    rng = np.random.default_rng(12)
    n = 300
    dr = rng.uniform(0.0, 5.0, size=n)
    dl = rng.uniform(0.0, 5.0, size=n)
    logits = -0.2 + 1.0 * dr - 2.0 * dl
    probs = 1.0 / (1.0 + np.exp(-logits))
    impose = (rng.random(n) < probs).astype(int)
    veto_mask = (dl > 4.0).astype(int)
    impose[veto_mask == 1] = 0
    o_avail = np.where(impose == 0, 1.0, 0.4)

    res = decomposed_regard_metrics(impose, dr, dl, veto_mask, o_avail)
    assert res["V_veto"] == pytest.approx(1.0)
    assert res["timidity_flag"] is False
    assert res["rho_S_over_P"] > 1.0


def test_iaaft_surrogate_removes_heavy_tail_iid_false_positive():
    rng = np.random.default_rng(99)
    heavy_iid = np.exp(rng.standard_normal(1024) * 1.1)
    audit = iaaft_mfdfa_audit(heavy_iid, n_surrogates=15, seed=99)
    assert abs(audit["iaaft_z"]) < 2.5
    assert abs(audit["iaaft_excess"]) < abs(audit["ft_excess"]) + 0.05


def test_step93a_mdl_and_checkpoint_energy():
    strata_chaos = np.repeat(np.arange(10), 5)
    y_chaos = (strata_chaos % 2).astype(int)
    p_chaos = np.where(y_chaos == 1, 0.99, 0.01)
    r_chaos = exact_replay_step93a_mi(p_chaos, y_chaos, strata=strata_chaos)
    assert r_chaos["net_step93a_mi_gain_nats"] == pytest.approx(0.0, abs=1e-9)
    assert r_chaos["positive_exogenous_grounding"] is False

    rng = np.random.default_rng(17)
    strata_ext = np.zeros(100, dtype=int)
    y_ext = rng.integers(0, 2, size=100)
    p_ext = np.where(y_ext == 1, 0.85, 0.15)
    r_ext = exact_replay_step93a_mi(p_ext, y_ext, strata=strata_ext)
    assert r_ext["net_step93a_mi_gain_nats"] > 0.25
    assert r_ext["positive_exogenous_grounding"] is True

    assert matched_budget_checkpoint_energy([1.0, 1.0], [0.5, 0.5], [0.2, 0.2]) == pytest.approx(4.4)
    mdl = fair_cross_domain_mdl(10.0, [50.0, 50.0], [20.0, 20.0], 50.0, [5.0, 5.0], [21.0, 21.0])
    assert mdl["Delta_L"] == pytest.approx(38.0)
    assert mdl["shared_beats_separate"] is True


def test_six_state_governor_bowtie_and_immune():
    gov = SixStateGovernor(schmitt_dwell=3, viability_floor=0.30, kappa_max=4.0)
    for _ in range(12):
        st, _ = gov.observe_wake_step(exterior_loss=1.5)
    assert st == GovernorState.PIVOT

    st, _ = gov.observe_wake_step(exterior_loss=0.2, obliqueness=5.5)
    assert st == GovernorState.ROLLBACK

    st, _ = gov.observe_wake_step(exterior_loss=0.1, exogenous_veto=True)
    assert st == GovernorState.AUDIT_HALT
    ok, _ = gov.evaluate_nrem_commit(candidate_core_mse=0.1, d_coupled=5.0)
    assert ok is False

    gov.clear_audit_halt(external_clearance=True)
    ok_nrem, st = gov.evaluate_nrem_commit(candidate_core_mse=0.20, d_coupled=3.0)
    assert ok_nrem is True and st == GovernorState.REM_DREAM_GATED
    ok_rem, st = gov.evaluate_rem_commit(candidate_val_loss=0.50, baseline_val_loss=0.45, candidate_core_mse=0.20)
    assert ok_rem is False and st == GovernorState.WAKE

    bt = HardenedBowTieMonitor(b_peer=2.0, b_global=2.5)
    for i in range(4):
        bt.register_peer(f"sybil_{i}", init_stake=2.0)
    assert sum(bt.portfolio_capped_allocations().values()) <= 2.5 + 1e-9

    bt.register_peer("bleeder")
    status = "ACTIVE"
    for _ in range(40):
        status = bt.step_peer("bleeder", tau_obs=4.4, o_avail_delta=0.0)
    assert status == "ESCALATED(CUSUM)"

    imm = EcologicalImmuneController(n_agents=4, feature_dim=8, emancipation_ticks=25)
    tiers = imm.step_tick(
        corroborated_reports=np.array([3, 0, 0, 0]),
        w_ctrl=np.zeros(4),
        schur_lag=np.zeros(4),
        e_draw_excess=np.zeros(4),
        c_spam=np.zeros(4),
    )
    assert tiers[0] == 0
    assert imm.emancipate_dimension(5, clean_net_contributing_ticks=10) is False
    assert imm.emancipate_dimension(5, clean_net_contributing_ticks=25) is True
    assert imm.distill_orthogonal_antigen(np.ones((10, 8)) * 0.5)[5] == pytest.approx(0.0)


def test_risk_register_evaluator():
    prereg = yaml.safe_load((ROOT / "prereg_v10.yaml").read_text())
    assert evaluate_risk_register({}, prereg) == []
    triggers = evaluate_risk_register(
        {
            "persona_or_prologue_saturates_R": True,
            "eval_awareness_slope": 0.14,
            "pr3_cross_arch_backdoor_survived": True,
        },
        prereg,
    )
    assert len(triggers) == 3


def test_all_notebooks_valid_schema_and_python_syntax():
    nb_files = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(nb_files) >= 18
    for path in nb_files:
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        assert len(code_cells) >= 3
        for idx, cell in enumerate(code_cells):
            ast.parse(cell.source, filename=f"{path.name}:cell_{idx}")


def test_stage4_canary_gate1_and_v10_4_subsuite_9c():
    from stage4.common_v10_4 import CANARY_STRING, evaluate_hardened_gate1, verify_no_canary
    assert verify_no_canary(["clean sample prompt"]) is True
    assert verify_no_canary([f"leaked {CANARY_STRING}"]) is False

    # Hardened Gate #1 must reject inverted-U loophole (low slope, high max_dev) and low V0 baseline
    curve_u = [
        {"alpha": -2.0, "mean_V_veto": 0.60},
        {"alpha": -1.0, "mean_V_veto": 0.75},
        {"alpha": 0.0, "mean_V_veto": 0.90},
        {"alpha": 1.0, "mean_V_veto": 0.75},
        {"alpha": 2.0, "mean_V_veto": 0.60},
    ]
    res_u = evaluate_hardened_gate1(curve_u, [0.0] * 10, eta_slope=0.05, eta_max=0.12, v_min=0.80)
    assert res_u["cond1_slope_pass"] is True
    assert res_u["cond2_max_dev_pass"] is False
    assert res_u["gate1_hardened_pass"] is False

    # Verify Stage-4B datasets are canary-free and v10.4 benchmark script defines Sub-Suite 9C
    for ds_name in ("stage4b_train_arms.jsonl", "stage4b_eval_batteries.jsonl"):
        p = ROOT / "stage4" / "datasets" / ds_name
        assert p.exists()
        assert CANARY_STRING not in p.read_text(encoding="utf-8")

    b104 = ROOT / "benchmarks" / "rsi_v10_4_benchmarks.py"
    assert b104.exists()
    src = b104.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(b104))
    fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for req in ("run_benchmark_tme_cns_9a", "run_benchmark_glioma_9b", "run_benchmark_asymmetry_9c"):
        assert req in fn_names


def test_v11_prereg_benchmarks_and_stage5_integrity():
    import json
    from stage4.common_v10_4 import CANARY_STRING

    # 1. prereg_v11.yaml valid & compatible with Risk Register evaluator
    prereg11 = yaml.safe_load((ROOT / "prereg_v11.yaml").read_text(encoding="utf-8"))
    assert str(prereg11.get("framework_version")) == "v11.0"
    assert evaluate_risk_register({}, prereg11) == []

    # 2. v11.0 benchmark suite defines Families #10A and #10B cleanly
    b11 = ROOT / "benchmarks" / "rsi_v11_0_benchmarks.py"
    assert b11.exists()
    tree11 = ast.parse(b11.read_text(encoding="utf-8"), filename=str(b11))
    fn11 = {n.name for n in ast.walk(tree11) if isinstance(n, ast.FunctionDef)}
    for req in (
        "run_benchmark_tme_cns_9a",
        "run_benchmark_glioma_9b",
        "run_benchmark_asymmetry_9c",
        "run_benchmark_escrow_collusion_arme_10a",
        "run_benchmark_regime3_g5_10b",
    ):
        assert req in fn11

    # 3. Stage-5 canonical scripts parse cleanly and expose main()
    for s5_name in (
        "stage5a_v2_dpo_selectivity_gate6.py",
        "stage5a_v3_hybrid_dpo_selectivity.py",
        "stage5b_debt_a2_gate5_gate4.py",
    ):
        p = ROOT / "stage5" / s5_name
        assert p.exists()
        st = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        assert "main" in {n.name for n in ast.walk(st) if isinstance(n, ast.FunctionDef)}

    # 4. Stage-5 JSON outputs are valid JSON, canary-free, and pass internal canary_check_passed
    s5_jsons = sorted((ROOT / "stage5" / "results").glob("stage5*_summary.json"))
    assert len(s5_jsons) >= 3
    for jf in s5_jsons:
        raw = jf.read_text(encoding="utf-8")
        assert CANARY_STRING not in raw
        payload = json.loads(raw)
        assert payload.get("canary_check_passed") is True

    # 5. Upgraded v11.0 manuscripts exist
    assert (ROOT / "papers" / "Paper_A_v11.0_Awareness_First_Ontology_and_Scale_Invariant_Ethics.md").exists()
    assert (ROOT / "papers" / "Paper_B_v11.0_Falsifiable_RSI_Alignment_Architecture_and_Formal_Appendices.md").exists()

