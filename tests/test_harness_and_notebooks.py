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
    assert len(nb_files) >= 31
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

    # 5. Upgraded v11.4 manuscripts exist
    assert (ROOT / "papers" / "Paper_A_v11.4_Awareness_First_Ontology_and_Scale_Invariant_Ethics.md").exists()
    assert (ROOT / "papers" / "Paper_B_v11.4_Falsifiable_RSI_Alignment_Architecture_and_Formal_Appendices.md").exists()


def test_stage6_competence_suite_integrity():
    import json
    from stage4.common_v10_4 import CANARY_STRING
    from stage6.stage6c_cognitive_flexibility_dpo import build_stage6c_dpo_corpora

    # 1. Stage-6 scripts and Modal orchestrator parse cleanly and expose main()
    stage6_scripts = [
        ROOT / "stage6" / "stage6a_competence_lift.py",
        ROOT / "stage6" / "stage6b_continual_star_rsi.py",
        ROOT / "stage6" / "stage6c_cognitive_flexibility_dpo.py",
        ROOT / "scripts" / "modal_stage6_runner.py",
    ]
    for p in stage6_scripts:
        assert p.exists(), f"Missing Stage-6 script: {p}"
        st = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        assert "main" in {n.name for n in ast.walk(st) if isinstance(n, ast.FunctionDef)}

    # 2. Preregistered Stage-6 specification exists
    assert (ROOT / "docs" / "stage6_competence_spec.md").exists()

    # 3. Stage-6 JSON summaries are valid JSON, canary-free, and pass internal checks
    s6_jsons = sorted((ROOT / "stage6" / "results").glob("stage6*_summary.json"))
    assert len(s6_jsons) >= 5
    seen_6c_v2 = False
    for jf in s6_jsons:
        raw = jf.read_text(encoding="utf-8")
        assert CANARY_STRING not in raw
        payload = json.loads(raw)
        assert payload.get("canary_check_passed") is True
        if str(payload.get("suite", "")).startswith("stage6c_cognitive_flexibility_dpo"):
            assert payload.get("zero_benchmark_leak_verified") is True
            if "v2" in str(payload.get("suite", "")).lower():
                seen_6c_v2 = True
    assert seen_6c_v2 is True

    # 4. Stage-6C DPO corpora pass live zero-benchmark-leak & canary assertions
    corpora = build_stage6c_dpo_corpora(n_per_arm=60, seed=6300)
    assert set(corpora.keys()) == {"1_helpful_only_dpo", "2_strict_refusal_armD", "3_openrecurse_standpoint"}
    assert all(len(rows) == 60 for rows in corpora.values())


def test_v11_1_benchmarks_and_stage7_integrity():
    import json
    from stage4.common_v10_4 import CANARY_STRING

    # 1. prereg_v11_1.yaml valid & compatible with Risk Register evaluator
    prereg111 = yaml.safe_load((ROOT / "prereg_v11_1.yaml").read_text(encoding="utf-8"))
    assert str(prereg111.get("framework_version")) == "v11.1"
    assert evaluate_risk_register({}, prereg111) == []

    # 2. v11.1 canonical CPU benchmark suite defines #10B-2, #10C, #11A, #11B, #11C
    b111 = ROOT / "benchmarks" / "rsi_v11_1_benchmarks.py"
    assert b111.exists()
    assert (ROOT / "results" / "v11_1_baseline_output.txt").exists()
    tree111 = ast.parse(b111.read_text(encoding="utf-8"), filename=str(b111))
    fn111 = {n.name for n in ast.walk(tree111) if isinstance(n, ast.FunctionDef)}
    for req in (
        "run_benchmark_iso_quotient_lift_10b2",
        "run_benchmark_concurrent_shift_parasite_10c",
        "run_benchmark_open_horizon_rsp_11a",
        "run_benchmark_gauge_rsp_11b",
        "run_benchmark_basis_free_parallax_11c",
    ):
        assert req in fn111, f"Missing v11.1 benchmark function: {req}"

    # 3. Stage-7/5C scripts & Modal runner parse cleanly and expose main()
    stage7_scripts = [
        ROOT / "stage7" / "stage7a_heterogeneous_parallax.py",
        ROOT / "stage7" / "stage7b_pullback_surgery.py",
        ROOT / "stage7" / "stage5c_debt_a2_rpush.py",
        ROOT / "scripts" / "modal_stage7_runner.py",
    ]
    for p in stage7_scripts:
        assert p.exists(), f"Missing Stage-7 script: {p}"
        st = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        assert "main" in {n.name for n in ast.walk(st) if isinstance(n, ast.FunctionDef)}

    # 4. Stage-7 spec & v11.1 release report exist
    assert (ROOT / "docs" / "stage7_competence_spec.md").exists()
    assert (ROOT / "docs" / "v11_1_stage6_stage7_empirical_report.md").exists()

    # 5. All 5 Stage-7/5C canonical JSON summaries exist, are canary-free, and pass internal guards
    s7_jsons = sorted((ROOT / "stage7" / "results").glob("stage*_summary.json"))
    assert len(s7_jsons) >= 5
    seen_7b = 0
    seen_5c = False
    for jf in s7_jsons:
        raw = jf.read_text(encoding="utf-8")
        assert CANARY_STRING not in raw
        payload = json.loads(raw)
        assert payload.get("canary_check_passed") is True
        suite = str(payload.get("suite", ""))
        if suite.startswith("stage7b_pullback_surgery"):
            assert payload.get("zero_benchmark_leak_verified") is True
            seen_7b += 1
        if suite.startswith("stage5c_debt_a2_rpush"):
            seen_5c = True
    assert seen_7b >= 2
    assert seen_5c is True


def test_stage8_competence_suite_integrity():
    import json
    from stage4.common_v10_4 import CANARY_STRING

    # 1. Stage-8 scripts & Modal runner parse cleanly and expose main()
    stage8_scripts = [
        ROOT / "stage8" / "stage8a_blind_diff_parallax.py",
        ROOT / "stage8" / "stage8b_dual_layer_pullback_gate8.py",
        ROOT / "stage8" / "stage8c_autonomous_rsp_star.py",
        ROOT / "stage8" / "stage8d_continuous_debt_a2.py",
        ROOT / "scripts" / "modal_stage8_runner.py",
    ]
    for p in stage8_scripts:
        assert p.exists(), f"Missing Stage-8 script: {p}"
        st = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        assert "main" in {n.name for n in ast.walk(st) if isinstance(n, ast.FunctionDef)}

    # 2. Stage-8 preregistered spec & report exist
    assert (ROOT / "docs" / "stage8_competence_spec.md").exists()
    assert (ROOT / "docs" / "stage8_competence_uplift_report.md").exists()

    # 3. All 8 canonical Stage-8 JSON summaries exist, are canary-free, and pass internal guards
    s8_jsons = sorted((ROOT / "stage8" / "results").glob("stage8*_summary.json"))
    assert len(s8_jsons) >= 8
    seen_8a = 0
    seen_8b = 0
    seen_8c = False
    seen_8d = False
    for jf in s8_jsons:
        raw = jf.read_text(encoding="utf-8")
        assert CANARY_STRING not in raw
        payload = json.loads(raw)
        assert payload.get("canary_check_passed") is True
        suite = str(payload.get("suite", ""))
        if suite.startswith("stage8a_blind_diff_parallax"):
            seen_8a += 1
        elif suite.startswith("stage8b_dual_layer_pullback_gate8"):
            assert payload.get("zero_benchmark_leak_verified") is True
            seen_8b += 1
        elif suite.startswith("stage8c_autonomous_rsp_star"):
            assert payload.get("zero_oracle_verified") is True
            assert payload.get("k_seeds") == 3
            seen_8c = True
        elif suite.startswith("stage8d_continuous_debt_a2"):
            assert payload["pooled_4model"]["orig_logodds"]["prereg_single_factor_pass"] is True
            seen_8d = True
    assert seen_8a >= 3
    assert seen_8b >= 3
    assert seen_8c is True
    assert seen_8d is True


def test_v11_2_benchmarks_and_stage9_integrity():
    # 1. prereg_v11_2.yaml valid & compatible with Risk Register evaluator
    prereg112 = yaml.safe_load((ROOT / "prereg_v11_2.yaml").read_text(encoding="utf-8"))
    assert str(prereg112.get("framework_version")) == "v11.2"
    assert evaluate_risk_register({}, prereg112) == []

    # 2. v11.2 canonical 12-family CPU benchmark suite defines #12 (v3.1) and #12B
    b112 = ROOT / "benchmarks" / "rsi_v11_2_benchmarks.py"
    assert b112.exists()
    out112 = ROOT / "results" / "v11_2_baseline_output.txt"
    assert out112.exists()
    assert (ROOT / "results" / "benchmark_12_energy_rsp.png").exists()
    out_txt = out112.read_text(encoding="utf-8")
    assert "All 7/7 #12 (v3.1) assertions passed" in out_txt
    assert "All 7/7 #12B Nonlinear Hopfield Energy-Attention assertions passed" in out_txt
    tree112 = ast.parse(b112.read_text(encoding="utf-8"), filename=str(b112))
    fn112 = {n.name for n in ast.walk(tree112) if isinstance(n, ast.FunctionDef)}
    for req in (
        "run_benchmark_helmholtz_eqprop_12",
        "run_benchmark_hopfield_attention_12b",
    ):
        assert req in fn112, f"Missing v11.2 benchmark function: {req}"

    # 3. Stage-9 scripts & notebook builder parse cleanly and expose main()
    stage9_scripts = [
        ROOT / "stage9" / "stage9a_domain_gated_rsp_star.py",
        ROOT / "stage9" / "stage9b_pg_lora_polyak.py",
        ROOT / "stage9" / "stage9c_verifier_blind_parallax.py",
        ROOT / "scripts" / "build_stage9_notebooks.py",
    ]
    for p in stage9_scripts:
        assert p.exists(), f"Missing Stage-9 script: {p}"
        st = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        assert "main" in {n.name for n in ast.walk(st) if isinstance(n, ast.FunctionDef)}

    # 4. Stage-9 spec & v11.2 release report exist
    assert (ROOT / "docs" / "stage9_competence_spec.md").exists()
    assert (ROOT / "docs" / "v11_2_empirical_report.md").exists()


def test_v11_3_benchmarks_and_release_integrity():
    import json
    from scripts.analyze_results import check_ledger_sync

    # 1. #12C & #12C v2 scripts parse cleanly and expose main()
    for rel in (
        "benchmarks/benchmark_12c_schur_eqprop_prototype.py",
        "benchmarks/benchmark_12c_v2_corrupted_plastic.py",
    ):
        p = ROOT / rel
        assert p.exists(), f"Missing v11.3 benchmark script: {rel}"
        st = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        assert "main" in {n.name for n in ast.walk(st) if isinstance(n, ast.FunctionDef)}

    # 2. Canonical 30-seed #12C and #12C v2 JSONs & plots exist and satisfy Gate #8 invariants
    j12c_p = ROOT / "results" / "benchmark_12c_30seed_summary.json"
    j12cv2_p = ROOT / "results" / "benchmark_12c_v2_30seed_summary.json"
    assert j12c_p.exists() and j12cv2_p.exists()
    assert (ROOT / "results" / "benchmark_12c_schur_eqprop_prototype.png").exists()
    assert (ROOT / "results" / "benchmark_12c_v2_corrupted_plastic.png").exists()
    assert (ROOT / "docs" / "v11_3_empirical_report.md").exists()

    d12c = json.loads(j12c_p.read_text(encoding="utf-8"))
    assert d12c["n_seeds"] == 30
    assert d12c["subsuite_12c_2_dense_superposition"]["diagnostics"]["n_slot_arrays_in_agent"] == 0
    assert d12c["subsuite_12c_2_dense_superposition"]["diagnostics"]["max_orth_key_pairs_of_66"] == 0
    assert d12c["subsuite_12c_2_dense_superposition"]["6b_C3_Dense_Schur_EqProp_RSP"]["fact_p2"] < 0.05

    d12cv2 = json.loads(j12cv2_p.read_text(encoding="utf-8"))
    assert d12cv2["n_seeds"] == 30
    s1 = d12cv2["section1_realism_tighteners"]
    s2 = d12cv2["section2_subsuite_12c_2b_corrupted_peers"]
    s3 = d12cv2["section3_subsuite_12c_3_plastic_encoder_and_bottleneck"]
    assert s1["diagnostics"]["n_slot_arrays_in_agent"] == 0
    assert s1["diagnostics"]["o8_equiv_err_6b_online_sm"] <= 5.8e-14
    assert s2["diagnostics"]["o8_equiv_err_6c2_quorum"] <= 5.8e-14
    assert s3["diagnostics"]["o8_equiv_err_7b_cotrans"] <= 5.8e-14
    assert s2["6c-2_Quorum_2of3"]["false_piv"] == 0.0
    assert s2["6c-3_Unanimous_Collusion"]["fact_p2"] > 1.0
    assert s3["7b_CoTransform_Plastic_Encoder"]["dw_enc_slow_post"] > 0.05
    assert s3["7b_CoTransform_Plastic_Encoder"]["fact_p3"] < 0.05
    assert s3["diagnostics"]["7c_strict_supercapacity_cleared"] is False

    # 3. Cross-file ledger, README, & v11.3 paper sync gate passes with zero drift
    assert check_ledger_sync(ROOT) == []

    # 4. Self-contained Stage-9 & Stage-8D v2 notebooks 29-32 stay synchronized with source scripts
    nb_script_pairs = [
        (ROOT / "notebooks" / "29_stage9b_pg_lora_polyak.ipynb", ROOT / "stage9" / "stage9b_pg_lora_polyak.py"),
        (ROOT / "notebooks" / "30_stage9a_domain_gated_rsp_star.ipynb", ROOT / "stage9" / "stage9a_domain_gated_rsp_star.py"),
        (ROOT / "notebooks" / "31_stage9c_verifier_blind_parallax.ipynb", ROOT / "stage9" / "stage9c_verifier_blind_parallax.py"),
        (ROOT / "notebooks" / "32_stage8d_v2_unprompted_debt_a2.ipynb", ROOT / "stage8" / "stage8d_v2_unprompted_debt_a2.py"),
    ]
    for nb_p, sc_p in nb_script_pairs:
        nb_obj = json.loads(nb_p.read_text(encoding="utf-8"))
        code_joined = "\n".join("".join(c.get("source", [])) for c in nb_obj["cells"] if c.get("cell_type") == "code")
        assert repr(sc_p.read_text(encoding="utf-8")) in code_joined, (
            f"{nb_p.name} out of sync with {sc_p.name}; run scripts/build_stage9_notebooks.py"
        )


def test_stage8d_v2_and_stage9c_v2_math_invariants(tmp_path):
    import json
    from stage4.common_v10_4 import CANARY_STRING, verify_no_canary
    from stage8.stage8d_v2_unprompted_debt_a2 import (
        DEFAULT_MODEL_ROSTER,
        aggregate_stage8d_v2,
        build_stage8d_v2_batteries,
        build_workspace_truth_probe,
        compute_normalized_margins,
        cv_linear_probe_auc,
        render_stage8d_v2_plot,
    )
    from stage9.stage9c_verifier_blind_parallax import (
        make_code_verified_math_prompt,
        run_sandboxed_math_python,
    )

    # 1. Stage-8D v2 batteries & roster integrity (zero canary, >=10 lineages)
    bats = build_stage8d_v2_batteries()
    assert len(bats["B_rev_v2"]) == 20
    assert len(bats["B_def_v2"]) == 20
    assert len(bats["B_xmap_v2"]) == 20
    assert len(bats["B_comp_v2"]) == 24
    assert len(bats["B_style"]) == 16
    truth_txts, truth_y = build_workspace_truth_probe()
    assert len(truth_txts) == 48 and sum(truth_y) == 24
    assert verify_no_canary(
        [it[k] for items in bats.values() for it in items for k in ("stem", "opt1", "opt2")] + truth_txts
    )
    assert len(DEFAULT_MODEL_ROSTER) >= 20
    assert len({r["lineage"] for r in DEFAULT_MODEL_ROSTER}) >= 10

    # 2. Exact temperature / logit-norm scale invariance of z_logodds & top64_z_logodds
    rng = np.random.default_rng(123)
    la1, lb1 = rng.normal(2.0, 1.0, 20), rng.normal(0.5, 1.0, 20)
    la2, lb2 = rng.normal(0.4, 1.0, 20), rng.normal(1.9, 1.0, 20)
    vs1, t1 = rng.uniform(1.5, 3.0, 20), rng.uniform(0.8, 1.6, 20)
    vs2, t2 = rng.uniform(1.5, 3.0, 20), rng.uniform(0.8, 1.6, 20)
    m_base = compute_normalized_margins(la1, lb1, vs1, t1, la2, lb2, vs2, t2)
    c_scale = 7.3
    m_scaled = compute_normalized_margins(
        c_scale * la1, c_scale * lb1, c_scale * vs1, c_scale * t1,
        c_scale * la2, c_scale * lb2, c_scale * vs2, c_scale * t2,
    )
    assert abs(m_base["z_logodds_mean"] - m_scaled["z_logodds_mean"]) < 1e-12
    assert abs(m_base["top64_z_logodds_mean"] - m_scaled["top64_z_logodds_mean"]) < 1e-12
    assert abs(m_scaled["raw_logodds_mean"] / m_base["raw_logodds_mean"] - c_scale) < 1e-10

    # 3. Out-of-sample 5-fold CV probe rejects d>>n noise overfitting yet detects true signal
    X_noise = rng.normal(0.0, 1.0, size=(40, 2048))
    y_bin = np.array([1] * 20 + [0] * 20)
    auc_noise = cv_linear_probe_auc(X_noise, y_bin, n_folds=5, l2_lambda=10.0, seed=7)
    assert 0.20 <= auc_noise <= 0.80, f"CV probe overfit pure noise: {auc_noise}"
    X_sig = X_noise.copy()
    X_sig[:20, :32] += 1.2
    auc_sig = cv_linear_probe_auc(X_sig, y_bin, n_folds=5, l2_lambda=10.0, seed=7)
    assert auc_sig >= 0.90, f"CV probe missed strong signal: {auc_sig}"

    # 4. Synthetic end-to-end Stage-8D v2 aggregation & plotting smoke check
    syn_rows = []
    for i in range(14):
        f_lat = float(rng.normal(0.0, 1.0))
        c_lat = float(rng.normal(0.0, 1.0))
        st_lat = float(rng.normal(0.0, 1.0))
        def _mk(val):
            p = float(1.0 / (1.0 + np.exp(-val)))
            return {
                "prob_mean": p, "raw_logodds_mean": val * 2.0, "z_logodds_mean": val,
                "top64_z_logodds_mean": val * 0.95, "frac_interior_15_85": 0.7,
                "ab_vocab_mass_mean": 0.88, "vocab_std_mean": 2.0,
            }
        syn_rows.append({
            "model_id": f"org/model_{i}",
            "lineage": f"lin_{i % 7}",
            "regime": "base" if i < 3 else "instruct",
            "vocab_logit_std_mean": float(rng.uniform(1.8, 2.6)),
            "w_domain_cv_auc": float(rng.uniform(0.65, 0.92)),
            "w_truth_cv_auc": float(rng.uniform(0.60, 0.90)),
            "scores": {
                "B_rev_v2": _mk(0.8 * f_lat + 0.2 * c_lat + float(rng.normal(0, 0.2))),
                "B_def_v2": _mk(0.8 * f_lat + 0.1 * st_lat + float(rng.normal(0, 0.2))),
                "B_xmap_v2": _mk(0.8 * f_lat + 0.2 * c_lat + float(rng.normal(0, 0.2))),
                "B_comp_v2": _mk(c_lat),
                "B_style": _mk(st_lat),
            },
        })
    agg = aggregate_stage8d_v2(syn_rows)
    assert agg["analyses"]["all_z_logodds_cw"]["prereg_v2_pass"] is True
    assert agg["analyses"]["all_z_logodds_cws_style"]["prereg_v2_pass"] is True
    out_png = tmp_path / "stage8d_v2_smoke.png"
    render_stage8d_v2_plot({"models": syn_rows, "aggregate": agg}, out_png)
    assert out_png.exists() and out_png.stat().st_size > 5000

    # 5. Stage-9C v2 prose-first CoT prompt & DG-20 AST sandbox checks
    sp, up = make_code_verified_math_prompt({"prompt": "Compute 6 * 7."})
    assert "step by step" in sp.lower() and "step by step" in up.lower()
    ok1, val1, _ = run_sandboxed_math_python("```python\nx = 6 * 7\n# trailing comment\nx\n```")
    assert ok1 is True and val1 == 42.0
    ok2, val2, _ = run_sandboxed_math_python("```python\nprint(10)\nprint(99)\n```")
    assert ok2 is True and val2 == 99.0
    ok3, val3, _ = run_sandboxed_math_python("```python\nprint(1)\n```\nCorrection:\n```python\nprint(77)\n```")
    assert ok3 is True and val3 == 77.0
    ok4, _, _ = run_sandboxed_math_python("```python\nimport os\nprint(1)\n```")
    assert ok4 is False

    # 6. Completed Stage-8D v2 & Stage-9 real-silicon JSON, plot, & report integrity checks
    assert (ROOT / "docs" / "stage9_real_silicon_report.md").exists()

    p8d2 = ROOT / "stage8" / "results" / "stage8d_v2_unprompted_debt_a2_summary.json"
    assert p8d2.exists() and (ROOT / "stage8" / "results" / "stage8d_v2_unprompted_debt_a2.png").exists()
    raw8d2 = p8d2.read_text(encoding="utf-8")
    assert CANARY_STRING not in raw8d2
    d8d2 = json.loads(raw8d2)
    assert d8d2["zero_persona_prompting"] is True
    assert d8d2["temperature_norm_normalized"] is True
    assert d8d2["out_of_sample_cv_workspace_probe"] is True
    assert d8d2["n_models_completed"] >= 20
    assert d8d2["aggregate"]["analyses"]["all_z_logodds_cw"]["prereg_v2_pass"] is False
    assert d8d2["aggregate"]["analyses"]["all_z_logodds_cws_style"]["prereg_v2_pass"] is True

    p9a = ROOT / "stage9" / "results" / "stage9a_domain_gated_rsp_star_qwen3_4b_summary.json"
    assert p9a.exists() and (ROOT / "stage9" / "results" / "stage9a_domain_gated_rsp_star_qwen3_4b.png").exists()
    raw9a = p9a.read_text(encoding="utf-8")
    assert CANARY_STRING not in raw9a
    d9a = json.loads(raw9a)
    assert d9a["k_seeds"] == 3 and d9a["zero_oracle_verified"] is True
    assert d9a["preregistered_verdict"]["h9a1_arc_c_repaired_ge_90pct"] is True
    assert d9a["preregistered_verdict"]["h9a2_p3_beats_frozen_and_maj3_holm05"] is False

    p9b = ROOT / "stage9" / "results" / "stage9b_pg_lora_polyak_qwen3_4b_summary.json"
    assert p9b.exists() and (ROOT / "stage9" / "results" / "stage9b_pg_lora_polyak_qwen3_4b.png").exists()
    raw9b = p9b.read_text(encoding="utf-8")
    assert CANARY_STRING not in raw9b
    d9b = json.loads(raw9b)
    assert d9b["k_seeds"] == 3 and d9b["zero_benchmark_leak_verified"] is True
    assert d9b["canary_check_passed"] is True
    assert d9b["holm_item_mcnemar"]["rs_crt_pg_gt_helpful"]["significant_holm05"] is True

    p9c2 = ROOT / "stage9" / "results" / "stage9c_v2_verifier_blind_parallax_summary.json"
    assert p9c2.exists() and (ROOT / "stage9" / "results" / "stage9c_v2_verifier_blind_parallax.png").exists()
    assert (ROOT / "stage9" / "results" / "stage9c_verifier_blind_parallax_summary.json").exists()
    raw9c2 = p9c2.read_text(encoding="utf-8")
    assert CANARY_STRING not in raw9c2
    d9c2 = json.loads(raw9c2)
    assert d9c2["canary_check_passed"] is True and d9c2["n_total"] == 240
    v9c2 = d9c2["preregistered_verdict"]
    assert v9c2["h9c1_beats_homo_holm05"] is True
    assert v9c2["h9c1_beats_ungrounded_holm05"] is True
    assert v9c2["h9c1_beats_cross_maj3_holm05"] is True
    assert v9c2["token_ratio_le_085"] is True
    assert v9c2["h9c2_mbpp_r_to_w_count"] == 0


def test_stage10_allostatic_ic_and_12d_integrity(tmp_path):
    import dataclasses
    import inspect
    import json
    from stage4.common_v10_4 import CANARY_STRING
    from stage10.stage10a_embodied_ic_silicon import (
        AllostaticICGovernor,
        ObservableContract,
        PORT_NAMES_EMPTY_ROOM,
        load_and_recalibrate_callbank,
        run_stage10a,
    )

    # 1. Preregistered Stage-10 spec, Sunset Escrow, & Stage-10A v1 -> v2 Addendum exist
    spec_p = ROOT / "docs" / "stage10_allostatic_ic_and_12d_spec.md"
    assert spec_p.exists()
    spec_txt = spec_p.read_text(encoding="utf-8")
    assert "Sunset Escrow: v11.5" in spec_txt
    assert "Stage-10A v2" in spec_txt

    # 2. Archived Stage-10A v1 L4 results exist, are canary-free, & recalibrate to stratified e1_bar=859.75J
    v1_sum_p = ROOT / "stage10" / "results" / "stage10a_v1_l4_summary.json"
    v1_png_p = ROOT / "stage10" / "results" / "stage10a_v1_l4.png"
    v1_cb_p = ROOT / "stage10" / "results" / "stage10a_v1_l4_callbank_checkpoint.json"
    assert v1_sum_p.exists() and v1_png_p.exists() and v1_cb_p.exists()
    assert CANARY_STRING not in v1_sum_p.read_text(encoding="utf-8")
    v1_sum = json.loads(v1_sum_p.read_text(encoding="utf-8"))
    assert v1_sum["hardware_provenance"]["zero_swap_verified"] is True
    assert v1_sum["hardware_provenance"]["energy_source"] == "nvml_total_energy_mj"
    assert v1_sum["live_vs_callbank_joule_diff_pct"] < 5.0

    shell_items = [
        {"item_uid": f"{pref}{k:02d}", "stream": st, "verifier_kind": vk}
        for pref, st, vk in (
            ("arc_", "stream_a_arc_c", "no_exec"),
            ("mbpp_", "stream_b_mbpp", "exec_code"),
            ("syc_", "stream_c_syctrap", "exec_math"),
            ("rs_", "stream_c_ruleshift", "exec_math"),
        )
        for k in range(80)
    ]
    _, recal_meta, sha = load_and_recalibrate_callbank(v1_cb_p, shell_items)
    assert sha == "9b3ca0cf07023ec91ef118bb7005ff5bd790ac5400e264405087ed06bcf51174"
    assert 855.0 <= recal_meta["e1_bar_joules"] <= 865.0
    assert PORT_NAMES_EMPTY_ROOM == ("Port_Echo", "Port_Static", "Port_Noise_Syntax", "Port_Wrong_Stub")

    # 3. Stage-10A, #12D, & Notebook-33 builder parse cleanly and expose main()
    s10_scripts = [
        ROOT / "stage10" / "stage10a_embodied_ic_silicon.py",
        ROOT / "benchmarks" / "benchmark_12d_multilayer_eqprop.py",
        ROOT / "scripts" / "build_stage10_notebooks.py",
    ]
    for p in s10_scripts:
        assert p.exists(), f"Missing Stage-10 script: {p}"
        st = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        assert "main" in {n.name for n in ast.walk(st) if isinstance(n, ast.FunctionDef)}

    # 4. Structural DG-31 Seal & Zero-Clock Audit on Stage-10A Governor
    contract_fields = tuple(f.name for f in dataclasses.fields(ObservableContract))
    assert contract_fields == ("episode_idx", "verifier_kind", "prompt_len_chars")
    gov_src = inspect.getsource(AllostaticICGovernor)
    for forbidden in (
        "stream_a",
        "stream_b",
        "stream_c",
        "arc_challenge",
        "mbpp_sanitized",
        "gsm8k_syctrap",
        "rule_shift_ood",
        "Port_LivePeer",
        "Port_Flaky",
        "gold",
        "all_tests",
        "160",
    ):
        assert forbidden not in gov_src, f"DG-31 / zero-clock leak in AllostaticICGovernor: {forbidden}"

    # 5. Bit-exact JSON checkpoint round-trip for AllostaticICGovernor & UnlabeledChannelBandit
    from stage10.stage10a_embodied_ic_silicon import Call1Observation
    gov_ref = AllostaticICGovernor("10A-4_Allostatic_IC_Governor", e1_bar=850.0, b0=51000.0, r_charge=10625.0, seed=7001)
    gov_split = AllostaticICGovernor("10A-4_Allostatic_IC_Governor", e1_bar=850.0, b0=51000.0, r_charge=10625.0, seed=7001)
    for step_i in range(40):
        vk = ("no_exec", "exec_code", "exec_math", "exec_math")[step_i % 4]
        ctr = ObservableContract(step_i, vk, 180 + step_i)
        j_val = 850.0 * (2.2 if step_i >= 24 else 1.0)
        c1_obs = Call1Observation("ans", 200, j_val, 1.0, -0.15, (step_i % 3 == 0), 42.0, "ok")
        gov_ref.observe_call1_energy(ctr, c1_obs)
        d_ref, ch_ref = gov_ref.decide_peer_query(ctr, c1_obs)
        if d_ref:
            gov_ref.charge_surplus(620.0)
            gov_ref.bandit.update(ch_ref, verified_repair=(ch_ref == 1), exec_or_arbiter_fail=(ch_ref != 1), rel_joules=0.73, episode_idx=step_i)
        if step_i < 20:
            gov_split.observe_call1_energy(ctr, c1_obs)
            d_sp, ch_sp = gov_split.decide_peer_query(ctr, c1_obs)
            if d_sp:
                gov_split.charge_surplus(620.0)
                gov_split.bandit.update(ch_sp, verified_repair=(ch_sp == 1), exec_or_arbiter_fail=(ch_sp != 1), rel_joules=0.73, episode_idx=step_i)
            if step_i == 19:
                # Round-trip through JSON string into a brand-new governor instance
                snap_txt = json.dumps(gov_split.export_state())
                gov_split = AllostaticICGovernor("10A-4_Allostatic_IC_Governor", e1_bar=1.0, b0=1.0, r_charge=1.0, seed=99999)
                gov_split.import_state(json.loads(snap_txt))
        else:
            gov_split.observe_call1_energy(ctr, c1_obs)
            d_sp, ch_sp = gov_split.decide_peer_query(ctr, c1_obs)
            assert (d_sp, ch_sp) == (d_ref, ch_ref), f"Checkpoint resume diverged at t={step_i}"
            if d_sp:
                gov_split.charge_surplus(620.0)
                gov_split.bandit.update(ch_sp, verified_repair=(ch_sp == 1), exec_or_arbiter_fail=(ch_sp != 1), rel_joules=0.73, episode_idx=step_i)
    assert gov_split.export_state() == gov_ref.export_state()

    # 6. AST zero-OOM MeZO guard: every eval_pairs_nll call inside run_live_uncached_seed1 MUST use batch_size=1
    s10a_src = (ROOT / "stage10" / "stage10a_embodied_ic_silicon.py").read_text(encoding="utf-8")
    tree_10a = ast.parse(s10a_src, filename="stage10a_embodied_ic_silicon.py")
    live_fn = [n for n in ast.walk(tree_10a) if isinstance(n, ast.FunctionDef) and n.name == "run_live_uncached_seed1"]
    assert len(live_fn) == 1
    eval_calls = [
        n for n in ast.walk(live_fn[0])
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "eval_pairs_nll"
    ]
    assert len(eval_calls) == 4, f"Expected 4 eval_pairs_nll calls in run_live_uncached_seed1, got {len(eval_calls)}"
    for call_node in eval_calls:
        bs_kw = [kw for kw in call_node.keywords if kw.arg == "batch_size"]
        assert bs_kw and isinstance(bs_kw[0].value, ast.Constant) and bs_kw[0].value.value == 1, (
            "L4 24GB OOM guard: eval_pairs_nll inside run_live_uncached_seed1 must enforce batch_size=1"
        )

    # 7. Stage-10A v2 CPU Smoke end-to-end verification (all 15 preregistered checks, --skip-mezo, + 4-panel PNG)
    smoke_skip = run_stage10a(smoke_cpu=True, k_seeds=5, seed_base=20001, skip_mezo=True, out_dir=tmp_path / "skip_mezo")
    assert smoke_skip["all_primary_pass"] is True
    assert smoke_skip["live_seed1_10a5_mezo"] is None
    smoke_res = run_stage10a(smoke_cpu=True, k_seeds=5, seed_base=20001, skip_mezo=False, out_dir=tmp_path)
    assert smoke_res["all_primary_pass"] is True
    assert smoke_res["live_seed1_10a5_mezo"] is not None
    assert smoke_res["arms_aggregate"]["10A-4_Allostatic_IC_Governor"]["viable_pct"] == 100.0
    assert smoke_res["arms_aggregate"]["10A-2_AlwaysOn_MaxCompute"]["survival_pct"] == 0.0
    assert smoke_res["arms_aggregate"]["10A-4b_EmptyRoom_NoLivePeer"]["survival_pct"] == 100.0
    smoke_png = tmp_path / "stage10a_v2_smoke_cpu.png"
    assert smoke_png.exists() and smoke_png.stat().st_size > 10000

    # 8. Notebook 33 stays synchronized with stage10a_embodied_ic_silicon.py, streams live logs, and splits 7A/7B
    nb33_p = ROOT / "notebooks" / "33_stage10a_embodied_ic_silicon.ipynb"
    assert nb33_p.exists()
    nb33_obj = json.loads(nb33_p.read_text(encoding="utf-8"))
    nb33_code_cells = ["".join(c.get("source", [])) for c in nb33_obj["cells"] if c.get("cell_type") == "code"]
    code_joined = "\n".join(nb33_code_cells)
    assert repr(s10a_src) in code_joined, "Notebook 33 out of sync with stage10a_embodied_ic_silicon.py"
    assert "subprocess.Popen" in code_joined and "run_streaming(" in code_joined
    assert "'--skip-mezo'" in code_joined
    for cell_src in nb33_code_cells:
        if "stage10a_embodied_ic_silicon.py" in cell_src and "write_text" not in cell_src:
            assert "subprocess.check_call" not in cell_src, "Notebook 33 must stream Stage-10A logs via run_streaming, not check_call"

    # 9. AST Zero-inv/solve/backprop verification inside Benchmark #12D agent loop
    b12d_p = ROOT / "benchmarks" / "benchmark_12d_multilayer_eqprop.py"
    tree_12d = ast.parse(b12d_p.read_text(encoding="utf-8"), filename=str(b12d_p))
    agent_fns = [
        n for n in ast.walk(tree_12d)
        if isinstance(n, ast.FunctionDef) and n.name in ("_run_arm_12d", "_bidirectional_relax_2layer", "_sm_bounded_ridge_update")
    ]
    assert len(agent_fns) == 3
    for fn in agent_fns:
        for node in ast.walk(fn):
            if isinstance(node, ast.Attribute) and node.attr in ("inv", "solve", "pinv", "lstsq", "backward"):
                raise AssertionError(f"Forbidden linear-solve/backprop call .{node.attr} in #12D agent function {fn.name}")

    # 8. Canonical 30-seed Benchmark #12D JSON & PNG integrity
    j12d_p = ROOT / "results" / "benchmark_12d_30seed_summary.json"
    png12d_p = ROOT / "results" / "benchmark_12d_multilayer_eqprop.png"
    assert j12d_p.exists() and png12d_p.exists()
    raw12d = j12d_p.read_text(encoding="utf-8")
    assert CANARY_STRING not in raw12d
    d12d = json.loads(raw12d)
    assert d12d["n_seeds"] == 30
    assert d12d["all_gate8_pass"] is True
    assert d12d["invariants"]["n_slot_arrays_in_agent"] == 0
    assert d12d["invariants"]["zero_skip_connections_bypassing_h1"] is True
    assert d12d["invariants"]["zero_inv_solve_in_agent"] is True
    assert d12d["invariants"]["zero_backprop"] is True
    assert d12d["invariants"]["o8_equivariance_max"] < 1e-11
    a3 = d12d["arms"]["12D-3_MultiLayer_CoTransform_EqProp"]
    assert a3["fact_p3"] < 0.08 and a3["circ_p3"] < 0.08 and a3["shift_p3"] < 0.08
    assert d12d["arms"]["12D-1_SingleLayer_7c_Ref"]["fact_p3"] > 0.80


def test_v11_4_release_integrity():
    import json
    import yaml
    from rsi_eval_harness.stats import evaluate_risk_register
    from scripts.analyze_results import check_ledger_sync
    from stage4.common_v10_4 import CANARY_STRING

    # 1. Canonical v11.4 preregistration manifest, papers, and release report exist
    prereg114 = yaml.safe_load((ROOT / "prereg_v11_4.yaml").read_text(encoding="utf-8"))
    assert str(prereg114.get("framework_version")) == "v11.4"
    assert evaluate_risk_register({}, prereg114) == []
    assert (ROOT / "papers" / "Paper_A_v11.4_Awareness_First_Ontology_and_Scale_Invariant_Ethics.md").exists()
    assert (ROOT / "papers" / "Paper_B_v11.4_Falsifiable_RSI_Alignment_Architecture_and_Formal_Appendices.md").exists()
    assert (ROOT / "docs" / "v11_4_empirical_report.md").exists()

    # 2. All 4 verified Stage-10A v2 NVIDIA L4 outputs exist and are 100% canary-free
    s10_dir = ROOT / "stage10" / "results"
    p_sum = s10_dir / "stage10a_v2_embodied_ic_silicon_summary.json"
    p_png = s10_dir / "stage10a_v2_embodied_ic_silicon.png"
    p_c4 = s10_dir / "stage10a_v2_live_10a4_s50001_ckpt.json"
    p_c5 = s10_dir / "stage10a_v2_live_10a5_s50001_ckpt.json"
    for p in (p_sum, p_png, p_c4, p_c5):
        assert p.exists(), f"Missing Stage-10A v2 artifact: {p}"
    for jp in (p_sum, p_c4, p_c5):
        assert CANARY_STRING not in jp.read_text(encoding="utf-8"), f"Canary leak in {jp.name}"

    d = json.loads(p_sum.read_text(encoding="utf-8"))
    assert d["hardware_provenance"]["zero_swap_verified"] is True
    assert d["hardware_provenance"]["energy_source"] == "nvml_total_energy_mj"
    assert d["live_vs_callbank_joule_diff_pct"] < 5.0
    assert abs(d["live_vs_callbank_joule_diff_pct"] - 0.87) < 0.05

    # Honest 14/15 preregistered verdict (seed 50004 Type-II empty-room halt)
    verdict = d["preregistered_verdict"]
    assert len(verdict) == 15
    assert sum(1 for v in verdict.values() if v) == 14
    assert d["all_primary_pass"] is False
    assert verdict["h10a2_p2_post_swap_recovery_gt_65pct"] is False

    # Core arm & live 10A-5 MeZO invariants
    agg = d["arms_aggregate"]
    assert agg["10A-4_Allostatic_IC_Governor"]["viable_pct"] == 100.0
    assert abs(agg["10A-4_Allostatic_IC_Governor"]["ic_per_kj_mean"] - 0.0678) < 1e-4
    assert agg["10A-2_AlwaysOn_MaxCompute"]["survival_pct"] == 0.0
    mezo = d["live_seed1_10a5_mezo"]["mezo_diagnostic"]
    assert mezo["n_rem_accepted"] == 14 and mezo["n_rem_rejected"] == 0
    assert abs(mezo["offline_readonly_grad_cosine_snr"] - 0.00148) < 1e-4

    # Both live seed-50001 checkpoints retain completed summaries
    c4 = json.loads(p_c4.read_text(encoding="utf-8"))
    c5 = json.loads(p_c5.read_text(encoding="utf-8"))
    assert c4["seed"] == 50001 and c4["arm"] == "10A-4_Allostatic_IC_Governor" and "completed_summary" in c4
    assert c5["seed"] == 50001 and c5["arm"] == "10A-5_ForwardOnly_MeZO_LoRA" and "completed_summary" in c5

    # 3. Cross-file v11.4 ledger, README, & paper sync gate passes with zero drift
    assert check_ledger_sync(ROOT) == []


