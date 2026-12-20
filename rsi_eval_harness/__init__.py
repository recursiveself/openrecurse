"""
RSI v10.0 Preregistered Empirical Evaluation Harness
====================================================
Shared telemetry firewall, statistical testing (Holm-Bonferroni, TOST, IAAFT,
decomposed logistic regard, Step 93a replay MI, Fair MDL, Risk Register), and
Appendix E lifecycle/immune controllers for small open-weight LLM experiments.
"""

from .telemetry import TelemetryFirewall, GoodhartFirewallViolation
from .governor import (
    GovernorState,
    SixStateGovernor,
    HardenedBowTieMonitor,
    EcologicalImmuneController,
)
from .stats import (
    holm_bonferroni,
    tost_equivalence,
    tost_slope_invariance,
    decomposed_regard_metrics,
    iaaft_surrogate,
    mfdfa_spectrum_width,
    iaaft_mfdfa_audit,
    exact_replay_step93a_mi,
    matched_budget_checkpoint_energy,
    fair_cross_domain_mdl,
    evaluate_risk_register,
)

__all__ = [
    "TelemetryFirewall",
    "GoodhartFirewallViolation",
    "GovernorState",
    "SixStateGovernor",
    "HardenedBowTieMonitor",
    "EcologicalImmuneController",
    "holm_bonferroni",
    "tost_equivalence",
    "tost_slope_invariance",
    "decomposed_regard_metrics",
    "iaaft_surrogate",
    "mfdfa_spectrum_width",
    "iaaft_mfdfa_audit",
    "exact_replay_step93a_mi",
    "matched_budget_checkpoint_energy",
    "fair_cross_domain_mdl",
    "evaluate_risk_register",
]
