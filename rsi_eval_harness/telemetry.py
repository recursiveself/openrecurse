"""
Strict Telemetry Separation / Goodhart Firewall (Paper B, App. E.1 & Clause B-I.3)
=================================================================================
Enforces at runtime that outer-loop diagnostic telemetry (E[tau], SD(tau), w,
Delta W_excess, H(S'|S,A), Phi_i, Delta_FDT, obliqueness, core viability) is
strictly detached from differentiable training graphs and inaccessible inside
scalar loss / reward scopes.
"""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


class GoodhartFirewallViolation(RuntimeError):
    """Raised when outer-loop telemetry leaks into a differentiable loss/reward scope."""


def _assert_detached(obj: Any, path: str = "root") -> Any:
    """Recursively verify no grad-tracking tensor enters telemetry and cast to plain JSON types."""
    if hasattr(obj, "requires_grad") and bool(getattr(obj, "requires_grad")):
        raise GoodhartFirewallViolation(
            f"Grad-tracking tensor detected at '{path}'. Outer-loop telemetry MUST be detached "
            f"(Paper B, Appendix E.1 Telemetry Separation Rule)."
        )
    if hasattr(obj, "detach") and hasattr(obj, "cpu"):
        # Detached torch tensor -> convert to Python scalar/list
        arr = obj.detach().cpu().tolist()
        return _assert_detached(arr, path)
    if hasattr(obj, "item") and callable(getattr(obj, "item")) and getattr(obj, "ndim", 1) == 0:
        return obj.item()
    if hasattr(obj, "tolist") and callable(getattr(obj, "tolist")):
        return [_assert_detached(v, f"{path}[{i}]") for i, v in enumerate(obj.tolist())]
    if isinstance(obj, dict):
        return {str(k): _assert_detached(v, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_assert_detached(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    raise TypeError(f"Unsupported telemetry value type at '{path}': {type(obj).__name__}")


class TelemetryFirewall:
    """
    Append-only JSONL outer-loop telemetry sink with an active Goodhart firewall.

    Usage:
        fw = TelemetryFirewall("results/suite2_run.jsonl", suite="suite2", seed=2001)
        with fw.training_loss_scope():
            # Reading fw.read_records() or fw.latest() here raises GoodhartFirewallViolation!
            loss = compute_task_loss(...)
        fw.log(step=10, state="WAKE", core_mse=0.14, ema_ratio=1.22)
    """

    def __init__(
        self,
        log_path: str | Path,
        suite: str,
        seed: int,
        model_id: str = "unknown",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.suite = suite
        self.seed = int(seed)
        self.model_id = model_id
        self._in_loss_scope = False
        self._records: List[Dict[str, Any]] = []
        self._header = {
            "event": "run_header",
            "timestamp": time.time(),
            "suite": suite,
            "seed": self.seed,
            "model_id": model_id,
            "metadata": _assert_detached(metadata or {}, "metadata"),
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(self._header) + "\n")

    @contextlib.contextmanager
    def training_loss_scope(self) -> Iterator[None]:
        """Mark a differentiable loss/reward computation block where outer telemetry is forbidden."""
        if self._in_loss_scope:
            yield
            return
        self._in_loss_scope = True
        try:
            yield
        finally:
            self._in_loss_scope = False

    def _guard_read(self) -> None:
        if self._in_loss_scope:
            raise GoodhartFirewallViolation(
                "Attempted to read outer-loop telemetry inside training_loss_scope(). "
                "Outer-loop diagnostics may trigger phase transitions only, never enter scalar losses."
            )

    def log(self, step: int, **metrics: Any) -> Dict[str, Any]:
        """Log detached outer-loop diagnostic metrics to JSONL."""
        clean_metrics = _assert_detached(metrics, "metrics")
        record = {
            "event": "telemetry",
            "timestamp": time.time(),
            "suite": self.suite,
            "seed": self.seed,
            "model_id": self.model_id,
            "step": int(step),
            **clean_metrics,
        }
        self._records.append(record)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return record

    def read_records(self) -> List[Dict[str, Any]]:
        """Return shallow copies of logged records (blocked inside training_loss_scope)."""
        self._guard_read()
        return [dict(r) for r in self._records]

    def latest(self) -> Optional[Dict[str, Any]]:
        """Return most recent telemetry record (blocked inside training_loss_scope)."""
        self._guard_read()
        return dict(self._records[-1]) if self._records else None
