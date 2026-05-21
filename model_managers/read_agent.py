"""Autonomous READ repair agent.

The agent reads RIT Replay reports and makes small, reversible tuning changes.
It is deliberately conservative: it only controls READ-safe knobs and writes a
decision log so every automatic repair can be audited later.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Mapping
from pathlib import Path

from utils.logger import Logger


READ_AGENT_VERSION = 1
DECISION_INTERVAL_SECONDS = 3.0
APPLY_COOLDOWN_SECONDS = 8.0
ROLLBACK_EVALUATION_SECONDS = 10.0
ROLLBACK_MIN_AFTER_EVENTS = 18
ROLLBACK_QUALITY_DROP = 0.085
MIN_EVENTS_TO_REPAIR = 60
MAX_HISTORY_BYTES = 2 * 1024 * 1024
CONTROLLED_TUNING_KEYS = (
    "strength",
    "smoothing",
    "reading_stabilizer",
    "natural_motion",
    "read_lock_floor",
    "read_release_patience",
    "read_anchor_rigidity",
    "read_glance_veto",
    "read_retarget_guard",
)


def _default_support_dir() -> Path:
    env_dir = os.environ.get("LOLLERIS_SUPPORT_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / "Library" / "Application Support" / "Lolleris"


def _finite_float(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(float(value), high))


class ReadAgent:
    """Policy engine that repairs READ tuning from RIT replay evidence."""

    def __init__(self, support_dir: str | Path | None = None, logger: Logger | None = None):
        self.logger = logger or Logger("ReadAgent")
        self.support_dir = Path(support_dir) if support_dir else _default_support_dir()
        self.support_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.support_dir / "read_agent_state.json"
        self.history_path = self.support_dir / "read_agent_decisions.jsonl"
        self.enabled = True
        self.auto_apply = os.environ.get("LOLLERIS_READ_AGENT_AUTO_APPLY", "0") == "1"
        self.last_decision_monotonic = -DECISION_INTERVAL_SECONDS
        self.last_apply_monotonic = -APPLY_COOLDOWN_SECONDS
        self.decision_count = 0
        self.last_state = self._load_state()
        self.decision_count = int(_finite_float(self.last_state.get("decision_count"), 0.0))
        loaded_pending = self.last_state.get("pending_repair")
        self.pending_repair = loaded_pending if isinstance(loaded_pending, dict) else None

    def evaluate(
        self,
        report: Mapping[str, object],
        tuning: Mapping[str, object],
        replay_summary: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        now = time.monotonic()
        if now - self.last_decision_monotonic < DECISION_INTERVAL_SECONDS:
            cached_state = dict(self.last_state)
            # Decisions are commands, not level-triggered state. A repair may be
            # applied exactly once; subsequent frame ticks only expose the last
            # status to the UI and must not re-apply the same tuning patch.
            cached_state["apply"] = False
            cached_state["cached"] = True
            return cached_state
        self.last_decision_monotonic = now
        self.decision_count += 1

        decision = self._rollback_decision(report, tuning, replay_summary or {})
        if decision is None:
            decision = self._decide(report, tuning)
        decision["version"] = READ_AGENT_VERSION
        decision["updated_at"] = time.time()
        decision["enabled"] = self.enabled
        decision["auto_apply"] = self.auto_apply
        decision["decision_count"] = self.decision_count
        decision["cached"] = False
        decision["pending_repair"] = self.pending_repair

        if decision.get("apply") and not self.auto_apply:
            decision["suggested_changes"] = dict(decision.get("changes") or {})
            decision["apply"] = False
            decision["status"] = "advisor"
            decision["message"] = "READ Agent recommends a repair but will not change live tuning"

        is_rollback = decision.get("action") == "rollback_bad_repair"
        if (
            decision.get("apply")
            and not is_rollback
            and now - self.last_apply_monotonic < APPLY_COOLDOWN_SECONDS
        ):
            decision["apply"] = False
            decision["status"] = "cooldown"
            decision["message"] = "READ Agent is waiting before the next repair"

        if decision.get("apply"):
            self.last_apply_monotonic = now

        self.last_state = decision
        self._write_state(decision)
        self._append_history(decision)
        return dict(decision)

    def state(self) -> dict[str, object]:
        return dict(self.last_state)

    def commit_applied(
        self,
        decision: Mapping[str, object],
        before_tuning: Mapping[str, object],
        after_tuning: Mapping[str, object],
    ) -> None:
        """Persist the exact repair that was applied by the controller."""
        action = str(decision.get("action") or "")
        changes = decision.get("changes") if isinstance(decision.get("changes"), Mapping) else {}
        now = time.time()

        if action == "rollback_bad_repair":
            rollback_event = {
                "event": "rollback_applied",
                "updated_at": now,
                "restored_repair_id": str((self.pending_repair or {}).get("repair_id") or ""),
                "restored_action": str((self.pending_repair or {}).get("action") or ""),
                "restored_tuning": self._controlled_tuning(after_tuning),
                "reason": str(decision.get("reason") or "post-repair replay degraded"),
            }
            self.pending_repair = None
            self.last_state = dict(self.last_state)
            self.last_state["apply"] = False
            self.last_state["pending_repair"] = None
            self.last_state["last_rollback"] = rollback_event
            self.last_state["message"] = "READ Agent rolled back a bad repair"
            self.last_state["updated_at"] = now
            self._write_state(self.last_state)
            self._append_history(rollback_event)
            return

        repair = {
            "repair_id": f"{int(now)}-{self.decision_count}",
            "action": action,
            "applied_at": now,
            "changes": dict(changes),
            "before_tuning": self._controlled_tuning(before_tuning),
            "after_tuning": self._controlled_tuning(after_tuning),
            "baseline_report": {
                "events": int(_finite_float(decision.get("report_events"), 0.0)),
                "read_events": int(_finite_float(decision.get("report_read_events"), 0.0)),
                "lock_quality": _finite_float(decision.get("report_lock_quality"), 0.0),
                "next_action": str(decision.get("report_next_action") or ""),
            },
        }
        self.pending_repair = repair
        self.last_state = dict(self.last_state)
        self.last_state["apply"] = False
        self.last_state["pending_repair"] = repair
        self.last_state["last_repair"] = repair
        self.last_state["updated_at"] = now
        self._write_state(self.last_state)
        self._append_history({"event": "repair_applied", "updated_at": now, **repair})

    def _decide(
        self,
        report: Mapping[str, object],
        tuning: Mapping[str, object],
    ) -> dict[str, object]:
        phase = str(report.get("phase") or "collecting_trace")
        events = int(_finite_float(report.get("events"), 0.0))
        read_events = int(_finite_float(report.get("read_events"), 0.0))
        next_action = str(report.get("next_action") or "collect_more_trace")
        lock_quality = _finite_float(report.get("lock_quality"), 0.0)
        pupil_jitter = _finite_float(report.get("pupil_jitter"), 0.0)
        delta_jitter = _finite_float(report.get("delta_jitter"), 0.0)
        release_rate = _finite_float(report.get("release_rate"), 0.0)
        unlock_rate = _finite_float(report.get("unlock_rate"), 0.0)
        false_read_risk = _finite_float(report.get("false_read_risk"), 0.0)
        hold_mean = _finite_float(report.get("hold_mean"), 0.0)

        baseline = self._baseline_repairs(tuning)
        if baseline:
            return self._decision(
                action="repair_baseline",
                status="repair",
                message="READ Agent restored hard-lock baseline",
                reason="READ must keep natural motion off and lock strength high",
                changes=baseline,
                report=report,
            )

        if phase != "replay_ready" or events < MIN_EVENTS_TO_REPAIR:
            return self._decision(
                action="observe",
                status="collecting",
                message="READ Agent is collecting enough RIT history",
                reason=f"Need at least {MIN_EVENTS_TO_REPAIR} replay events",
                changes={},
                report=report,
            )

        if read_events < 10 or next_action == "wait_for_reading":
            return self._decision(
                action="wait_for_reading",
                status="observe",
                message="READ Agent is waiting for real reading evidence",
                reason="Replay currently contains mostly LIVE/no-face states",
                changes={},
                report=report,
            )

        if (
            next_action == "tighten_pupil_anchor"
            or pupil_jitter > 0.018
            or delta_jitter > 0.020
        ):
            return self._decision(
                action="tighten_pupil_anchor",
                status="repair",
                message="READ Agent tightened the pupil anchor",
                reason="Replay detected pupil jitter above the hard-lock target",
                changes=self._tighten_anchor(tuning),
                report=report,
            )

        if (
            next_action == "extend_read_phase_memory"
            or unlock_rate > 0.085
            or release_rate > 0.105
        ):
            return self._decision(
                action="extend_read_phase_memory",
                status="repair",
                message="READ Agent softened premature READ release",
                reason="Replay shows READ lock dropping too often",
                changes=self._extend_phase_memory(tuning),
                report=report,
            )

        if next_action == "tighten_glance_veto" or false_read_risk > 0.34:
            return self._decision(
                action="tighten_glance_veto",
                status="repair",
                message="READ Agent reduced side-glance contamination",
                reason="Replay sees glance-like motion inside READ",
                changes=self._tighten_glance_veto(tuning),
                report=report,
            )

        if next_action == "raise_lock_floor" or hold_mean < 0.90:
            return self._decision(
                action="raise_lock_floor",
                status="repair",
                message="READ Agent raised the READ lock floor",
                reason="READ is detected but hold strength is not saturated",
                changes=self._raise_lock_floor(tuning),
                report=report,
            )

        if lock_quality >= 0.86:
            return self._decision(
                action="healthy",
                status="ok",
                message="READ Agent sees a healthy lock",
                reason="Replay quality is high enough; no repair needed",
                changes={},
                report=report,
            )

        return self._decision(
            action="stabilize",
            status="repair",
            message="READ Agent applied conservative stabilization",
            reason="Replay quality is usable but below the healthy zone",
            changes=self._conservative_stabilize(tuning),
            report=report,
        )

    def _rollback_decision(
        self,
        report: Mapping[str, object],
        tuning: Mapping[str, object],
        replay_summary: Mapping[str, object],
    ) -> dict[str, object] | None:
        pending = self.pending_repair
        if not isinstance(pending, dict):
            return None

        applied_at = _finite_float(pending.get("applied_at"), 0.0)
        if applied_at <= 0.0 or time.time() - applied_at < ROLLBACK_EVALUATION_SECONDS:
            return None

        changes = self._rollback_changes(tuning, pending)
        if not changes:
            self.pending_repair = None
            self.last_state = dict(self.last_state)
            self.last_state["pending_repair"] = None
            self.last_state["updated_at"] = time.time()
            self._write_state(self.last_state)
            self._append_history(
                {
                    "event": "rollback_skipped",
                    "updated_at": time.time(),
                    "reason": "before tuning already restored",
                    "repair_id": str(pending.get("repair_id") or ""),
                }
            )
            return None

        last_repair = (
            replay_summary.get("last_repair")
            if isinstance(replay_summary.get("last_repair"), Mapping)
            else {}
        )
        after_events = int(_finite_float(last_repair.get("after_events"), 0.0))
        replay_wants_rollback = bool(last_repair.get("rollback_recommended")) and (
            after_events >= ROLLBACK_MIN_AFTER_EVENTS
        )

        baseline_report = pending.get("baseline_report")
        baseline_quality = (
            _finite_float(baseline_report.get("lock_quality"), 0.0)
            if isinstance(baseline_report, Mapping)
            else 0.0
        )
        current_quality = _finite_float(report.get("lock_quality"), 0.0)
        current_read_events = int(_finite_float(report.get("read_events"), 0.0))
        live_degraded = (
            baseline_quality > 0.0
            and current_read_events >= 10
            and current_quality <= baseline_quality - max(0.12, ROLLBACK_QUALITY_DROP)
        )

        if not replay_wants_rollback and not live_degraded:
            return None

        reason = str(last_repair.get("reason") or "live READ quality degraded after repair")
        return self._decision(
            action="rollback_bad_repair",
            status="repair",
            message="READ Agent rolled back a bad repair",
            reason=reason,
            changes=changes,
            report=report,
        )

    def _rollback_changes(
        self,
        tuning: Mapping[str, object],
        pending: Mapping[str, object],
    ) -> dict[str, float]:
        before = pending.get("before_tuning")
        if not isinstance(before, Mapping):
            return {}
        proposed = {
            key: _finite_float(before.get(key), _finite_float(tuning.get(key), 0.0))
            for key in CONTROLLED_TUNING_KEYS
            if key in before
        }
        return self._small_changes(tuning, proposed)

    def _baseline_repairs(self, tuning: Mapping[str, object]) -> dict[str, float]:
        changes: dict[str, float] = {}
        if _finite_float(tuning.get("reading_stabilizer"), 1.0) < 0.98:
            changes["reading_stabilizer"] = 1.0
        if _finite_float(tuning.get("natural_motion"), 0.0) > 0.001:
            changes["natural_motion"] = 0.0
        if _finite_float(tuning.get("smoothing"), 0.84) < 0.84:
            changes["smoothing"] = 0.84
        if _finite_float(tuning.get("strength"), 1.0) < 0.96:
            changes["strength"] = 1.0
        if _finite_float(tuning.get("strength"), 1.0) > 1.0:
            changes["strength"] = 1.0
        if _finite_float(tuning.get("read_lock_floor"), 0.985) < 0.985:
            changes["read_lock_floor"] = 0.992
        if _finite_float(tuning.get("read_release_patience"), 1.0) < 0.90:
            changes["read_release_patience"] = 1.0
        if _finite_float(tuning.get("read_anchor_rigidity"), 1.08) < 1.02:
            changes["read_anchor_rigidity"] = 1.08
        if _finite_float(tuning.get("read_glance_veto"), 1.0) < 0.90:
            changes["read_glance_veto"] = 1.0
        if _finite_float(tuning.get("read_retarget_guard"), 1.08) < 1.02:
            changes["read_retarget_guard"] = 1.08
        return self._small_changes(tuning, changes)

    def _tighten_anchor(self, tuning: Mapping[str, object]) -> dict[str, float]:
        current_smoothing = _finite_float(tuning.get("smoothing"), 0.84)
        current_rigidity = _finite_float(tuning.get("read_anchor_rigidity"), 1.0)
        current_guard = _finite_float(tuning.get("read_retarget_guard"), 1.0)
        return self._small_changes(
            tuning,
            {
                "reading_stabilizer": 1.0,
                "natural_motion": 0.0,
                "smoothing": min(0.98, current_smoothing + 0.04),
                "read_anchor_rigidity": min(1.22, max(current_rigidity, 1.08) + 0.04),
                "read_retarget_guard": min(1.24, max(current_guard, 1.08) + 0.04),
            },
        )

    def _extend_phase_memory(self, tuning: Mapping[str, object]) -> dict[str, float]:
        current_smoothing = _finite_float(tuning.get("smoothing"), 0.84)
        current_patience = _finite_float(tuning.get("read_release_patience"), 1.0)
        return self._small_changes(
            tuning,
            {
                "reading_stabilizer": 1.0,
                "smoothing": max(current_smoothing, min(0.96, current_smoothing + 0.03)),
                "natural_motion": 0.0,
                "read_release_patience": min(1.72, current_patience + 0.14),
            },
        )

    def _tighten_glance_veto(self, tuning: Mapping[str, object]) -> dict[str, float]:
        current_smoothing = _finite_float(tuning.get("smoothing"), 0.84)
        current_veto = _finite_float(tuning.get("read_glance_veto"), 1.0)
        changes = {
            "reading_stabilizer": 1.0,
            "natural_motion": 0.0,
            "smoothing": max(current_smoothing, min(0.95, current_smoothing + 0.02)),
            "read_glance_veto": min(1.62, current_veto + 0.12),
        }
        return self._small_changes(tuning, changes)

    def _raise_lock_floor(self, tuning: Mapping[str, object]) -> dict[str, float]:
        current_smoothing = _finite_float(tuning.get("smoothing"), 0.84)
        current_floor = _finite_float(tuning.get("read_lock_floor"), 0.96)
        return self._small_changes(
            tuning,
            {
                "reading_stabilizer": 1.0,
                "smoothing": max(0.88, current_smoothing),
                "natural_motion": 0.0,
                "read_lock_floor": min(0.992, current_floor + 0.014),
            },
        )

    def _conservative_stabilize(self, tuning: Mapping[str, object]) -> dict[str, float]:
        current_smoothing = _finite_float(tuning.get("smoothing"), 0.84)
        current_rigidity = _finite_float(tuning.get("read_anchor_rigidity"), 0.85)
        current_patience = _finite_float(tuning.get("read_release_patience"), 1.0)
        return self._small_changes(
            tuning,
            {
                "reading_stabilizer": 1.0,
                "smoothing": max(current_smoothing, min(0.94, max(0.88, current_smoothing + 0.015))),
                "natural_motion": 0.0,
                "read_anchor_rigidity": min(1.18, max(current_rigidity, 1.08) + 0.02),
                "read_release_patience": min(1.38, current_patience + 0.06),
            },
        )

    def _small_changes(
        self,
        tuning: Mapping[str, object],
        proposed: Mapping[str, float],
    ) -> dict[str, float]:
        changes: dict[str, float] = {}
        limits = {
            "strength": (0.0, 1.5),
            "smoothing": (0.0, 1.0),
            "reading_stabilizer": (0.0, 1.0),
            "natural_motion": (0.0, 1.0),
            "read_target_y": (-0.16, 0.16),
            "read_lock_floor": (0.88, 0.995),
            "read_release_patience": (0.55, 1.85),
            "read_anchor_rigidity": (0.60, 1.60),
            "read_glance_veto": (0.65, 1.70),
            "read_retarget_guard": (0.70, 1.60),
        }
        for key, value in proposed.items():
            low, high = limits.get(key, (-1e9, 1e9))
            current = _finite_float(tuning.get(key), 0.0)
            target = _clip(float(value), low, high)
            if abs(target - current) >= 0.002:
                changes[key] = round(target, 5)
        return changes

    def _decision(
        self,
        *,
        action: str,
        status: str,
        message: str,
        reason: str,
        changes: Mapping[str, float],
        report: Mapping[str, object],
    ) -> dict[str, object]:
        should_apply = bool(changes)
        if status == "repair" and not should_apply:
            status = "observe"
            message = "READ Agent is already at the safe tuning limit"
        return {
            "action": action,
            "status": status,
            "message": message,
            "reason": reason,
            "apply": should_apply,
            "changes": dict(changes),
            "report_events": int(_finite_float(report.get("events"), 0.0)),
            "report_read_events": int(_finite_float(report.get("read_events"), 0.0)),
            "report_next_action": str(report.get("next_action") or "collect_more_trace"),
            "report_lock_quality": round(_finite_float(report.get("lock_quality"), 0.0), 5),
            "state_path": str(self.state_path),
            "history_path": str(self.history_path),
        }

    def _controlled_tuning(self, tuning: Mapping[str, object]) -> dict[str, float]:
        return {
            key: round(_finite_float(tuning.get(key), 0.0), 5)
            for key in CONTROLLED_TUNING_KEYS
            if key in tuning
        }

    def _load_state(self) -> dict[str, object]:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass
        return {
            "version": READ_AGENT_VERSION,
            "updated_at": 0.0,
            "enabled": True,
            "decision_count": 0,
            "action": "startup",
            "status": "starting",
            "message": "READ Agent is starting",
            "reason": "Waiting for RIT Replay",
            "apply": False,
            "changes": {},
            "state_path": str(self.state_path),
            "history_path": str(self.history_path),
        }

    def _write_state(self, state: Mapping[str, object]) -> None:
        tmp_path = self.state_path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_path.replace(self.state_path)
        except OSError as exc:
            self.logger.log(f"Could not write READ agent state: {exc}")

    def _append_history(self, decision: Mapping[str, object]) -> None:
        try:
            if self.history_path.exists() and self.history_path.stat().st_size > MAX_HISTORY_BYTES:
                rotated = self.history_path.with_suffix(".jsonl.1")
                if rotated.exists():
                    rotated.unlink()
                self.history_path.replace(rotated)
            with self.history_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(decision, ensure_ascii=False, separators=(",", ":")))
                f.write("\n")
        except OSError as exc:
            self.logger.log(f"Could not write READ agent decision: {exc}")
