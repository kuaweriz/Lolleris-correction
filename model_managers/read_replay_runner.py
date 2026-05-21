"""Offline replay runner for READ-agent quality checks.

The runner replays the local RIT trace file without touching the camera. It
computes recent/previous quality and measures whether the last automatic repair
actually improved the READ lock. The READ agent can then rollback bad repairs.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Mapping

from utils.logger import Logger


REPLAY_VERSION = 1
RUN_INTERVAL_SECONDS = 5.0
WINDOW_SECONDS = 24.0
MAX_TRACE_LINES = 1400
ROLLBACK_QUALITY_DROP = 0.085
ROLLBACK_MIN_AFTER_EVENTS = 18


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


class ReadReplayRunner:
    """Replay RIT traces and write a compact self-test summary."""

    def __init__(self, support_dir: str | Path | None = None, logger: Logger | None = None):
        self.logger = logger or Logger("ReadReplayRunner")
        self.support_dir = Path(support_dir) if support_dir else _default_support_dir()
        self.support_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.support_dir / "rit_trace.jsonl"
        self.agent_state_path = self.support_dir / "read_agent_state.json"
        self.summary_path = self.support_dir / "read_replay_summary.json"
        self.last_run_monotonic = -RUN_INTERVAL_SECONDS
        self.last_summary = self._load_summary()

    def run_if_needed(self, force: bool = False) -> dict[str, object]:
        now = time.monotonic()
        if not force and now - self.last_run_monotonic < RUN_INTERVAL_SECONDS:
            return dict(self.last_summary)
        self.last_run_monotonic = now

        events = self._load_trace_events()
        summary = self._summarize(events)
        self.last_summary = summary
        self._write_summary(summary)
        return dict(summary)

    def state(self) -> dict[str, object]:
        return dict(self.last_summary)

    def _summarize(self, events: list[dict[str, object]]) -> dict[str, object]:
        if not events:
            return self._empty_summary("no_trace")

        latest_time = _finite_float(events[-1].get("time"), time.time())
        recent = [
            event
            for event in events
            if _finite_float(event.get("time"), latest_time) >= latest_time - WINDOW_SECONDS
        ]
        previous = [
            event
            for event in events
            if latest_time - WINDOW_SECONDS * 2
            <= _finite_float(event.get("time"), latest_time)
            < latest_time - WINDOW_SECONDS
        ]
        recent_metrics = self._metrics(recent)
        previous_metrics = self._metrics(previous)
        trend = recent_metrics["quality"] - previous_metrics["quality"] if previous else 0.0
        last_repair = self._last_repair_summary(events)

        return {
            "version": REPLAY_VERSION,
            "updated_at": time.time(),
            "phase": "ready",
            "trace_events": len(events),
            "recent_events": len(recent),
            "previous_events": len(previous),
            "recent_quality": round(recent_metrics["quality"], 5),
            "previous_quality": round(previous_metrics["quality"], 5),
            "quality_trend": round(trend, 5),
            "recent_read_events": recent_metrics["read_events"],
            "recent_pupil_jitter": round(recent_metrics["pupil_jitter"], 7),
            "recent_false_read_risk": round(recent_metrics["false_read_risk"], 5),
            "last_repair": last_repair,
            "rollback_recommended": bool(last_repair.get("rollback_recommended")),
            "summary_path": str(self.summary_path),
            "trace_path": str(self.trace_path),
        }

    def _last_repair_summary(self, events: list[dict[str, object]]) -> dict[str, object]:
        state = self._load_agent_state()
        pending = state.get("pending_repair") if isinstance(state.get("pending_repair"), dict) else {}
        if not pending:
            return {
                "has_pending": False,
                "rollback_recommended": False,
                "reason": "no pending repair",
            }

        applied_at = _finite_float(pending.get("applied_at"), 0.0)
        if applied_at <= 0.0:
            return {
                "has_pending": True,
                "rollback_recommended": False,
                "reason": "pending repair has no applied timestamp",
            }

        before = [
            event
            for event in events
            if applied_at - WINDOW_SECONDS <= _finite_float(event.get("time"), 0.0) < applied_at
        ]
        after = [
            event
            for event in events
            if _finite_float(event.get("time"), 0.0) >= applied_at + 2.0
        ]
        before_metrics = self._metrics(before)
        after_metrics = self._metrics(after)
        quality_delta = after_metrics["quality"] - before_metrics["quality"]
        risk_delta = after_metrics["false_read_risk"] - before_metrics["false_read_risk"]
        enough_after = after_metrics["events"] >= ROLLBACK_MIN_AFTER_EVENTS
        rollback = enough_after and (
            quality_delta <= -ROLLBACK_QUALITY_DROP
            or risk_delta >= 0.18
            or after_metrics["pupil_jitter"] > before_metrics["pupil_jitter"] + 0.014
        )

        if not enough_after:
            reason = "waiting for post-repair trace"
        elif rollback:
            reason = "post-repair replay degraded"
        else:
            reason = "post-repair replay acceptable"

        return {
            "has_pending": True,
            "repair_id": str(pending.get("repair_id") or ""),
            "action": str(pending.get("action") or ""),
            "applied_at": applied_at,
            "before_events": before_metrics["events"],
            "after_events": after_metrics["events"],
            "before_quality": round(before_metrics["quality"], 5),
            "after_quality": round(after_metrics["quality"], 5),
            "quality_delta": round(quality_delta, 5),
            "before_false_read_risk": round(before_metrics["false_read_risk"], 5),
            "after_false_read_risk": round(after_metrics["false_read_risk"], 5),
            "rollback_recommended": bool(rollback),
            "reason": reason,
        }

    def _metrics(self, events: list[Mapping[str, object]]) -> dict[str, object]:
        if not events:
            return {
                "events": 0,
                "read_events": 0,
                "quality": 0.0,
                "pupil_jitter": 0.0,
                "delta_jitter": 0.0,
                "false_read_risk": 0.0,
            }

        active = [
            event
            for event in events
            if bool(event.get("reading_active")) or _finite_float(event.get("hold_strength")) > 0.20
        ]
        release_rate = self._mean(1.0 if _finite_float(event.get("release")) > 0.42 else 0.0 for event in events)
        guard_rate = self._mean(1.0 if bool(event.get("motion_guard")) else 0.0 for event in events)
        hold_mean = self._mean(_finite_float(event.get("hold_strength")) for event in active)
        pupil_jitter = self._mean_step(self._points(active, "pupil"))
        delta_jitter = self._mean_step(self._points(active, "pupil_delta"))
        false_read_risk = self._false_read_risk(active)
        unlock_rate = self._unlock_rate(events)

        low_hold_penalty = max(0.0, 0.92 - hold_mean) * 0.42 if active else 0.08
        quality = 1.0
        quality -= min(pupil_jitter * 16.0, 0.50)
        quality -= min(delta_jitter * 11.0, 0.32)
        quality -= release_rate * 0.36
        quality -= unlock_rate * 0.42
        quality -= guard_rate * 0.14
        quality -= false_read_risk * 0.30
        quality -= low_hold_penalty

        return {
            "events": len(events),
            "read_events": len(active),
            "quality": _clip(quality, 0.0, 1.0),
            "pupil_jitter": pupil_jitter,
            "delta_jitter": delta_jitter,
            "false_read_risk": false_read_risk,
        }

    def _points(self, events: list[Mapping[str, object]], field: str) -> list[tuple[float, float]]:
        points: list[tuple[float, float]] = []
        for event in events:
            values = event.get(field)
            if not isinstance(values, Mapping):
                continue
            points.append((_finite_float(values.get("avg_x")), _finite_float(values.get("avg_y"))))
        return points

    def _false_read_risk(self, events: list[Mapping[str, object]]) -> float:
        risks: list[float] = []
        for event in events:
            features = event.get("features")
            if not isinstance(features, Mapping):
                continue
            side_score = _finite_float(features.get("side_score"))
            center_score = _finite_float(features.get("center_score"))
            directness = max(
                _finite_float(features.get("path_direct_ratio")),
                _finite_float(features.get("recent_direct_ratio")),
                _finite_float(features.get("fresh_direct_ratio")),
            )
            bidirectional = _finite_float(features.get("bidirectional_ratio"))
            max_step = _finite_float(features.get("max_step"))
            side_risk = _clip((side_score - center_score + 0.18) / 0.72, 0.0, 1.0)
            direct_risk = _clip((directness - 0.72) / 0.26, 0.0, 1.0)
            jump_risk = _clip((max_step - 0.048) / 0.060, 0.0, 1.0)
            return_guard = _clip((0.14 - bidirectional) / 0.14, 0.0, 1.0)
            risks.append(max(side_risk * 0.66, direct_risk * return_guard, jump_risk * 0.70))
        return self._mean(risks)

    def _unlock_rate(self, events: list[Mapping[str, object]]) -> float:
        if len(events) < 2:
            return 0.0
        transitions = 0
        prev_active = bool(events[0].get("reading_active")) or _finite_float(events[0].get("hold_strength")) > 0.20
        for event in events[1:]:
            active = bool(event.get("reading_active")) or _finite_float(event.get("hold_strength")) > 0.20
            if prev_active and not active:
                transitions += 1
            prev_active = active
        return transitions / max(len(events) - 1, 1)

    def _load_trace_events(self) -> list[dict[str, object]]:
        if not self.trace_path.exists():
            return []
        try:
            lines = self.trace_path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            self.logger.log(f"Could not read RIT trace for replay: {exc}")
            return []

        events: list[dict[str, object]] = []
        for line in lines[-MAX_TRACE_LINES:]:
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                events.append(data)
        return events

    def _load_agent_state(self) -> dict[str, object]:
        try:
            data = json.loads(self.agent_state_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return {}

    def _load_summary(self) -> dict[str, object]:
        try:
            data = json.loads(self.summary_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else self._empty_summary("no_summary")
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return self._empty_summary("no_summary")

    def _write_summary(self, summary: Mapping[str, object]) -> None:
        tmp_path = self.summary_path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_path.replace(self.summary_path)
        except OSError as exc:
            self.logger.log(f"Could not write READ replay summary: {exc}")

    def _empty_summary(self, phase: str) -> dict[str, object]:
        return {
            "version": REPLAY_VERSION,
            "updated_at": time.time(),
            "phase": phase,
            "trace_events": 0,
            "recent_quality": 0.0,
            "previous_quality": 0.0,
            "quality_trend": 0.0,
            "rollback_recommended": False,
            "last_repair": {"has_pending": False, "rollback_recommended": False},
            "summary_path": str(self.summary_path),
            "trace_path": str(self.trace_path),
        }

    @staticmethod
    def _mean(values) -> float:
        numbers = [_finite_float(value) for value in values]
        if not numbers:
            return 0.0
        return sum(numbers) / len(numbers)

    @staticmethod
    def _mean_step(points: list[tuple[float, float]]) -> float:
        if len(points) < 2:
            return 0.0
        total = 0.0
        count = 0
        prev_x, prev_y = points[0]
        for x, y in points[1:]:
            total += math.hypot(x - prev_x, y - prev_y)
            count += 1
            prev_x, prev_y = x, y
        return total / max(count, 1)
