"""Local RIT telemetry and replay analysis.

RIT Trace Lab is intentionally small and offline-only. It records short gaze
state events, replays the recent window, and produces a compact quality report
that the UI and future AI supervisor can use without guessing.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from pathlib import Path
from typing import Mapping

from utils.logger import Logger


TRACE_VERSION = 1
TRACE_INTERVAL_SECONDS = 0.10
ANALYSIS_INTERVAL_SECONDS = 2.0
LOG_INTERVAL_SECONDS = 12.0
RECENT_WINDOW_SECONDS = 24.0
MAX_TRACE_BYTES = 6 * 1024 * 1024
MAX_RECENT_EVENTS = 720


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


def _sanitize_mapping(values: Mapping[str, object], limit: int = 32) -> dict[str, float]:
    clean: dict[str, float] = {}
    for index, (key, value) in enumerate(values.items()):
        if index >= limit:
            break
        clean[str(key)] = round(_finite_float(value), 7)
    return clean


def _sanitize_context(values: Mapping[str, object]) -> dict[str, object]:
    clean: dict[str, object] = {}
    for key in ("front_app", "window_title", "label", "permission_state", "error"):
        value = values.get(key)
        if value is None:
            continue
        clean[key] = str(value)[:180]
    clean["confidence"] = round(_clip(_finite_float(values.get("confidence")), 0.0, 1.0), 4)
    clean["updated_at"] = round(_finite_float(values.get("updated_at")), 6)
    return clean


class RITTraceLab:
    """Write RIT events and analyze recent behavior as a local replay lab."""

    def __init__(
        self,
        support_dir: str | Path | None = None,
        logger: Logger | None = None,
    ):
        self.logger = logger or Logger("RITTraceLab")
        self.support_dir = Path(support_dir) if support_dir else _default_support_dir()
        self.support_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.support_dir / "rit_trace.jsonl"
        self.report_path = self.support_dir / "rit_replay_report.json"
        self.recent: deque[dict[str, object]] = deque(maxlen=MAX_RECENT_EVENTS)
        self.last_trace_monotonic = -TRACE_INTERVAL_SECONDS
        self.last_analysis_monotonic = -ANALYSIS_INTERVAL_SECONDS
        self.last_log_monotonic = -LOG_INTERVAL_SECONDS
        self.last_report = self._load_report()

    def record(self, event: Mapping[str, object]) -> dict[str, object]:
        now = time.monotonic()
        if now - self.last_trace_monotonic < TRACE_INTERVAL_SECONDS:
            return self.last_report
        self.last_trace_monotonic = now

        normalized = self._normalize_event(event)
        self.recent.append(normalized)
        self._append_event(normalized)

        if now - self.last_analysis_monotonic >= ANALYSIS_INTERVAL_SECONDS:
            self.last_analysis_monotonic = now
            self.last_report = self._analyze_recent()
            self._write_report(self.last_report)
            if (
                int(self.last_report.get("events", 0) or 0) >= 8
                and now - self.last_log_monotonic >= LOG_INTERVAL_SECONDS
            ):
                self.last_log_monotonic = now
                self.logger.log(
                    "RIT Replay Lab: "
                    f"lock={float(self.last_report.get('lock_quality', 0.0)) * 100:.0f}% "
                    f"jitter={float(self.last_report.get('pupil_jitter', 0.0)):.4f} "
                    f"risk={float(self.last_report.get('false_read_risk', 0.0)) * 100:.0f}% "
                    f"events={int(self.last_report.get('events', 0) or 0)}"
                )
        return self.last_report

    def state(self) -> dict[str, object]:
        report = dict(self.last_report)
        report["trace_path"] = str(self.trace_path)
        report["report_path"] = str(self.report_path)
        return report

    def _normalize_event(self, event: Mapping[str, object]) -> dict[str, object]:
        features = event.get("features")
        screen_context = event.get("screen_context")
        tuning = event.get("tuning")
        pupil = event.get("pupil")
        deltas = event.get("pupil_delta")

        normalized: dict[str, object] = {
            "version": TRACE_VERSION,
            "time": round(_finite_float(event.get("time"), time.time()), 6),
            "reading_active": bool(event.get("reading_active")),
            "reading_score": round(_clip(_finite_float(event.get("reading_score")), 0.0, 1.0), 5),
            "hold_strength": round(_clip(_finite_float(event.get("hold_strength")), 0.0, 1.0), 5),
            "release": round(_clip(_finite_float(event.get("release")), 0.0, 1.0), 5),
            "personal_probability": round(
                _clip(_finite_float(event.get("personal_probability"), -1.0), -1.0, 1.0),
                5,
            ),
            "motion_guard": bool(event.get("motion_guard")),
            "manual_aim": bool(event.get("manual_aim")),
            "correction_alpha": round(_clip(_finite_float(event.get("correction_alpha"), 1.0), 0.0, 1.0), 5),
            "applied": bool(event.get("applied")),
            "reason": str(event.get("reason") or ""),
        }
        if isinstance(features, Mapping):
            normalized["features"] = _sanitize_mapping(features, limit=40)
        else:
            normalized["features"] = {}
        if isinstance(screen_context, Mapping):
            normalized["screen_context"] = _sanitize_context(screen_context)
        else:
            normalized["screen_context"] = {}
        if isinstance(tuning, Mapping):
            normalized["tuning"] = _sanitize_mapping(tuning, limit=12)
        else:
            normalized["tuning"] = {}
        if isinstance(pupil, Mapping):
            normalized["pupil"] = _sanitize_mapping(pupil, limit=12)
        else:
            normalized["pupil"] = {}
        if isinstance(deltas, Mapping):
            normalized["pupil_delta"] = _sanitize_mapping(deltas, limit=12)
        else:
            normalized["pupil_delta"] = {}
        return normalized

    def _append_event(self, event: Mapping[str, object]) -> None:
        try:
            if self.trace_path.exists() and self.trace_path.stat().st_size > MAX_TRACE_BYTES:
                rotated = self.trace_path.with_suffix(".jsonl.1")
                if rotated.exists():
                    rotated.unlink()
                self.trace_path.replace(rotated)
            with self.trace_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")))
                f.write("\n")
        except OSError as exc:
            self.logger.log(f"Could not write RIT trace: {exc}")

    def _events_in_window(self) -> list[dict[str, object]]:
        if not self.recent:
            return []
        latest_time = _finite_float(self.recent[-1].get("time"), time.time())
        cutoff = latest_time - RECENT_WINDOW_SECONDS
        return [
            event
            for event in self.recent
            if _finite_float(event.get("time"), latest_time) >= cutoff
        ]

    def _analyze_recent(self) -> dict[str, object]:
        events = self._events_in_window()
        total = len(events)
        if total < 8:
            return self._empty_report(total, "collecting_trace")

        active_events = [
            event
            for event in events
            if bool(event.get("reading_active")) or _finite_float(event.get("hold_strength")) > 0.20
        ]
        active_count = len(active_events)
        read_ratio = active_count / max(total, 1)
        score_mean = self._mean(event.get("reading_score") for event in events)
        hold_mean = self._mean(event.get("hold_strength") for event in active_events)
        release_rate = self._mean(1.0 if _finite_float(event.get("release")) > 0.42 else 0.0 for event in events)
        guard_rate = self._mean(1.0 if bool(event.get("motion_guard")) else 0.0 for event in events)
        applied_ratio = self._mean(1.0 if bool(event.get("applied")) else 0.0 for event in active_events)
        pupil_jitter = self._pupil_jitter(active_events)
        delta_jitter = self._delta_jitter(active_events)
        false_read_risk = self._false_read_risk(active_events)
        unlock_rate = self._unlock_rate(events)
        context_summary = self._screen_context_summary(events)

        low_hold_penalty = max(0.0, 0.92 - hold_mean) * 0.42 if active_count else 0.08
        quality = 1.0
        quality -= min(pupil_jitter * 16.0, 0.50)
        quality -= min(delta_jitter * 11.0, 0.32)
        quality -= release_rate * 0.36
        quality -= unlock_rate * 0.42
        quality -= guard_rate * 0.14
        quality -= false_read_risk * 0.30
        quality -= low_hold_penalty
        lock_quality = _clip(quality, 0.0, 1.0)

        recommendation, next_action = self._recommend(
            total=total,
            active_count=active_count,
            lock_quality=lock_quality,
            pupil_jitter=pupil_jitter,
            delta_jitter=delta_jitter,
            false_read_risk=false_read_risk,
            release_rate=release_rate,
            unlock_rate=unlock_rate,
            hold_mean=hold_mean,
            read_ratio=read_ratio,
        )

        return {
            "version": TRACE_VERSION,
            "updated_at": time.time(),
            "phase": "replay_ready",
            "events": total,
            "read_events": active_count,
            "read_ratio": round(read_ratio, 5),
            "reading_score_mean": round(score_mean, 5),
            "hold_mean": round(hold_mean, 5),
            "pupil_jitter": round(pupil_jitter, 7),
            "delta_jitter": round(delta_jitter, 7),
            "release_rate": round(release_rate, 5),
            "unlock_rate": round(unlock_rate, 5),
            "motion_guard_rate": round(guard_rate, 5),
            "applied_ratio": round(applied_ratio, 5),
            "false_read_risk": round(false_read_risk, 5),
            "lock_quality": round(lock_quality, 5),
            "screen_context_label": context_summary["label"],
            "screen_context_confidence": context_summary["confidence"],
            "screen_context_samples": context_summary["samples"],
            "reading_context_ratio": context_summary["reading_context_ratio"],
            "context_permission_state": context_summary["permission_state"],
            "recommendation": recommendation,
            "next_action": next_action,
            "policy": {
                "reading_stabilizer": 1.0,
                "natural_motion": 0.0,
                "prefer_hard_lock": True,
                "replay_window_seconds": RECENT_WINDOW_SECONDS,
            },
        }

    def _recommend(
        self,
        *,
        total: int,
        active_count: int,
        lock_quality: float,
        pupil_jitter: float,
        delta_jitter: float,
        false_read_risk: float,
        release_rate: float,
        unlock_rate: float,
        hold_mean: float,
        read_ratio: float,
    ) -> tuple[str, str]:
        if total < 60:
            return (
                "Collecting a longer RIT trace before changing policy.",
                "collect_more_trace",
            )
        if active_count < 10:
            return (
                "RIT sees mostly LIVE state; wait for real reading before optimizing lock.",
                "wait_for_reading",
            )
        if pupil_jitter > 0.018 or delta_jitter > 0.020:
            return (
                "Pupil jitter is above the hard-lock target; keep READ life motion disabled and preserve anchor longer.",
                "tighten_pupil_anchor",
            )
        if unlock_rate > 0.085 or release_rate > 0.105:
            return (
                "READ lock is releasing too often; replay suggests longer phase memory and softer release gates.",
                "extend_read_phase_memory",
            )
        if false_read_risk > 0.34 and read_ratio > 0.35:
            return (
                "Replay sees side/glance patterns inside READ; tighten the glance veto before retraining.",
                "tighten_glance_veto",
            )
        if hold_mean < 0.90:
            return (
                "READ is detected, but hold is not saturated; raise the lock floor before training more data.",
                "raise_lock_floor",
            )
        if lock_quality >= 0.86:
            return (
                "RIT lock is healthy; keep collecting passive samples and prepare screen-aware context next.",
                "collect_passive_context",
            )
        return (
            "RIT is usable but not stable enough; keep replay tracing and avoid aggressive self-training.",
            "observe_before_retrain",
        )

    def _empty_report(self, total: int, phase: str) -> dict[str, object]:
        return {
            "version": TRACE_VERSION,
            "updated_at": time.time(),
            "phase": phase,
            "events": total,
            "read_events": 0,
            "read_ratio": 0.0,
            "reading_score_mean": 0.0,
            "hold_mean": 0.0,
            "pupil_jitter": 0.0,
            "delta_jitter": 0.0,
            "release_rate": 0.0,
            "unlock_rate": 0.0,
            "motion_guard_rate": 0.0,
            "applied_ratio": 0.0,
            "false_read_risk": 0.0,
            "lock_quality": 0.0,
            "screen_context_label": "unknown",
            "screen_context_confidence": 0.0,
            "screen_context_samples": 0,
            "reading_context_ratio": 0.0,
            "context_permission_state": "unknown",
            "recommendation": "Collecting initial RIT trace.",
            "next_action": "collect_more_trace",
            "policy": {
                "reading_stabilizer": 1.0,
                "natural_motion": 0.0,
                "prefer_hard_lock": True,
                "replay_window_seconds": RECENT_WINDOW_SECONDS,
            },
        }

    def _pupil_jitter(self, events: list[Mapping[str, object]]) -> float:
        points: list[tuple[float, float]] = []
        for event in events:
            pupil = event.get("pupil")
            if not isinstance(pupil, Mapping):
                continue
            points.append((
                _finite_float(pupil.get("avg_x")),
                _finite_float(pupil.get("avg_y")),
            ))
        return self._mean_step(points)

    def _delta_jitter(self, events: list[Mapping[str, object]]) -> float:
        points: list[tuple[float, float]] = []
        for event in events:
            delta = event.get("pupil_delta")
            if not isinstance(delta, Mapping):
                continue
            points.append((
                _finite_float(delta.get("avg_x")),
                _finite_float(delta.get("avg_y")),
            ))
        return self._mean_step(points)

    def _false_read_risk(self, events: list[Mapping[str, object]]) -> float:
        if not events:
            return 0.0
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

    def _screen_context_summary(self, events: list[Mapping[str, object]]) -> dict[str, object]:
        contexts: list[Mapping[str, object]] = []
        for event in events:
            context = event.get("screen_context")
            if isinstance(context, Mapping) and context:
                contexts.append(context)
        if not contexts:
            return {
                "label": "unknown",
                "confidence": 0.0,
                "samples": 0,
                "reading_context_ratio": 0.0,
                "permission_state": "unknown",
            }

        labels: dict[str, int] = {}
        permission_states: dict[str, int] = {}
        confidences: list[float] = []
        reading_context_count = 0
        for context in contexts:
            label = str(context.get("label") or "unknown")
            labels[label] = labels.get(label, 0) + 1
            permission = str(context.get("permission_state") or "unknown")
            permission_states[permission] = permission_states.get(permission, 0) + 1
            confidences.append(_clip(_finite_float(context.get("confidence")), 0.0, 1.0))
            if label == "reading_context":
                reading_context_count += 1

        label = max(labels, key=labels.get)
        permission_state = max(permission_states, key=permission_states.get)
        return {
            "label": label,
            "confidence": round(self._mean(confidences), 4),
            "samples": len(contexts),
            "reading_context_ratio": round(reading_context_count / max(len(contexts), 1), 5),
            "permission_state": permission_state,
        }

    def _load_report(self) -> dict[str, object]:
        try:
            data = json.loads(self.report_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else self._empty_report(0, "collecting_trace")
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return self._empty_report(0, "collecting_trace")

    def _write_report(self, report: Mapping[str, object]) -> None:
        tmp_path = self.report_path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_path.replace(self.report_path)
        except OSError as exc:
            self.logger.log(f"Could not write RIT replay report: {exc}")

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
