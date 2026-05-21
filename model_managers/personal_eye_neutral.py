"""Personal per-eye neutral map for READ stabilization.

The READ lock should not assume that every user's tracked pupil center is
exactly zero. This module learns a small, persistent left/right neutral offset
from clean high-confidence READ frames and exposes that neutral as the anchor
used by gaze correction.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from pathlib import Path
from typing import Mapping

import numpy as np

from utils.logger import Logger


PROFILE_VERSION = 1
MAX_RECENT_SAMPLES = 180
RECENT_WINDOW_SECONDS = 18.0
UPDATE_INTERVAL_SECONDS = 2.0
MIN_WINDOW_SAMPLES = 9
MIN_RECORD_HOLD = 0.56
MIN_RECORD_SCORE = 0.07
MIN_RECORD_ALPHA = 0.32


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


def _smoothstep(edge0: float, edge1: float, value: float) -> float:
    if edge0 == edge1:
        return 1.0 if value >= edge1 else 0.0
    t = _clip((value - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class PersonalEyeNeutralMap:
    """Learns a persistent READ neutral offset for each eye."""

    def __init__(self, support_dir: str | Path | None = None, logger: Logger | None = None):
        self.logger = logger or Logger("PersonalEyeNeutral")
        self.support_dir = Path(support_dir) if support_dir else _default_support_dir()
        self.support_dir.mkdir(parents=True, exist_ok=True)
        self.profile_path = self.support_dir / "personal_eye_neutral.json"
        self.recent: dict[str, deque[dict[str, float]]] = {
            "L": deque(maxlen=MAX_RECENT_SAMPLES),
            "R": deque(maxlen=MAX_RECENT_SAMPLES),
        }
        self.last_update_monotonic: dict[str, float] = {
            "L": -UPDATE_INTERVAL_SECONDS,
            "R": -UPDATE_INTERVAL_SECONDS,
        }
        self.profile = self._load_profile()
        self._bootstrap_from_trace_if_needed()
        if not self.profile_path.exists():
            self._save_profile()

    def state(self) -> dict[str, object]:
        eyes = self.profile.get("eyes") if isinstance(self.profile.get("eyes"), Mapping) else {}
        return {
            "version": PROFILE_VERSION,
            "profile_path": str(self.profile_path),
            "updated_at": _finite_float(self.profile.get("updated_at"), 0.0),
            "samples_seen": int(_finite_float(self.profile.get("samples_seen"), 0.0)),
            "status": str(self.profile.get("status") or "Personal neutral is collecting clean READ frames"),
            "eyes": {
                side: self._eye_state(side, eyes.get(side) if isinstance(eyes, Mapping) else {})
                for side in ("L", "R")
            },
        }

    def neutral_for(
        self,
        eye_side: str,
        fallback: tuple[float, float] = (0.0, 0.0),
    ) -> np.ndarray:
        """Return a confidence-gated neutral offset for one eye."""
        eye = self._eye_record(eye_side)
        confidence = _clip(_finite_float(eye.get("confidence"), 0.0), 0.0, 1.0)
        gate = _smoothstep(0.08, 0.56, confidence)
        # READ samples are collected while the user is scanning text, so their
        # horizontal median is not a safe anatomical neutral. A bad learned X
        # offset makes the corrected pupil drift sideways even when the user is
        # looking elsewhere. Keep horizontal READ anchoring centered until a
        # dedicated calibration flow exists; only allow a small vertical bias.
        horizontal_gate = 0.0
        vertical_gate = gate * 0.10
        fallback_y = _clip(float(fallback[1]), -0.16, 0.16)
        learned = np.asarray(
            [
                _clip(_finite_float(eye.get("x"), fallback[0]), fallback[0] - 0.035, fallback[0] + 0.035),
                _clip(_finite_float(eye.get("y"), fallback_y), fallback_y - 0.035, fallback_y + 0.035),
            ],
            dtype=np.float32,
        )
        base = np.asarray(fallback, dtype=np.float32)
        return np.asarray(
            [
                base[0] * (1.0 - horizontal_gate) + learned[0] * horizontal_gate,
                base[1] * (1.0 - vertical_gate) + learned[1] * vertical_gate,
            ],
            dtype=np.float32,
        )

    def confidence(self, eye_side: str) -> float:
        return _clip(_finite_float(self._eye_record(eye_side).get("confidence"), 0.0), 0.0, 1.0)

    def record(
        self,
        left_eye,
        right_eye,
        *,
        le_closed: bool,
        re_closed: bool,
        hold_strength: float,
        reading_score: float,
        motion_guard: bool,
        manual_aim: bool,
        correction_alpha: float,
        applied: bool,
    ) -> bool:
        """Record clean READ observations and update the persistent map if safe."""
        if (
            not applied
            or motion_guard
            or manual_aim
            or hold_strength < MIN_RECORD_HOLD
            or reading_score < MIN_RECORD_SCORE
            or correction_alpha < MIN_RECORD_ALPHA
        ):
            return False

        now_wall = time.time()
        now_mono = time.monotonic()
        updated = False
        if not le_closed:
            updated = self._record_eye("L", left_eye, now_wall, now_mono, hold_strength, reading_score) or updated
        if not re_closed:
            updated = self._record_eye("R", right_eye, now_wall, now_mono, hold_strength, reading_score) or updated
        if updated:
            self._save_profile()
        return updated

    def reset(self) -> str:
        self.profile = self._empty_profile()
        self.recent["L"].clear()
        self.recent["R"].clear()
        self._save_profile()
        return "Personal eye neutral map reset"

    def _record_eye(
        self,
        eye_side: str,
        eye_data,
        now_wall: float,
        now_mono: float,
        hold_strength: float,
        reading_score: float,
    ) -> bool:
        openness = _finite_float(getattr(eye_data, "openness", 1.0), 1.0)
        if openness < 0.24:
            return False

        raw = np.asarray(getattr(eye_data, "pupil_offset", (0.0, 0.0)), dtype=np.float32)
        if raw.shape[0] < 2 or not np.all(np.isfinite(raw[:2])):
            return False
        if abs(float(raw[0])) > 0.32 or abs(float(raw[1])) > 0.26:
            return False

        self.recent[eye_side].append(
            {
                "time": now_wall,
                "x": float(raw[0]),
                "y": float(raw[1]),
                "openness": openness,
                "hold": _clip(hold_strength, 0.0, 1.0),
                "score": _clip(reading_score, 0.0, 1.0),
            }
        )
        eye = self._eye_record(eye_side)
        eye["samples"] = int(_finite_float(eye.get("samples"), 0.0)) + 1
        self.profile["samples_seen"] = int(_finite_float(self.profile.get("samples_seen"), 0.0)) + 1
        if now_mono - self.last_update_monotonic[eye_side] < UPDATE_INTERVAL_SECONDS:
            return False
        self.last_update_monotonic[eye_side] = now_mono
        return self._update_eye_from_recent(eye_side, now_wall)

    def _update_eye_from_recent(self, eye_side: str, now_wall: float) -> bool:
        samples = [
            sample
            for sample in self.recent[eye_side]
            if now_wall - _finite_float(sample.get("time"), now_wall) <= RECENT_WINDOW_SECONDS
        ]
        if len(samples) < MIN_WINDOW_SAMPLES:
            self._set_status(f"Eye {eye_side}: collecting stable neutral samples")
            return False

        points = np.asarray([[sample["x"], sample["y"]] for sample in samples], dtype=np.float32)
        median = np.median(points, axis=0)
        deviation = np.abs(points - median)
        central = np.logical_and(deviation[:, 0] <= 0.105, deviation[:, 1] <= 0.085)
        min_central = max(MIN_WINDOW_SAMPLES, int(len(points) * 0.34))
        if int(np.sum(central)) >= min_central:
            points = points[central]
            samples = [sample for sample, keep in zip(samples, central) if bool(keep)]
            median = np.median(points, axis=0)
        p20 = np.percentile(points, 20, axis=0)
        p80 = np.percentile(points, 80, axis=0)
        spread = p80 - p20

        x_spread = float(spread[0])
        y_spread = float(spread[1])
        if x_spread > 0.185 or y_spread > 0.145:
            self._set_status(
                f"Eye {eye_side}: waiting for steadier READ frames "
                f"(spread {x_spread:.3f}/{y_spread:.3f})"
            )
            return False

        mean_hold = float(np.mean([sample["hold"] for sample in samples]))
        mean_score = float(np.mean([sample["score"] for sample in samples]))
        openness = float(np.mean([sample["openness"] for sample in samples]))
        stability = (1.0 - x_spread / 0.170) * (1.0 - y_spread / 0.135)
        quality = _clip(stability * mean_hold * (0.55 + 0.45 * mean_score) * _smoothstep(0.30, 0.48, openness), 0.0, 1.0)
        if quality < 0.08:
            self._set_status(f"Eye {eye_side}: neutral candidate rejected as too noisy")
            return False

        eye = self._eye_record(eye_side)
        confidence = _clip(_finite_float(eye.get("confidence"), 0.0), 0.0, 1.0)
        if confidence < 0.18:
            alpha = 0.26
        else:
            alpha = 0.035 + 0.105 * quality

        old = np.asarray(
            [
                _finite_float(eye.get("x"), float(median[0])),
                _finite_float(eye.get("y"), float(median[1])),
            ],
            dtype=np.float32,
        )
        updated = old * (1.0 - alpha) + median * alpha
        eye["x"] = round(_clip(float(updated[0]), -0.18, 0.18), 6)
        eye["y"] = round(_clip(float(updated[1]), -0.16, 0.16), 6)
        eye["confidence"] = round(_clip(confidence + 0.035 + quality * 0.070, 0.0, 0.98), 5)
        eye["windows"] = int(_finite_float(eye.get("windows"), 0.0)) + 1
        eye["dispersion_x"] = round(x_spread, 6)
        eye["dispersion_y"] = round(y_spread, 6)
        eye["updated_at"] = now_wall

        self.profile["updated_at"] = now_wall
        self._set_status(
            f"Eye {eye_side}: neutral {eye['x']:+.3f}/{eye['y']:+.3f}, "
            f"confidence {float(eye['confidence']) * 100:.0f}%"
        )
        return True

    def _eye_record(self, eye_side: str) -> dict[str, object]:
        eyes = self.profile.setdefault("eyes", {})
        if not isinstance(eyes, dict):
            eyes = {}
            self.profile["eyes"] = eyes
        eye = eyes.setdefault(eye_side, {})
        if not isinstance(eye, dict):
            eye = {}
            eyes[eye_side] = eye
        return eye

    def _eye_state(self, eye_side: str, eye: object) -> dict[str, object]:
        data = eye if isinstance(eye, Mapping) else {}
        confidence = _clip(_finite_float(data.get("confidence"), 0.0), 0.0, 1.0)
        return {
            "x": round(_clip(_finite_float(data.get("x"), 0.0), -0.18, 0.18), 6),
            "y": round(_clip(_finite_float(data.get("y"), 0.0), -0.16, 0.16), 6),
            "confidence": round(confidence, 5),
            "active": confidence >= 0.12,
            "samples": int(_finite_float(data.get("samples"), 0.0)),
            "windows": int(_finite_float(data.get("windows"), 0.0)),
            "dispersion_x": round(_finite_float(data.get("dispersion_x"), 0.0), 6),
            "dispersion_y": round(_finite_float(data.get("dispersion_y"), 0.0), 6),
            "updated_at": _finite_float(data.get("updated_at"), 0.0),
        }

    def _set_status(self, status: str) -> None:
        self.profile["status"] = status

    def _bootstrap_from_trace_if_needed(self) -> None:
        eyes = self.profile.get("eyes") if isinstance(self.profile.get("eyes"), Mapping) else {}
        if isinstance(eyes, Mapping):
            if any(_finite_float((eyes.get(side) or {}).get("confidence"), 0.0) >= 0.12 for side in ("L", "R")):
                return

        trace_path = self.support_dir / "rit_trace.jsonl"
        if not trace_path.exists():
            return
        try:
            lines = trace_path.read_text(encoding="utf-8").splitlines()[-1800:]
        except OSError:
            return

        values: dict[str, list[tuple[float, float]]] = {"L": [], "R": []}
        for line in lines:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            pupil = event.get("pupil") if isinstance(event.get("pupil"), Mapping) else {}
            if not bool(event.get("applied")):
                continue
            if bool(event.get("motion_guard")) or bool(event.get("manual_aim")):
                continue
            if _finite_float(event.get("hold_strength"), 0.0) < MIN_RECORD_HOLD:
                continue
            if _finite_float(event.get("reading_score"), 0.0) < MIN_RECORD_SCORE:
                continue
            if _finite_float(event.get("correction_alpha"), 0.0) < MIN_RECORD_ALPHA:
                continue
            if _finite_float(pupil.get("left_closed"), 0.0) > 0.0 or _finite_float(pupil.get("right_closed"), 0.0) > 0.0:
                continue
            values["L"].append(
                (
                    _finite_float(pupil.get("left_x"), 0.0),
                    _finite_float(pupil.get("left_y"), 0.0),
                )
            )
            values["R"].append(
                (
                    _finite_float(pupil.get("right_x"), 0.0),
                    _finite_float(pupil.get("right_y"), 0.0),
                )
            )

        updated = False
        now = time.time()
        for side, samples in values.items():
            if len(samples) < 24:
                continue
            points = np.asarray(samples, dtype=np.float32)
            median = np.median(points, axis=0)
            deviation = np.abs(points - median)
            central = np.logical_and(deviation[:, 0] <= 0.120, deviation[:, 1] <= 0.090)
            if int(np.sum(central)) >= 18:
                points = points[central]
                median = np.median(points, axis=0)
            spread = np.percentile(points, 80, axis=0) - np.percentile(points, 20, axis=0)
            x_spread = float(spread[0])
            y_spread = float(spread[1])
            if x_spread > 0.155 or y_spread > 0.100:
                continue
            stability = (1.0 - x_spread / 0.155) * (1.0 - y_spread / 0.100)
            confidence = _clip(0.38 + stability * 0.22, 0.28, 0.62)
            eye = self._eye_record(side)
            eye["x"] = round(_clip(float(median[0]), -0.18, 0.18), 6)
            eye["y"] = round(_clip(float(median[1]), -0.16, 0.16), 6)
            eye["confidence"] = round(confidence, 5)
            eye["samples"] = int(len(points))
            eye["windows"] = 1
            eye["dispersion_x"] = round(x_spread, 6)
            eye["dispersion_y"] = round(y_spread, 6)
            eye["updated_at"] = now
            updated = True

        if updated:
            self.profile["updated_at"] = now
            self.profile["samples_seen"] = sum(
                int(_finite_float(self._eye_record(side).get("samples"), 0.0))
                for side in ("L", "R")
            )
            self._set_status("Personal neutral bootstrapped from recent READ trace")
            self._save_profile()

    def _empty_profile(self) -> dict[str, object]:
        return {
            "version": PROFILE_VERSION,
            "updated_at": 0.0,
            "samples_seen": 0,
            "status": "Personal neutral is collecting clean READ frames",
            "eyes": {
                "L": {},
                "R": {},
            },
        }

    def _load_profile(self) -> dict[str, object]:
        if not self.profile_path.exists():
            return self._empty_profile()
        try:
            data = json.loads(self.profile_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or int(data.get("version", 0) or 0) != PROFILE_VERSION:
                return self._empty_profile()
            eyes = data.setdefault("eyes", {})
            if not isinstance(eyes, dict):
                data["eyes"] = {"L": {}, "R": {}}
            else:
                eyes.setdefault("L", {})
                eyes.setdefault("R", {})
            data.setdefault("status", "Personal neutral loaded")
            data.setdefault("samples_seen", 0)
            data.setdefault("updated_at", 0.0)
            return data
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return self._empty_profile()

    def _save_profile(self) -> None:
        try:
            self.profile_path.write_text(
                json.dumps(self.profile, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError as exc:
            self.logger.log(f"Could not save personal eye neutral map: {exc}")
