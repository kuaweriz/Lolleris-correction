"""Personal reading-state model trained from local user samples."""

from __future__ import annotations

import csv
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from utils.logger import Logger


FEATURE_NAMES = [
    "duration",
    "sample_count",
    "horizontal_motion",
    "vertical_motion",
    "total_horizontal_motion",
    "x_range",
    "y_range",
    "mean_x_abs",
    "end_x_abs",
    "active_ratio",
    "active_span",
    "small_step_count",
    "active_step_count",
    "sign_changes",
    "bidirectional_ratio",
    "max_step",
    "median_active_step",
    "path_direct_ratio",
    "recent_abs",
    "recent_direct_ratio",
    "recent_changes",
    "fresh_abs",
    "fresh_direct_ratio",
    "fresh_changes",
    "side_score",
    "center_score",
    "dominance",
]

POSITIVE_LABELS = {"read", "reading"}
NEGATIVE_LABELS = {"live", "glance", "look"}
VALID_LABELS = POSITIVE_LABELS | NEGATIVE_LABELS
TARGET_SAMPLES_PER_LABEL = 300
MIN_SAMPLES_PER_GROUP = 20
RECORDING_WARMUP_SECONDS = 3.0
MAX_HISTORY_FILES = 24
AUTO_RECORDING_INTERVAL_SECONDS = 0.28
AUTO_TRAIN_INTERVAL_SECONDS = 90.0
AUTO_MIN_POOL_TO_TRAIN = 90
AUTO_MIN_LABEL_SAMPLES_TO_TRAIN = 20
AUTO_MIN_NEW_SAMPLES_TO_TRAIN = 60
AUTO_CLASS_BALANCE_MARGIN = 25
OFFLINE_BOOTSTRAP_VERSION = 1
OFFLINE_BOOTSTRAP_SAMPLES_PER_LABEL = 420
OFFLINE_BOOTSTRAP_SEED = 73019
AI_AGENT_VERSION = 1
AE_AGENT_VERSION = AI_AGENT_VERSION
AE_DECISION_INTERVAL_SECONDS = 8.0
AE_MIN_MODEL_ACCURACY = 0.84
AE_BALANCED_RETRAIN_MIN_LABELS = 60


@dataclass
class TrainingResult:
    success: bool
    message: str
    samples: int = 0
    positives: int = 0
    negatives: int = 0
    accuracy: float = 0.0
    threshold: float = 0.5
    history_files: int = 0


class PersonalReadingModel:
    """Tiny standardized logistic model with no external dependencies."""

    def __init__(
        self,
        feature_names: list[str],
        mean: list[float],
        scale: list[float],
        weights: list[float],
        bias: float,
        threshold: float = 0.5,
        samples: int = 0,
        positives: int = 0,
        negatives: int = 0,
        training_accuracy: float = 0.0,
    ):
        self.feature_names = feature_names
        self.mean = np.asarray(mean, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)
        self.weights = np.asarray(weights, dtype=np.float32)
        self.bias = float(bias)
        self.threshold = float(threshold)
        self.samples = int(samples)
        self.positives = int(positives)
        self.negatives = int(negatives)
        self.training_accuracy = float(training_accuracy)

    @classmethod
    def load(cls, path: Path) -> "PersonalReadingModel | None":
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            mean = [float(value) for value in data["mean"]]
            scale = [float(value) for value in data["scale"]]
            weights = [float(value) for value in data["weights"]]
            bias = float(data["bias"])
            threshold = float(data.get("threshold", 0.5))
            samples = int(data.get("samples", 0) or 0)
            positives = int(data.get("positives", 0) or 0)
            negatives = int(data.get("negatives", 0) or 0)
            training_accuracy = float(data.get("training_accuracy", 0.0) or 0.0)
            values = [*mean, *scale, *weights, bias, threshold]
            if any(not math.isfinite(value) for value in values):
                return None
            return cls(
                feature_names=list(data["feature_names"]),
                mean=mean,
                scale=scale,
                weights=weights,
                bias=bias,
                threshold=threshold,
                samples=samples,
                positives=positives,
                negatives=negatives,
                training_accuracy=training_accuracy,
            )
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return None

    def predict(self, features: Mapping[str, float]) -> float:
        values = np.asarray(
            [float(features.get(name, 0.0)) for name in self.feature_names],
            dtype=np.float32,
        )
        normalized = (values - self.mean) / self.scale
        logit = float(np.dot(normalized, self.weights) + self.bias)
        if not math.isfinite(logit):
            return 0.5
        if logit >= 0:
            return 1.0 / (1.0 + math.exp(-logit))
        exp_value = math.exp(logit)
        return exp_value / (1.0 + exp_value)


class PersonalReadingLearner:
    """Records labeled gaze-motion samples and trains the personal model."""

    def __init__(self, logger: Logger | None = None, support_dir: str | Path | None = None):
        self.logger = logger or Logger("PersonalReadingAI")
        self.support_dir = Path(support_dir) if support_dir else self._default_support_dir()
        self.support_dir.mkdir(parents=True, exist_ok=True)
        self.samples_path = self.support_dir / "reading_samples.csv"
        self.model_path = self.support_dir / "reading_model.json"
        self.config_path = self.support_dir / "training_config.json"
        self.optimization_path = self.support_dir / "optimization_profile.json"
        self.offline_bootstrap_path = (
            self.support_dir
            / f"reading_samples_trained_offline_bootstrap_v{OFFLINE_BOOTSTRAP_VERSION}.csv"
        )
        self.state_path = Path(
            os.environ.get("LOLLERIS_TRAINING_STATE_FILE")
            or self.support_dir / "training_state.json"
        )
        self.model = PersonalReadingModel.load(self.model_path)
        self.auto_training_enabled = self._load_auto_training_enabled(default=True)
        self.offline_bootstrap_enabled = self._load_offline_bootstrap_enabled(default=True)
        self.ae_agent_enabled = self._load_ae_agent_enabled(default=True)
        self.auto_last_sample_time = 0.0
        self.auto_last_train_time = 0.0
        self.auto_last_train_pool_total = 0
        self.auto_last_label: str | None = None
        self.auto_last_confidence = 0.0
        self.auto_accept_counts = {"read": 0, "live": 0, "glance": 0}
        self.ae_last_decision_time = 0.0
        self.ae_last_action = "startup"
        self.ae_decision_count = 0
        self.ae_status = "AI Agent is preparing autonomous training"
        self.ae_plan: list[str] = []
        self.auto_status = (
            "AI Auto Pilot is collecting clean gaze samples"
            if self.auto_training_enabled
            else "AI Auto Pilot is paused"
        )
        self.recording_label: str | None = None
        self.recording_started_at = 0.0
        self.last_sample_time = 0.0
        self.last_prediction: float | None = None
        self.last_status = "Personal AI ready" if self.model else "No personal AI model yet"
        if self.model:
            self.logger.log(
                f"Loaded personal AI model from {self.model_path} "
                f"(threshold {self.model.threshold:.2f})"
            )
        self.sample_counts = self._count_samples()
        self.auto_last_train_pool_total = sum(self._count_training_pool().values())
        self._last_state_write_time = 0.0
        if self.ae_agent_enabled:
            self.run_ae_agent(force=True, reason="startup")
        elif self.model is None and self.offline_bootstrap_enabled:
            self.bootstrap_offline_model(force=False)
        else:
            self._write_state()

    @staticmethod
    def _default_support_dir() -> Path:
        env_dir = os.environ.get("LOLLERIS_SUPPORT_DIR")
        if env_dir:
            return Path(env_dir)
        return Path.home() / "Library" / "Application Support" / "Lolleris"

    @property
    def has_model(self) -> bool:
        return self.model is not None

    def set_recording_label(self, label: str | None) -> str:
        normalized = label.lower() if label else None
        if normalized in {"stop", "none", ""}:
            normalized = None
        if normalized is not None and normalized not in VALID_LABELS:
            return f"Unknown training label: {label}"

        if normalized == "reading":
            normalized = "read"
        if normalized == "look":
            normalized = "glance"
        self.recording_label = normalized
        self.recording_started_at = time.monotonic()
        self.last_sample_time = 0.0
        if self.recording_label:
            self.last_status = (
                f"Get ready for {self.recording_label.upper()}. "
                f"Samples start after {RECORDING_WARMUP_SECONDS:.0f}s."
            )
        else:
            self.last_status = "Recording stopped"
        self.logger.log(self.last_status)
        self._write_state()
        return self.last_status

    def set_auto_training_enabled(self, enabled: bool) -> str:
        self.auto_training_enabled = bool(enabled)
        self.auto_status = (
            "AI Auto Pilot enabled: clean samples are collected in the background"
            if self.auto_training_enabled
            else "AI Auto Pilot paused"
        )
        self.last_status = self.auto_status
        self._save_config()
        self.logger.log(self.auto_status)
        self._write_state()
        return self.auto_status

    def toggle_auto_training(self) -> str:
        return self.set_auto_training_enabled(not self.auto_training_enabled)

    def set_ae_agent_enabled(self, enabled: bool) -> str:
        self.ae_agent_enabled = bool(enabled)
        self.ae_status = (
            "AI Agent enabled: autonomous model decisions are active"
            if self.ae_agent_enabled
            else "AI Agent paused"
        )
        self.ae_last_action = "enable" if self.ae_agent_enabled else "pause"
        self._save_config()
        self.logger.log(self.ae_status)
        if self.ae_agent_enabled:
            self.run_ae_agent(force=True, reason="enabled")
        else:
            self._write_state()
        return self.ae_status

    def toggle_ae_agent(self) -> str:
        return self.set_ae_agent_enabled(not self.ae_agent_enabled)

    def run_ae_agent(self, force: bool = False, reason: str = "tick") -> str:
        if not self.ae_agent_enabled:
            self.ae_status = "AI Agent paused"
            return self.ae_status

        now = time.monotonic()
        if not force and now - self.ae_last_decision_time < AE_DECISION_INTERVAL_SECONDS:
            return self.ae_status

        self.ae_last_decision_time = now
        self.ae_decision_count += 1
        pool = self._count_training_pool()
        read = int(pool.get("read", 0))
        live = int(pool.get("live", 0))
        glance = int(pool.get("glance", 0))
        min_label = min(pool, key=pool.get) if pool else "read"
        profile = self._read_optimization_profile()
        self.ae_plan = [
            "watch model health",
            "keep READ/LIVE/LOOK balanced",
            "train only when the dataset is useful",
        ]

        if self.model is None:
            if self.offline_bootstrap_enabled:
                self.ae_last_action = "offline_bootstrap"
                self.ae_status = "AI Agent is building a starter model without the user"
                self.logger.log(f"{self.ae_status} ({reason})")
                result = self.bootstrap_offline_model(force=False)
                self.ae_status = (
                    f"AI Agent built offline model on {result.samples} samples"
                    if result.success
                    else f"AI Agent kept waiting: {result.message}"
                )
                self._write_state()
                return self.ae_status
            self.ae_last_action = "wait_for_policy"
            self.ae_status = "AI Agent needs offline bootstrap enabled to build without the user"
            self._write_state()
            return self.ae_status

        policy = profile.get("policy") if isinstance(profile.get("policy"), dict) else {}
        agent_version = int(
            policy.get("ai_agent_version", policy.get("ae_agent_version", 0)) or 0
        )
        if (
            not profile
            or int(profile.get("version", 0) or 0) < 1
            or agent_version < AI_AGENT_VERSION
        ):
            self.ae_last_action = "sync_optimization_profile"
            self.ae_status = "AI Agent synchronized the optimization profile"
            self._write_optimization_profile_from_model(source="ai_agent_profile")
            self._write_state()
            return self.ae_status

        if self.model.training_accuracy < AE_MIN_MODEL_ACCURACY and self.offline_bootstrap_enabled:
            self.ae_last_action = "rebuild_weak_model"
            self.ae_status = "AI Agent is rebuilding a weak model without the user"
            self.logger.log(self.ae_status)
            result = self.bootstrap_offline_model(force=True)
            self.ae_status = (
                f"AI Agent rebuilt model on {result.samples} samples"
                if result.success
                else f"AI Agent kept weak model: {result.message}"
            )
            self._write_state()
            return self.ae_status

        new_since_last_train = sum(pool.values()) - self.auto_last_train_pool_total
        balanced_for_retrain = min(read, live, glance) >= AE_BALANCED_RETRAIN_MIN_LABELS
        if (
            self._can_train()
            and balanced_for_retrain
            and new_since_last_train >= AUTO_MIN_NEW_SAMPLES_TO_TRAIN
        ):
            self.ae_last_action = "adaptive_retrain"
            self.ae_status = "AI Agent is retraining from balanced autonomous memory"
            self.logger.log(self.ae_status)
            result = self.train()
            self.auto_last_train_time = now
            self.auto_last_train_pool_total = sum(self._count_training_pool().values())
            self.ae_status = (
                f"AI Agent retrained model on {result.samples} samples"
                if result.success
                else f"AI Agent kept current model: {result.message}"
            )
            self._write_state()
            return self.ae_status

        if max(read, live, glance) - min(read, live, glance) > AUTO_CLASS_BALANCE_MARGIN:
            self.ae_last_action = f"balance_{min_label}"
            self.ae_status = f"AI Agent is waiting for more {min_label.upper()} evidence"
            self.ae_plan = [
                f"prefer {min_label.upper()} samples",
                "reject overrepresented labels",
                "retrain after balanced memory grows",
            ]
        else:
            self.ae_last_action = "monitor"
            self.ae_status = "AI Agent is monitoring; no manual action needed"
        self._write_state()
        return self.ae_status

    def set_ai_agent_enabled(self, enabled: bool) -> str:
        return self.set_ae_agent_enabled(enabled)

    def toggle_ai_agent(self) -> str:
        return self.toggle_ae_agent()

    def run_ai_agent(self, force: bool = False, reason: str = "tick") -> str:
        return self.run_ae_agent(force=force, reason=reason)

    def predict(self, features: Mapping[str, float]) -> float | None:
        if self.model is None:
            self.last_prediction = None
            return None
        probability = self.model.predict(features)
        self.last_prediction = probability
        if time.monotonic() - self._last_state_write_time > 0.50:
            self._write_state()
        return probability

    def record_if_needed(self, features: Mapping[str, float], now: float) -> None:
        self.run_ae_agent(force=False, reason="camera_tick")
        if not self.recording_label:
            self._auto_record_if_needed(features, now)
            return
        if now - self.recording_started_at < RECORDING_WARMUP_SECONDS:
            return
        if now - self.last_sample_time < 0.10:
            return
        if not self._sample_is_clean(self.recording_label, features):
            return
        self.last_sample_time = now
        self._append_sample(self.recording_label, features)
        self.sample_counts[self.recording_label] = self.sample_counts.get(self.recording_label, 0) + 1
        total = sum(self.sample_counts.values())
        self.last_status = f"Recording {self.recording_label.upper()} samples: {total}"
        self._write_state()

    def train(self) -> TrainingResult:
        result = train_personal_reading_model(self.samples_path, self.model_path)
        self.last_status = result.message
        if result.success:
            self.model = PersonalReadingModel.load(self.model_path)
            self._archive_and_reset_samples(result)
            self.sample_counts = self._count_samples()
            self.recording_label = None
            self._write_optimization_profile(result, source="training_pool")
            self.last_status = (
                f"{result.message}. Current samples reset; saved history stays for future training."
            )
        else:
            self.sample_counts = self._count_samples()
        self.logger.log(result.message)
        self._write_state()
        return result

    def bootstrap_offline_model(self, force: bool = False) -> TrainingResult:
        """Create a starter model from synthetic gaze-motion data, no user required."""
        if self.model is not None and not force:
            result = TrainingResult(
                True,
                "Offline AI bootstrap skipped: local model already exists",
                samples=self.model.samples,
                positives=self.model.positives,
                negatives=self.model.negatives,
                accuracy=self.model.training_accuracy,
                threshold=self.model.threshold,
            )
            self.last_status = result.message
            self._write_state()
            return result

        self._ensure_offline_bootstrap_samples(force=force)
        result = self.train()
        if result.success:
            self.model = PersonalReadingModel.load(self.model_path)
            self.auto_last_train_time = time.monotonic()
            self.auto_last_train_pool_total = sum(self._count_training_pool().values())
            self.auto_status = (
                f"Offline AI bootstrap ready: synthetic READ/LIVE/LOOK model "
                f"trained on {result.samples} samples"
            )
            self.last_status = self.auto_status
            self._write_optimization_profile(result, source="offline_bootstrap")
        else:
            self.auto_status = f"Offline AI bootstrap kept data: {result.message}"
            self.last_status = self.auto_status
        self.logger.log(self.last_status)
        self._write_state()
        return result

    def reset_samples(self) -> str:
        """Clear the current recording session without deleting the trained model."""
        self.recording_label = None
        if self.samples_path.exists():
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            archive_path = self.support_dir / f"reading_samples_reset_{timestamp}.csv"
            try:
                self.samples_path.replace(archive_path)
                self.last_status = "Training samples reset"
                self.logger.log(f"Archived reset samples to {archive_path}")
            except OSError as exc:
                self.last_status = f"Could not reset samples: {exc}"
                self.logger.log(self.last_status)
        else:
            self.last_status = "Training samples already empty"
        self.sample_counts = self._count_samples()
        self._write_state()
        return self.last_status

    def delete_model(self) -> str:
        """Remove the active personal model while keeping recorded training data."""
        self.recording_label = None
        self.model = None
        if self.model_path.exists():
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            archive_path = self.support_dir / f"reading_model_deleted_{timestamp}.json"
            try:
                self.model_path.replace(archive_path)
                self.last_status = "Personal model removed; training data was kept"
                self.logger.log(f"Archived deleted personal model to {archive_path}")
            except OSError as exc:
                self.last_status = f"Could not delete personal model: {exc}"
                self.logger.log(self.last_status)
        else:
            self.last_status = "No personal model to remove"
        self._write_state()
        return self.last_status

    def state(self) -> dict[str, object]:
        training_pool = self._count_training_pool()
        model_samples = self.model.samples if self.model else 0
        model_accuracy = self.model.training_accuracy if self.model else 0.0
        readiness = self._readiness(training_pool)
        elapsed = 0.0
        warmup_remaining = 0.0
        clean_recording = 0.0
        if self.recording_label:
            elapsed = max(0.0, time.monotonic() - self.recording_started_at)
            warmup_remaining = max(0.0, RECORDING_WARMUP_SECONDS - elapsed)
            clean_recording = max(0.0, elapsed - RECORDING_WARMUP_SECONDS)
        return {
            "has_model": self.has_model,
            "recording_label": self.recording_label,
            "samples": dict(self.sample_counts),
            "training_pool": dict(training_pool),
            "history_files": len(self._history_sample_paths()),
            "target_per_label": TARGET_SAMPLES_PER_LABEL,
            "min_read_samples": MIN_SAMPLES_PER_GROUP,
            "min_non_read_samples": MIN_SAMPLES_PER_GROUP,
            "can_train": self._can_train(),
            "can_train_reason": readiness["can_train_reason"],
            "recommended_label": readiness["recommended_label"],
            "readiness_score": readiness["readiness_score"],
            "balance_score": readiness["balance_score"],
            "pool_total": readiness["pool_total"],
            "auto_training_enabled": self.auto_training_enabled,
            "auto_last_label": self.auto_last_label,
            "auto_last_confidence": self.auto_last_confidence,
            "auto_status": self.auto_status,
            "auto_accept_counts": dict(self.auto_accept_counts),
            "ai_agent_enabled": self.ae_agent_enabled,
            "ai_agent_version": AI_AGENT_VERSION,
            "ai_status": self.ae_status,
            "ai_last_action": self.ae_last_action,
            "ai_decision_count": self.ae_decision_count,
            "ai_plan": list(self.ae_plan),
            "ae_agent_enabled": self.ae_agent_enabled,
            "ae_agent_version": AE_AGENT_VERSION,
            "ae_status": self.ae_status,
            "ae_last_action": self.ae_last_action,
            "ae_decision_count": self.ae_decision_count,
            "ae_plan": list(self.ae_plan),
            "offline_bootstrap_enabled": self.offline_bootstrap_enabled,
            "offline_bootstrap_path": str(self.offline_bootstrap_path),
            "offline_bootstrap_samples_per_label": OFFLINE_BOOTSTRAP_SAMPLES_PER_LABEL,
            "optimization_profile": self._read_optimization_profile(),
            "last_prediction": self.last_prediction,
            "last_status": self.last_status,
            "recording_warmup_seconds": RECORDING_WARMUP_SECONDS,
            "recording_elapsed_seconds": elapsed,
            "recording_warmup_remaining_seconds": warmup_remaining,
            "recording_clean_seconds": clean_recording,
            "model_samples": model_samples,
            "model_accuracy": model_accuracy,
            "model_threshold": self.model.threshold if self.model else 0.0,
            "samples_path": str(self.samples_path),
            "model_path": str(self.model_path),
            "state_path": str(self.state_path),
        }

    def _load_auto_training_enabled(self, default: bool = True) -> bool:
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            return bool(data.get("auto_training_enabled", default))
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return default

    def _load_offline_bootstrap_enabled(self, default: bool = True) -> bool:
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            return bool(data.get("offline_bootstrap_enabled", default))
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return default

    def _load_ae_agent_enabled(self, default: bool = True) -> bool:
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            return bool(data.get("ai_agent_enabled", data.get("ae_agent_enabled", default)))
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return default

    def _save_config(self) -> None:
        payload = {
            "auto_training_enabled": self.auto_training_enabled,
            "offline_bootstrap_enabled": self.offline_bootstrap_enabled,
            "ai_agent_enabled": self.ae_agent_enabled,
            "ae_agent_enabled": self.ae_agent_enabled,
        }
        tmp_path = self.config_path.with_suffix(".json.tmp")
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp_path.replace(self.config_path)
        except OSError as exc:
            self.logger.log(f"Could not save training config: {exc}")

    def _read_optimization_profile(self) -> dict[str, object]:
        try:
            data = json.loads(self.optimization_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return {}

    def _write_optimization_profile_from_model(self, source: str) -> None:
        if self.model is None:
            return
        result = TrainingResult(
            True,
            "Optimization profile synchronized",
            samples=self.model.samples,
            positives=self.model.positives,
            negatives=self.model.negatives,
            accuracy=self.model.training_accuracy,
            threshold=self.model.threshold,
            history_files=len(self._history_sample_paths()),
        )
        self._write_optimization_profile(result, source=source)

    def _write_optimization_profile(self, result: TrainingResult, source: str) -> None:
        pool = self._count_training_pool()
        payload = {
            "version": 1,
            "source": source,
            "updated_at": time.time(),
            "model_samples": result.samples,
            "positives": result.positives,
            "negatives": result.negatives,
            "training_accuracy": result.accuracy,
            "threshold": result.threshold,
            "offline_bootstrap_version": OFFLINE_BOOTSTRAP_VERSION,
            "offline_samples_per_label": OFFLINE_BOOTSTRAP_SAMPLES_PER_LABEL,
            "pool": pool,
            "policy": {
                "ai_agent_enabled": self.ae_agent_enabled,
                "ai_agent_version": AI_AGENT_VERSION,
                "ae_agent_enabled": self.ae_agent_enabled,
                "ae_agent_version": AE_AGENT_VERSION,
                "auto_training_enabled": self.auto_training_enabled,
                "offline_bootstrap_enabled": self.offline_bootstrap_enabled,
                "min_label_samples_to_auto_train": AUTO_MIN_LABEL_SAMPLES_TO_TRAIN,
                "new_samples_to_retrain": AUTO_MIN_NEW_SAMPLES_TO_TRAIN,
                "balance_margin": AUTO_CLASS_BALANCE_MARGIN,
            },
        }
        tmp_path = self.optimization_path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
            tmp_path.replace(self.optimization_path)
        except OSError as exc:
            self.logger.log(f"Could not write optimization profile: {exc}")

    def _readiness(self, pool: dict[str, int]) -> dict[str, object]:
        read = int(pool.get("read", 0))
        live = int(pool.get("live", 0))
        glance = int(pool.get("glance", 0))
        non_read = live + glance
        ratios = {
            "read": read / max(TARGET_SAMPLES_PER_LABEL, 1),
            "live": live / max(TARGET_SAMPLES_PER_LABEL, 1),
            "glance": glance / max(TARGET_SAMPLES_PER_LABEL, 1),
        }
        recommended_label = min(ratios, key=ratios.get)
        min_group_progress = min(
            read / max(MIN_SAMPLES_PER_GROUP, 1),
            non_read / max(MIN_SAMPLES_PER_GROUP, 1),
            1.0,
        )
        balance_score = min(ratios.values(), default=0.0)
        readiness_score = float(max(min_group_progress * 0.42, min(balance_score, 1.0)))
        if read < MIN_SAMPLES_PER_GROUP:
            can_train_reason = f"Need {MIN_SAMPLES_PER_GROUP - read} more READ samples"
            recommended_label = "read"
        elif non_read < MIN_SAMPLES_PER_GROUP:
            can_train_reason = f"Need {MIN_SAMPLES_PER_GROUP - non_read} more LIVE/LOOK samples"
            recommended_label = "live" if live <= glance else "glance"
        else:
            can_train_reason = "Ready to train"
        return {
            "recommended_label": recommended_label,
            "readiness_score": min(readiness_score, 1.0),
            "balance_score": min(balance_score, 1.0),
            "pool_total": read + live + glance,
            "can_train_reason": can_train_reason,
        }

    def _append_sample(self, label: str, features: Mapping[str, float]) -> None:
        needs_header = not self.samples_path.exists() or self.samples_path.stat().st_size == 0
        row = {
            "timestamp": f"{time.time():.6f}",
            "label": label,
        }
        for name in FEATURE_NAMES:
            row[name] = f"{float(features.get(name, 0.0)):.8f}"

        with self.samples_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["timestamp", "label", *FEATURE_NAMES])
            if needs_header:
                writer.writeheader()
            writer.writerow(row)

    def _ensure_offline_bootstrap_samples(self, force: bool = False) -> None:
        if self.offline_bootstrap_path.exists() and not force:
            return

        rng = np.random.default_rng(OFFLINE_BOOTSTRAP_SEED + OFFLINE_BOOTSTRAP_VERSION)
        rows: list[tuple[str, dict[str, float]]] = []
        for label in ("read", "live", "glance"):
            accepted = 0
            attempts = 0
            while accepted < OFFLINE_BOOTSTRAP_SAMPLES_PER_LABEL and attempts < OFFLINE_BOOTSTRAP_SAMPLES_PER_LABEL * 80:
                attempts += 1
                features = self._synthetic_features(label, rng)
                if not self._sample_is_clean(label, features):
                    continue
                rows.append((label, features))
                accepted += 1

        if not rows:
            self.logger.log("Offline AI bootstrap could not generate samples")
            return

        tmp_path = self.offline_bootstrap_path.with_suffix(".csv.tmp")
        with tmp_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["timestamp", "label", *FEATURE_NAMES])
            writer.writeheader()
            base_timestamp = time.time()
            for index, (label, features) in enumerate(rows):
                row = {"timestamp": f"{base_timestamp + index * 0.001:.6f}", "label": label}
                for name in FEATURE_NAMES:
                    row[name] = f"{float(features.get(name, 0.0)):.8f}"
                writer.writerow(row)
        tmp_path.replace(self.offline_bootstrap_path)
        self.logger.log(
            f"Offline AI bootstrap generated {len(rows)} synthetic training samples "
            f"at {self.offline_bootstrap_path}"
        )

    def _synthetic_features(self, label: str, rng: np.random.Generator) -> dict[str, float]:
        def uniform(low: float, high: float) -> float:
            return float(rng.uniform(low, high))

        def integer(low: int, high: int) -> float:
            return float(rng.integers(low, high + 1))

        if label == "read":
            duration = uniform(0.42, 0.72)
            total_motion = uniform(0.014, 0.064)
            active_steps = integer(4, 13)
            small_steps = max(3.0, active_steps - integer(0, 3))
            max_step = uniform(0.010, 0.044)
            median_step = uniform(0.004, min(0.026, max_step * 0.78))
            return {
                "duration": duration,
                "sample_count": integer(8, 18),
                "horizontal_motion": total_motion / uniform(7.0, 14.0),
                "vertical_motion": uniform(0.002, 0.024),
                "total_horizontal_motion": total_motion,
                "x_range": uniform(0.018, 0.085),
                "y_range": uniform(0.020, 0.150),
                "mean_x_abs": uniform(0.018, 0.105),
                "end_x_abs": uniform(0.016, 0.120),
                "active_ratio": uniform(0.30, 0.86),
                "active_span": uniform(0.12, duration),
                "small_step_count": small_steps,
                "active_step_count": active_steps,
                "sign_changes": integer(1, 5),
                "bidirectional_ratio": uniform(0.13, 0.62),
                "max_step": max_step,
                "median_active_step": median_step,
                "path_direct_ratio": uniform(0.04, 0.62),
                "recent_abs": uniform(0.006, 0.044),
                "recent_direct_ratio": uniform(0.08, 0.72),
                "recent_changes": integer(0, 3),
                "fresh_abs": uniform(0.002, 0.020),
                "fresh_direct_ratio": uniform(0.08, 0.82),
                "fresh_changes": integer(0, 2),
                "side_score": uniform(0.00, 0.34),
                "center_score": uniform(0.26, 0.95),
                "dominance": uniform(0.85, 3.2),
            }

        if label == "glance":
            duration = uniform(0.28, 0.72)
            max_step = uniform(0.020, 0.088)
            total_motion = uniform(max(0.016, max_step * 0.70), 0.185)
            return {
                "duration": duration,
                "sample_count": integer(6, 17),
                "horizontal_motion": uniform(0.003, 0.024),
                "vertical_motion": uniform(0.002, 0.027),
                "total_horizontal_motion": total_motion,
                "x_range": uniform(0.030, 0.165),
                "y_range": uniform(0.012, 0.195),
                "mean_x_abs": uniform(0.120, 0.310),
                "end_x_abs": uniform(0.130, 0.330),
                "active_ratio": uniform(0.18, 0.68),
                "active_span": uniform(0.05, min(duration, 0.42)),
                "small_step_count": integer(1, 6),
                "active_step_count": integer(2, 9),
                "sign_changes": integer(0, 1),
                "bidirectional_ratio": uniform(0.00, 0.17),
                "max_step": max_step,
                "median_active_step": uniform(0.006, min(0.040, max_step * 0.78)),
                "path_direct_ratio": uniform(0.56, 0.98),
                "recent_abs": uniform(0.006, 0.085),
                "recent_direct_ratio": uniform(0.66, 0.99),
                "recent_changes": integer(0, 1),
                "fresh_abs": uniform(0.002, 0.042),
                "fresh_direct_ratio": uniform(0.70, 1.00),
                "fresh_changes": 0.0,
                "side_score": uniform(0.30, 1.00),
                "center_score": uniform(0.00, 0.34),
                "dominance": uniform(0.75, 4.2),
            }

        duration = uniform(0.42, 0.72)
        total_motion = uniform(0.0008, 0.015)
        max_step = uniform(0.001, 0.024)
        return {
            "duration": duration,
            "sample_count": integer(8, 18),
            "horizontal_motion": uniform(0.0002, 0.0034),
            "vertical_motion": uniform(0.001, 0.018),
            "total_horizontal_motion": total_motion,
            "x_range": uniform(0.002, 0.036),
            "y_range": uniform(0.008, 0.130),
            "mean_x_abs": uniform(0.010, 0.205),
            "end_x_abs": uniform(0.010, 0.210),
            "active_ratio": uniform(0.00, 0.24),
            "active_span": uniform(0.00, 0.18),
            "small_step_count": integer(0, 3),
            "active_step_count": integer(0, 4),
            "sign_changes": integer(0, 2),
            "bidirectional_ratio": uniform(0.00, 0.24),
            "max_step": max_step,
            "median_active_step": uniform(0.000, min(0.010, max_step)),
            "path_direct_ratio": uniform(0.00, 0.82),
            "recent_abs": uniform(0.000, 0.012),
            "recent_direct_ratio": uniform(0.00, 1.00),
            "recent_changes": integer(0, 1),
            "fresh_abs": uniform(0.000, 0.006),
            "fresh_direct_ratio": uniform(0.00, 1.00),
            "fresh_changes": 0.0,
            "side_score": uniform(0.00, 0.44),
            "center_score": uniform(0.00, 0.84),
            "dominance": uniform(0.20, 1.85),
        }

    def _auto_record_if_needed(self, features: Mapping[str, float], now: float) -> None:
        if not self.auto_training_enabled:
            return
        if now - self.auto_last_sample_time < AUTO_RECORDING_INTERVAL_SECONDS:
            return

        candidate = self._auto_label(features)
        if candidate is None:
            if now - self._last_state_write_time > 1.50:
                self.auto_status = "AI Auto Pilot is scanning for a clean gaze segment"
                self._write_state()
            return

        label, confidence = candidate
        if not self._auto_accepts_label(label):
            return
        if not self._sample_is_clean(label, features):
            return

        self.auto_last_sample_time = now
        self._append_sample(label, features)
        self.sample_counts[label] = self.sample_counts.get(label, 0) + 1
        self.auto_accept_counts[label] = self.auto_accept_counts.get(label, 0) + 1
        self.auto_last_label = label
        self.auto_last_confidence = confidence
        self.auto_status = f"AI Auto Pilot captured {label.upper()} at {confidence * 100:.0f}% confidence"

        total = sum(self.sample_counts.values())
        if total % 25 == 0:
            self.logger.log(self.auto_status)

        self._maybe_auto_train(now)
        self._write_state()

    def _auto_label(self, features: Mapping[str, float]) -> tuple[str, float] | None:
        duration = float(features.get("duration", 0.0))
        sample_count = float(features.get("sample_count", 0.0))
        horizontal_motion = float(features.get("horizontal_motion", 0.0))
        vertical_motion = float(features.get("vertical_motion", 0.0))
        total_motion = float(features.get("total_horizontal_motion", 0.0))
        x_range = float(features.get("x_range", 0.0))
        y_range = float(features.get("y_range", 0.0))
        end_x_abs = float(features.get("end_x_abs", 0.0))
        active_ratio = float(features.get("active_ratio", 0.0))
        active_span = float(features.get("active_span", 0.0))
        small_steps = float(features.get("small_step_count", 0.0))
        active_steps = float(features.get("active_step_count", 0.0))
        sign_changes = float(features.get("sign_changes", 0.0))
        bidirectional = float(features.get("bidirectional_ratio", 0.0))
        max_step = float(features.get("max_step", 0.0))
        median_step = float(features.get("median_active_step", 0.0))
        path_direct = float(features.get("path_direct_ratio", 0.0))
        recent_direct = float(features.get("recent_direct_ratio", 0.0))
        recent_changes = float(features.get("recent_changes", 0.0))
        fresh_direct = float(features.get("fresh_direct_ratio", 0.0))
        fresh_changes = float(features.get("fresh_changes", 0.0))
        side_score = float(features.get("side_score", 0.0))
        center_score = float(features.get("center_score", 0.0))
        dominance = float(features.get("dominance", 0.0))

        if duration < 0.24 or sample_count < 6 or max_step > 0.100:
            return None

        directness = max(path_direct, recent_direct, fresh_direct)
        stable_vertical = y_range < 0.165 and vertical_motion < 0.034
        one_way_transition = (
            directness > 0.86
            and bidirectional < 0.08
            and sign_changes <= 1
            and recent_changes <= 1
            and total_motion > 0.016
        )
        central_scan = (
            center_score > 0.20
            and stable_vertical
            and not one_way_transition
            and small_steps >= 3
            and active_steps >= 3
            and active_ratio > 0.22
            and active_span > 0.08
            and total_motion > 0.010
            and horizontal_motion > 0.0012
            and max_step < 0.048
            and median_step < 0.030
            and (
                sign_changes >= 1
                or recent_changes >= 1
                or fresh_changes >= 1
                or bidirectional > 0.08
                or x_range > 0.012
            )
        )
        if central_scan:
            confidence = 0.72
            confidence += min(0.14, (center_score - 0.20) * 0.20)
            confidence += min(0.10, (bidirectional + min(sign_changes, 3.0) * 0.08))
            confidence += min(0.04, max(0.0, 0.040 - max_step))
            return "read", self._clip01(confidence)

        directed_glance = (
            side_score > 0.34
            and directness > 0.60
            and bidirectional < 0.22
            and sign_changes <= 1
            and recent_changes <= 1
            and total_motion > 0.012
            and (max_step > 0.018 or end_x_abs > 0.12)
        ) or (
            side_score > 0.52
            and total_motion < 0.220
            and bidirectional < 0.25
            and not central_scan
        )
        if directed_glance:
            confidence = 0.70
            confidence += min(0.18, side_score * 0.16)
            confidence += min(0.08, directness * 0.07)
            confidence += 0.04 if max_step > 0.024 else 0.0
            return "glance", self._clip01(confidence)

        quiet_live = (
            stable_vertical
            and total_motion < 0.0075
            and active_steps <= 2
            and max_step < 0.022
            and side_score < 0.35
        )
        natural_live = (
            stable_vertical
            and center_score < 0.76
            and active_ratio < 0.18
            and total_motion < 0.014
            and max_step < 0.030
            and not one_way_transition
            and not directed_glance
        )
        if quiet_live or natural_live:
            stillness = max(0.0, 1.0 - total_motion / 0.018)
            confidence = 0.68 + min(0.20, stillness * 0.16) + min(0.06, max(0.0, dominance) * 0.01)
            return "live", self._clip01(confidence)

        return None

    def _auto_accepts_label(self, label: str) -> bool:
        pool = self._count_training_pool()
        label_count = int(pool.get(label, 0))
        counts = [int(pool.get(key, 0)) for key in ("read", "live", "glance")]
        min_count = min(counts, default=0)
        if label_count >= TARGET_SAMPLES_PER_LABEL and min_count < TARGET_SAMPLES_PER_LABEL:
            return False
        if label_count > min_count + AUTO_CLASS_BALANCE_MARGIN:
            return False
        return True

    def _maybe_auto_train(self, now: float) -> None:
        if not self.auto_training_enabled:
            return
        if now - self.auto_last_train_time < AUTO_TRAIN_INTERVAL_SECONDS:
            return
        if not self._can_train():
            return

        pool = self._count_training_pool()
        if any(
            int(pool.get(label, 0)) < AUTO_MIN_LABEL_SAMPLES_TO_TRAIN
            for label in ("read", "live", "glance")
        ):
            return

        pool_total = sum(pool.values())
        if pool_total < AUTO_MIN_POOL_TO_TRAIN:
            return
        new_since_last_train = pool_total - self.auto_last_train_pool_total
        if self.model is not None and new_since_last_train < AUTO_MIN_NEW_SAMPLES_TO_TRAIN:
            return

        self.auto_status = "AI Auto Pilot is training a fresh local model"
        self.logger.log(self.auto_status)
        result = self.train()
        self.auto_last_train_time = now
        self.auto_last_train_pool_total = sum(self._count_training_pool().values())
        self.auto_status = (
            f"AI Auto Pilot trained model on {result.samples} samples"
            if result.success
            else f"AI Auto Pilot kept data: {result.message}"
        )

    @staticmethod
    def _clip01(value: float) -> float:
        return float(max(0.0, min(float(value), 1.0)))

    def _count_samples(self) -> dict[str, int]:
        return self._count_rows([self.samples_path])

    def _count_training_pool(self) -> dict[str, int]:
        return self._count_rows([self.samples_path, *self._history_sample_paths()])

    def _count_rows(self, paths: list[Path]) -> dict[str, int]:
        counts = {"read": 0, "live": 0, "glance": 0}
        for path in paths:
            if not path.exists():
                continue
            try:
                with path.open("r", newline="", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        label = (row.get("label") or "").lower()
                        if label == "reading":
                            label = "read"
                        if label == "look":
                            label = "glance"
                        if label in counts:
                            counts[label] += 1
            except OSError:
                pass
        return counts

    def _can_train(self) -> bool:
        pool = self._count_training_pool()
        read = pool.get("read", 0)
        non_read = pool.get("live", 0) + pool.get("glance", 0)
        return read >= MIN_SAMPLES_PER_GROUP and non_read >= MIN_SAMPLES_PER_GROUP

    def _history_sample_paths(self) -> list[Path]:
        paths = sorted(self.support_dir.glob("reading_samples_trained_*.csv"))
        return paths[-MAX_HISTORY_FILES:]

    def _sample_is_clean(self, label: str, features: Mapping[str, float]) -> bool:
        duration = float(features.get("duration", 0.0))
        sample_count = float(features.get("sample_count", 0.0))
        total_motion = float(features.get("total_horizontal_motion", 0.0))
        max_step = float(features.get("max_step", 0.0))
        side_score = float(features.get("side_score", 0.0))
        center_score = float(features.get("center_score", 0.0))
        bidirectional = float(features.get("bidirectional_ratio", 0.0))
        sign_changes = float(features.get("sign_changes", 0.0))
        small_steps = float(features.get("small_step_count", 0.0))
        active_steps = float(features.get("active_step_count", 0.0))
        path_direct = float(features.get("path_direct_ratio", 0.0))
        recent_direct = float(features.get("recent_direct_ratio", 0.0))
        y_range = float(features.get("y_range", 0.0))
        vertical_motion = float(features.get("vertical_motion", 0.0))

        if duration < 0.18 or sample_count < 5 or max_step > 0.115:
            return False
        if label == "read":
            too_direct = total_motion > 0.030 and max(path_direct, recent_direct) > 0.88
            if side_score > 0.62 or y_range > 0.230 or vertical_motion > 0.052:
                return False
            return (
                total_motion > 0.007
                and active_steps >= 2
                and small_steps >= 2
                and not (too_direct and bidirectional < 0.08 and sign_changes <= 1)
            )
        if label == "live":
            reading_like = (
                center_score > 0.36
                and small_steps >= 4
                and active_steps >= 4
                and total_motion > 0.020
                and (bidirectional > 0.10 or sign_changes >= 1)
                and y_range < 0.170
            )
            return not reading_like
        if label == "glance":
            return total_motion > 0.010 and (
                side_score > 0.14
                or path_direct > 0.48
                or recent_direct > 0.52
                or max_step > 0.020
            )
        return True

    def _write_state(self) -> None:
        payload = self.state()
        tmp_path = self.state_path.with_suffix(".json.tmp")
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp_path.replace(self.state_path)
            self._last_state_write_time = time.monotonic()
        except OSError as exc:
            self.logger.log(f"Could not write training state: {exc}")

    def _archive_and_reset_samples(self, result: TrainingResult) -> None:
        if not self.samples_path.exists():
            return
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        archive_path = self.support_dir / f"reading_samples_trained_{timestamp}.csv"
        try:
            self.samples_path.replace(archive_path)
            archived_counts = self._count_rows([archive_path])
            archived_total = sum(archived_counts.values())
            self.logger.log(f"Archived {archived_total} new training samples to {archive_path}")
        except OSError as exc:
            self.logger.log(f"Could not reset training samples: {exc}")


def train_personal_reading_model(samples_path: Path, model_path: Path) -> TrainingResult:
    source_paths = _training_source_paths(samples_path)
    history_file_count = sum(1 for path in source_paths if path.name.startswith("reading_samples_trained_"))
    rows = _load_training_rows(source_paths)
    if not rows:
        return TrainingResult(False, "No training samples yet")

    x = np.asarray([[row[name] for name in FEATURE_NAMES] for row in rows], dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=1000.0, neginf=-1000.0)
    x = np.clip(x, -1000.0, 1000.0)
    y = np.asarray([row["target"] for row in rows], dtype=np.float32)
    positives = int(np.sum(y == 1.0))
    negatives = int(np.sum(y == 0.0))
    if positives < MIN_SAMPLES_PER_GROUP or negatives < MIN_SAMPLES_PER_GROUP:
        return TrainingResult(
            False,
            (
                f"Need at least {MIN_SAMPLES_PER_GROUP} READ and "
                f"{MIN_SAMPLES_PER_GROUP} non-read samples "
                f"(now read={positives}, live/look={negatives})"
            ),
            samples=len(rows),
            positives=positives,
            negatives=negatives,
            history_files=history_file_count,
        )

    mean = np.mean(x, axis=0)
    scale = np.std(x, axis=0)
    scale = np.where(scale < 1e-5, 1.0, scale)
    x_norm = np.clip((x - mean) / scale, -8.0, 8.0)

    weights = np.zeros(x_norm.shape[1], dtype=np.float64)
    bias = 0.0
    sample_weights = np.where(y > 0.5, 0.5 / positives, 0.5 / negatives).astype(np.float64) * len(y)

    for step in range(1200):
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            logits = x_norm @ weights + bias
        logits = np.nan_to_num(logits, nan=0.0, posinf=60.0, neginf=-60.0)
        probs = _sigmoid(logits)
        error = (probs - y) * sample_weights
        error = np.clip(error, -4.0, 4.0)
        lr = 0.035 * (0.997 ** step)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            grad_w = (x_norm.T @ error) / len(y) + 0.004 * weights
        grad_w = np.nan_to_num(grad_w, nan=0.0, posinf=3.0, neginf=-3.0)
        grad_w = np.clip(grad_w, -3.0, 3.0)
        weights -= lr * grad_w
        weights = np.clip(weights, -4.0, 4.0)
        bias -= lr * float(np.clip(np.mean(error), -3.0, 3.0))
        bias = float(np.clip(bias, -4.0, 4.0))

    if not np.all(np.isfinite(weights)) or not math.isfinite(bias):
        return TrainingResult(
            False,
            "Training became unstable; samples were kept. Record cleaner examples and train again.",
            samples=len(rows),
            positives=positives,
            negatives=negatives,
            history_files=history_file_count,
        )

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        logits = x_norm @ weights + bias
    logits = np.nan_to_num(logits, nan=0.0, posinf=60.0, neginf=-60.0)
    probabilities = _sigmoid(logits)
    if not np.all(np.isfinite(probabilities)):
        return TrainingResult(
            False,
            "Training produced invalid probabilities; samples were kept.",
            samples=len(rows),
            positives=positives,
            negatives=negatives,
            history_files=history_file_count,
        )
    threshold, accuracy = _best_threshold(probabilities, y)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "trained_at": time.time(),
        "feature_names": FEATURE_NAMES,
        "mean": mean.astype(float).tolist(),
        "scale": scale.astype(float).tolist(),
        "weights": weights.astype(float).tolist(),
        "bias": float(bias),
        "threshold": float(threshold),
        "samples": len(rows),
        "positives": positives,
        "negatives": negatives,
        "training_accuracy": float(accuracy),
    }
    tmp_path = model_path.with_suffix(".json.tmp")
    if model_path.exists():
        backup_path = model_path.with_name("reading_model_previous.json")
        try:
            backup_path.write_text(model_path.read_text(encoding="utf-8"), encoding="utf-8")
        except OSError:
            pass
    tmp_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    tmp_path.replace(model_path)

    return TrainingResult(
        True,
        (
            f"Personal AI trained: {len(rows)} total samples "
            f"({history_file_count} saved sessions), "
            f"accuracy {accuracy * 100:.0f}%"
        ),
        samples=len(rows),
        positives=positives,
        negatives=negatives,
        accuracy=float(accuracy),
        threshold=float(threshold),
        history_files=history_file_count,
    )


def _training_source_paths(samples_path: Path) -> list[Path]:
    support_dir = samples_path.parent
    history_paths = sorted(support_dir.glob("reading_samples_trained_*.csv"))[-MAX_HISTORY_FILES:]
    paths: list[Path] = []
    if samples_path.exists():
        paths.append(samples_path)
    paths.extend(path for path in history_paths if path != samples_path)
    return paths


def _load_training_rows(paths: list[Path]) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    seen: set[tuple[str, str]] = set()
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", newline="", encoding="utf-8") as f:
            for raw in csv.DictReader(f):
                label = (raw.get("label") or "").lower()
                if label == "reading":
                    label = "read"
                if label == "look":
                    label = "glance"
                if label not in VALID_LABELS:
                    continue
                try:
                    row = {name: float(raw.get(name, 0.0) or 0.0) for name in FEATURE_NAMES}
                except ValueError:
                    continue
                if any(not math.isfinite(value) for value in row.values()):
                    continue
                identity = (str(path), raw.get("timestamp") or str(len(rows)))
                if identity in seen:
                    continue
                seen.add(identity)
                row["target"] = 1.0 if label in POSITIVE_LABELS else 0.0
                rows.append(row)
    return rows


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _best_threshold(probabilities: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    best_threshold = 0.5
    best_score = -1.0
    for threshold in np.linspace(0.35, 0.70, 36):
        pred = probabilities >= threshold
        pos_mask = targets > 0.5
        neg_mask = ~pos_mask
        tpr = float(np.mean(pred[pos_mask])) if np.any(pos_mask) else 0.0
        tnr = float(np.mean(~pred[neg_mask])) if np.any(neg_mask) else 0.0
        balanced = (tpr + tnr) * 0.5
        if balanced > best_score:
            best_score = balanced
            best_threshold = float(threshold)
    return best_threshold, best_score
