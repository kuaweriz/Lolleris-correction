"""Passive desktop context for autonomous RIT decisions.

The engine intentionally avoids screenshots and OCR. It samples only the
frontmost application and, when macOS allows it, the active window title. That
small context is enough to bias training decisions without asking the user to
sit in front of a calibration screen.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from utils.logger import Logger


CONTEXT_SAMPLE_INTERVAL_SECONDS = 4.0
CONTEXT_VERSION = 1


def _default_support_dir() -> Path:
    env_dir = os.environ.get("LOLLERIS_SUPPORT_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / "Library" / "Application Support" / "Lolleris"


def _clip01(value: float) -> float:
    return max(0.0, min(float(value), 1.0))


class PassiveScreenContextEngine:
    """Sample privacy-light desktop context for RIT and AI training policy."""

    def __init__(self, support_dir: str | Path | None = None, logger: Logger | None = None):
        self.logger = logger or Logger("ScreenContext")
        self.support_dir = Path(support_dir) if support_dir else _default_support_dir()
        self.support_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.support_dir / "screen_context_state.json"
        self.last_sample_monotonic = -CONTEXT_SAMPLE_INTERVAL_SECONDS
        self.last_state = self._load_state()

    def sample_if_needed(self) -> dict[str, object]:
        now = time.monotonic()
        if now - self.last_sample_monotonic < CONTEXT_SAMPLE_INTERVAL_SECONDS:
            return dict(self.last_state)
        self.last_sample_monotonic = now
        self.last_state = self._sample()
        self._write_state(self.last_state)
        return dict(self.last_state)

    def state(self) -> dict[str, object]:
        self.sample_if_needed()
        return dict(self.last_state)

    def _sample(self) -> dict[str, object]:
        app_name = ""
        window_title = ""
        permission_state = "ok"
        error = ""
        try:
            result = subprocess.run(
                [
                    "osascript",
                    "-e",
                    (
                        'tell application "System Events"\n'
                        'set frontApp to name of first application process whose frontmost is true\n'
                        'set windowTitle to ""\n'
                        'try\n'
                        'tell process frontApp\n'
                        'if (count of windows) > 0 then set windowTitle to name of front window\n'
                        'end tell\n'
                        'end try\n'
                        'return frontApp & linefeed & windowTitle\n'
                        'end tell'
                    ),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=1.2,
            )
            if result.returncode == 0:
                lines = result.stdout.splitlines()
                app_name = lines[0].strip() if lines else ""
                window_title = lines[1].strip() if len(lines) > 1 else ""
            else:
                permission_state = "limited"
                error = (result.stderr or result.stdout or "").strip()[:180]
        except (OSError, subprocess.SubprocessError) as exc:
            permission_state = "limited"
            error = str(exc)[:180]

        label, confidence = self._classify(app_name, window_title, permission_state)
        return {
            "version": CONTEXT_VERSION,
            "updated_at": time.time(),
            "front_app": app_name,
            "window_title": window_title[:160],
            "label": label,
            "confidence": round(confidence, 4),
            "permission_state": permission_state,
            "error": error,
            "state_path": str(self.state_path),
        }

    def _classify(self, app_name: str, window_title: str, permission_state: str) -> tuple[str, float]:
        if permission_state != "ok":
            return "context_limited", 0.18

        app = app_name.casefold()
        title = window_title.casefold()
        combined = f"{app} {title}"
        if not combined.strip():
            return "unknown", 0.20

        read_apps = (
            "safari",
            "chrome",
            "firefox",
            "preview",
            "books",
            "pages",
            "textedit",
            "obsidian",
            "notion",
            "acrobat",
            "skim",
            "reeder",
        )
        read_words = (
            ".pdf",
            "docs",
            "document",
            "reader",
            "read",
            "article",
            "paper",
            "книга",
            "документ",
            "статья",
            "читать",
            "pdf",
        )
        communication_words = (
            "telegram",
            "whatsapp",
            "messages",
            "slack",
            "discord",
            "zoom",
            "facetime",
            "meet",
        )
        build_words = (
            "codex",
            "xcode",
            "terminal",
            "cursor",
            "visual studio",
            "pycharm",
            "github",
        )

        if any(word in combined for word in communication_words):
            return "conversation", 0.70
        if any(word in combined for word in build_words):
            return "workbench", 0.64

        confidence = 0.0
        if any(word in app for word in read_apps):
            confidence += 0.54
        if any(word in title for word in read_words):
            confidence += 0.30
        if len(window_title) > 32:
            confidence += 0.08
        if confidence > 0.0:
            return "reading_context", _clip01(confidence)

        return "general", 0.42

    def _load_state(self) -> dict[str, object]:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass
        return {
            "version": CONTEXT_VERSION,
            "updated_at": 0.0,
            "front_app": "",
            "window_title": "",
            "label": "unknown",
            "confidence": 0.0,
            "permission_state": "unknown",
            "error": "",
            "state_path": str(self.state_path),
        }

    def _write_state(self, state: dict[str, object]) -> None:
        tmp_path = self.state_path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_path.replace(self.state_path)
        except OSError as exc:
            self.logger.log(f"Could not write screen context state: {exc}")
