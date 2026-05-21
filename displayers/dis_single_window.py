"""
Single Window Gaze Corrector

A simplified gaze correction application that:
- Uses a single window (no socket communication)
- Allows real-time toggle of gaze correction with 'g' key
- Supports injectable face predictor backends
- Decoupled architecture: FacePredictor -> GazeCorrector
- Calibration mode for camera offset adjustment
"""

from __future__ import annotations

import json
import os
import math
import subprocess
import threading
import time
import cv2
import numpy as np
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - OpenCV fallback for minimal installs
    Image = None
    ImageDraw = None
    ImageFont = None

from utils.logger import Logger
from utils.camera_selection import (
    CameraInfo,
    camera_name,
    is_virtual_camera,
    is_virtual_camera_name,
    list_macos_cameras,
    load_saved_camera_open_id,
    load_saved_camera_name,
    physical_camera_options,
    save_camera_id,
)
from utils.virtual_camera_bridge import VirtualCameraFrameSink
from utils.obs_mjpeg_bridge import ObsMjpegBridge
from displayers.face_predictor import (
    FacePredictor,
    EyeExtractionConfig,
    create_face_predictor,
)
from model_managers.gaze_corrector_v1 import GazeCorrector


################################################################################
# Configuration
################################################################################


UI_FONT_FAMILIES = {
    "rounded": ("/System/Library/Fonts/SFNSRounded.ttf", "/System/Library/Fonts/SFNSRounded.ttf"),
    "system": ("/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/SFNS.ttf"),
    "compact": ("/System/Library/Fonts/SFCompact.ttf", "/System/Library/Fonts/SFCompact.ttf"),
    "mono": ("/System/Library/Fonts/SFNSMono.ttf", "/System/Library/Fonts/SFNSMono.ttf"),
    "serif": ("/System/Library/Fonts/NewYork.ttf", "/System/Library/Fonts/NewYork.ttf"),
}


UI_STYLE_PALETTES = {
    "orange": {"accent": (255, 220, 72), "live": (236, 122, 255), "glow": (64, 82, 92)},
    "ice": {"accent": (255, 230, 130), "live": (255, 164, 92), "glow": (72, 86, 100)},
    "blue": {"accent": (255, 210, 92), "live": (230, 130, 255), "glow": (56, 72, 98)},
    "mint": {"accent": (178, 242, 132), "live": (255, 190, 118), "glow": (42, 82, 66)},
    "violet": {"accent": (255, 148, 222), "live": (128, 214, 255), "glow": (70, 46, 96)},
    "rose": {"accent": (176, 132, 255), "live": (255, 156, 214), "glow": (78, 48, 74)},
    "amber": {"accent": (86, 205, 255), "live": (72, 156, 255), "glow": (66, 72, 44)},
    "matrix": {"accent": (106, 255, 136), "live": (74, 214, 255), "glow": (36, 74, 42)},
    "graphite": {"accent": (230, 230, 222), "live": (255, 210, 128), "glow": (56, 68, 78)},
}

UI_STYLE_NAMES = {
    "orange": ("Cyan", "Циан"),
    "ice": ("Ice", "Лёд"),
    "blue": ("Blue", "Синий"),
    "mint": ("Mint", "Мята"),
    "violet": ("Violet", "Фиолет"),
    "rose": ("Rose", "Роза"),
    "amber": ("Amber", "Янтарь"),
    "matrix": ("Matrix", "Матрица"),
    "graphite": ("Graphite", "Графит"),
}

UI_FONT_NAMES = {
    "rounded": ("Rounded", "Скруглённый"),
    "system": ("System", "Системный"),
    "compact": ("Compact", "Компактный"),
    "mono": ("Mono", "Моно"),
    "serif": ("Serif", "Сериф"),
}


READ_TARGET_RANGE = 0.16
APP_BRAND = "Lolleris"
APP_SUBTITLE = "Local gaze engine"
TRAINING_WINDOW_SIZE = (1040, 680)
SETTINGS_WINDOW_SIZE = (1040, 760)
LOGS_WINDOW_SIZE = (920, 620)
READ_DIAGNOSTICS_WINDOW_SIZE = (1040, 720)
PERFORMANCE_TIERS = [
    ("quality", (1280, 720)),
    ("balanced", (960, 540)),
    ("fast", (768, 432)),
]
PERFORMANCE_HIGH_WATERMARK_SECONDS = 0.055
PERFORMANCE_LOW_WATERMARK_SECONDS = 0.026


@lru_cache(maxsize=96)
def _load_ui_font(size: int, bold: bool = False, font_style: str = "rounded"):
    if ImageFont is None:
        return None
    regular_path, bold_path = UI_FONT_FAMILIES.get(font_style, UI_FONT_FAMILIES["rounded"])
    font_path = bold_path if bold else regular_path
    try:
        return ImageFont.truetype(font_path, size=size)
    except OSError:
        return ImageFont.load_default()


@lru_cache(maxsize=2048)
def _measure_ui_text(text: str, size: int, bold: bool = False, font_style: str = "rounded") -> tuple[int, int]:
    font = _load_ui_font(size, bold, font_style)
    if font is not None and Image is not None and ImageDraw is not None:
        try:
            scratch = Image.new("RGBA", (1, 1))
            draw = ImageDraw.Draw(scratch)
            bbox = draw.textbbox((0, 0), text, font=font, anchor="ls")
            return bbox[2] - bbox[0], bbox[3] - bbox[1]
        except Exception:
            pass
    scale = size / 34.0
    return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0]


@lru_cache(maxsize=1024)
def _render_ui_text_patch(
    text: str,
    size: int,
    color: tuple[int, int, int],
    bold: bool = False,
    font_style: str = "rounded",
) -> tuple[np.ndarray, int, int] | None:
    font = _load_ui_font(size, bold, font_style)
    if font is None or Image is None or ImageDraw is None:
        return None

    try:
        scratch = Image.new("RGBA", (1, 1))
        draw = ImageDraw.Draw(scratch)
        bbox = draw.textbbox((0, 0), text, font=font, anchor="ls")
    except Exception:
        return None

    pad = 3
    patch_w = max(1, bbox[2] - bbox[0] + pad * 2)
    patch_h = max(1, bbox[3] - bbox[1] + pad * 2)
    patch = Image.new("RGBA", (patch_w, patch_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(patch)
    rgb = (int(color[2]), int(color[1]), int(color[0]), 255)
    draw.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=rgb, anchor="ls")
    return np.asarray(patch, dtype=np.float32), bbox[0] - pad, bbox[1] - pad


@dataclass
class DisplayConfig:
    """Configuration for the display application."""

    video_size: tuple[int, int] = (640, 480)
    face_detect_size: tuple[int, int] = (320, 240)
    processing_max_size: tuple[int, int] = (1280, 720)
    window_name: str = APP_BRAND

    @property
    def x_ratio(self) -> float:
        return self.video_size[0] / self.face_detect_size[0]

    @property
    def y_ratio(self) -> float:
        return self.video_size[1] / self.face_detect_size[1]


@dataclass
class CalibrationConfig:
    """Configuration for calibration mode."""

    step_xy: float = 0.5      # cm per key press for X/Y
    step_z: float = 0.5       # cm per key press for Z
    step_focal: float = 10.0  # pixels per key press for focal length


class CameraFrameStream:
    """Continuously read the latest camera frame so processing never builds a backlog."""

    def __init__(self, cap, logger: Logger):
        self.cap = cap
        self.logger = logger
        self.started_at = time.monotonic()
        self._lock = threading.Lock()
        self._running = True
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._last_frame_time = 0.0
        self._failed_reads = 0
        self._thread = threading.Thread(target=self._reader, name="lolleris-camera-stream", daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        while self._running:
            ret, frame = self.cap.read()
            now = time.monotonic()
            with self._lock:
                if ret and frame is not None:
                    self._frame = frame
                    self._frame_id += 1
                    self._last_frame_time = now
                    self._failed_reads = 0
                else:
                    self._failed_reads += 1
            if not ret:
                time.sleep(0.01)

    def snapshot(self) -> tuple[int, np.ndarray | None, float, int]:
        with self._lock:
            frame = self._frame
            frame_id = self._frame_id
            last_frame_time = self._last_frame_time
            failed_reads = self._failed_reads

        age = time.monotonic() - last_frame_time if last_frame_time > 0.0 else 999.0
        return frame_id, frame, age, failed_reads

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=0.5)
        self.cap.release()


################################################################################
# Single Window Gaze Corrector
################################################################################


class SingleWindowGazeCorrector:
    """
    Single-window gaze correction application with real-time toggle.

    This class orchestrates:
    - FacePredictor: Detects faces and extracts eye data
    - GazeCorrector: Applies gaze correction model

    Controls:
        - 'g': Toggle gaze correction on/off
        - 'c': Toggle calibration mode
        - 'q': Quit

    Calibration Mode Controls:
        - Arrow keys: Adjust X/Y offset
        - '+'/'-': Adjust Z offset
        - '['/']': Adjust focal length
        - 'r': Reset to default
    """

    # Arrow key codes (platform-dependent)
    # KEY_UP = 82
    # KEY_DOWN = 84
    # KEY_LEFT = 81
    # KEY_RIGHT = 83
    KEY_UP = 0
    KEY_DOWN = 1
    KEY_LEFT = 2
    KEY_RIGHT = 3

    def __init__(
        self,
        face_predictor: Optional[FacePredictor] = None,
        gaze_corrector: Optional[GazeCorrector] = None,
        display_config: Optional[DisplayConfig] = None,
        calibration_config: Optional[CalibrationConfig] = None,
        camera_id: int = 0,
        config_path: str = "./model_managers/gaze_corrector_v1_01.yaml",
    ):
        self.logger = Logger(self.__class__.__name__)
        self.display_cfg = display_config or DisplayConfig()
        self.calib_cfg = calibration_config or CalibrationConfig()

        # Initialize face predictor (injectable)
        self.face_predictor = face_predictor or create_face_predictor("mediapipe")
        self.logger.log(f"Using face predictor: {self.face_predictor.get_name()}")

        # Initialize gaze corrector (injectable)
        self.gaze_corrector = gaze_corrector or GazeCorrector(config_path=config_path)

        # Eye extraction config (matches model requirements)
        self.eye_config = EyeExtractionConfig()

        # State
        self.gaze_correction_enabled = True
        self.calibration_mode = False
        self.camera_id = camera_id
        self.settings_window_name = self.display_cfg.window_name
        self.should_quit = False
        self._dragging_control: Optional[str] = None
        self._slider_regions: dict[str, tuple[int, int, int, float, float]] = {}
        self._button_regions: dict[str, tuple[int, int, int, int]] = {}
        self.training_window_name = "Lolleris Training"
        self.settings_panel_window_name = "Lolleris Settings"
        self.logs_window_name = "Lolleris Logs"
        self.read_diagnostics_window_name = "Lolleris READ Diagnostics"
        self.training_window_open = False
        self.settings_window_open = False
        self.logs_window_open = False
        self.read_diagnostics_window_open = False
        self._training_window_created = False
        self._settings_window_created = False
        self._logs_window_created = False
        self._read_diagnostics_window_created = False
        self._training_button_regions: dict[str, tuple[int, int, int, int]] = {}
        self._settings_button_regions: dict[str, tuple[int, int, int, int]] = {}
        self._logs_button_regions: dict[str, tuple[int, int, int, int]] = {}
        self._read_diag_button_regions: dict[str, tuple[int, int, int, int]] = {}
        self._settings_slider_regions: dict[str, tuple[int, int, int, float, float]] = {}
        self._dragging_settings_control: Optional[str] = None
        self.control_panel_width = 480
        self.preview_max_size = (1280, 720)
        self._panel_origin_x = 0
        self._last_canvas_size: tuple[int, int] | None = None
        self._pending_window_resize_size: tuple[int, int] | None = None
        self._window_resize_retries = 0
        self.window_visible = True
        self._window_created = False
        self.control_file_path = os.environ.get("GAZE_CONTROL_FILE")
        self.native_request_file_path = os.environ.get("LOLLERIS_NATIVE_REQUEST_FILE")
        self.log_file_path = (
            os.environ.get("LOLLERIS_LOG_FILE")
            or os.path.expanduser("~/Library/Logs/Lolleris/Lolleris.log")
        )
        self.preferences_file_path = (
            os.environ.get("LOLLERIS_PREFERENCES_FILE")
            or os.path.expanduser("~/Library/Application Support/Lolleris/preferences.json")
        )
        self._preferences_mtime = 0.0
        self._ui_theme = "dark"
        self._ui_language = "ru"
        self._ui_style = "orange"
        self._ui_font_style = "rounded"
        self._last_control_mtime = self._initial_control_mtime()
        self._pending_hide_window = False
        self._pending_show_window = False
        self._preview_region: tuple[int, int, int, int] | None = None
        self._dragging_preview_aim = False
        self._aim_target_offsets: tuple[float, float] | None = None
        self._aim_applied_offsets: tuple[float, float] | None = None
        self._aim_save_when_settled = False
        self._last_aim_update = time.monotonic()
        self._aim_visible_until = 0.0
        self._pending_camera_id: Optional[int] = None
        self._pending_camera_label = ""
        self.camera_dropdown_open = False
        self.camera_options: list[CameraInfo] = []
        self._all_camera_options: list[CameraInfo] = []
        saved_camera_label = load_saved_camera_name()
        if saved_camera_label and is_virtual_camera_name(saved_camera_label):
            saved_camera_label = ""
        self.camera_label = saved_camera_label or f"Camera {self.camera_id}"
        self._camera_label_overrides: dict[int, str] = {}
        if saved_camera_label:
            self._camera_label_overrides[self.camera_id] = saved_camera_label
        self._camera_status_message = "Camera ready"
        self._camera_status_until = 0.0
        self._camera_switching = False
        self._camera_refresh_lock = threading.Lock()
        self._camera_refreshing = False
        self._camera_options_refreshed_at = 0.0
        self._camera_refresh_interval = 8.0
        self._camera_live_saved_for_id: Optional[int] = None
        self._next_camera_reopen_at = 0.0
        self._camera_reopen_attempts = 0
        self._camera_service_reset_done = False
        self._performance_tier_index = 0
        self._perf_samples: deque[float] = deque(maxlen=96)
        self._last_perf_tune_time = 0.0
        self._last_perf_log_time = 0.0
        self._apply_performance_tier(log=False)
        self._virtual_camera_sink = VirtualCameraFrameSink()
        self._obs_mjpeg_bridge = ObsMjpegBridge()
        self._obs_mjpeg_bridge.start()
        if self._obs_mjpeg_bridge.enabled:
            self.logger.log(f"OBS MJPEG bridge ready: {self._obs_mjpeg_bridge.url}")
        self.refresh_camera_options(async_refresh=True)

        # Store default values for reset
        self.default_camera_offset = self.gaze_corrector.get_camera_offset()
        self.default_focal_length = self.gaze_corrector.get_focal_length()

    def _initial_control_mtime(self) -> float:
        if not self.control_file_path:
            return 0.0
        try:
            return os.path.getmtime(self.control_file_path)
        except OSError:
            return 0.0

    def create_settings_panel(self) -> None:
        """Create the single application window with camera and controls."""
        cv2.namedWindow(self.display_cfg.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.display_cfg.window_name, self.handle_settings_mouse)
        self.window_visible = True
        self._window_created = True

    def apply_settings_panel(self) -> None:
        """Kept for compatibility with older app loops."""

    def draw_settings_panel(self) -> None:
        """Kept for compatibility; the panel is now drawn into the main canvas."""

    def request_show_window(self) -> None:
        self._pending_show_window = True
        self._pending_hide_window = False

    def request_hide_window(self) -> None:
        self._pending_hide_window = True
        self._pending_show_window = False

    def apply_pending_window_actions(self) -> None:
        """Run window create/destroy outside OpenCV mouse callbacks."""
        if self._pending_hide_window:
            self._pending_hide_window = False
            self.hide_window()
        if self._pending_show_window:
            self._pending_show_window = False
            self.show_window()

    def show_window(self) -> None:
        """Show or recreate the camera window while keeping the camera process alive."""
        if not self._window_created:
            self.create_settings_panel()
        self.window_visible = True
        self._last_canvas_size = None

    def hide_window(self, already_closed: bool = False) -> None:
        """Hide the camera window but keep capture/model processing alive."""
        self.window_visible = False
        self._window_created = False
        self._last_canvas_size = None
        self._dragging_control = None
        self._dragging_preview_aim = False
        self._aim_target_offsets = None
        self._aim_applied_offsets = None
        self._aim_save_when_settled = False
        self._slider_regions.clear()
        self._button_regions.clear()
        if not already_closed:
            try:
                cv2.destroyWindow(self.display_cfg.window_name)
                cv2.waitKey(1)
            except cv2.error:
                pass

    def _apply_camera_options(
        self,
        cameras: list[CameraInfo],
        *,
        refresh_finished: bool = False,
    ) -> None:
        """Update the camera list without blocking the UI thread."""
        with self._camera_refresh_lock:
            active_id = self._pending_camera_id if self._pending_camera_id is not None else self.camera_id
            if cameras:
                self._all_camera_options = list(cameras)
                self.camera_options = self._camera_options_for_display(cameras, active_id)
            elif not self.camera_options:
                self.camera_options = [CameraInfo(self.camera_id, f"Camera {self.camera_id}")]

            active_camera = next((camera for camera in cameras if camera.id == active_id), None)
            active_name = self._camera_label_overrides.get(
                active_id,
                camera_name(active_id, cameras) if cameras else f"Camera {active_id}",
            )
            active_is_hidden_virtual = (
                is_virtual_camera(active_camera)
                if active_camera is not None
                else is_virtual_camera_name(active_name)
            )
            if all(camera.id != active_id for camera in self.camera_options) and not active_is_hidden_virtual:
                self.camera_options.append(CameraInfo(active_id, f"Camera {active_id}"))
                self.camera_options = self._deduplicate_camera_options(self.camera_options, active_id)

            if active_is_hidden_virtual and self.camera_options:
                # OpenCV can remap a real camera to a native slot that macOS
                # names as virtual/stale. Keep the UI label on the requested
                # physical camera, but never queue an automatic switch from this
                # refresh path; doing that can loop and freeze the app.
                label_key = self._camera_label_key(self.camera_label)
                matching_physical = next(
                    (
                        camera
                        for camera in self.camera_options
                        if self._camera_label_key(camera.name) == label_key
                    ),
                    None,
                )
                active_id = matching_physical.id if matching_physical is not None else self.camera_options[0].id

            if not self.camera_options and cameras:
                self.camera_label = self.tr("No physical camera", "Нет физической камеры")
            else:
                self.camera_label = self._camera_label_overrides.get(
                    active_id,
                    camera_name(active_id, self.camera_options),
                )
            self._camera_options_refreshed_at = time.monotonic()
            if refresh_finished:
                self._camera_refreshing = False

    def _start_camera_refresh(self, force: bool = False) -> None:
        with self._camera_refresh_lock:
            if self._camera_refreshing:
                return
            self._camera_refreshing = True

        def worker() -> None:
            cameras = list_macos_cameras(force_refresh=force)
            self._apply_camera_options(cameras, refresh_finished=True)

        threading.Thread(target=worker, name="lolleris-camera-refresh", daemon=True).start()

    @staticmethod
    def _camera_label_key(label: str) -> str:
        return label.replace("\xa0", " ").strip().casefold()

    def _camera_options_for_display(
        self,
        cameras: list[CameraInfo],
        active_id: int,
    ) -> list[CameraInfo]:
        cameras = physical_camera_options(cameras)
        options = [
            camera.with_name(self._camera_label_overrides.get(camera.id, camera.name))
            for camera in cameras
        ]
        return self._deduplicate_camera_options(options, active_id)

    def _deduplicate_camera_options(
        self,
        options: list[CameraInfo],
        active_id: int,
    ) -> list[CameraInfo]:
        """Hide stale native slots after OpenCV remaps a physical camera."""
        active_label = self._camera_label_overrides.get(active_id)
        cleaned: list[CameraInfo] = []
        seen: dict[str, int] = {}
        for camera in options:
            label = self._camera_label_overrides.get(camera.id, camera.name)
            key = self._camera_label_key(label)
            if not key:
                continue
            existing_index = seen.get(key)
            if existing_index is None:
                seen[key] = len(cleaned)
                cleaned.append(camera.with_name(label))
                continue

            if camera.id == active_id:
                cleaned[existing_index] = camera.with_name(label)
                continue

            existing = cleaned[existing_index]
            if existing.id == active_id:
                continue

        active_key = self._camera_label_key(active_label) if active_label else ""
        if (
            active_label
            and active_key not in seen
            and all(camera.id != active_id for camera in cleaned)
        ):
            cleaned.insert(0, CameraInfo(active_id, active_label))
        return cleaned

    def refresh_camera_options(self, force: bool = False, async_refresh: bool = False) -> None:
        """Refresh camera names shown in the in-app selector."""
        with self._camera_refresh_lock:
            is_fresh = (
                bool(self.camera_options)
                and time.monotonic() - self._camera_options_refreshed_at < self._camera_refresh_interval
            )
        if not force and is_fresh:
            return

        if async_refresh:
            self._start_camera_refresh(force=force)
            return

        self._apply_camera_options(list_macos_cameras(force_refresh=force))

    def toggle_camera_dropdown(self) -> None:
        self.camera_dropdown_open = not self.camera_dropdown_open
        if self.camera_dropdown_open:
            self.refresh_camera_options(force=True, async_refresh=True)
            self.logger.log("Camera dropdown opened")

    def request_camera_select(self, camera_id: int, label: str) -> None:
        """Queue a camera switch from the UI; applied in the main loop."""
        self.camera_dropdown_open = False

        if self._camera_switching:
            self._set_camera_status("Camera is already opening", 1.4)
            return

        current_label_key = self._camera_label_key(self.camera_label)
        requested_label_key = self._camera_label_key(label)
        if (
            requested_label_key
            and requested_label_key == current_label_key
            and not is_virtual_camera_name(label)
        ):
            self._camera_label_overrides[self.camera_id] = label
            self.camera_label = label
            self._save_selected_camera()
            self._set_camera_status("Already selected", 1.4)
            return

        self.camera_label = label
        self._set_camera_status(f"Switching to {self._short_label(label, 28)}...", 2.5)
        if camera_id != self.camera_id:
            self._pending_camera_id = camera_id
            self._pending_camera_label = label
            self._camera_switching = True
        else:
            self._camera_label_overrides[self.camera_id] = label
            self._save_selected_camera()
            self._set_camera_status("Already selected", 1.4)

    def _short_camera_label(self, max_chars: int = 25) -> str:
        label = self.camera_label.replace("\xa0", " ")
        return self._short_label(label, max_chars)

    def _short_label(self, label: str, max_chars: int) -> str:
        return label if len(label) <= max_chars else label[: max_chars - 3].rstrip() + "..."

    def _set_camera_status(self, message: str, ttl: float = 2.0) -> None:
        self._camera_status_message = message
        self._camera_status_until = time.monotonic() + ttl

    def _camera_status_text(self) -> str:
        if self._camera_switching:
            return "Opening camera..."
        if self._camera_refreshing:
            return "Scanning cameras..."
        if time.monotonic() < self._camera_status_until:
            return self._camera_status_message
        return f"{self.tr('Selected', 'Выбрана')}: {self._short_camera_label(22)}"

    def _remember_camera_label(self, camera_id: int, label: str) -> None:
        clean_label = label.strip() or f"Camera {camera_id}"
        self._camera_label_overrides[camera_id] = clean_label
        with self._camera_refresh_lock:
            replaced = False
            updated_options: list[CameraInfo] = []
            for camera in self.camera_options:
                if camera.id == camera_id:
                    updated_options.append(camera.with_name(clean_label))
                    replaced = True
                else:
                    updated_options.append(camera)
            if not replaced:
                updated_options.append(CameraInfo(camera_id, clean_label))
            self.camera_options = self._deduplicate_camera_options(updated_options, camera_id)

    def _camera_info_for_id(self, camera_id: int) -> CameraInfo | None:
        with self._camera_refresh_lock:
            cameras = list(self._all_camera_options) + list(self.camera_options)
        return next((camera for camera in cameras if camera.id == camera_id), None)

    def _selected_physical_camera_info(self) -> CameraInfo | None:
        label_key = self._camera_label_key(self.camera_label)
        with self._camera_refresh_lock:
            cameras = list(self._all_camera_options) + list(self.camera_options)

        current_info = next((camera for camera in cameras if camera.id == self.camera_id), None)
        if current_info is not None and not is_virtual_camera(current_info):
            return current_info

        return next(
            (
                camera
                for camera in cameras
                if not is_virtual_camera(camera) and self._camera_label_key(camera.name) == label_key
            ),
            None,
        )

    def _save_selected_camera(self, open_camera_id: int | None = None) -> None:
        if is_virtual_camera_name(self.camera_label):
            return
        info = self._selected_physical_camera_info()
        saved_id = info.id if info is not None else self.camera_id
        save_camera_id(
            saved_id,
            info.name if info is not None else self.camera_label,
            info.unique_id if info is not None else None,
            open_camera_id,
        )

    def _fit_text(self, text: str, max_width: int, size: int, bold: bool = False) -> str:
        if self._measure_text(text, size, bold)[0] <= max_width:
            return text
        trimmed = text
        while len(trimmed) > 4:
            trimmed = trimmed[:-1].rstrip()
            candidate = trimmed + "..."
            if self._measure_text(candidate, size, bold)[0] <= max_width:
                return candidate
        return "..."

    def _measure_text(self, text: str, size: int, bold: bool = False) -> tuple[int, int]:
        return _measure_ui_text(text, size, bold, self._ui_font_style)

    def _draw_text(
        self,
        image: np.ndarray,
        text: str,
        org: tuple[int, int],
        size: int,
        color: tuple[int, int, int],
        bold: bool = False,
    ) -> None:
        """Draw sharper macOS text with a safe OpenCV fallback."""
        rendered = _render_ui_text_patch(text, size, tuple(color), bold, self._ui_font_style)
        if rendered is None:
            scale = size / 34.0
            thickness = 2 if bold else 1
            cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
            return

        x, y = org
        patch_np, offset_x, offset_y = rendered
        left = x + offset_x
        top = y + offset_y
        right = left + patch_np.shape[1]
        bottom = top + patch_np.shape[0]

        dst_left = max(left, 0)
        dst_top = max(top, 0)
        dst_right = min(right, image.shape[1])
        dst_bottom = min(bottom, image.shape[0])
        if dst_right <= dst_left or dst_bottom <= dst_top:
            return

        src_x1 = dst_left - left
        src_y1 = dst_top - top
        src_x2 = src_x1 + (dst_right - dst_left)
        src_y2 = src_y1 + (dst_bottom - dst_top)
        src = patch_np[src_y1:src_y2, src_x1:src_x2]
        alpha = src[:, :, 3:4] / 255.0
        color_bgr = src[:, :, :3][:, :, ::-1]
        roi = image[dst_top:dst_bottom, dst_left:dst_right].astype(np.float32)
        image[dst_top:dst_bottom, dst_left:dst_right] = np.clip(
            color_bgr * alpha + roi * (1.0 - alpha), 0, 255
        ).astype(np.uint8)

    def _draw_round_rect(
        self,
        image: np.ndarray,
        rect: tuple[int, int, int, int],
        color: tuple[int, int, int],
        radius: int = 7,
        border_color: tuple[int, int, int] | None = None,
        border: int = 1,
    ) -> None:
        x1, y1, x2, y2 = rect
        if x2 <= x1 or y2 <= y1:
            return
        radius = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
        if radius == 0:
            cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
        else:
            cv2.rectangle(image, (x1 + radius, y1), (x2 - radius, y2), color, -1)
            cv2.rectangle(image, (x1, y1 + radius), (x2, y2 - radius), color, -1)
            cv2.circle(image, (x1 + radius, y1 + radius), radius, color, -1, cv2.LINE_AA)
            cv2.circle(image, (x2 - radius, y1 + radius), radius, color, -1, cv2.LINE_AA)
            cv2.circle(image, (x1 + radius, y2 - radius), radius, color, -1, cv2.LINE_AA)
            cv2.circle(image, (x2 - radius, y2 - radius), radius, color, -1, cv2.LINE_AA)

        if border_color is not None and border > 0:
            if radius == 0:
                cv2.rectangle(image, (x1, y1), (x2, y2), border_color, border, cv2.LINE_AA)
                return
            cv2.line(image, (x1 + radius, y1), (x2 - radius, y1), border_color, border, cv2.LINE_AA)
            cv2.line(image, (x1 + radius, y2), (x2 - radius, y2), border_color, border, cv2.LINE_AA)
            cv2.line(image, (x1, y1 + radius), (x1, y2 - radius), border_color, border, cv2.LINE_AA)
            cv2.line(image, (x2, y1 + radius), (x2, y2 - radius), border_color, border, cv2.LINE_AA)
            cv2.ellipse(image, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, border_color, border, cv2.LINE_AA)
            cv2.ellipse(image, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, border_color, border, cv2.LINE_AA)
            cv2.ellipse(image, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, border_color, border, cv2.LINE_AA)
            cv2.ellipse(image, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, border_color, border, cv2.LINE_AA)

    def set_correction_enabled(self, enabled: bool) -> None:
        self.gaze_correction_enabled = enabled
        self.gaze_corrector.set_tuning(enabled=enabled)

    def process_control_command(self) -> None:
        """Handle menu-bar commands written by the native macOS launcher."""
        if not self.control_file_path:
            return
        try:
            mtime = os.path.getmtime(self.control_file_path)
        except OSError:
            return
        if mtime <= self._last_control_mtime:
            return
        self._last_control_mtime = mtime

        try:
            with open(self.control_file_path, "r", encoding="utf-8") as f:
                command = f.readline().strip().lower()
        except OSError:
            return

        if command == "show":
            self.request_show_window()
        elif command == "hide":
            self.request_hide_window()
        elif command == "enable":
            self.set_correction_enabled(True)
        elif command == "disable":
            self.set_correction_enabled(False)
        elif command == "toggle":
            self.toggle_correction()
        elif command == "logs":
            self.open_logs()
        elif command in {"read_lab", "read_diagnostics"}:
            self.open_read_diagnostics()
        elif command == "training":
            self.open_training_window()
        elif command == "settings":
            self.open_settings_window()
        elif command == "record_read":
            self.set_ai_training_label("read")
        elif command == "record_live":
            self.set_ai_training_label("live")
        elif command == "record_glance":
            self.set_ai_training_label("glance")
        elif command == "record_stop":
            self.set_ai_training_label(None)
        elif command == "smart_training":
            self.start_smart_training_capture()
        elif command == "auto_training_on":
            self.set_auto_personal_training(True)
        elif command == "auto_training_off":
            self.set_auto_personal_training(False)
        elif command == "auto_training_toggle":
            self.toggle_auto_personal_training()
        elif command == "bootstrap_ai":
            self.bootstrap_offline_personal_ai()
        elif command == "optimize_ai":
            self.bootstrap_offline_personal_ai()
        elif command in {"ai_agent_run", "ae_agent_run"}:
            self.run_ai_personal_agent()
        elif command in {"ai_agent_toggle", "ae_agent_toggle"}:
            self.toggle_ai_personal_agent()
        elif command == "train_ai":
            self.train_personal_ai()
        elif command == "reset_training":
            self.reset_personal_ai_samples()
        elif command == "delete_personal_model":
            self.delete_personal_ai_model()
        elif command == "quit":
            self.request_quit()

    def refresh_preferences(self) -> None:
        try:
            mtime = os.path.getmtime(self.preferences_file_path)
        except OSError:
            return
        if mtime <= self._preferences_mtime:
            return
        self._preferences_mtime = mtime
        try:
            with open(self.preferences_file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return
        theme = str(data.get("theme", "dark")).lower()
        language = str(data.get("language", "ru")).lower()
        style = str(data.get("style", "orange")).lower()
        font_style = str(data.get("font", "rounded")).lower()
        self._ui_theme = "light" if theme == "light" else "dark"
        self._ui_language = "ru" if language == "ru" else "en"
        self._ui_style = style if style in UI_STYLE_PALETTES else "orange"
        self._ui_font_style = font_style if font_style in UI_FONT_FAMILIES else "rounded"

    def tr(self, en: str, ru: str) -> str:
        return ru if self._ui_language == "ru" else en

    def _style_name(self, style: str) -> str:
        en, ru = UI_STYLE_NAMES.get(style, (style.title(), style.title()))
        return self.tr(en, ru)

    def _font_name(self, font_style: str) -> str:
        en, ru = UI_FONT_NAMES.get(font_style, (font_style.title(), font_style.title()))
        return self.tr(en, ru)

    def _training_reason_text(self, reason: str) -> str:
        if self._ui_language != "ru":
            return reason
        if reason == "Ready to train":
            return "Готово к обучению"
        if reason.startswith("Need ") and " more READ samples" in reason:
            count = reason.removeprefix("Need ").split(" more", 1)[0]
            return f"Нужно ещё {count} образцов ЧТЕНИЯ"
        if reason.startswith("Need ") and " more LIVE/LOOK samples" in reason:
            count = reason.removeprefix("Need ").split(" more", 1)[0]
            return f"Нужно ещё {count} образцов LIVE/ВЗГЛЯД"
        return reason

    def _training_label_text(self, label: str) -> str:
        normalized = label.lower()
        if normalized in {"read", "reading"}:
            return self.tr("READ", "ЧТЕНИЕ")
        if normalized in {"glance", "look"}:
            return self.tr("LOOK", "ВЗГЛЯД")
        if normalized == "live":
            return "LIVE"
        return label.upper()

    def _auto_training_status_text(self, state: dict[str, object]) -> str:
        raw_status = str(state.get("auto_status") or "")
        enabled = bool(state.get("auto_training_enabled"))
        label = str(state.get("auto_last_label") or "")
        confidence = float(state.get("auto_last_confidence") or 0.0)
        if self._ui_language != "ru":
            return raw_status or (
                "AI Auto Pilot is collecting clean gaze samples"
                if enabled
                else "AI Auto Pilot is paused"
            )

        raw_lower = raw_status.lower()
        if not enabled or "paused" in raw_lower:
            return "AI-автопилот на паузе"
        if "offline ai bootstrap ready" in raw_lower:
            return "Офлайн-модель собрана без вашего участия"
        if "offline ai bootstrap" in raw_lower:
            return "Офлайн-bootstrap готовит модель без камеры"
        if "training" in raw_lower:
            return "AI-автопилот дообучает локальную модель"
        if "trained model" in raw_lower:
            return "AI-автопилот обновил локальную модель"
        if label:
            return (
                f"AI-автопилот: {self._training_label_text(label)} "
                f"{confidence * 100:.0f}%"
            )
        return "AI-автопилот ищет чистый сегмент взгляда"

    def _ae_agent_status_text(self, state: dict[str, object]) -> str:
        raw_status = str(state.get("ai_status") or state.get("ae_status") or "")
        enabled = bool(state.get("ai_agent_enabled", state.get("ae_agent_enabled")))
        action = str(state.get("ai_last_action") or state.get("ae_last_action") or "")
        if self._ui_language != "ru":
            return raw_status or (
                "AI Agent is active"
                if enabled
                else "AI Agent is paused"
            )

        if not enabled or "paused" in raw_status.lower():
            return "AI-агент на паузе"
        action_lower = action.lower()
        raw_lower = raw_status.lower()
        if "offline_bootstrap" in action_lower or "starter model" in raw_lower:
            return "AI-агент собирает модель без вашего участия"
        if "retrain" in action_lower:
            return "AI-агент сам дообучает модель"
        if "balance_" in action_lower or "waiting for more" in raw_lower:
            label = action_lower.replace("balance_", "").upper()
            return f"AI-агент добирает баланс: {label}"
        if "sync" in action_lower:
            return "AI-агент синхронизировал профиль оптимизации"
        if "monitor" in action_lower:
            return "AI-агент наблюдает, действий не нужно"
        return "AI-агент сам выбирает следующий шаг"

    def _rit_recommendation_text(self, report: dict[str, object], fallback_action: str = "collect_more_trace") -> str:
        action = str(report.get("next_action") or fallback_action)
        raw_recommendation = str(report.get("recommendation") or "")
        if self._ui_language != "ru":
            return raw_recommendation or "RIT Replay is collecting trace."

        messages = {
            "collect_more_trace": "RIT собирает длинную историю перед изменением политики.",
            "wait_for_reading": "RIT видит в основном LIVE; ждём реальное чтение для оптимизации.",
            "tighten_pupil_anchor": "Дрожание выше цели; якорь зрачка будет держаться дольше.",
            "extend_read_phase_memory": "READ часто отпускает замок; нужна длиннее память фазы.",
            "tighten_glance_veto": "В READ попадают боковые взгляды; нужен строже фильтр glance.",
            "raise_lock_floor": "READ найден, но замок слабый; нужно поднять нижний порог фиксации.",
            "collect_passive_context": "Замок здоровый; дальше собираем пассивный экранный контекст.",
            "observe_before_retrain": "RIT пригоден, но нестабилен; продолжаем наблюдение до дообучения.",
        }
        return messages.get(action, "RIT Replay продолжает локальную диагностику.")

    def _screen_context_text(self, context: dict[str, object]) -> str:
        label = str(context.get("label") or "unknown")
        confidence = float(context.get("confidence") or 0.0)
        app_name = str(context.get("front_app") or "").strip()
        if self._ui_language != "ru":
            if not app_name:
                return "Screen context: passive mode"
            return f"Screen context: {app_name} / {label} {confidence * 100:.0f}%"

        labels = {
            "reading_context": "чтение",
            "conversation": "диалог",
            "workbench": "работа",
            "general": "общий режим",
            "context_limited": "ограничен",
            "unknown": "ожидание",
        }
        display_label = labels.get(label, "режим")
        if not app_name:
            return f"Контекст: {display_label}"
        return f"Контекст: {app_name} / {display_label} {confidence * 100:.0f}%"

    def _read_agent_text(self, agent: dict[str, object]) -> str:
        action = str(agent.get("action") or "startup")
        status = str(agent.get("status") or "starting")
        if self._ui_language != "ru":
            return str(agent.get("message") or f"READ Agent: {action}")

        actions = {
            "startup": "запуск",
            "observe": "сбор истории",
            "wait_for_reading": "ждёт чтение",
            "healthy": "замок здоров",
            "repair_baseline": "вернул базу",
            "tighten_pupil_anchor": "укрепил якорь",
            "extend_read_phase_memory": "удлинил память",
            "tighten_glance_veto": "режет glance",
            "raise_lock_floor": "поднял lock",
            "stabilize": "стабилизирует",
            "rollback_bad_repair": "откатил ремонт",
        }
        statuses = {
            "starting": "старт",
            "collecting": "сбор",
            "observe": "наблюдение",
            "ok": "норма",
            "repair": "ремонт",
            "cooldown": "пауза",
        }
        return f"READ-агент: {actions.get(action, action)} / {statuses.get(status, status)}"

    def _read_replay_text(self, replay: dict[str, object]) -> str:
        if not replay:
            return self.tr("Replay: waiting", "Replay: ожидание")
        phase = str(replay.get("phase") or "")
        last_repair = replay.get("last_repair") if isinstance(replay.get("last_repair"), dict) else {}
        if bool(replay.get("rollback_recommended")) or bool(last_repair.get("rollback_recommended")):
            return self.tr("Replay: rollback requested", "Replay: нужен откат")
        if last_repair.get("has_pending"):
            delta = float(last_repair.get("quality_delta") or 0.0)
            after_events = int(last_repair.get("after_events") or 0)
            return self.tr(
                f"Replay: repair {delta * 100:+.0f}% / {after_events} frames",
                f"Replay: ремонт {delta * 100:+.0f}% / {after_events} кадров",
            )
        if phase not in {"ready", ""}:
            return self.tr("Replay: collecting trace", "Replay: собирает трассу")
        quality = float(replay.get("recent_quality") or 0.0)
        trend = float(replay.get("quality_trend") or 0.0)
        return self.tr(
            f"Replay: {quality * 100:.0f}% {trend * 100:+.0f}%",
            f"Replay: {quality * 100:.0f}% {trend * 100:+.0f}%",
        )

    def _read_core_text(self, profile: dict[str, object]) -> str:
        if not profile:
            return self.tr("Core: default", "Ядро: база")
        anchor = float(profile.get("anchor_rigidity") or 1.0) * 100.0
        patience = float(profile.get("release_patience") or 1.0) * 100.0
        veto = float(profile.get("glance_veto") or 1.0) * 100.0
        if self._ui_language != "ru":
            return f"Core A{anchor:.0f} R{patience:.0f} V{veto:.0f}"
        return f"Ядро Я{anchor:.0f} R{patience:.0f} G{veto:.0f}"

    def _eye_neutral_text(self, profile: dict[str, object]) -> str:
        if not profile:
            return self.tr("Neutral: collecting", "Нейтраль: сбор")
        eyes = profile.get("eyes") if isinstance(profile.get("eyes"), dict) else {}
        left = eyes.get("L") if isinstance(eyes.get("L"), dict) else {}
        right = eyes.get("R") if isinstance(eyes.get("R"), dict) else {}
        l_conf = float(left.get("confidence") or 0.0)
        r_conf = float(right.get("confidence") or 0.0)
        if l_conf < 0.12 and r_conf < 0.12:
            return self.tr("Neutral: learning clean READ frames", "Нейтраль: учится на чистом READ")
        l_x = float(left.get("x") or 0.0)
        l_y = float(left.get("y") or 0.0)
        r_x = float(right.get("x") or 0.0)
        r_y = float(right.get("y") or 0.0)
        if self._ui_language != "ru":
            return f"Neutral L {l_x:+.2f}/{l_y:+.2f} {l_conf * 100:.0f}%  R {r_x:+.2f}/{r_y:+.2f} {r_conf * 100:.0f}%"
        return f"Нейтраль L {l_x:+.2f}/{l_y:+.2f} {l_conf * 100:.0f}%  R {r_x:+.2f}/{r_y:+.2f} {r_conf * 100:.0f}%"

    def _ui_palette(self) -> dict[str, tuple[int, int, int]]:
        return UI_STYLE_PALETTES.get(self._ui_style, UI_STYLE_PALETTES["orange"])

    def compose_app_frame(self, frame: np.ndarray) -> np.ndarray:
        """Compose the camera preview and the control panel into one window."""
        self._update_preview_aim_motion()
        frame_h, frame_w = frame.shape[:2]
        max_w, max_h = self.preview_max_size
        scale = min(max_w / max(frame_w, 1), max_h / max(frame_h, 1))
        scale = max(0.25, min(scale, 2.0))
        preview_w = max(1, int(frame_w * scale))
        preview_h = max(1, int(frame_h * scale))

        if (preview_w, preview_h) != (frame_w, frame_h):
            interpolation = cv2.INTER_AREA if preview_w < frame_w or preview_h < frame_h else cv2.INTER_LINEAR
            preview = cv2.resize(frame, (preview_w, preview_h), interpolation=interpolation)
        else:
            preview = frame

        canvas_h = max(preview_h, 720)
        canvas_w = preview_w + self.control_panel_width
        canvas = np.full((canvas_h, canvas_w, 3), (16, 18, 23), dtype=np.uint8)

        preview_y = (canvas_h - preview_h) // 2
        canvas[preview_y:preview_y + preview_h, 0:preview_w] = preview
        self._preview_region = (0, preview_y, preview_w, preview_y + preview_h)
        cv2.rectangle(canvas, (0, preview_y), (preview_w - 1, preview_y + preview_h - 1), (44, 49, 58), 1)

        self._panel_origin_x = preview_w
        cv2.line(canvas, (preview_w, 0), (preview_w, canvas_h), (54, 60, 72), 1, cv2.LINE_AA)
        self.draw_control_panel(canvas, preview_w, canvas_h)
        self._draw_preview_aim_overlay(canvas)

        canvas_size = (canvas_w, canvas_h)
        if self._last_canvas_size != canvas_size:
            cv2.resizeWindow(self.display_cfg.window_name, canvas_w, canvas_h)
            self._last_canvas_size = canvas_size
            self._pending_window_resize_size = canvas_size
            self._window_resize_retries = 12
            self.logger.log(f"Window canvas size set to {canvas_w}x{canvas_h}")

        return canvas

    def _make_inactive_preview_frame(self, message: str) -> np.ndarray:
        """Create a clean preview frame when no physical camera is producing video."""
        width, height = self.display_cfg.video_size
        width = max(width, 1280)
        height = max(height, 720)
        frame = np.full((height, width, 3), (11, 16, 22), dtype=np.uint8)
        for y in range(height):
            shade = int(42 * y / max(1, height - 1))
            frame[y, :, 1] = np.clip(frame[y, :, 1] + shade, 0, 255)
            frame[y, :, 2] = np.clip(frame[y, :, 2] + shade // 2, 0, 255)

        center = (width // 2, height // 2 - 42)
        icon_w = 128
        icon_h = 72
        x1 = center[0] - icon_w // 2
        y1 = center[1] - icon_h // 2
        x2 = center[0] + icon_w // 2
        y2 = center[1] + icon_h // 2
        icon_color = (184, 199, 208)
        cv2.rectangle(frame, (x1, y1), (x2 - 28, y2), icon_color, -1, cv2.LINE_AA)
        pts = np.array([[x2 - 28, center[1] - 22], [x2 + 20, y1 - 6], [x2 + 20, y2 + 6], [x2 - 28, center[1] + 22]])
        cv2.fillConvexPoly(frame, pts, icon_color, cv2.LINE_AA)
        cv2.line(frame, (x1 - 34, y2 + 34), (x2 + 42, y1 - 46), icon_color, 8, cv2.LINE_AA)

        text = self.tr(message, "Нет live-кадра с физической камеры")
        hint = self.tr(
            "Choose another camera or close the app using the camera.",
            "Выберите другую камеру или закройте приложение, которое держит камеру.",
        )
        text_w = self._measure_text(text, 28, True)[0]
        hint_w = self._measure_text(hint, 15, False)[0]
        self._draw_text(frame, text, (max(24, (width - text_w) // 2), center[1] + 92), 28, (238, 242, 246), bold=True)
        self._draw_text(frame, hint, (max(24, (width - hint_w) // 2), center[1] + 126), 15, (160, 172, 184))
        return frame

    def _display_app_frame_and_get_key(self, display_frame: np.ndarray) -> int:
        key = -1
        if self.window_visible:
            if not self._window_created:
                self.create_settings_panel()
            app_frame = self.compose_app_frame(display_frame)
            cv2.imshow(self.display_cfg.window_name, app_frame)
            self._apply_pending_window_resize()
            self._draw_auxiliary_windows()
            try:
                if cv2.getWindowProperty(self.display_cfg.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    self.logger.log("Main window hidden")
                    self.hide_window(already_closed=True)
                    return -1
            except cv2.error:
                self.hide_window(already_closed=True)
                return -1
            key = cv2.waitKeyEx(1)
        return key

    def _draw_auxiliary_windows(self) -> None:
        if self.training_window_open:
            if not self._training_window_created:
                self.open_training_window()
            cv2.imshow(self.training_window_name, self._make_training_window_frame())
            try:
                if cv2.getWindowProperty(self.training_window_name, cv2.WND_PROP_VISIBLE) < 1:
                    self.training_window_open = False
                    self._training_window_created = False
            except cv2.error:
                self.training_window_open = False
                self._training_window_created = False

        if self.settings_window_open:
            if not self._settings_window_created:
                self.open_settings_window()
            cv2.imshow(self.settings_panel_window_name, self._make_settings_window_frame())
            try:
                if cv2.getWindowProperty(self.settings_panel_window_name, cv2.WND_PROP_VISIBLE) < 1:
                    self.settings_window_open = False
                    self._settings_window_created = False
            except cv2.error:
                self.settings_window_open = False
                self._settings_window_created = False

        if self.logs_window_open:
            if not self._logs_window_created:
                self.open_logs()
            cv2.imshow(self.logs_window_name, self._make_logs_window_frame())
            try:
                if cv2.getWindowProperty(self.logs_window_name, cv2.WND_PROP_VISIBLE) < 1:
                    self.logs_window_open = False
                    self._logs_window_created = False
            except cv2.error:
                self.logs_window_open = False
                self._logs_window_created = False

        if self.read_diagnostics_window_open:
            if not self._read_diagnostics_window_created:
                self.open_read_diagnostics()
            cv2.imshow(self.read_diagnostics_window_name, self._make_read_diagnostics_window_frame())
            try:
                if cv2.getWindowProperty(self.read_diagnostics_window_name, cv2.WND_PROP_VISIBLE) < 1:
                    self.read_diagnostics_window_open = False
                    self._read_diagnostics_window_created = False
            except cv2.error:
                self.read_diagnostics_window_open = False
                self._read_diagnostics_window_created = False

    def _draw_window_button(
        self,
        image: np.ndarray,
        regions: dict[str, tuple[int, int, int, int]],
        key: str,
        rect: tuple[int, int, int, int],
        label: str,
        active: bool = False,
        danger: bool = False,
    ) -> None:
        x1, y1, x2, y2 = rect
        accent = self._ui_palette()["accent"]
        fill = (42, 32, 22)
        border = (116, 94, 64)
        text_color = (226, 242, 250)
        if active:
            fill = accent
            border = tuple(min(c + 44, 255) for c in accent)
            text_color = (8, 14, 20)
        if danger:
            fill = (48, 24, 38)
            border = (226, 86, 152)
            text_color = (255, 196, 222)
        self._draw_round_rect(image, rect, fill, 5, border)
        cv2.line(image, (x1 + 8, y1 + 2), (x2 - 8, y1 + 2), tuple(min(c + 28, 255) for c in fill), 1, cv2.LINE_AA)
        size = 14
        while size > 9:
            text_size = self._measure_text(label, size, active)
            if text_size[0] <= x2 - x1 - 14:
                break
            size -= 1
        tx = x1 + (x2 - x1 - text_size[0]) // 2
        ty = y1 + (y2 - y1 + text_size[1]) // 2
        self._draw_text(image, label, (tx, ty), size, text_color, bold=active)
        regions[key] = rect

    def _draw_window_slider(
        self,
        image: np.ndarray,
        regions: dict[str, tuple[int, int, int, float, float]],
        key: str,
        label: str,
        value: float,
        min_value: float,
        max_value: float,
        y: int,
        x1: int,
        x2: int,
        suffix: str = "%",
    ) -> None:
        value = max(min_value, min(value, max_value))
        ratio = 0.0 if max_value == min_value else (value - min_value) / (max_value - min_value)
        knob_x = int(x1 + ratio * (x2 - x1))
        track_y = y + 25
        accent = self._ui_palette()["accent"]
        self._draw_text(image, label, (x1, y), 14, (220, 238, 246), bold=True)
        value_text = f"{value:+.0f}{suffix}" if min_value < 0 else f"{value:.0f}{suffix}"
        self._draw_text(image, value_text, (x2 + 22, y), 14, accent, bold=True)
        cv2.line(image, (x1, track_y), (x2, track_y), (42, 54, 68), 5, cv2.LINE_AA)
        if min_value < 0 < max_value:
            zero_x = int(x1 + (0 - min_value) / (max_value - min_value) * (x2 - x1))
            cv2.line(image, (zero_x, track_y - 10), (zero_x, track_y + 10), (94, 114, 132), 1, cv2.LINE_AA)
            cv2.line(image, (zero_x, track_y), (knob_x, track_y), accent, 5, cv2.LINE_AA)
        else:
            cv2.line(image, (x1, track_y), (knob_x, track_y), accent, 5, cv2.LINE_AA)
        cv2.circle(image, (knob_x, track_y), 12, (6, 10, 16), -1, cv2.LINE_AA)
        cv2.circle(image, (knob_x, track_y), 7, accent, -1, cv2.LINE_AA)
        regions[key] = (x1, track_y, x2, min_value, max_value)

    def _mouse_point_candidates(
        self,
        window_name: str,
        image_size: tuple[int, int] | None,
        x: int,
        y: int,
    ) -> list[tuple[int, int]]:
        """Return likely image-space mouse points for normal and scaled macOS windows."""
        candidates: list[tuple[int, int]] = []

        def add(px: float, py: float) -> None:
            point = (int(round(px)), int(round(py)))
            if point not in candidates:
                candidates.append(point)

        add(x, y)
        if image_size is None:
            return candidates

        image_w, image_h = image_size
        if image_w <= 0 or image_h <= 0:
            return candidates

        try:
            _left, _top, window_w, window_h = cv2.getWindowImageRect(window_name)
        except cv2.error:
            window_w = window_h = 0

        if window_w > 0 and window_h > 0:
            add(x * image_w / window_w, y * image_h / window_h)

        # Retina/high-DPI builds can report logical points while the frame uses pixels.
        add(x * 2.0, y * 2.0)
        add(x * 0.5, y * 0.5)
        return [
            (px, py)
            for px, py in candidates
            if -24 <= px <= image_w + 24 and -24 <= py <= image_h + 24
        ]

    @staticmethod
    def _point_in_rect(x: int, y: int, rect: tuple[int, int, int, int], pad: int = 0) -> bool:
        x1, y1, x2, y2 = rect
        return x1 - pad <= x <= x2 + pad and y1 - pad <= y <= y2 + pad

    def _hit_button(
        self,
        regions: dict[str, tuple[int, int, int, int]],
        candidates: list[tuple[int, int]],
        pad: int = 3,
    ) -> str | None:
        for x, y in candidates:
            for key, rect in regions.items():
                if self._point_in_rect(x, y, rect, pad=pad):
                    return key
        return None

    def _hit_slider(
        self,
        regions: dict[str, tuple[int, int, int, float, float]],
        candidates: list[tuple[int, int]],
        pad_x: int = 18,
        pad_y: int = 20,
    ) -> tuple[str, int] | None:
        for x, y in candidates:
            for key, region in regions.items():
                x1, track_y, x2, _min_value, _max_value = region
                if x1 - pad_x <= x <= x2 + pad_x and track_y - pad_y <= y <= track_y + pad_y:
                    return key, x
        return None

    def _slider_drag_x(
        self,
        regions: dict[str, tuple[int, int, int, float, float]],
        key: str,
        candidates: list[tuple[int, int]],
    ) -> int:
        x1, track_y, x2, _min_value, _max_value = regions[key]
        for x, y in candidates:
            if track_y - 30 <= y <= track_y + 30:
                return max(x1, min(x, x2))
        return max(x1, min(candidates[0][0], x2))

    def _make_training_window_frame(self) -> np.ndarray:
        state = self.gaze_corrector.get_personal_ai_state()
        samples = state.get("samples") if isinstance(state.get("samples"), dict) else {}
        pool = state.get("training_pool") if isinstance(state.get("training_pool"), dict) else {}
        target = int(state.get("target_per_label") or 300)
        recording = state.get("recording_label")
        has_model = bool(state.get("has_model"))
        model_accuracy = float(state.get("model_accuracy") or 0.0)
        model_threshold = float(state.get("model_threshold") or 0.0)
        model_samples = int(state.get("model_samples") or 0)
        pool_total = int(state.get("pool_total") or 0)
        can_train = bool(state.get("can_train"))
        recommended = str(state.get("recommended_label") or "read")
        readiness = float(state.get("readiness_score") or 0.0)
        balance = float(state.get("balance_score") or 0.0)
        warmup_remaining = float(state.get("recording_warmup_remaining_seconds") or 0.0)
        clean_seconds = float(state.get("recording_clean_seconds") or 0.0)
        prediction = state.get("personal_probability")
        auto_enabled = bool(state.get("auto_training_enabled"))
        auto_last_label = str(state.get("auto_last_label") or "")
        auto_confidence = float(state.get("auto_last_confidence") or 0.0)
        auto_status = str(state.get("auto_status") or "")
        ae_enabled = bool(state.get("ai_agent_enabled", state.get("ae_agent_enabled")))
        ae_status = self._ae_agent_status_text(state)
        ae_action = str(state.get("ai_last_action") or state.get("ae_last_action") or "monitor")
        ae_count = int(state.get("ai_decision_count") or state.get("ae_decision_count") or 0)
        rit_report = state.get("rit_report") if isinstance(state.get("rit_report"), dict) else {}
        rit_quality = float(rit_report.get("lock_quality") or 0.0) if isinstance(rit_report, dict) else 0.0
        rit_jitter = float(rit_report.get("pupil_jitter") or 0.0) if isinstance(rit_report, dict) else 0.0
        rit_events = int(rit_report.get("events") or 0) if isinstance(rit_report, dict) else 0
        rit_action = str(rit_report.get("next_action") or "collect_more_trace") if isinstance(rit_report, dict) else "collect_more_trace"
        screen_context = state.get("screen_context") if isinstance(state.get("screen_context"), dict) else {}
        read_agent = state.get("read_agent") if isinstance(state.get("read_agent"), dict) else {}
        read_replay = state.get("read_replay") if isinstance(state.get("read_replay"), dict) else {}
        read_core = state.get("read_core_profile") if isinstance(state.get("read_core_profile"), dict) else {}
        eye_neutral = state.get("eye_neutral_profile") if isinstance(state.get("eye_neutral_profile"), dict) else {}
        status_source = ae_status if ae_enabled else ""
        if not status_source and (auto_status or auto_enabled):
            status_source = self._auto_training_status_text(state)
        status = str(status_source or state.get("last_status") or "Auto Pilot will collect clean examples and train the model.")

        width, height = TRAINING_WINDOW_SIZE
        frame = np.full((height, width, 3), (8, 12, 20), dtype=np.uint8)
        for y in range(frame.shape[0]):
            frame[y, :, 0] = np.minimum(36, frame[y, :, 0] + y // 34)
            frame[y, :, 1] = np.minimum(26, frame[y, :, 1] + y // 80)
            frame[y, :, 2] = np.minimum(42, frame[y, :, 2] + y // 30)
        self._training_button_regions.clear()
        accent = self._ui_palette()["accent"]
        live = self._ui_palette()["live"]
        look = (126, 238, 174)

        if recording:
            active_label = str(recording).upper()
            badge = self.tr(f"WARMUP {warmup_remaining:.0f}s", f"ПОДГОТОВКА {warmup_remaining:.0f}с") if warmup_remaining > 0 else self.tr(f"CAPTURING {active_label}", f"ЗАПИСЬ {active_label}")
        elif ae_enabled:
            badge = self.tr("AI AGENT", "AI-АГЕНТ")
        elif auto_enabled:
            badge = self.tr("AI AUTOPILOT", "AI-АВТОПИЛОТ")
        elif can_train:
            badge = self.tr("READY TO TRAIN", "ГОТОВО К ОБУЧЕНИЮ")
        elif has_model:
            badge = self.tr("MODEL ONLINE", "МОДЕЛЬ ГОТОВА")
        else:
            badge = self.tr("COLLECT DATA", "СОБЕРИТЕ ДАННЫЕ")

        self._draw_text(frame, self.tr("Lolleris AI Training Studio", "AI-студия обучения Lolleris"), (42, 58), 30, (238, 248, 255), bold=True)
        self._draw_text(frame, self.tr("AI agent: decides, optimizes, retrains without supervision.", "AI-агент сам решает, оптимизирует и дообучает без присмотра."), (44, 86), 14, (148, 174, 190))
        badge_w = 184
        self._draw_round_rect(frame, (width - badge_w - 42, 34, width - 42, 66), (22, 31, 42), 5, accent)
        badge_w_text = self._measure_text(badge, 12, True)[0]
        self._draw_text(frame, badge, (width - badge_w - 42 + (badge_w - badge_w_text) // 2, 56), 12, accent, bold=True)
        cv2.line(frame, (42, 102), (260, 102), accent, 2, cv2.LINE_AA)
        cv2.line(frame, (width - 260, 102), (width - 42, 102), live, 2, cv2.LINE_AA)

        left_card = (38, 118, 338, 484)
        mid_card = (360, 118, 682, 484)
        right_card = (704, 118, 1002, 484)
        footer_card = (38, 500, 1002, 622)
        for rect in (left_card, mid_card, right_card, footer_card):
            self._draw_round_rect(frame, rect, (14, 21, 32), 7, (42, 84, 104))

        lx1, ly1, lx2, _ly2 = left_card
        self._draw_text(frame, self.tr("AI Agent", "AI-агент"), (lx1 + 22, ly1 + 34), 19, (238, 248, 255), bold=True)
        self._draw_text(frame, self.tr("Autonomous AI controller", "Автономный AI-контроллер"), (lx1 + 22, ly1 + 68), 12, (144, 164, 180))
        next_color = {"read": accent, "live": live, "glance": look}.get(recommended, accent)
        next_label = self._training_label_text(recommended)
        auto_state_text = "AI" if ae_enabled else (self.tr("ON", "ВКЛ") if auto_enabled else self.tr("OFF", "ВЫКЛ"))
        self._draw_text(frame, auto_state_text, (lx1 + 22, ly1 + 110), 36, accent if auto_enabled else (156, 170, 184), bold=True)
        self._draw_text(frame, self.tr(f"Needs more: {next_label}", f"Нужен класс: {next_label}"), (lx1 + 122, ly1 + 100), 13, next_color, bold=True)
        if auto_last_label:
            last_label = self._training_label_text(auto_last_label)
            last_line = self.tr(
                f"Last AI sample: {last_label} / {auto_confidence * 100:.0f}%",
                f"Последний: {last_label} / {auto_confidence * 100:.0f}%",
            )
        else:
            last_line = self.tr("No autonomous samples yet", "Автообразцов пока нет")
        decision_line = self.tr(
            f"Decision: {ae_action} / cycle {ae_count}",
            f"Решение: {ae_action} / цикл {ae_count}",
        )
        self._draw_text(frame, self._fit_text(decision_line, 188, 12), (lx1 + 122, ly1 + 124), 12, (188, 206, 218))
        if recording:
            timer = self.tr(f"Warmup {warmup_remaining:.1f}s", f"Подготовка {warmup_remaining:.1f}с") if warmup_remaining > 0 else self.tr(f"Clean capture {clean_seconds:.1f}s", f"Чистая запись {clean_seconds:.1f}с")
        elif ae_enabled:
            timer = self.tr("Agent runs decisions without supervision.", "Агент принимает решения без присмотра.")
        elif auto_enabled:
            timer = self.tr("Runs quietly while you use the app.", "Работает тихо, пока вы пользуетесь приложением.")
        else:
            timer = self.tr("Paused. Manual capture still works.", "Пауза. Ручной сбор всё ещё работает.")
        self._draw_text(frame, self._fit_text(timer, 236, 14), (lx1 + 22, ly1 + 144), 14, (188, 206, 218), bold=True)
        self._draw_text(frame, self._fit_text(status, 240, 12), (lx1 + 22, ly1 + 174), 12, (136, 156, 172))
        self._draw_window_button(frame, self._training_button_regions, "train_ai_run_top", (lx1 + 22, ly1 + 208, lx2 - 22, ly1 + 250), self.tr("RUN AI DECISION", "ЗАПУСТИТЬ AI"), ae_enabled)
        self._draw_window_button(frame, self._training_button_regions, "train_read", (lx1 + 22, ly1 + 270, lx1 + 100, ly1 + 310), self.tr("READ", "ЧТЕНИЕ"), recording == "read")
        self._draw_window_button(frame, self._training_button_regions, "train_live", (lx1 + 112, ly1 + 270, lx1 + 190, ly1 + 310), "LIVE", recording == "live")
        self._draw_window_button(frame, self._training_button_regions, "train_look", (lx1 + 202, ly1 + 270, lx2 - 22, ly1 + 310), self.tr("LOOK", "ВЗГЛЯД"), recording == "glance")
        manual_label = self.tr("SMART MANUAL", "УМНЫЙ РУЧНОЙ")
        manual_key = "train_stop_top" if recording else "train_smart_top"
        self._draw_window_button(frame, self._training_button_regions, manual_key, (lx1 + 22, ly1 + 324, lx2 - 22, ly1 + 358), manual_label if not recording else self.tr("STOP CAPTURE", "ОСТАНОВИТЬ"), bool(recording), danger=bool(recording))

        mx1, my1, mx2, _my2 = mid_card
        self._draw_text(frame, self.tr("Dataset Balance", "Баланс датасета"), (mx1 + 22, my1 + 34), 19, (238, 248, 255), bold=True)
        self._draw_text(frame, self.tr(f"Current session + saved memory: {pool_total} samples", f"Текущая сессия + память: {pool_total} образцов"), (mx1 + 22, my1 + 62), 12, (144, 164, 180))
        count_rows = [
            (self.tr("READ", "ЧТЕНИЕ"), "read", accent, self.tr("screen reading / centered scan", "чтение с экрана / центр")),
            ("LIVE", "live", live, self.tr("natural conversation", "обычный живой взгляд")),
            (self.tr("LOOK", "ВЗГЛЯД"), "glance", look, self.tr("intentional side glances", "короткие взгляды в сторону")),
        ]
        row_y = my1 + 88
        for label, key, color, description in count_rows:
            current = int(samples.get(key, 0))
            total = int(pool.get(key, current))
            ratio = max(0.0, min(total / max(target, 1), 1.0))
            self._draw_text(frame, label, (mx1 + 22, row_y), 15, color, bold=True)
            self._draw_text(frame, description, (mx1 + 82, row_y), 11, (126, 146, 162))
            cv2.line(frame, (mx1 + 22, row_y + 24), (mx2 - 28, row_y + 24), (42, 54, 68), 8, cv2.LINE_AA)
            cv2.line(frame, (mx1 + 22, row_y + 24), (int(mx1 + 22 + ratio * (mx2 - mx1 - 50)), row_y + 24), color, 8, cv2.LINE_AA)
            self._draw_text(frame, self.tr(f"session {current}  total {total}/{target}", f"сессия {current}  всего {total}/{target}"), (mx1 + 22, row_y + 48), 11, (182, 200, 212))
            row_y += 70
        self._draw_text(frame, self.tr(f"Readiness {readiness * 100:.0f}%", f"Готовность {readiness * 100:.0f}%"), (mx1 + 22, my1 + 306), 11, (182, 200, 212))
        cv2.line(frame, (mx1 + 22, my1 + 320), (mx2 - 28, my1 + 320), (42, 54, 68), 7, cv2.LINE_AA)
        cv2.line(frame, (mx1 + 22, my1 + 320), (int(mx1 + 22 + readiness * (mx2 - mx1 - 50)), my1 + 320), accent, 7, cv2.LINE_AA)
        self._draw_text(frame, self.tr(f"Balance {balance * 100:.0f}%", f"Баланс {balance * 100:.0f}%"), (mx1 + 22, my1 + 338), 11, (182, 200, 212))
        cv2.line(frame, (mx1 + 22, my1 + 352), (mx2 - 28, my1 + 352), (42, 54, 68), 7, cv2.LINE_AA)
        cv2.line(frame, (mx1 + 22, my1 + 352), (int(mx1 + 22 + balance * (mx2 - mx1 - 50)), my1 + 352), live, 7, cv2.LINE_AA)

        rx1, ry1, rx2, _ry2 = right_card
        self._draw_text(frame, self.tr("Local Model", "Локальная модель"), (rx1 + 22, ry1 + 34), 19, (238, 248, 255), bold=True)
        model_line = self.tr(f"Online, fit {model_accuracy * 100:.0f}%", f"Активна, точность {model_accuracy * 100:.0f}%") if has_model else self.tr("No active model", "Нет активной модели")
        self._draw_text(frame, model_line, (rx1 + 22, ry1 + 70), 18, accent if has_model else (174, 190, 204), bold=True)
        fit_ratio = model_accuracy if has_model else readiness
        cv2.line(frame, (rx1 + 22, ry1 + 102), (rx2 - 22, ry1 + 102), (42, 54, 68), 9, cv2.LINE_AA)
        cv2.line(frame, (rx1 + 22, ry1 + 102), (int(rx1 + 22 + max(0.0, min(fit_ratio, 1.0)) * (rx2 - rx1 - 44)), ry1 + 102), accent, 9, cv2.LINE_AA)
        self._draw_text(frame, self.tr(f"Model samples: {model_samples}", f"Образцы модели: {model_samples}"), (rx1 + 22, ry1 + 142), 13, (190, 208, 220))
        self._draw_text(frame, self.tr(f"Threshold: {model_threshold:.2f}", f"Порог: {model_threshold:.2f}") if has_model else self.tr("Threshold: pending", "Порог: нет модели"), (rx1 + 22, ry1 + 168), 13, (190, 208, 220))
        if isinstance(prediction, (int, float)):
            self._draw_text(frame, self.tr(f"Live signal: {float(prediction) * 100:.0f}%", f"Live-сигнал: {float(prediction) * 100:.0f}%"), (rx1 + 22, ry1 + 194), 13, live, bold=True)
        else:
            self._draw_text(frame, self.tr("Live signal: waiting for model", "Live-сигнал: ждём модель"), (rx1 + 22, ry1 + 194), 13, (126, 146, 162))
        rit_line = self.tr(
            f"RIT Replay: lock {rit_quality * 100:.0f}%  jitter {rit_jitter:.4f}  n={rit_events}",
            f"RIT Replay: замок {rit_quality * 100:.0f}%  дрожь {rit_jitter:.4f}  n={rit_events}",
        )
        rit_note = self._rit_recommendation_text(rit_report, rit_action)
        context_line = self._screen_context_text(screen_context)
        read_agent_line = (
            f"{self._read_agent_text(read_agent)} · "
            f"{self._read_replay_text(read_replay)} · "
            f"{self._read_core_text(read_core)} · "
            f"{self._eye_neutral_text(eye_neutral)}"
        )
        self._draw_text(frame, self._fit_text(rit_line, rx2 - rx1 - 46, 11), (rx1 + 22, ry1 + 222), 11, accent if rit_quality >= 0.72 else (255, 210, 92))
        self._draw_text(frame, self._fit_text(rit_note, rx2 - rx1 - 46, 10), (rx1 + 22, ry1 + 240), 10, (148, 170, 186))
        self._draw_text(frame, self._fit_text(context_line, rx2 - rx1 - 46, 10), (rx1 + 22, ry1 + 256), 10, (134, 204, 218))
        self._draw_text(frame, self._fit_text(read_agent_line, rx2 - rx1 - 46, 10), (rx1 + 22, ry1 + 270), 10, accent, bold=True)
        split_x = rx1 + (rx2 - rx1) // 2
        train_label = self.tr("TRAIN", "ОБУЧИТЬ") if can_train else self.tr("LATER", "ПОЗЖЕ")
        self._draw_window_button(frame, self._training_button_regions, "train_offline_model_card", (rx1 + 22, ry1 + 288, split_x - 8, ry1 + 328), self.tr("WITHOUT ME", "БЕЗ МЕНЯ"), not has_model)
        self._draw_window_button(frame, self._training_button_regions, "train_model_card", (split_x + 8, ry1 + 288, rx2 - 22, ry1 + 328), train_label, can_train)
        self._draw_window_button(frame, self._training_button_regions, "train_delete_model", (rx1 + 22, ry1 + 342, rx2 - 22, ry1 + 378), self.tr("DELETE MODEL", "УДАЛИТЬ МОДЕЛЬ"), False, danger=True)

        fx1, fy1, fx2, _fy2 = footer_card
        self._draw_text(frame, self.tr("Autonomous Training Protocol", "Протокол автономного обучения"), (fx1 + 22, fy1 + 32), 18, (238, 248, 255), bold=True)
        reason = self._training_reason_text(str(state.get("can_train_reason") or ""))
        self._draw_text(frame, self._fit_text(reason, 330, 13), (fx2 - 360, fy1 + 32), 13, accent if can_train else (174, 190, 204), bold=True)
        steps = [
            ("1", self.tr("SENSE", "АНАЛИЗ"), self.tr("AI reads gaze motion in the background.", "AI фоном читает микродвижения взгляда.")),
            ("2", self.tr("FILTER", "ФИЛЬТР"), self.tr("Only confident clean segments become samples.", "В датасет попадают только чистые сегменты.")),
            ("3", self.tr("BALANCE", "БАЛАНС"), self.tr("Classes stay even: read, live, side look.", "Классы держатся ровно: чтение, live, взгляд.")),
            ("4", self.tr("RETRAIN", "ДООБУЧ."), self.tr("Local model refreshes itself when enough data appears.", "Локальная модель обновляется сама.")),
        ]
        for index, (num, title, body) in enumerate(steps):
            x = fx1 + 24 + index * 232
            self._draw_round_rect(frame, (x, fy1 + 50, x + 30, fy1 + 80), (28, 38, 52), 4, accent)
            self._draw_text(frame, num, (x + 10, fy1 + 72), 14, accent, bold=True)
            self._draw_text(frame, title, (x + 42, fy1 + 64), 12, (226, 240, 248), bold=True)
            self._draw_text(frame, self._fit_text(body, 170, 10), (x + 42, fy1 + 84), 10, (136, 156, 172))

        yb = 632
        ae_bottom = self.tr("AI ON", "AI ВКЛ") if ae_enabled else self.tr("AI OFF", "AI ВЫКЛ")
        auto_bottom = self.tr("AUTO ON", "АВТО ВКЛ") if auto_enabled else self.tr("AUTO OFF", "АВТО ВЫКЛ")
        self._draw_window_button(frame, self._training_button_regions, "train_ai_toggle", (38, yb, 168, yb + 36), ae_bottom, ae_enabled)
        self._draw_window_button(frame, self._training_button_regions, "train_auto_toggle", (180, yb, 306, yb + 36), auto_bottom, auto_enabled)
        self._draw_window_button(frame, self._training_button_regions, "train_offline_model", (318, yb, 464, yb + 36), self.tr("WITHOUT ME", "БЕЗ МЕНЯ"), not has_model)
        self._draw_window_button(frame, self._training_button_regions, "train_reset", (476, yb, 620, yb + 36), self.tr("RESET SESSION", "СБРОС СЕССИИ"), False, danger=True)
        self._draw_window_button(frame, self._training_button_regions, "train_read_lab", (632, yb, 762, yb + 36), self.tr("READ LAB", "READ ЛАБ"), False)
        self._draw_window_button(frame, self._training_button_regions, "train_logs", (774, yb, 884, yb + 36), self.tr("LOGS", "ЛОГИ"), False)
        self._draw_window_button(frame, self._training_button_regions, "train_close", (896, yb, 1002, yb + 36), self.tr("CLOSE", "ЗАКРЫТЬ"), False)
        return frame

    def _make_settings_window_frame(self) -> np.ndarray:
        tuning = self.gaze_corrector.get_tuning()
        width, height = SETTINGS_WINDOW_SIZE
        frame = np.full((height, width, 3), (9, 13, 21), dtype=np.uint8)
        for y in range(height):
            frame[y, :, 0] = np.minimum(38, frame[y, :, 0] + y // 34)
            frame[y, :, 1] = np.minimum(28, frame[y, :, 1] + y // 72)
            frame[y, :, 2] = np.minimum(44, frame[y, :, 2] + y // 38)
        self._settings_button_regions.clear()
        self._settings_slider_regions.clear()
        accent = self._ui_palette()["accent"]
        live = self._ui_palette()["live"]
        primary = (238, 248, 255)
        muted = (148, 174, 190)

        self._draw_text(frame, self.tr("Lolleris Settings", "Настройки Lolleris"), (42, 58), 30, primary, bold=True)
        self._draw_text(
            frame,
            self.tr(
                "Language, correction tuning, visual themes, palettes, and interface type.",
                "Язык, коррекция взгляда, темы, палитры и стиль интерфейса.",
            ),
            (44, 86),
            14,
            muted,
        )
        active_label = self.tr("RUSSIAN UI", "РУССКИЙ ИНТЕРФЕЙС") if self._ui_language == "ru" else "ENGLISH UI"
        badge_w = 190
        self._draw_round_rect(frame, (width - badge_w - 42, 34, width - 42, 66), (22, 31, 42), 5, accent)
        badge_text_w = self._measure_text(active_label, 12, True)[0]
        self._draw_text(frame, active_label, (width - badge_w - 42 + (badge_w - badge_text_w) // 2, 56), 12, accent, bold=True)
        cv2.line(frame, (42, 102), (270, 102), accent, 2, cv2.LINE_AA)
        cv2.line(frame, (width - 270, 102), (width - 42, 102), live, 2, cv2.LINE_AA)

        tune_card = (38, 118, 510, 574)
        style_card = (532, 118, 1002, 574)
        footer_card = (38, 592, 1002, 704)
        for rect in (tune_card, style_card, footer_card):
            self._draw_round_rect(frame, rect, (14, 21, 32), 7, (42, 84, 104))

        tx1, ty1, tx2, _ty2 = tune_card
        self._draw_text(frame, self.tr("Correction", "Коррекция"), (tx1 + 24, ty1 + 34), 20, primary, bold=True)
        self._draw_text(
            frame,
            self.tr("Fine tune the actual gaze engine.", "Тонкая настройка самого движка взгляда."),
            (tx1 + 24, ty1 + 62),
            12,
            muted,
        )

        sliders = [
            ("strength", self.tr("Correction power", "Сила коррекции"), tuning.strength * 100.0, 0.0, 150.0, "%"),
            ("read_y", self.tr("Reading direction shift", "Сдвиг направления чтения"), tuning.read_target_y / READ_TARGET_RANGE * 100.0, -100.0, 100.0, "%"),
            ("stabilizer", self.tr("Read lock", "Фиксация чтения"), tuning.reading_stabilizer * 100.0, 0.0, 100.0, "%"),
            ("smooth", self.tr("Temporal smoothing", "Плавность во времени"), tuning.smoothing * 100.0, 0.0, 100.0, "%"),
            ("live", self.tr("Natural eye motion", "Живое движение глаз"), tuning.natural_motion * 100.0, 0.0, 100.0, "%"),
            ("read_floor", self.tr("READ lock floor", "Нижний порог READ"), tuning.read_lock_floor * 100.0, 88.0, 99.5, "%"),
            ("read_patience", self.tr("Release patience", "Терпение release"), tuning.read_release_patience * 100.0, 55.0, 185.0, "%"),
            ("read_rigidity", self.tr("Pupil anchor rigidity", "Жёсткость якоря"), tuning.read_anchor_rigidity * 100.0, 60.0, 160.0, "%"),
            ("read_veto", self.tr("Glance veto", "Фильтр glance"), tuning.read_glance_veto * 100.0, 65.0, 170.0, "%"),
            ("read_guard", self.tr("Retarget guard", "Защита retarget"), tuning.read_retarget_guard * 100.0, 70.0, 160.0, "%"),
        ]
        y = ty1 + 94
        for key, label, value, min_value, max_value, suffix in sliders:
            self._draw_window_slider(frame, self._settings_slider_regions, key, label, value, min_value, max_value, y, tx1 + 28, tx2 - 134, suffix)
            y += 42

        sx1, sy1, sx2, _sy2 = style_card
        self._draw_text(frame, self.tr("Interface", "Интерфейс"), (sx1 + 24, sy1 + 34), 20, primary, bold=True)
        self._draw_text(
            frame,
            self.tr("Switch language and redesign the cockpit without restarting.", "Меняйте язык и дизайн без перезапуска."),
            (sx1 + 24, sy1 + 62),
            12,
            muted,
        )

        self._draw_text(frame, self.tr("Language", "Язык"), (sx1 + 24, sy1 + 104), 13, muted, bold=True)
        self._draw_window_button(frame, self._settings_button_regions, "language_ru", (sx1 + 24, sy1 + 116, sx1 + 142, sy1 + 154), "Русский", self._ui_language == "ru")
        self._draw_window_button(frame, self._settings_button_regions, "language_en", (sx1 + 154, sy1 + 116, sx1 + 272, sy1 + 154), "English", self._ui_language == "en")

        self._draw_text(frame, self.tr("Theme", "Тема"), (sx1 + 24, sy1 + 186), 13, muted, bold=True)
        self._draw_window_button(frame, self._settings_button_regions, "theme_dark", (sx1 + 24, sy1 + 198, sx1 + 142, sy1 + 236), self.tr("Dark", "Тёмная"), self._ui_theme == "dark")
        self._draw_window_button(frame, self._settings_button_regions, "theme_light", (sx1 + 154, sy1 + 198, sx1 + 272, sy1 + 236), self.tr("Light", "Светлая"), self._ui_theme == "light")

        self._draw_text(frame, self.tr("Color preset", "Цветовой стиль"), (sx1 + 24, sy1 + 268), 13, muted, bold=True)
        style_keys = ["orange", "ice", "blue", "mint", "violet", "rose", "amber", "matrix", "graphite"]
        button_w = 132
        button_h = 34
        gap = 10
        for index, style in enumerate(style_keys):
            row = index // 3
            col = index % 3
            bx1 = sx1 + 24 + col * (button_w + gap)
            by1 = sy1 + 282 + row * 44
            self._draw_window_button(
                frame,
                self._settings_button_regions,
                f"style_{style}",
                (bx1, by1, bx1 + button_w, by1 + button_h),
                self._style_name(style),
                self._ui_style == style,
            )
            swatch = UI_STYLE_PALETTES[style]["accent"]
            cv2.circle(frame, (bx1 + 12, by1 + 17), 5, swatch, -1, cv2.LINE_AA)

        fx1, fy1, fx2, _fy2 = footer_card
        self._draw_text(frame, self.tr("Typography", "Шрифт"), (fx1 + 24, fy1 + 34), 18, primary, bold=True)
        font_keys = ["rounded", "system", "compact", "mono", "serif"]
        font_button_w = 142
        for index, font_key in enumerate(font_keys):
            bx1 = fx1 + 24 + index * (font_button_w + 10)
            self._draw_window_button(
                frame,
                self._settings_button_regions,
                f"font_{font_key}",
                (bx1, fy1 + 52, bx1 + font_button_w, fy1 + 90),
                self._font_name(font_key),
                self._ui_font_style == font_key,
            )

        self._draw_window_button(frame, self._settings_button_regions, "settings_reset", (38, 718, 204, 752), self.tr("Reset Tuning", "Сбросить коррекцию"), False, danger=True)
        self._draw_window_button(frame, self._settings_button_regions, "settings_close", (842, 718, 1002, 752), self.tr("Close", "Закрыть"), False)
        cv2.line(frame, (42, 584), (1002, 584), accent, 1, cv2.LINE_AA)
        return frame

    def _read_recent_log_lines(self, limit: int = 80) -> list[str]:
        log_path = os.path.expanduser(self.log_file_path)
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                lines = [line.rstrip() for line in f.readlines()]
        except OSError:
            return []
        return [line for line in lines[-limit:] if line.strip()]

    def _log_line_parts(self, line: str) -> tuple[str, str, str, str]:
        clean = line.strip()
        lower = clean.lower()
        if (
            len(clean) > 24
            and clean[4:5] == "-"
            and clean[13:14] == ":"
        ):
            stamp = clean[11:23]
            source = "runtime"
            message = clean[24:]
            if "+[" in clean and "]: " in clean:
                source = clean.split("+[", 1)[1].split("]:", 1)[0]
                message = clean.split("]:", 1)[1].strip()
        else:
            stamp = "--:--:--.---"
            source = "system"
            message = clean

        if clean.startswith("E") or any(word in lower for word in ("error", "failed", "blocked", "traceback", "could not")):
            level = "ERROR"
        elif clean.startswith("W") or "warning" in lower or "warn" in lower:
            level = "WARN"
        elif "camera" in lower or "avfoundation" in lower:
            level = "CAM"
        elif any(word in lower for word in ("model", "training", "ai", "gaze")):
            level = "AI"
        elif any(word in lower for word in ("ready", "opened", "loaded", "success", "enabled")):
            level = "OK"
        else:
            level = "INFO"
        return stamp, source, message, level

    def _log_level_colors(self, level: str) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        accent = self._ui_palette()["accent"]
        if level == "ERROR":
            return (46, 26, 40), (255, 118, 168)
        if level == "WARN":
            return (46, 42, 24), (250, 212, 94)
        if level == "CAM":
            return (24, 42, 50), (112, 218, 248)
        if level == "AI":
            return (42, 28, 52), self._ui_palette()["live"]
        if level == "OK":
            return (24, 46, 38), (132, 238, 176)
        return (24, 33, 44), accent

    def _make_logs_window_frame(self) -> np.ndarray:
        width, height = LOGS_WINDOW_SIZE
        frame = np.full((height, width, 3), (20, 14, 9), dtype=np.uint8)
        for y in range(height):
            frame[y, :, 0] = np.minimum(44, frame[y, :, 0] + y // 28)
            frame[y, :, 1] = np.minimum(30, frame[y, :, 1] + y // 60)
            frame[y, :, 2] = np.minimum(18, frame[y, :, 2] + y // 120)

        self._logs_button_regions.clear()
        accent = self._ui_palette()["accent"]
        live = self._ui_palette()["live"]
        log_path = os.path.expanduser(self.log_file_path)
        lines = self._read_recent_log_lines()
        visible_lines = lines[-17:]

        self._draw_text(frame, self.tr("Lolleris Logs", "Логи Lolleris"), (42, 58), 30, (238, 248, 255), bold=True)
        self._draw_text(frame, self.tr("Live runtime events, camera state, model status, and errors.", "События приложения, состояние камеры, модели и ошибки."), (44, 86), 14, (148, 174, 190))
        badge = self.tr("LIVE VIEW", "ЖИВОЙ ПРОСМОТР")
        badge_w = 118
        self._draw_round_rect(frame, (width - badge_w - 42, 34, width - 42, 66), (36, 26, 18), 5, accent)
        self._draw_text(frame, badge, (width - badge_w - 18, 56), 13, accent, bold=True)

        self._draw_round_rect(frame, (38, 112, width - 38, 532), (28, 20, 14), 7, (118, 96, 58))
        cv2.line(frame, (54, 136), (width - 54, 136), accent, 1, cv2.LINE_AA)
        self._draw_text(frame, self.tr("TIME", "ВРЕМЯ"), (64, 130), 10, (116, 142, 158), bold=True)
        self._draw_text(frame, self.tr("SOURCE", "ИСТОЧНИК"), (164, 130), 10, (116, 142, 158), bold=True)
        self._draw_text(frame, self.tr("EVENT", "СОБЫТИЕ"), (300, 130), 10, (116, 142, 158), bold=True)

        if not visible_lines:
            self._draw_text(frame, self.tr("No log events yet.", "Пока нет событий."), (64, 226), 20, (222, 236, 246), bold=True)
            self._draw_text(frame, self._fit_text(log_path, width - 128, 12), (64, 254), 12, (136, 156, 172))
        else:
            row_y = 158
            row_h = 22
            for index, line in enumerate(visible_lines):
                y1 = row_y + index * row_h
                y2 = y1 + row_h - 3
                stamp, source, message, level = self._log_line_parts(line)
                fill, color = self._log_level_colors(level)
                row_bg = (30, 22, 16) if index % 2 == 0 else (24, 18, 13)
                cv2.rectangle(frame, (52, y1 - 14), (width - 54, y2), row_bg, -1)
                self._draw_round_rect(frame, (64, y1 - 12, 116, y2 - 1), fill, 4, color)
                level_w = self._measure_text(level, 9, True)[0]
                self._draw_text(frame, level, (64 + (52 - level_w) // 2, y1 + 1), 9, color, bold=True)
                self._draw_text(frame, stamp, (130, y1 + 1), 10, (132, 152, 168))
                self._draw_text(frame, self._fit_text(source, 104, 10, bold=True), (218, y1 + 1), 10, (190, 212, 224), bold=True)
                message = self._fit_text(message, width - 370, 12)
                self._draw_text(frame, message, (332, y1 + 2), 12, (226, 238, 246))

        path_label = self._fit_text(log_path, width - 210, 11)
        self._draw_text(frame, path_label, (42, 556), 11, (126, 146, 162))
        self._draw_window_button(frame, self._logs_button_regions, "logs_refresh", (42, 572, 178, 608), self.tr("REFRESH", "ОБНОВИТЬ"), False)
        self._draw_window_button(frame, self._logs_button_regions, "logs_open_file", (194, 572, 352, 608), self.tr("OPEN FILE", "ОТКРЫТЬ ФАЙЛ"), False)
        self._draw_window_button(frame, self._logs_button_regions, "logs_reveal", (368, 572, 526, 608), self.tr("REVEAL", "ПОКАЗАТЬ"), False)
        self._draw_window_button(frame, self._logs_button_regions, "logs_close", (width - 194, 572, width - 42, 608), self.tr("CLOSE", "ЗАКРЫТЬ"), False)
        cv2.line(frame, (width - 180, 92), (width - 42, 92), live, 1, cv2.LINE_AA)
        return frame

    def _read_diag_reasons(
        self,
        detector: dict[str, object],
        report: dict[str, object],
        agent: dict[str, object],
    ) -> list[tuple[str, str]]:
        features = detector.get("features") if isinstance(detector.get("features"), dict) else {}
        score = float(detector.get("score") or 0.0)
        hold = float(detector.get("effective_hold") or 0.0)
        release = float(detector.get("release") or 0.0)
        release_remaining = float(detector.get("release_remaining") or 0.0)
        center = float(features.get("center_score") or 0.0)
        side = float(features.get("side_score") or 0.0)
        directness = max(
            float(features.get("path_direct_ratio") or 0.0),
            float(features.get("recent_direct_ratio") or 0.0),
            float(features.get("fresh_direct_ratio") or 0.0),
        )
        bidirectional = float(features.get("bidirectional_ratio") or 0.0)
        active_steps = float(features.get("active_step_count") or 0.0)
        small_steps = float(features.get("small_step_count") or 0.0)
        sign_changes = float(features.get("sign_changes") or 0.0)
        vertical_motion = float(features.get("vertical_motion") or 0.0)
        y_range = float(features.get("y_range") or 0.0)
        max_step = float(features.get("max_step") or 0.0)
        read_events = int(report.get("read_events") or 0)

        reasons: list[tuple[str, str]] = []
        if release_remaining > 0.05:
            reasons.append((
                self.tr("Release gate is active", "Активен release-фильтр"),
                self.tr("The system is waiting after a glance or a motion burst.", "Система ждёт после взгляда в сторону или резкого движения."),
            ))
        if read_events < 10:
            reasons.append((
                self.tr("Replay has too little READ evidence", "В replay мало READ-событий"),
                self.tr("The agent will not repair blindly until real reading frames appear.", "Агент не чинит вслепую, пока не появятся реальные кадры чтения."),
            ))
        if side > center + 0.12:
            reasons.append((
                self.tr("Side signal beats center signal", "Боковой сигнал сильнее центра"),
                self.tr("This looks more like a glance than screen reading.", "Это больше похоже на взгляд в сторону, чем на чтение."),
            ))
        if directness > 0.78 and bidirectional < 0.10 and sign_changes < 1:
            reasons.append((
                self.tr("Motion is one-way", "Движение однонаправленное"),
                self.tr("Reading usually has tiny returns; one-way motion is treated as LOOK.", "В чтении обычно есть микро-возвраты; прямой ход считается LOOK."),
            ))
        if active_steps < 2 or small_steps < 2:
            reasons.append((
                self.tr("Not enough micro-steps", "Мало микрошагов"),
                self.tr("READ needs several small horizontal movements inside the recent window.", "READ ждёт несколько мелких горизонтальных движений в недавнем окне."),
            ))
        if vertical_motion > 0.034 or y_range > 0.17:
            reasons.append((
                self.tr("Vertical drift is high", "Слишком много вертикального дрейфа"),
                self.tr("The detector treats vertical motion as unstable for screen reading.", "Детектор считает вертикальное движение нестабильным для чтения."),
            ))
        if max_step > 0.070:
            reasons.append((
                self.tr("A large jump was detected", "Обнаружен крупный скачок"),
                self.tr("Large jumps unlock READ to avoid dragging pupils through a glance.", "Крупные скачки снимают READ, чтобы не тянуть зрачки во время glance."),
            ))
        if not reasons:
            if bool(detector.get("active")) or hold > 0.22:
                reasons.append((
                    self.tr("READ is locked", "READ зафиксирован"),
                    self.tr("Signal, hold, and replay are currently acceptable.", "Сигнал, фиксация и replay сейчас выглядят допустимо."),
                ))
            elif score < 0.08:
                reasons.append((
                    self.tr("READ signal is below threshold", "READ-сигнал ниже порога"),
                    self.tr("Move through real text slowly; the detector is waiting for scan-like motion.", "Медленно ведите взгляд по тексту; детектор ждёт движение, похожее на чтение."),
                ))
            else:
                reasons.append((
                    self.tr("The detector is observing", "Детектор наблюдает"),
                    self.tr("It has a partial signal but not enough confidence to lock yet.", "Есть частичный сигнал, но пока недостаточно уверенности для фиксации."),
                ))

        agent_reason = str(agent.get("reason") or "")
        if agent_reason:
            reasons.append((
                self.tr("READ Agent note", "Заметка READ Agent"),
                self._fit_text(agent_reason, 350, 11),
            ))
        return reasons[:7]

    def _draw_diag_meter(
        self,
        frame: np.ndarray,
        label: str,
        value: float,
        x1: int,
        y: int,
        x2: int,
        color: tuple[int, int, int],
        text: str | None = None,
    ) -> None:
        value = max(0.0, min(float(value), 1.0))
        self._draw_text(frame, label, (x1, y), 12, (154, 178, 194), bold=True)
        cv2.line(frame, (x1, y + 18), (x2, y + 18), (42, 54, 68), 7, cv2.LINE_AA)
        cv2.line(frame, (x1, y + 18), (int(x1 + value * (x2 - x1)), y + 18), color, 7, cv2.LINE_AA)
        cv2.circle(frame, (int(x1 + value * (x2 - x1)), y + 18), 8, (8, 12, 18), -1, cv2.LINE_AA)
        cv2.circle(frame, (int(x1 + value * (x2 - x1)), y + 18), 5, color, -1, cv2.LINE_AA)
        display = text if text is not None else f"{value * 100:.0f}%"
        self._draw_text(frame, display, (x2 + 14, y + 3), 12, color, bold=True)

    def _make_read_diagnostics_window_frame(self) -> np.ndarray:
        state = self.gaze_corrector.get_personal_ai_state()
        detector = state.get("read_detector_state") if isinstance(state.get("read_detector_state"), dict) else {}
        features = detector.get("features") if isinstance(detector.get("features"), dict) else {}
        report = state.get("rit_report") if isinstance(state.get("rit_report"), dict) else {}
        replay = state.get("read_replay") if isinstance(state.get("read_replay"), dict) else {}
        agent = state.get("read_agent") if isinstance(state.get("read_agent"), dict) else {}
        core = state.get("read_core_profile") if isinstance(state.get("read_core_profile"), dict) else {}
        eye_neutral = state.get("eye_neutral_profile") if isinstance(state.get("eye_neutral_profile"), dict) else {}
        screen_context = state.get("screen_context") if isinstance(state.get("screen_context"), dict) else {}

        width, height = READ_DIAGNOSTICS_WINDOW_SIZE
        frame = np.full((height, width, 3), (7, 11, 18), dtype=np.uint8)
        for y in range(height):
            frame[y, :, 0] = np.minimum(38, frame[y, :, 0] + y // 30)
            frame[y, :, 1] = np.minimum(28, frame[y, :, 1] + y // 76)
            frame[y, :, 2] = np.minimum(48, frame[y, :, 2] + y // 34)

        self._read_diag_button_regions.clear()
        accent = self._ui_palette()["accent"]
        live = self._ui_palette()["live"]
        good = (132, 238, 176)
        warn = (255, 210, 92)
        bad = (255, 118, 168)
        primary = (238, 248, 255)
        muted = (148, 174, 190)

        active = bool(detector.get("active"))
        score = float(detector.get("score") or 0.0)
        hold = float(detector.get("effective_hold") or 0.0)
        release = float(detector.get("release") or 0.0)
        probability = state.get("personal_probability")
        quality = float(report.get("lock_quality") or 0.0)
        read_events = int(report.get("read_events") or 0)
        total_events = int(report.get("events") or 0)
        mode = self.tr("READ LOCKED", "READ ЗАФИКСИРОВАН") if active or hold > 0.22 else self.tr("LIVE / OBSERVE", "LIVE / НАБЛЮДЕНИЕ")
        mode_color = accent if active or hold > 0.22 else live

        self._draw_text(frame, self.tr("Lolleris READ Diagnostics", "Диагностика READ Lolleris"), (42, 58), 30, primary, bold=True)
        self._draw_text(frame, self.tr("Transparent explanation of what the detector and agent are doing now.", "Прозрачное объяснение, что сейчас делают детектор и агент."), (44, 86), 14, muted)
        self._draw_round_rect(frame, (width - 218, 34, width - 42, 68), (22, 31, 42), 5, mode_color)
        mode_w = self._measure_text(mode, 12, True)[0]
        self._draw_text(frame, mode, (width - 218 + (176 - mode_w) // 2, 57), 12, mode_color, bold=True)
        cv2.line(frame, (42, 104), (270, 104), accent, 2, cv2.LINE_AA)
        cv2.line(frame, (width - 270, 104), (width - 42, 104), live, 2, cv2.LINE_AA)

        left_card = (38, 122, 338, 560)
        mid_card = (360, 122, 682, 560)
        right_card = (704, 122, 1002, 560)
        footer_card = (38, 576, 1002, 666)
        for rect in (left_card, mid_card, right_card, footer_card):
            self._draw_round_rect(frame, rect, (14, 21, 32), 7, (42, 84, 104))

        lx1, ly1, lx2, _ = left_card
        self._draw_text(frame, self.tr("Live Decision", "Живое решение"), (lx1 + 22, ly1 + 34), 19, primary, bold=True)
        self._draw_text(frame, self._fit_text(self._screen_context_text(screen_context), 250, 11), (lx1 + 22, ly1 + 58), 11, muted)
        self._draw_diag_meter(frame, self.tr("READ signal", "READ-сигнал"), score, lx1 + 22, ly1 + 88, lx2 - 74, accent)
        self._draw_diag_meter(frame, self.tr("Lock memory", "Память фиксации"), hold, lx1 + 22, ly1 + 142, lx2 - 74, good if hold > 0.22 else warn)
        self._draw_diag_meter(frame, self.tr("Release pressure", "Давление release"), release, lx1 + 22, ly1 + 196, lx2 - 74, bad if release > 0.42 else warn)
        if isinstance(probability, (int, float)):
            self._draw_diag_meter(frame, self.tr("Personal model", "Личная модель"), float(probability), lx1 + 22, ly1 + 250, lx2 - 74, live)
        else:
            self._draw_diag_meter(frame, self.tr("Personal model", "Личная модель"), 0.0, lx1 + 22, ly1 + 250, lx2 - 74, (92, 112, 128), self.tr("none", "нет"))
        self._draw_diag_meter(frame, self.tr("Replay quality", "Качество replay"), quality, lx1 + 22, ly1 + 304, lx2 - 74, good if quality >= 0.72 else warn)
        self._draw_text(frame, self.tr(f"RIT frames: {read_events}/{total_events}", f"RIT кадры: {read_events}/{total_events}"), (lx1 + 22, ly1 + 382), 13, accent, bold=True)
        self._draw_text(frame, self._fit_text(self._read_replay_text(replay), 250, 12), (lx1 + 22, ly1 + 410), 12, muted)

        mx1, my1, mx2, _ = mid_card
        self._draw_text(frame, self.tr("Why This State", "Почему такое состояние"), (mx1 + 22, my1 + 34), 19, primary, bold=True)
        reasons = self._read_diag_reasons(detector, report, agent)
        row_y = my1 + 68
        for index, (title, body) in enumerate(reasons):
            color = accent if index == 0 else (86, 205, 255)
            self._draw_round_rect(frame, (mx1 + 22, row_y - 14, mx1 + 42, row_y + 6), (28, 38, 52), 4, color)
            self._draw_text(frame, str(index + 1), (mx1 + 29, row_y + 2), 10, color, bold=True)
            self._draw_text(frame, self._fit_text(title, 235, 13, bold=True), (mx1 + 52, row_y), 13, primary, bold=True)
            self._draw_text(frame, self._fit_text(body, 248, 10), (mx1 + 52, row_y + 18), 10, muted)
            row_y += 52

        rx1, ry1, rx2, _ = right_card
        self._draw_text(frame, self.tr("Motion Features", "Признаки движения"), (rx1 + 22, ry1 + 34), 19, primary, bold=True)
        directness = max(
            float(features.get("path_direct_ratio") or 0.0),
            float(features.get("recent_direct_ratio") or 0.0),
            float(features.get("fresh_direct_ratio") or 0.0),
        )
        feature_rows = [
            (self.tr("Center score", "Центр"), float(features.get("center_score") or 0.0), 1.0, accent),
            (self.tr("Side score", "Боковой риск"), float(features.get("side_score") or 0.0), 1.0, bad),
            (self.tr("Horizontal motion", "Гориз. движение"), float(features.get("total_horizontal_motion") or 0.0), 0.14, live),
            (self.tr("Vertical motion", "Вертикаль"), float(features.get("vertical_motion") or 0.0), 0.055, warn),
            (self.tr("Return ratio", "Возврат"), float(features.get("bidirectional_ratio") or 0.0), 0.30, good),
            (self.tr("Directness", "Прямота"), directness, 1.0, bad if directness > 0.78 else warn),
            (self.tr("Sign changes", "Смены хода"), float(features.get("sign_changes") or 0.0), 4.0, good),
            (self.tr("Max step", "Макс. шаг"), float(features.get("max_step") or 0.0), 0.08, bad),
        ]
        row_y = ry1 + 68
        for label, raw, scale, color in feature_rows:
            value = max(0.0, min(raw / max(scale, 1e-6), 1.0))
            value_text = f"{raw:.3f}" if scale <= 1.0 else f"{raw:.0f}"
            self._draw_diag_meter(frame, label, value, rx1 + 22, row_y, rx2 - 82, color, value_text)
            row_y += 43

        fx1, fy1, fx2, _ = footer_card
        action = str(agent.get("action") or "startup")
        status = str(agent.get("status") or "starting")
        changes = agent.get("changes") if isinstance(agent.get("changes"), dict) else {}
        change_text = ", ".join(f"{key}={value}" for key, value in changes.items()) if changes else self.tr("no pending tuning patch", "нет применяемой правки")
        core_text = f"{self._read_core_text(core)} · {self._eye_neutral_text(eye_neutral)}"
        footer_title = self.tr(f"Agent: {action} / {status}", f"Агент: {action} / {status}")
        self._draw_text(frame, self._fit_text(footer_title, 430, 16, bold=True), (fx1 + 22, fy1 + 30), 16, primary, bold=True)
        self._draw_text(frame, self._fit_text(change_text, 520, 11), (fx1 + 22, fy1 + 56), 11, muted)
        self._draw_text(frame, self._fit_text(core_text, 260, 13, bold=True), (fx2 - 330, fy1 + 30), 13, accent, bold=True)
        self._draw_text(frame, self._fit_text(str(agent.get("message") or ""), 300, 11), (fx2 - 330, fy1 + 56), 11, muted)

        self._draw_window_button(frame, self._read_diag_button_regions, "read_diag_logs", (42, 678, 178, 710), self.tr("LOGS", "ЛОГИ"), False)
        self._draw_window_button(frame, self._read_diag_button_regions, "read_diag_settings", (194, 678, 370, 710), self.tr("SETTINGS", "НАСТРОЙКИ"), False)
        self._draw_window_button(frame, self._read_diag_button_regions, "read_diag_training", (386, 678, 562, 710), self.tr("TRAINING", "ОБУЧЕНИЕ"), False)
        self._draw_window_button(frame, self._read_diag_button_regions, "read_diag_close", (width - 194, 678, width - 42, 710), self.tr("CLOSE", "ЗАКРЫТЬ"), False)
        return frame

    def _apply_pending_window_resize(self) -> None:
        if self._pending_window_resize_size is None or self._window_resize_retries <= 0:
            return
        width, height = self._pending_window_resize_size
        try:
            cv2.resizeWindow(self.display_cfg.window_name, width, height)
        except cv2.error:
            return
        self._window_resize_retries -= 1
        if self._window_resize_retries <= 0:
            self._pending_window_resize_size = None

    def draw_control_panel(self, canvas: np.ndarray, x0: int, height: int) -> None:
        """Draw the integrated control panel on the right side of the app."""
        self.refresh_preferences()
        tuning = self.gaze_corrector.get_tuning()
        reading_active, reading_score, effective_hold = self.gaze_corrector.get_reading_state()
        personal_ai = self.gaze_corrector.get_personal_ai_state()
        panel_w = self.control_panel_width
        x1 = x0 + panel_w
        compact = height <= 760
        margin = 22 if compact else 28
        left = x0 + margin
        right = x1 - margin
        self._slider_regions.clear()
        self._button_regions.clear()

        light = self._ui_theme == "light"
        panel_top = (246, 249, 252) if light else (8, 11, 18)
        panel_bottom = (225, 233, 242) if light else (18, 14, 28)
        card_bg = (255, 255, 255) if light else (18, 23, 34)
        card_line = (186, 209, 224) if light else (48, 86, 104)
        muted = (86, 101, 116) if light else (145, 166, 184)
        text = (20, 26, 34) if light else (238, 248, 255)
        palette = self._ui_palette()
        accent = palette["accent"]
        live_accent = palette["live"]

        # Panel shell: restrained glass surface with subtle technical guides.
        for yy in range(height):
            t = yy / max(1, height - 1)
            color = tuple(int(panel_top[i] * (1.0 - t) + panel_bottom[i] * t) for i in range(3))
            canvas[yy, x0 + 1:x1] = color
        grid = (32, 44, 58) if not light else (210, 224, 235)
        for yy in range(64, height, 72):
            cv2.line(canvas, (x0 + 24, yy), (x1 - 24, yy), grid, 1, cv2.LINE_AA)
        cv2.line(canvas, (x0 + 1, 0), (x0 + 1, height), accent, 1, cv2.LINE_AA)
        cv2.line(canvas, (x0 + 4, 0), (x0 + 4, height), (32, 58, 72), 1, cv2.LINE_AA)

        header_h = 106 if compact else 118
        cv2.rectangle(canvas, (x0 + 1, 0), (x1, header_h), (10, 15, 24) if not light else (248, 251, 255), -1)
        cv2.line(canvas, (left, header_h - 15), (right, header_h - 15), (42, 70, 84) if not light else (194, 216, 230), 1, cv2.LINE_AA)
        cv2.line(canvas, (left, header_h - 13), (left + 96, header_h - 13), accent, 2, cv2.LINE_AA)
        cv2.line(canvas, (right - 96, header_h - 13), (right, header_h - 13), live_accent, 2, cv2.LINE_AA)

        title_x = left + 4
        title_font = 24 if compact else 30
        subtitle_font = 11 if compact else 12
        mark_x, mark_y = title_x + 8, 35 if compact else 42
        cv2.line(canvas, (mark_x - 8, mark_y - 16), (mark_x + 18, mark_y - 16), accent, 2, cv2.LINE_AA)
        cv2.line(canvas, (mark_x - 8, mark_y - 16), (mark_x - 8, mark_y + 12), accent, 2, cv2.LINE_AA)
        cv2.line(canvas, (mark_x + 4, mark_y + 12), (mark_x + 30, mark_y + 12), live_accent, 2, cv2.LINE_AA)
        title = self._fit_text(APP_BRAND, right - title_x - (126 if compact else 150), title_font, bold=True)
        self._draw_text(canvas, title, (title_x + 38, 40 if compact else 48), title_font, text, bold=True)
        self._draw_text(canvas, self.tr(APP_SUBTITLE, "Локальный движок взгляда"), (title_x + 40, 62 if compact else 74), subtitle_font, muted)
        self._draw_text(canvas, self.tr("DIRECTION LOCK  /  LOCAL AI", "ФИКСАЦИЯ ВЗГЛЯДА  /  ЛОКАЛЬНЫЙ AI"), (title_x + 40, 80 if compact else 94), 10, (112, 212, 236) if not light else (42, 120, 146), bold=True)

        on_label = self.tr("ON", "ВКЛ") if tuning.enabled and self.gaze_correction_enabled else self.tr("OFF", "ВЫКЛ")
        self._draw_button(
            canvas,
            "toggle",
            (right - (92 if compact else 108), 24 if compact else 30, right, 58 if compact else 68),
            on_label,
            tuning.enabled and self.gaze_correction_enabled,
        )

        camera_y1, camera_y2 = (118, 170) if compact else (132, 190)
        self._draw_round_rect(canvas, (left, camera_y1, right, camera_y2), card_bg, 4, card_line)
        cv2.line(canvas, (left + 10, camera_y1 + 8), (left + 10, camera_y2 - 8), accent, 2, cv2.LINE_AA)
        self._draw_text(canvas, self.tr("INPUT STREAM", "ИСТОЧНИК КАМЕРЫ"), (left + 22, camera_y1 + 22), 11 if compact else 12, muted, bold=True)
        name_x = left + (144 if compact else 162)
        camera_text = self._fit_text(self._short_camera_label(32), right - name_x - 34, 14 if compact else 15, bold=True)
        self._draw_text(canvas, camera_text, (name_x, camera_y1 + 22), 14 if compact else 15, text, bold=True)
        self._draw_text(canvas, self._camera_status_text(), (name_x, camera_y1 + 40), 10 if compact else 11, (116, 185, 202) if not light else (60, 112, 132))
        chevron = "▲" if self.camera_dropdown_open else "▼"
        self._draw_text(canvas, chevron, (right - 24, camera_y1 + 24), 13, accent, bold=True)
        self._button_regions["camera_toggle"] = (left, camera_y1, right, camera_y2)

        mode_label = self.tr("READ", "ЧТЕНИЕ") if reading_active else self.tr("LIVE", "ЖИВОЙ")
        mode_color = accent if reading_active else live_accent
        mode_y1, mode_y2 = (184, 260) if compact else (204, 286)
        self._draw_round_rect(canvas, (left, mode_y1, right, mode_y2), card_bg, 4, card_line)
        cv2.line(canvas, (left + 10, mode_y1 + 8), (left + 10, mode_y2 - 8), mode_color, 2, cv2.LINE_AA)
        mode_title = self._fit_text(self.tr("INTENT VECTOR", "РЕЖИМ ВЗГЛЯДА"), right - left - 160, 15)
        self._draw_text(canvas, mode_title, (left + 22, mode_y1 + 24), 14 if compact else 15, text, bold=True)
        badge_w = 78
        self._draw_round_rect(canvas, (right - badge_w - 14, mode_y1 + 12, right - 14, mode_y1 + 40), (22, 31, 42), 4, mode_color)
        self._draw_text(canvas, mode_label, (right - badge_w + 10, mode_y1 + 32), 15 if compact else 17, mode_color, bold=True)
        self._draw_meter(canvas, left + 22, mode_y1 + 58, left + 208, reading_score, self.tr("READ SIGNAL", "СИГНАЛ ЧТЕНИЯ"))
        self._draw_meter(canvas, left + 230, mode_y1 + 58, right - 18, effective_hold, self.tr("LOCK MEMORY", "ПАМЯТЬ ФИКСАЦИИ"))

        sliders = [
            ("strength", self.tr("Correction Power", "Сила коррекции"), tuning.strength * 100.0, 0.0, 150.0, "%"),
            ("read_y", self.tr("Direction Shift", "Сдвиг взгляда"), tuning.read_target_y / READ_TARGET_RANGE * 100.0, -100.0, 100.0, "%"),
            ("stabilizer", self.tr("Read Lock", "Фиксация чтения"), tuning.reading_stabilizer * 100.0, 0.0, 100.0, "%"),
            ("smooth", self.tr("Smoothness", "Плавность"), tuning.smoothing * 100.0, 0.0, 100.0, "%"),
            ("live", self.tr("Natural Motion", "Живость глаз"), tuning.natural_motion * 100.0, 0.0, 100.0, "%"),
        ]

        row1_y = height - (72 if compact else 84)
        row2_y = row1_y + (36 if compact else 42)
        ai_y1 = row1_y - (136 if compact else 154)
        ai_y2 = row1_y - 12

        track_x1 = left + 2
        track_x2 = right - (118 if compact else 126)
        y = 292 if compact else 320
        slider_step = 43 if compact else 48
        for key, label, value, min_value, max_value, suffix in sliders:
            self._draw_slider(canvas, key, label, value, min_value, max_value, suffix, y, track_x1, track_x2)
            y += slider_step

        self._draw_personal_ai_panel(canvas, left, right, ai_y1, ai_y2, personal_ai)

        gap = 10
        col_w = (right - left - gap * 2) // 3
        button_h = 30 if compact else 34
        self._draw_button(canvas, "app_quit", (left, row1_y, left + col_w, row1_y + button_h), self.tr("EXIT", "ВЫХОД"), False, danger=True)
        self._draw_button(canvas, "training", (left + col_w + gap, row1_y, left + col_w * 2 + gap, row1_y + button_h), self.tr("TRAINING", "ОБУЧЕНИЕ"), False)
        self._draw_button(canvas, "settings", (left + col_w * 2 + gap * 2, row1_y, right, row1_y + button_h), self.tr("SETTINGS", "НАСТРОЙКИ"), False)
        self._draw_button(canvas, "reset", (left, row2_y, left + col_w, row2_y + button_h), self.tr("RECENTER", "ЦЕНТР"), False)
        self._draw_button(canvas, "read_lab", (left + col_w + gap, row2_y, left + col_w * 2 + gap, row2_y + button_h), self.tr("READ LAB", "READ ЛАБ"), False)
        self._draw_button(canvas, "logs", (left + col_w * 2 + gap * 2, row2_y, right, row2_y + button_h), self.tr("LOGS", "ЛОГИ"), False)
        if self.camera_dropdown_open:
            self._draw_camera_dropdown(canvas, left, right, camera_y2 + 8)

    def _draw_personal_ai_panel(
        self,
        canvas: np.ndarray,
        left: int,
        right: int,
        y1: int,
        y2: int,
        state: dict[str, object],
    ) -> None:
        light = self._ui_theme == "light"
        card_bg = (255, 255, 255) if light else (15, 20, 31)
        card_line = (184, 210, 224) if light else (48, 92, 112)
        primary = (26, 34, 44) if light else (235, 247, 255)
        secondary = (80, 96, 112) if light else (158, 182, 198)
        muted = (104, 118, 134) if light else (118, 139, 154)
        accent = self._ui_palette()["accent"]
        live_accent = self._ui_palette()["live"]
        recording_label = state.get("recording_label")
        samples = state.get("samples") if isinstance(state.get("samples"), dict) else {}
        training_pool = state.get("training_pool") if isinstance(state.get("training_pool"), dict) else {}
        has_model = bool(state.get("has_model"))
        probability = state.get("personal_probability")
        model_samples = int(state.get("model_samples") or 0)
        model_accuracy = float(state.get("model_accuracy") or 0.0)
        auto_enabled = bool(state.get("auto_training_enabled"))
        auto_status = str(state.get("auto_status") or "")
        status = str(state.get("last_status") or "")
        if auto_status:
            status = self._auto_training_status_text(state)
        if len(status) > 46:
            status = status[:43] + "..."

        model_text = self.tr("MODEL ONLINE", "МОДЕЛЬ ГОТОВА") if has_model else self.tr("DATA NEEDED", "НУЖНЫ ДАННЫЕ")
        if auto_enabled and not has_model:
            model_text = self.tr("AUTO PILOT", "АВТОПИЛОТ")
        if has_model and model_accuracy > 0:
            model_text = self.tr(f"FIT {model_accuracy * 100:.0f}%", f"ТОЧНОСТЬ {model_accuracy * 100:.0f}%")
        if isinstance(probability, (int, float)) and not has_model:
            model_text = self.tr(f"SIGNAL {float(probability) * 100:.0f}%", f"СИГНАЛ {float(probability) * 100:.0f}%")
        read_count = int(samples.get("read", 0)) if isinstance(samples, dict) else 0
        live_count = int(samples.get("live", 0)) if isinstance(samples, dict) else 0
        look_count = int(samples.get("glance", 0)) if isinstance(samples, dict) else 0
        pool_total = 0
        if isinstance(training_pool, dict):
            pool_total = (
                int(training_pool.get("read", 0))
                + int(training_pool.get("live", 0))
                + int(training_pool.get("glance", 0))
            )

        self._draw_round_rect(canvas, (left, y1, right, y2), card_bg, 4, card_line)
        cv2.line(canvas, (left + 10, y1 + 9), (left + 10, y2 - 9), accent if has_model else (72, 96, 112), 2, cv2.LINE_AA)
        cv2.line(canvas, (left + 18, y1 + 8), (left + 118, y1 + 8), accent, 1, cv2.LINE_AA)
        cv2.line(canvas, (right - 118, y1 + 8), (right - 18, y1 + 8), live_accent, 1, cv2.LINE_AA)

        model_text = self._fit_text(model_text, 150, 13, bold=True)
        model_width = self._measure_text(model_text, 13, bold=True)[0]
        self._draw_text(canvas, self.tr("PERSONAL MODEL", "ЛИЧНАЯ МОДЕЛЬ"), (left + 22, y1 + 27), 15, primary, bold=True)
        self._draw_text(canvas, model_text, (right - 18 - model_width, y1 + 24), 13, accent, bold=True)
        target = int(state.get("target_per_label") or 300)
        sample_text = self.tr(
            f"Dataset balance  READ {read_count}/{target}  LIVE {live_count}/{target}  LOOK {look_count}/{target}",
            f"Баланс данных  ЧТЕНИЕ {read_count}/{target}  LIVE {live_count}/{target}  ВЗГЛЯД {look_count}/{target}",
        )
        if pool_total > 0 and model_samples > 0:
            status = self.tr(
                f"Memory pool {pool_total} frames  /  active model {model_samples}",
                f"Память {pool_total} кадров  /  активная модель {model_samples}",
            )
        sample_text = self._fit_text(sample_text, right - left - 142, 11)
        status = status or self.tr(
            "Record clean READ, LIVE, and LOOK sequences, then synthesize the personal model.",
            "Запишите чистые ЧТЕНИЕ, LIVE и ВЗГЛЯД, затем обучите личную модель.",
        )
        status = self._fit_text(status, right - left - 54, 10)
        self._draw_text(canvas, sample_text, (left + 22, y1 + 47), 11, secondary)
        self._draw_text(canvas, status, (left + 22, y1 + 64), 10, muted)

        bar_y = y1 + 82
        bar_gap = 8
        bar_w = (right - left - 44 - bar_gap * 2) // 3
        phases = [
            (self.tr("READ", "ЧТЕНИЕ"), read_count / max(target, 1), accent),
            ("LIVE", live_count / max(target, 1), live_accent),
            (self.tr("LOOK", "ВЗГЛЯД"), look_count / max(target, 1), (126, 238, 174)),
        ]
        for index, (label, ratio, color) in enumerate(phases):
            bx1 = left + 22 + index * (bar_w + bar_gap)
            bx2 = bx1 + bar_w
            ratio = max(0.0, min(float(ratio), 1.0))
            cv2.line(canvas, (bx1, bar_y + 16), (bx2, bar_y + 16), (48, 58, 68) if not light else (205, 216, 226), 5, cv2.LINE_AA)
            cv2.line(canvas, (bx1, bar_y + 16), (int(bx1 + ratio * (bx2 - bx1)), bar_y + 16), color, 5, cv2.LINE_AA)
            self._draw_text(canvas, label, (bx1, bar_y + 8), 9, color, bold=True)
            self._draw_text(canvas, f"{ratio * 100:.0f}%", (bx2 - 30, bar_y + 8), 9, secondary)

        if recording_label:
            footer = self.tr("Recording now", "Идёт запись")
        elif auto_enabled:
            footer = self.tr("AI Auto Pilot is collecting and retraining in the background", "AI-автопилот собирает данные и дообучается фоном")
        else:
            footer = self.tr("Use TRAINING to open the dedicated model window", "Откройте ОБУЧЕНИЕ для отдельного окна модели")
        self._draw_text(canvas, self._fit_text(footer, right - left - 46, 10), (left + 22, y2 - 14), 10, muted)

    def _draw_camera_dropdown(self, canvas: np.ndarray, left: int, right: int, y: int) -> None:
        """Draw the camera dropdown over the rest of the control panel."""
        with self._camera_refresh_lock:
            camera_options = list(self.camera_options)
            camera_refreshing = self._camera_refreshing

        x1 = left
        x2 = right
        row_h = 34
        max_rows = min(len(camera_options), 5) if camera_options else 1
        dropdown_h = max(1, max_rows) * row_h + 10
        bottom = y + dropdown_h

        light = self._ui_theme == "light"
        dropdown_bg = (249, 250, 252) if light else (24, 24, 30)
        dropdown_line = (198, 205, 217) if light else (82, 86, 98)
        self._draw_round_rect(canvas, (x1, y, x2, bottom), dropdown_bg, 5, dropdown_line)

        if not camera_options:
            label = "Scanning cameras..." if camera_refreshing else "No cameras found"
            color = (70, 76, 88) if light else (218, 222, 230)
            self._draw_text(canvas, label, (x1 + 18, y + 28), 14, color)
            return

        for index, camera in enumerate(camera_options[:max_rows]):
            row_y1 = y + 5 + index * row_h
            row_y2 = row_y1 + row_h
            active = (
                camera.id == self.camera_id
                or self._camera_label_key(camera.name) == self._camera_label_key(self.camera_label)
            )
            hover_bg = (237, 240, 245) if light else (39, 37, 34)
            active_bg = (230, 235, 245) if light else (48, 41, 35)
            self._draw_round_rect(canvas, (x1 + 6, row_y1, x2 - 6, row_y2), active_bg if active else hover_bg, 4)
            if active:
                cv2.circle(canvas, (x1 + 20, row_y1 + 18), 5, self._ui_palette()["accent"], -1, cv2.LINE_AA)

            name = self._fit_text(camera.name, x2 - x1 - 108, 14, bold=active)
            name_color = (35, 39, 46) if light else ((248, 248, 250) if active else (218, 222, 230))
            self._draw_text(canvas, name, (x1 + 34, row_y1 + 22), 14, name_color, bold=active)
            id_text = f"slot #{camera.id}"
            self._draw_text(canvas, id_text, (x2 - 62, row_y1 + 22), 12, (146, 152, 164))
            self._button_regions[f"camera_option:{camera.id}"] = (x1 + 6, row_y1, x2 - 6, row_y2)

    def _clamp_to_preview(self, x: int, y: int) -> tuple[int, int] | None:
        if self._preview_region is None:
            return None

        x1, y1, x2, y2 = self._preview_region
        if x2 <= x1 or y2 <= y1:
            return None
        return max(x1, min(x, x2 - 1)), max(y1, min(y, y2 - 1))

    def _is_inside_preview(self, x: int, y: int) -> bool:
        if self._preview_region is None:
            return False
        x1, y1, x2, y2 = self._preview_region
        return x1 <= x < x2 and y1 <= y < y2

    def _preview_point_to_offsets(self, x: int, y: int) -> tuple[float, float] | None:
        point = self._clamp_to_preview(x, y)
        if point is None or self._preview_region is None:
            return None

        _px, py = point
        x1, y1, x2, y2 = self._preview_region
        ny = ((py - y1) / max(1, y2 - y1 - 1) - 0.5) * 2.0
        ny = math.copysign(abs(ny) ** 1.18, ny)
        read_target_y = max(-READ_TARGET_RANGE, min(ny * READ_TARGET_RANGE, READ_TARGET_RANGE))
        return read_target_y, 0.0

    def _offsets_to_preview_point(self, offsets: tuple[float, float] | None = None) -> tuple[int, int] | None:
        if self._preview_region is None:
            return None

        if offsets is None:
            tuning = self.gaze_corrector.get_tuning()
            offsets = (tuning.read_target_y, 0.0)
        x1, y1, x2, y2 = self._preview_region
        nx = 0.0
        ny = max(-1.0, min(offsets[0] / READ_TARGET_RANGE, 1.0))
        nx = math.copysign(abs(nx) ** (1.0 / 1.18), nx)
        ny = math.copysign(abs(ny) ** (1.0 / 1.18), ny)
        x = int(x1 + (nx * 0.5 + 0.5) * max(1, x2 - x1 - 1))
        y = int(y1 + (ny * 0.5 + 0.5) * max(1, y2 - y1 - 1))
        return x, y

    def _set_gaze_from_preview_point(self, x: int, y: int, save: bool) -> None:
        offsets = self._preview_point_to_offsets(x, y)
        if offsets is None:
            return

        self._aim_target_offsets = offsets
        self._aim_visible_until = time.monotonic() + 1.2
        if self._aim_applied_offsets is None:
            tuning = self.gaze_corrector.get_tuning()
            self._aim_applied_offsets = (tuning.read_target_y, 0.0)

        if save:
            self._aim_save_when_settled = True
            self._update_preview_aim_motion(force=False, save=False)
        elif self._dragging_preview_aim:
            self._update_preview_aim_motion(force=False, save=False)

    def _update_preview_aim_motion(self, force: bool = False, save: bool = False) -> None:
        if self._aim_target_offsets is None:
            return

        now = time.monotonic()
        dt = max(1.0 / 120.0, min(now - self._last_aim_update, 0.10))
        self._last_aim_update = now

        if self._aim_applied_offsets is None:
            tuning = self.gaze_corrector.get_tuning()
            self._aim_applied_offsets = (tuning.read_target_y, 0.0)

        current = self._aim_applied_offsets
        target = self._aim_target_offsets
        if force:
            next_offsets = target
        else:
            response = 0.012 if self._dragging_preview_aim else 0.055
            alpha = 1.0 - math.exp(-dt / response)
            raw_next = (
                current[0] * (1.0 - alpha) + target[0] * alpha,
                current[1] * (1.0 - alpha) + target[1] * alpha,
            )
            speed_scale = max(0.5, min(dt * 60.0, 1.7))
            max_vertical_step = (0.050 if self._dragging_preview_aim else 0.030) * speed_scale
            max_horizontal_step = (0.050 if self._dragging_preview_aim else 0.030) * speed_scale
            next_offsets = (
                current[0] + max(-max_vertical_step, min(raw_next[0] - current[0], max_vertical_step)),
                current[1] + max(-max_horizontal_step, min(raw_next[1] - current[1], max_horizontal_step)),
            )

        if (
            not force
            and abs(next_offsets[0] - current[0]) < 0.0015
            and abs(next_offsets[1] - current[1]) < 0.0015
        ):
            if (
                self._aim_save_when_settled
                and abs(current[0] - target[0]) < 0.004
                and abs(current[1] - target[1]) < 0.004
            ):
                self.gaze_corrector.save_tuning_settings()
                self._aim_save_when_settled = False
                self._aim_target_offsets = None
                self._aim_applied_offsets = None
            return

        self._aim_applied_offsets = next_offsets
        self.gaze_corrector.set_tuning(
            read_target_y=next_offsets[0],
            read_target_x=0.0,
            save=save,
            reset_tracking=False,
        )

        if save or (
            not self._dragging_preview_aim
            and abs(next_offsets[0] - target[0]) < 0.004
            and abs(next_offsets[1] - target[1]) < 0.004
        ):
            if save:
                self._aim_save_when_settled = False
            elif self._aim_save_when_settled:
                self.gaze_corrector.save_tuning_settings()
                self._aim_save_when_settled = False
            self._aim_target_offsets = None
            self._aim_applied_offsets = None

    def _draw_preview_aim_overlay(self, canvas: np.ndarray) -> None:
        if not self._dragging_preview_aim and time.monotonic() > self._aim_visible_until:
            return

        point = self._offsets_to_preview_point()
        if point is None or self._preview_region is None:
            return

        x, y = point
        palette = self._ui_palette()
        color = palette["accent"] if self._dragging_preview_aim else palette["live"]
        shadow = (12, 13, 16)

        if self._aim_target_offsets is not None:
            target_point = self._offsets_to_preview_point(self._aim_target_offsets)
            if target_point is not None:
                tx, ty = target_point
                cv2.circle(canvas, (tx, ty), 4, shadow, -1, cv2.LINE_AA)
                cv2.circle(canvas, (tx, ty), 3, color, -1, cv2.LINE_AA)

        cv2.circle(canvas, (x, y), 7, shadow, -1, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), 5, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), 10, color, 1, cv2.LINE_AA)

    def _draw_meter(self, panel: np.ndarray, x1: int, y: int, x2: int, value: float, label: str) -> None:
        value = max(0.0, min(value, 1.0))
        label_color = (138, 162, 178)
        self._draw_text(panel, label, (x1, y - 8), 9, label_color, bold=True)
        track_x1 = x1
        track_y = y + 2
        cv2.line(panel, (track_x1, track_y), (x2, track_y), (42, 52, 64), 4, cv2.LINE_AA)
        fill_x = int(track_x1 + value * (x2 - track_x1))
        cv2.line(panel, (track_x1, track_y), (fill_x, track_y), self._ui_palette()["accent"], 4, cv2.LINE_AA)
        for tick in range(5):
            tx = int(track_x1 + tick * (x2 - track_x1) / 4)
            cv2.line(panel, (tx, track_y - 5), (tx, track_y - 2), (72, 86, 100), 1, cv2.LINE_AA)

    def reset_settings_panel(self) -> None:
        """Reset tuning sliders and saved tuning values."""
        self.gaze_corrector.reset_tuning()
        self.gaze_correction_enabled = True

    def toggle_correction(self) -> None:
        self.gaze_correction_enabled = not self.gaze_correction_enabled
        self.gaze_corrector.set_tuning(enabled=self.gaze_correction_enabled)

    def request_quit(self) -> None:
        self.should_quit = True

    def open_logs(self) -> None:
        self.logs_window_open = True
        if not self._logs_window_created:
            cv2.namedWindow(self.logs_window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.logs_window_name, *LOGS_WINDOW_SIZE)
            cv2.setMouseCallback(self.logs_window_name, self.handle_logs_mouse)
            self._logs_window_created = True
        self.logger.log("Opened Lolleris Logs window")

    def _open_log_file(self) -> None:
        log_path = os.path.expanduser(self.log_file_path)
        try:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            if not os.path.exists(log_path):
                with open(log_path, "a", encoding="utf-8"):
                    pass
            subprocess.Popen(["open", log_path])
            self.logger.log(f"Opened log file: {log_path}")
        except OSError as exc:
            self.logger.log(f"Could not open logs: {exc}")

    def _reveal_log_file(self) -> None:
        log_path = os.path.expanduser(self.log_file_path)
        try:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            if not os.path.exists(log_path):
                with open(log_path, "a", encoding="utf-8"):
                    pass
            subprocess.Popen(["open", "-R", log_path])
            self.logger.log(f"Revealed log file: {log_path}")
        except OSError as exc:
            self.logger.log(f"Could not reveal logs: {exc}")

    def open_training_window(self) -> None:
        self.training_window_open = True
        if not self._training_window_created:
            cv2.namedWindow(self.training_window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.training_window_name, *TRAINING_WINDOW_SIZE)
            cv2.setMouseCallback(self.training_window_name, self.handle_training_mouse)
            self._training_window_created = True
        self.logger.log("Opened Lolleris Training window")

    def open_settings_window(self) -> None:
        self.settings_window_open = True
        if not self._settings_window_created:
            cv2.namedWindow(self.settings_panel_window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.settings_panel_window_name, *SETTINGS_WINDOW_SIZE)
            cv2.setMouseCallback(self.settings_panel_window_name, self.handle_lolleris_settings_mouse)
            self._settings_window_created = True
        self.logger.log("Opened Lolleris Settings window")

    def open_read_diagnostics(self) -> None:
        self.read_diagnostics_window_open = True
        if not self._read_diagnostics_window_created:
            cv2.namedWindow(self.read_diagnostics_window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.read_diagnostics_window_name, *READ_DIAGNOSTICS_WINDOW_SIZE)
            cv2.setMouseCallback(self.read_diagnostics_window_name, self.handle_read_diagnostics_mouse)
            self._read_diagnostics_window_created = True
        self.logger.log("Opened Lolleris READ Diagnostics window")

    def _send_native_request(self, command: str) -> bool:
        if not self.native_request_file_path:
            return False
        try:
            os.makedirs(os.path.dirname(self.native_request_file_path), exist_ok=True)
            tmp_path = f"{self.native_request_file_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(f"{command}\n{time.time():.6f}\n")
            os.replace(tmp_path, self.native_request_file_path)
            return True
        except OSError as exc:
            self.logger.log(f"Could not send native request {command}: {exc}")
            return False

    def request_app_quit(self) -> None:
        self.should_quit = True

    def set_ai_training_label(self, label: str | None) -> None:
        message = self.gaze_corrector.set_personal_training_label(label)
        self.logger.log(message)

    def train_personal_ai(self) -> None:
        message = self.gaze_corrector.train_personal_reading_model()
        self.logger.log(message)

    def set_auto_personal_training(self, enabled: bool) -> None:
        message = self.gaze_corrector.set_auto_personal_training(enabled)
        self.logger.log(message)

    def toggle_auto_personal_training(self) -> None:
        message = self.gaze_corrector.toggle_auto_personal_training()
        self.logger.log(message)

    def bootstrap_offline_personal_ai(self) -> None:
        message = self.gaze_corrector.bootstrap_offline_personal_model(force=True)
        self.logger.log(message)

    def run_ae_personal_agent(self) -> None:
        message = self.gaze_corrector.run_ae_personal_agent(force=True)
        self.logger.log(message)

    def toggle_ae_personal_agent(self) -> None:
        message = self.gaze_corrector.toggle_ae_personal_agent()
        self.logger.log(message)

    def run_ai_personal_agent(self) -> None:
        message = self.gaze_corrector.run_ai_personal_agent(force=True)
        self.logger.log(message)

    def toggle_ai_personal_agent(self) -> None:
        message = self.gaze_corrector.toggle_ai_personal_agent()
        self.logger.log(message)

    def reset_personal_ai_samples(self) -> None:
        message = self.gaze_corrector.reset_personal_training_samples()
        self.logger.log(message)

    def delete_personal_ai_model(self) -> None:
        message = self.gaze_corrector.delete_personal_reading_model()
        self.logger.log(message)

    def start_smart_training_capture(self) -> None:
        state = self.gaze_corrector.get_personal_ai_state()
        label = str(state.get("recommended_label") or "read")
        if label == "look":
            label = "glance"
        if label not in {"read", "live", "glance"}:
            label = "read"
        message = self.gaze_corrector.set_personal_training_label(label)
        self.logger.log(f"Smart capture selected {label.upper()}: {message}")

    def _draw_button(
        self,
        panel: np.ndarray,
        key: str,
        rect: tuple[int, int, int, int],
        label: str,
        active: bool,
        danger: bool = False,
    ) -> None:
        x1, y1, x2, y2 = rect
        light = self._ui_theme == "light"
        color = (230, 238, 246) if light else (24, 32, 44)
        border = (166, 202, 220) if light else (54, 92, 110)
        text_color = (24, 36, 48) if light else (224, 242, 250)
        if active:
            color = self._ui_palette()["accent"]
            border = tuple(min(c + 42, 255) for c in color)
            text_color = (8, 14, 22)
        if danger:
            color = (246, 224, 232) if light else (48, 24, 38)
            border = (210, 78, 126) if light else (226, 86, 152)
            text_color = (114, 30, 58) if light else (255, 196, 222)

        self._draw_round_rect(panel, (x1, y1, x2, y2), color, 4, border)
        cv2.line(panel, (x1 + 8, y1 + 2), (x2 - 8, y1 + 2), tuple(min(c + 30, 255) for c in color), 1, cv2.LINE_AA)
        cv2.line(panel, (x1 + 8, y2 - 2), (x2 - 8, y2 - 2), tuple(max(c - 14, 0) for c in color), 1, cv2.LINE_AA)
        cv2.line(panel, (x1 + 4, y1 + 5), (x1 + 16, y1 + 5), border, 1, cv2.LINE_AA)
        cv2.line(panel, (x2 - 16, y2 - 5), (x2 - 4, y2 - 5), border, 1, cv2.LINE_AA)
        font_size = 14
        while font_size > 9:
            text_size = self._measure_text(label, font_size)
            if text_size[0] <= x2 - x1 - 12:
                break
            font_size -= 1
        tx = x1 + (x2 - x1 - text_size[0]) // 2
        ty = y1 + (y2 - y1 + text_size[1]) // 2
        self._draw_text(panel, label, (tx, ty), font_size, text_color, bold=active)
        self._button_regions[key] = rect

    def _draw_slider(
        self,
        panel: np.ndarray,
        key: str,
        label: str,
        value: float,
        min_value: float,
        max_value: float,
        suffix: str,
        y: int,
        x1: int = 30,
        x2: int = 380,
    ) -> None:
        light = self._ui_theme == "light"
        track_y = y + 22
        value = max(min_value, min(value, max_value))
        ratio = 0.0 if max_value == min_value else (value - min_value) / (max_value - min_value)
        knob_x = int(x1 + ratio * (x2 - x1))

        label_color = (35, 50, 62) if light else (218, 237, 246)
        track_color = (196, 212, 224) if light else (38, 50, 64)
        zero_color = (140, 160, 176) if light else (78, 98, 114)
        self._draw_text(panel, label.upper(), (x1, y), 11, label_color, bold=True)
        value_text = f"{value:+.0f}{suffix}" if min_value < 0 else f"{value:.0f}{suffix}"
        fill_color = self._ui_palette()["accent"]
        self._draw_text(panel, value_text, (x2 + 16, y), 13, fill_color, bold=True)
        cv2.line(panel, (x1, track_y), (x2, track_y), track_color, 4, cv2.LINE_AA)
        for tick in range(6):
            tx = int(x1 + tick * (x2 - x1) / 5)
            cv2.line(panel, (tx, track_y - 7), (tx, track_y - 4), (66, 82, 98), 1, cv2.LINE_AA)
        if min_value < 0 < max_value:
            zero_ratio = (0.0 - min_value) / (max_value - min_value)
            zero_x = int(x1 + zero_ratio * (x2 - x1))
            cv2.line(panel, (zero_x, track_y - 9), (zero_x, track_y + 9), zero_color, 1, cv2.LINE_AA)
            cv2.line(panel, (zero_x, track_y), (knob_x, track_y), fill_color, 4, cv2.LINE_AA)
        else:
            cv2.line(panel, (x1, track_y), (knob_x, track_y), fill_color, 4, cv2.LINE_AA)
        cv2.circle(panel, (knob_x, track_y), 9, (5, 9, 14), -1, cv2.LINE_AA)
        cv2.circle(panel, (knob_x, track_y), 6, fill_color, -1, cv2.LINE_AA)
        cv2.circle(panel, (knob_x, track_y), 12, fill_color, 1, cv2.LINE_AA)
        self._slider_regions[key] = (x1, track_y, x2, min_value, max_value)

    def handle_settings_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        """Handle clicks and drags in the custom settings panel."""
        candidates = self._mouse_point_candidates(
            self.display_cfg.window_name,
            self._last_canvas_size,
            x,
            y,
        )
        if event == cv2.EVENT_LBUTTONDOWN:
            key = self._hit_button(self._button_regions, candidates, pad=6)
            if key is not None:
                self._handle_button(key)
                return

            if self.camera_dropdown_open:
                self.camera_dropdown_open = False
                return

            for px, py in candidates:
                if self._is_inside_preview(px, py):
                    self._dragging_preview_aim = True
                    self._set_gaze_from_preview_point(px, py, save=False)
                    return

            slider_hit = self._hit_slider(self._slider_regions, candidates)
            if slider_hit is not None:
                key, slider_x = slider_hit
                self._dragging_control = key
                self._set_slider_from_x(key, slider_x, save=False)
                return

        elif event == cv2.EVENT_MOUSEMOVE:
            if self._dragging_preview_aim:
                px, py = next(
                    ((px, py) for px, py in candidates if self._is_inside_preview(px, py)),
                    candidates[0],
                )
                self._set_gaze_from_preview_point(px, py, save=False)
            elif self._dragging_control:
                slider_x = self._slider_drag_x(self._slider_regions, self._dragging_control, candidates)
                self._set_slider_from_x(self._dragging_control, slider_x, save=False)

        elif event == cv2.EVENT_LBUTTONUP:
            if self._dragging_preview_aim:
                px, py = next(
                    ((px, py) for px, py in candidates if self._is_inside_preview(px, py)),
                    candidates[0],
                )
                self._set_gaze_from_preview_point(px, py, save=True)
            elif self._dragging_control:
                slider_x = self._slider_drag_x(self._slider_regions, self._dragging_control, candidates)
                self._set_slider_from_x(self._dragging_control, slider_x, save=True)
            self._dragging_preview_aim = False
            self._dragging_control = None

    def handle_training_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        candidates = self._mouse_point_candidates(self.training_window_name, TRAINING_WINDOW_SIZE, x, y)
        key = self._hit_button(self._training_button_regions, candidates, pad=6)
        if key in ("train_ai_run_top", "train_ai_run", "train_ae_run_top", "train_ae_run"):
            self.run_ai_personal_agent()
        elif key in {"train_ai_toggle", "train_ae_toggle"}:
            self.toggle_ai_personal_agent()
        elif key in ("train_auto_toggle", "train_auto_toggle_top"):
            self.toggle_auto_personal_training()
        elif key in ("train_smart", "train_smart_top"):
            self.start_smart_training_capture()
        elif key == "train_read":
            self.set_ai_training_label("read")
        elif key == "train_live":
            self.set_ai_training_label("live")
        elif key == "train_look":
            self.set_ai_training_label("glance")
        elif key in ("train_stop", "train_stop_top"):
            self.set_ai_training_label(None)
        elif key in ("train_offline_model", "train_offline_model_card"):
            self.bootstrap_offline_personal_ai()
        elif key in ("train_model", "train_model_card"):
            self.train_personal_ai()
        elif key == "train_reset":
            self.reset_personal_ai_samples()
        elif key == "train_delete_model":
            self.delete_personal_ai_model()
        elif key == "train_read_lab":
            self.open_read_diagnostics()
        elif key == "train_logs":
            self.open_logs()
        elif key == "train_close":
            self.training_window_open = False
            self._training_window_created = False
            try:
                cv2.destroyWindow(self.training_window_name)
            except cv2.error:
                pass

    def handle_logs_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        candidates = self._mouse_point_candidates(self.logs_window_name, LOGS_WINDOW_SIZE, x, y)
        key = self._hit_button(self._logs_button_regions, candidates, pad=6)
        if key == "logs_refresh":
            self.logger.log("Refreshed Lolleris Logs window")
        elif key == "logs_open_file":
            self._open_log_file()
        elif key == "logs_reveal":
            self._reveal_log_file()
        elif key == "logs_close":
            self.logs_window_open = False
            self._logs_window_created = False
            try:
                cv2.destroyWindow(self.logs_window_name)
            except cv2.error:
                pass

    def handle_read_diagnostics_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        candidates = self._mouse_point_candidates(self.read_diagnostics_window_name, READ_DIAGNOSTICS_WINDOW_SIZE, x, y)
        key = self._hit_button(self._read_diag_button_regions, candidates, pad=6)
        if key == "read_diag_logs":
            self.open_logs()
        elif key == "read_diag_settings":
            self.open_settings_window()
        elif key == "read_diag_training":
            self.open_training_window()
        elif key == "read_diag_close":
            self.read_diagnostics_window_open = False
            self._read_diagnostics_window_created = False
            try:
                cv2.destroyWindow(self.read_diagnostics_window_name)
            except cv2.error:
                pass

    def handle_lolleris_settings_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        candidates = self._mouse_point_candidates(self.settings_panel_window_name, SETTINGS_WINDOW_SIZE, x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            key = self._hit_button(self._settings_button_regions, candidates, pad=6)
            if key is not None:
                self._handle_lolleris_settings_button(key)
                return
            slider_hit = self._hit_slider(self._settings_slider_regions, candidates)
            if slider_hit is not None:
                key, slider_x = slider_hit
                self._dragging_settings_control = key
                self._set_settings_slider_from_x(key, slider_x, save=False)
                return
        elif event == cv2.EVENT_MOUSEMOVE and self._dragging_settings_control:
            slider_x = self._slider_drag_x(self._settings_slider_regions, self._dragging_settings_control, candidates)
            self._set_settings_slider_from_x(self._dragging_settings_control, slider_x, save=False)
        elif event == cv2.EVENT_LBUTTONUP:
            if self._dragging_settings_control:
                slider_x = self._slider_drag_x(self._settings_slider_regions, self._dragging_settings_control, candidates)
                self._set_settings_slider_from_x(self._dragging_settings_control, slider_x, save=True)
            self._dragging_settings_control = None

    def _handle_lolleris_settings_button(self, key: str) -> None:
        if key == "language_ru":
            self._ui_language = "ru"
            self._save_preferences()
        elif key == "language_en":
            self._ui_language = "en"
            self._save_preferences()
        elif key == "theme_dark":
            self._ui_theme = "dark"
            self._save_preferences()
        elif key == "theme_light":
            self._ui_theme = "light"
            self._save_preferences()
        elif key.startswith("style_"):
            self._ui_style = key.split("_", 1)[1]
            self._save_preferences()
        elif key.startswith("font_"):
            font_style = key.split("_", 1)[1]
            if font_style in UI_FONT_FAMILIES:
                self._ui_font_style = font_style
                self._save_preferences()
        elif key == "settings_reset":
            self.reset_settings_panel()
        elif key == "settings_close":
            self.settings_window_open = False
            self._settings_window_created = False
            try:
                cv2.destroyWindow(self.settings_panel_window_name)
            except cv2.error:
                pass

    def _save_preferences(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.preferences_file_path), exist_ok=True)
            with open(self.preferences_file_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "theme": self._ui_theme,
                        "language": self._ui_language,
                        "style": self._ui_style,
                        "font": self._ui_font_style,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            self._preferences_mtime = os.path.getmtime(self.preferences_file_path)
        except OSError as exc:
            self.logger.log(f"Could not save preferences: {exc}")

    def _set_settings_slider_from_x(self, key: str, x: int, save: bool) -> None:
        x1, _track_y, x2, min_value, max_value = self._settings_slider_regions[key]
        ratio = max(0.0, min((x - x1) / max(1, x2 - x1), 1.0))
        value = min_value + ratio * (max_value - min_value)
        self._apply_tuning_value(key, value, save)

    def _handle_button(self, key: str) -> None:
        if key == "toggle":
            self.gaze_correction_enabled = not self.gaze_correction_enabled
            self.gaze_corrector.set_tuning(enabled=self.gaze_correction_enabled)
        elif key == "camera_toggle":
            self.toggle_camera_dropdown()
            return
        elif key.startswith("camera_option:"):
            try:
                camera_id = int(key.split(":", 1)[1])
            except ValueError:
                return
            camera = next((item for item in self.camera_options if item.id == camera_id), None)
            if camera is not None:
                self.request_camera_select(camera.id, camera.name)
            return
        elif key == "hide":
            self.request_hide_window()
            return
        elif key == "app_quit":
            self.request_app_quit()
            return
        elif key == "logs":
            self.open_logs()
            return
        elif key in ("read_lab", "read_diagnostics"):
            self.open_read_diagnostics()
            return
        elif key == "settings":
            self.open_settings_window()
            return
        elif key in ("training", "ai_training"):
            self.open_training_window()
            return
        elif key == "ai_record_read":
            self.set_ai_training_label("read")
            return
        elif key == "ai_record_live":
            self.set_ai_training_label("live")
            return
        elif key == "ai_record_glance":
            self.set_ai_training_label("glance")
            return
        elif key == "ai_record_stop":
            self.set_ai_training_label(None)
            return
        elif key == "ai_train":
            self.train_personal_ai()
            return
        elif key == "reset":
            self.reset_settings_panel()
            return

    def _set_slider_from_x(self, key: str, x: int, save: bool) -> None:
        x1, _track_y, x2, min_value, max_value = self._slider_regions[key]
        ratio = max(0.0, min((x - x1) / (x2 - x1), 1.0))
        value = min_value + ratio * (max_value - min_value)
        self._apply_tuning_value(key, value, save)

    def _apply_tuning_value(self, key: str, value: float, save: bool) -> None:
        kwargs = {"save": save, "reset_tracking": save}
        if key == "strength":
            kwargs["strength"] = value / 100.0
        elif key == "vertical":
            kwargs["vertical_offset"] = value
        elif key == "horizontal":
            kwargs["horizontal_offset"] = value
        elif key == "read_y":
            kwargs["read_target_y"] = value / 100.0 * READ_TARGET_RANGE
            kwargs["read_target_x"] = 0.0
        elif key == "smooth":
            kwargs["smoothing"] = value / 100.0
        elif key == "stabilizer":
            kwargs["reading_stabilizer"] = value / 100.0
        elif key == "live":
            kwargs["natural_motion"] = value / 100.0
        elif key == "read_floor":
            kwargs["read_lock_floor"] = value / 100.0
        elif key == "read_patience":
            kwargs["read_release_patience"] = value / 100.0
        elif key == "read_rigidity":
            kwargs["read_anchor_rigidity"] = value / 100.0
        elif key == "read_veto":
            kwargs["read_glance_veto"] = value / 100.0
        elif key == "read_guard":
            kwargs["read_retarget_guard"] = value / 100.0

        if key in ("vertical", "horizontal"):
            self.gaze_corrector.hold_manual_aim(0.24)

        self.gaze_corrector.set_tuning(**kwargs)

    def draw_status(self, frame) -> None:
        """Draw status overlay on frame."""
        tuning = self.gaze_corrector.get_tuning()
        reading_active, reading_score, effective_hold = self.gaze_corrector.get_reading_state()
        status = "GAZE ON" if self.gaze_correction_enabled and tuning.enabled else "GAZE OFF"
        color = (0, 255, 0) if self.gaze_correction_enabled and tuning.enabled else (0, 0, 255)

        mode = "READ" if reading_active else "LIVE"
        mode_color = (88, 220, 130) if reading_active else (120, 190, 255)

        cv2.rectangle(frame, (10, 10), (315, 138), (0, 0, 0), -1)
        cv2.putText(
            frame, status, (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"[{self.face_predictor.get_name()}]", (20, 52),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"Power {tuning.strength * 100:.0f}%  Smooth {tuning.smoothing * 100:.0f}%",
            (20, 73),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame,
            f"Eye direction {tuning.read_target_y / READ_TARGET_RANGE * 100:+.0f}%",
            (20, 93),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"Mode {mode}  read {reading_score * 100:.0f}%  hold {effective_hold * 100:.0f}%",
            (20, 111),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, mode_color, 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, "Reading Stabilizer | R reset",
            (20, 129),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (170, 170, 170), 1, cv2.LINE_AA
        )

    def draw_calibration_overlay(self, frame) -> None:
        """Draw calibration mode overlay with camera offset visualization."""
        h, w = frame.shape[:2]

        # Semi-transparent overlay background
        overlay = frame.copy()
        cv2.rectangle(overlay, (w - 260, 10), (w - 10, 245), (40, 40, 40), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Title
        cv2.putText(
            frame, "CALIBRATION MODE", (w - 250, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA
        )

        # Current camera offset
        offset = self.gaze_corrector.get_camera_offset()
        cv2.putText(
            frame, f"Camera Offset:", (w - 250, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"  X: {offset[0]:+.1f} cm", (w - 250, 80),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 200, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"  Y: {offset[1]:+.1f} cm", (w - 250, 100),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 255, 100), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"  Z: {offset[2]:+.1f} cm", (w - 250, 120),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 150, 100), 1, cv2.LINE_AA
        )

        # Eye position (estimated)
        eye_pos = self.gaze_corrector.get_last_eye_position()
        cv2.putText(
            frame, f"Eye Position:", (w - 250, 145),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"  X: {eye_pos[0]:+.1f} cm", (w - 250, 165),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"  Y: {eye_pos[1]:+.1f} cm", (w - 250, 180),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 255, 150), 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"  Z: {eye_pos[2]:+.1f} cm", (w - 250, 195),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 150), 1, cv2.LINE_AA
        )

        # Focal length
        focal = self.gaze_corrector.get_focal_length()
        cv2.putText(
            frame, f"Focal Length: {focal:.0f} px", (w - 250, 215),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 255), 1, cv2.LINE_AA
        )

        # Controls hint
        cv2.putText(
            frame, "[Arrows:XY] [+/-:Z] [[/]:F] [R:Reset]", (w - 250, 235),
            cv2.FONT_HERSHEY_SIMPLEX, 0.32, (180, 180, 180), 1, cv2.LINE_AA
        )

        # Draw camera position diagram (bottom left)
        self._draw_camera_diagram(frame, offset, eye_pos)

    def _draw_camera_diagram(
        self, frame, camera_offset: tuple, eye_pos: list
    ) -> None:
        """Draw a simple diagram showing camera and eye positions."""
        h, w = frame.shape[:2]

        # Diagram area
        diagram_x, diagram_y = 10, h - 160
        diagram_w, diagram_h = 150, 150

        # Background
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (diagram_x, diagram_y),
            (diagram_x + diagram_w, diagram_y + diagram_h),
            (30, 30, 30), -1
        )
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Title
        cv2.putText(
            frame, "Top View (X-Z)", (diagram_x + 10, diagram_y + 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA
        )

        # Center point (screen center, Z=0)
        center_x = diagram_x + diagram_w // 2
        center_y = diagram_y + diagram_h - 30

        # Scale: 1cm = 2 pixels
        scale = 2

        # Draw screen line
        cv2.line(
            frame,
            (diagram_x + 10, center_y),
            (diagram_x + diagram_w - 10, center_y),
            (100, 100, 100), 2
        )
        cv2.putText(
            frame, "Screen", (diagram_x + 50, center_y + 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100, 100, 100), 1, cv2.LINE_AA
        )

        # Draw camera position (offset from screen center)
        cam_px = center_x + int(camera_offset[0] * scale)
        cam_py = center_y + int(camera_offset[2] * scale)  # Z goes up in diagram
        cv2.circle(frame, (cam_px, cam_py), 6, (0, 255, 255), -1)
        cv2.putText(
            frame, "Cam", (cam_px - 12, cam_py - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1, cv2.LINE_AA
        )

        # Draw eye position (estimated)
        eye_px = center_x + int(eye_pos[0] * scale)
        eye_py = center_y + int(eye_pos[2] * scale)
        cv2.circle(frame, (eye_px, eye_py), 5, (255, 100, 100), -1)
        cv2.putText(
            frame, "Eye", (eye_px - 10, eye_py - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 100, 100), 1, cv2.LINE_AA
        )

        # Draw gaze line from eye to camera
        cv2.line(frame, (eye_px, eye_py), (cam_px, cam_py), (100, 255, 100), 1)

    def handle_calibration_key(self, key: int) -> bool:
        """
        Handle calibration mode key presses.

        Args:
            key: Key code

        Returns:
            True if key was handled
        """
        step_xy = self.calib_cfg.step_xy
        step_z = self.calib_cfg.step_z

        if key == self.KEY_LEFT:
            self.gaze_corrector.adjust_camera_offset(dx=-step_xy)
            return True
        elif key == self.KEY_RIGHT:
            self.gaze_corrector.adjust_camera_offset(dx=step_xy)
            return True
        elif key == self.KEY_UP:
            self.gaze_corrector.adjust_camera_offset(dy=-step_xy)
            return True
        elif key == self.KEY_DOWN:
            self.gaze_corrector.adjust_camera_offset(dy=step_xy)
            return True
        elif key == ord("+") or key == ord("="):
            self.gaze_corrector.adjust_camera_offset(dz=step_z)
            return True
        elif key == ord("-") or key == ord("_"):
            self.gaze_corrector.adjust_camera_offset(dz=-step_z)
            return True
        elif key == ord("["):
            self.gaze_corrector.adjust_focal_length(-self.calib_cfg.step_focal)
            return True
        elif key == ord("]"):
            self.gaze_corrector.adjust_focal_length(self.calib_cfg.step_focal)
            return True
        elif key == ord("r"):
            x, y, z = self.default_camera_offset
            self.gaze_corrector.set_camera_offset(x, y, z)
            self.gaze_corrector.set_focal_length(self.default_focal_length)
            self.logger.log("Camera offset and focal length reset to default")
            return True

        return False

    def process_frame(self, frame):
        """
        Process a single frame with gaze correction.

        Args:
            frame: BGR video frame

        Returns:
            Processed frame with gaze correction applied
        """
        display_frame = frame.copy()

        # Get eye data for all detected faces
        face_data_list = self.face_predictor.list_eye_data(frame, self.eye_config)
        if not face_data_list:
            self.gaze_corrector.reset_tracking()
            self.gaze_corrector.record_rit_status("no_face")
            return display_frame

        # Process first detected face
        for face_data in face_data_list:
            try:
                # Apply gaze correction (pass video_size)
                display_frame = self.gaze_corrector.apply_correction(
                    display_frame, face_data, self.display_cfg.video_size
                )
            except Exception as e:
                self.logger.log(f"Error: {e}")
            break  # Only process first face

        return display_frame

    def _prepare_pipeline_frame(self, frame: np.ndarray) -> np.ndarray:
        max_w, max_h = self.display_cfg.processing_max_size
        frame_h, frame_w = frame.shape[:2]
        scale = min(max_w / max(frame_w, 1), max_h / max(frame_h, 1), 1.0)
        if scale >= 0.999:
            return frame

        resized_w = max(1, int(frame_w * scale))
        resized_h = max(1, int(frame_h * scale))
        return cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_AREA)

    def _apply_performance_tier(self, log: bool = True) -> None:
        tier_name, max_size = PERFORMANCE_TIERS[self._performance_tier_index]
        self.display_cfg.processing_max_size = max_size
        self._last_canvas_size = None
        if log:
            self.logger.log(
                f"AI optimizer selected {tier_name} video tier "
                f"({max_size[0]}x{max_size[1]})"
            )

    def _record_pipeline_timing(self, elapsed_seconds: float) -> None:
        if elapsed_seconds <= 0.0:
            return
        self._perf_samples.append(float(elapsed_seconds))
        now = time.monotonic()
        if len(self._perf_samples) < 36 or now - self._last_perf_tune_time < 2.0:
            return

        samples = sorted(self._perf_samples)
        p90 = samples[int(0.90 * (len(samples) - 1))]
        avg = sum(samples) / len(samples)
        old_index = self._performance_tier_index
        if p90 > PERFORMANCE_HIGH_WATERMARK_SECONDS and self._performance_tier_index < len(PERFORMANCE_TIERS) - 1:
            self._performance_tier_index += 1
        elif (
            p90 < PERFORMANCE_LOW_WATERMARK_SECONDS
            and avg < PERFORMANCE_LOW_WATERMARK_SECONDS * 0.82
            and self._performance_tier_index > 0
        ):
            self._performance_tier_index -= 1

        self._last_perf_tune_time = now
        if self._performance_tier_index != old_index:
            self._perf_samples.clear()
            self._apply_performance_tier(log=True)
            return

        if now - self._last_perf_log_time > 30.0:
            tier_name, max_size = PERFORMANCE_TIERS[self._performance_tier_index]
            self.logger.log(
                f"AI optimizer steady: {tier_name} tier "
                f"{max_size[0]}x{max_size[1]}, avg={avg * 1000:.0f}ms, p90={p90 * 1000:.0f}ms"
            )
            self._last_perf_log_time = now

    def _frame_live_metrics(self, frame: np.ndarray) -> tuple[bool, float, float, float, float]:
        """Return a conservative live-camera quality estimate for fallback selection."""
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        sample = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
        mean = float(sample.mean())
        std = float(sample.std())
        bright_ratio = float(np.mean(sample > 28))
        score = mean * 0.55 + std * 1.35 + bright_ratio * 42.0
        usable = (
            (mean >= 12.0 and std >= 7.0)
            or (mean >= 2.0 and std >= 3.0)
            or (std >= 26.0 and bright_ratio >= 0.06)
            or bright_ratio >= 0.18
        )
        return usable, score, mean, std, bright_ratio

    def _frame_looks_blank(self, frame: np.ndarray) -> bool:
        """Detect AVFoundation placeholder frames that look opened but are not a live camera."""
        usable, _score, mean, std, bright_ratio = self._frame_live_metrics(frame)
        return not usable and mean < 1.1 and std < 3.0 and bright_ratio < 0.002

    def _skin_pixel_ratio(self, frame: np.ndarray) -> float:
        """Estimate how much of a probe frame looks like live face skin."""
        sample = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        ycrcb = cv2.cvtColor(sample, cv2.COLOR_BGR2YCrCb)
        y = ycrcb[:, :, 0]
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        skin_mask = (
            (y > 35)
            & (cr > 132)
            & (cr < 182)
            & (cb > 76)
            & (cb < 138)
        )
        return float(np.mean(skin_mask))

    def _frame_looks_virtual_idle_placeholder(
        self,
        frame: np.ndarray,
        temporal_delta: float,
    ) -> bool:
        """Reject static virtual-camera idle cards while searching for a real camera."""
        if temporal_delta > 0.35:
            return False

        sample = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
        mean = float(gray.mean())
        std = float(gray.std())
        dark_ratio = float(np.mean(gray < 42))
        bright_ratio = float(np.mean(gray > 170))
        center_bright_ratio = float(np.mean(gray[18:72, 34:126] > 148))
        saturation = float(hsv[:, :, 1].mean())
        skin_ratio = self._skin_pixel_ratio(frame)

        has_idle_card_shape = (
            dark_ratio > 0.34
            and center_bright_ratio > 0.006
            and std > 13.0
        ) or (
            mean < 96.0
            and bright_ratio > 0.006
            and center_bright_ratio > 0.012
            and saturation < 92.0
        )
        static_logo_card = (
            temporal_delta < 0.18
            and skin_ratio < 0.018
            and dark_ratio > 0.22
            and center_bright_ratio > 0.004
            and (bright_ratio > 0.004 or std > 10.0)
        )
        dark_text_card = (
            temporal_delta < 0.18
            and skin_ratio < 0.004
            and mean < 4.0
            and std > 3.0
            and dark_ratio > 0.985
        )
        return (skin_ratio < 0.012 and has_idle_card_shape) or static_logo_card or dark_text_card

    def _frame_looks_physical_probe(
        self,
        frame: np.ndarray,
        temporal_delta: float,
    ) -> bool:
        """Accept a native-virtual slot only if it looks like a live physical camera."""
        usable, _score, _mean, _std, _bright_ratio = self._frame_live_metrics(frame)
        if not usable:
            return False
        skin_ratio = self._skin_pixel_ratio(frame)
        if skin_ratio >= 0.018:
            return True

        # If this slot is mislabeled by macOS/OpenCV but the image is otherwise
        # usable and not one of the rejected idle cards, keep it. A physical
        # webcam may be pointed at a static room before the face enters frame.
        return temporal_delta >= 0.12 or skin_ratio >= 0.006 or usable

    def _camera_candidate_ids(self, preferred_id: int, requested_label: str) -> list[int]:
        candidates: list[int] = []
        with self._camera_refresh_lock:
            camera_options = list(self._all_camera_options or self.camera_options)

        def add(candidate_id: int) -> None:
            if candidate_id < 0 or candidate_id in candidates:
                return
            candidates.append(candidate_id)

        add(preferred_id)
        physical_first = sorted(
            (camera for camera in camera_options if not is_virtual_camera(camera)),
            key=lambda camera: camera.id,
        )
        for camera in physical_first:
            add(camera.id)

        # Saved open slots are only hints. Try the named physical cameras first
        # because AVFoundation slot numbers shift when virtual/iPhone cameras
        # appear or disappear.
        saved_open_id = load_saved_camera_open_id()
        if saved_open_id is not None:
            add(saved_open_id)

        # OpenCV can expose AVFoundation devices in a different order from the
        # native list, especially when camera extensions are installed. Keep a
        # tiny blind fallback so a hidden physical slot can still be found.
        native_limit = max((camera.id for camera in camera_options), default=2) + 1
        probe_limit = native_limit if camera_options else 4
        for camera_id in range(probe_limit):
            add(camera_id)

        return candidates

    def _open_camera_capture_direct(
        self,
        camera_id: int,
        require_live_frame: bool = True,
        reject_static_placeholder: bool = False,
        reject_native_virtual_slot: bool = False,
        allow_warmup_frame: bool = False,
    ):
        """Open one concrete OpenCV camera slot and verify it returns a live frame."""
        camera_id = self.camera_id if camera_id is None else camera_id
        backends: list[tuple[str, int | None]] = []
        if hasattr(cv2, "CAP_AVFOUNDATION"):
            backends.append(("AVFoundation", cv2.CAP_AVFOUNDATION))
        backends.append(("default", None))

        for backend_name, backend in backends:
            cap = (
                cv2.VideoCapture(camera_id, backend)
                if backend is not None
                else cv2.VideoCapture(camera_id)
            )
            if not cap.isOpened():
                cap.release()
                self.logger.log(f"Camera {camera_id} did not open with {backend_name}")
                continue

            requested_w = max(1280, min(self.display_cfg.video_size[0], self.display_cfg.processing_max_size[0]))
            requested_h = max(720, min(self.display_cfg.video_size[1], self.display_cfg.processing_max_size[1]))
            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 550)
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 550)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, requested_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, requested_h)
            cap.set(cv2.CAP_PROP_FPS, 30)
            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            has_frame = False
            empty_reads = 0
            best_metrics: tuple[bool, float, float, float, float] | None = None
            best_frame: np.ndarray | None = None
            previous_probe: np.ndarray | None = None
            max_temporal_delta = 0.0
            if reject_native_virtual_slot:
                probe_frames = 5
            else:
                probe_frames = 32 if require_live_frame else 12
            for _ in range(probe_frames):
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    empty_reads = 0
                    has_frame = True
                    metrics = self._frame_live_metrics(test_frame)
                    if best_metrics is None or metrics[1] > best_metrics[1]:
                        best_metrics = metrics
                        best_frame = test_frame.copy()
                    probe = cv2.resize(
                        cv2.cvtColor(test_frame, cv2.COLOR_BGR2GRAY),
                        (96, 54),
                        interpolation=cv2.INTER_AREA,
                    )
                    if previous_probe is not None:
                        delta = float(cv2.absdiff(probe, previous_probe).mean())
                        max_temporal_delta = max(max_temporal_delta, delta)
                    previous_probe = probe
                    if require_live_frame and metrics[0]:
                        break
                else:
                    empty_reads += 1
                    if reject_native_virtual_slot and empty_reads >= 2:
                        break
                    if empty_reads >= 10:
                        break
                time.sleep(0.025)
            if not has_frame:
                cap.release()
                self.logger.log(f"Camera {camera_id} opened with {backend_name} but returned no frames")
                continue

            if (
                reject_static_placeholder
                and best_frame is not None
                and self._frame_looks_virtual_idle_placeholder(best_frame, max_temporal_delta)
            ):
                cap.release()
                self.logger.log(
                    "Camera "
                    f"{camera_id} looks like a static virtual-camera placeholder "
                    f"(motion={max_temporal_delta:.3f}); trying another slot"
                )
                continue

            if best_metrics is not None:
                usable, score, mean, std, bright_ratio = best_metrics
                low_light_live = (
                    max_temporal_delta > 0.22
                    and mean > 2.0
                    and std > 4.0
                    and bright_ratio > 0.002
                )
                usable = usable or low_light_live
                if require_live_frame and not usable:
                    clean_dark_warmup = mean < 1.2 and std < 2.5 and bright_ratio < 0.001
                    if allow_warmup_frame and best_frame is not None and clean_dark_warmup:
                        self.logger.log(
                            "Camera "
                            f"{camera_id} returned dark startup frames; keeping it open "
                            f"for warmup (score={score:.1f}, mean={mean:.1f}, "
                            f"std={std:.1f}, bright={bright_ratio:.2f})"
                        )
                        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        self.logger.log(
                            f"Camera {camera_id} opened with {backend_name} at {actual_w}x{actual_h}"
                        )
                        return cap
                    cap.release()
                    self.logger.log(
                        "Camera "
                        f"{camera_id} returned a blank/inactive image "
                        f"(score={score:.1f}, mean={mean:.1f}, std={std:.1f}, bright={bright_ratio:.2f})"
                    )
                    continue

            if (
                reject_native_virtual_slot
                and best_frame is not None
                and not self._frame_looks_physical_probe(best_frame, max_temporal_delta)
            ):
                cap.release()
                self.logger.log(
                    "Camera "
                    f"{camera_id} is labeled virtual and did not look like a physical camera "
                    f"(motion={max_temporal_delta:.3f}); trying another slot"
                )
                continue

            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.logger.log(f"Camera {camera_id} opened with {backend_name} at {actual_w}x{actual_h}")
            return cap

        return None

    def _open_camera_capture(
        self,
        camera_id: Optional[int] = None,
        requested_label: str = "",
        allow_remap: bool = True,
    ):
        """Open the requested camera, remapping to a live slot if macOS names are out of order."""
        preferred_id = self.camera_id if camera_id is None else camera_id
        label = requested_label or self._camera_label_overrides.get(preferred_id, "")
        allow_fallback = allow_remap and (not label or not is_virtual_camera_name(label))
        candidates = self._camera_candidate_ids(preferred_id, label) if allow_fallback else [preferred_id]

        for candidate_id in candidates:
            candidate_info = self._camera_info_for_id(candidate_id)
            candidate_label = self._camera_label_overrides.get(
                candidate_id,
                candidate_info.name
                if candidate_info is not None
                else camera_name(candidate_id, self._all_camera_options or self.camera_options),
            )
            requested_is_physical = bool(label and not is_virtual_camera_name(label))
            candidate_is_native_virtual = (
                is_virtual_camera(candidate_info)
                if candidate_info is not None
                else is_virtual_camera_name(candidate_label)
            )
            if label and not is_virtual_camera_name(label) and candidate_is_native_virtual:
                self.logger.log(
                    f"Probing native-virtual slot {candidate_id} ({candidate_label}) "
                    f"only as an OpenCV remap candidate for physical camera {label}"
                )
            cap = self._open_camera_capture_direct(
                candidate_id,
                require_live_frame=True,
                reject_static_placeholder=bool(
                    label and not is_virtual_camera_name(label) and candidate_is_native_virtual
                ),
                reject_native_virtual_slot=bool(
                    label and not is_virtual_camera_name(label) and candidate_is_native_virtual
                ),
                allow_warmup_frame=bool(requested_is_physical and not candidate_is_native_virtual),
            )
            if cap is not None:
                if candidate_id != preferred_id:
                    pretty_label = self._short_label(label or f"Camera {preferred_id}", 28)
                    self._set_camera_status(f"{pretty_label} opened on slot #{candidate_id}", 3.0)
                    self.logger.log(
                        f"Camera slot remapped: requested {preferred_id}, opened {candidate_id}"
                    )
                return cap, candidate_id

        self._set_camera_status("No live camera frame", 3.0)

        return None, preferred_id

    def _reset_camera_services_once(self, force: bool = False) -> None:
        """Ask macOS to restart the camera broker once after virtual slots get stuck."""
        if self._camera_service_reset_done and not force:
            return
        self._camera_service_reset_done = True
        self.logger.log("Resetting macOS camera service after failed live-camera probes")
        try:
            subprocess.run(
                ["killall", "avconferenced"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.0,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass

    def _try_reopen_missing_camera(self) -> Optional[CameraFrameStream]:
        """Retry camera startup after macOS or another app temporarily held the device."""
        now = time.monotonic()
        if now < self._next_camera_reopen_at:
            return None

        self._camera_reopen_attempts += 1
        delay = min(6.0, 1.0 + self._camera_reopen_attempts * 0.65)
        self._next_camera_reopen_at = now + delay
        self.refresh_camera_options(force=True, async_refresh=True)
        if self._camera_reopen_attempts == 1 or self._camera_reopen_attempts % 6 == 0:
            self._reset_camera_services_once(force=self._camera_reopen_attempts % 6 == 0)
            time.sleep(0.45)
        self.logger.log(
            f"Retrying camera startup (attempt {self._camera_reopen_attempts})"
        )
        cap, actual_camera_id = self._open_camera_capture(
            self.camera_id,
            self.camera_label,
            allow_remap=True,
        )
        if cap is None:
            self._set_camera_status("Waiting for camera", 2.0)
            return None

        if actual_camera_id != self.camera_id:
            self.camera_id = actual_camera_id
        self._remember_camera_label(self.camera_id, self.camera_label)
        self._save_selected_camera()
        self._camera_live_saved_for_id = None
        self._camera_reopen_attempts = 0
        self._next_camera_reopen_at = 0.0
        self._camera_service_reset_done = False
        self._set_camera_status(f"Camera live on slot #{self.camera_id}", 3.0)
        self.logger.log(f"Camera recovered on startup retry: slot {self.camera_id}")
        self.gaze_corrector.reset_tracking()
        return CameraFrameStream(cap, self.logger)

    def _update_video_size_from_frame(self, frame: np.ndarray) -> None:
        frame_h, frame_w = frame.shape[:2]
        video_size = (frame_w, frame_h)
        if self.display_cfg.video_size == video_size:
            return

        self.display_cfg.video_size = video_size
        self.display_cfg.face_detect_size = (max(1, frame_w // 2), max(1, frame_h // 2))
        self._last_canvas_size = None
        self.logger.log(f"Video size updated to {frame_w}x{frame_h}")

    def _apply_pending_camera_switch(self, stream: Optional[CameraFrameStream]):
        if self._pending_camera_id is None:
            return stream

        next_camera_id = self._pending_camera_id
        requested_label = self._pending_camera_label
        self._pending_camera_id = None
        self._pending_camera_label = ""
        if next_camera_id == self.camera_id:
            self._camera_switching = False
            return stream

        self.logger.log(f"Switching camera {self.camera_id} -> {next_camera_id}")
        next_cap, actual_camera_id = self._open_camera_capture(
            next_camera_id,
            requested_label,
            allow_remap=True,
        )
        if next_cap is None:
            self.logger.log(f"Could not switch to camera {next_camera_id}")
            self.camera_label = self._camera_label_overrides.get(
                self.camera_id,
                camera_name(self.camera_id, self._all_camera_options or self.camera_options),
            )
            self._camera_switching = False
            self._set_camera_status("Camera did not respond", 3.0)
            self.refresh_camera_options(force=True, async_refresh=True)
            return stream

        if stream is not None:
            stream.release()
        self.camera_id = actual_camera_id
        self.camera_label = requested_label or camera_name(
            self.camera_id,
            self._all_camera_options or self.camera_options,
        )
        self._remember_camera_label(self.camera_id, self.camera_label)
        self._save_selected_camera()
        self._camera_live_saved_for_id = None
        self._camera_switching = False
        self._set_camera_status(f"Selected slot #{self.camera_id}", 2.0)
        self.refresh_camera_options(force=False, async_refresh=True)
        self.gaze_corrector.reset_tracking()
        return CameraFrameStream(next_cap, self.logger)

    def _recover_camera_stream(self, stream: CameraFrameStream, reason: str):
        """Try the physical stream again instead of falling into virtual camera slots."""
        self.logger.log(f"{reason}; looking for another live camera slot")
        stream.release()

        previous_id = self.camera_id
        requested_label = self.camera_label
        cap, actual_camera_id = self._open_camera_capture(
            self.camera_id,
            requested_label,
            allow_remap=True,
        )
        if cap is not None:
            self.camera_id = actual_camera_id
            self.camera_label = requested_label or camera_name(
                self.camera_id,
                self._all_camera_options or self.camera_options,
            )
            self._remember_camera_label(self.camera_id, self.camera_label)
            self._save_selected_camera()
            self._camera_live_saved_for_id = None
            self._set_camera_status(f"Recovered camera on slot #{self.camera_id}", 3.0)
            self.logger.log(f"Recovered camera stream: {previous_id} -> {self.camera_id}")
            self.gaze_corrector.reset_tracking()
            return CameraFrameStream(cap, self.logger)

        self.logger.log("Could not recover a live camera stream")
        return None

    def run(self):
        """Main application loop."""
        self.logger.log(f"Starting camera {self.camera_id}...")
        cap, actual_camera_id = self._open_camera_capture(self.camera_id, self.camera_label)
        if cap is None:
            self.logger.log(f"Could not open camera {self.camera_id}; keeping app open without live stream")
            stream: Optional[CameraFrameStream] = None
            self._next_camera_reopen_at = time.monotonic() + 0.5
        else:
            if actual_camera_id != self.camera_id:
                self.camera_id = actual_camera_id
            self._remember_camera_label(self.camera_id, self.camera_label)
            self._save_selected_camera()
            self._camera_live_saved_for_id = None
            stream = CameraFrameStream(cap, self.logger)

        self.create_settings_panel()
        self.logger.log("Press g toggle, t training, d READ diagnostics, o optimize AI, s settings, l logs, q hide")

        failed_reads = 0
        last_frame_id = 0
        blank_frame_streak = 0
        while True:
            self.process_control_command()
            self.apply_pending_window_actions()
            stream = self._apply_pending_camera_switch(stream)
            if self.should_quit:
                break

            if stream is None:
                recovered_stream = self._try_reopen_missing_camera()
                if recovered_stream is not None:
                    stream = recovered_stream
                    failed_reads = 0
                    last_frame_id = 0
                    blank_frame_streak = 0
                    continue
                display_frame = self._make_inactive_preview_frame("No live physical camera frame")
                self._obs_mjpeg_bridge.update(display_frame)
                key = self._display_app_frame_and_get_key(display_frame)
                time.sleep(0.03)
                key_ascii = key & 0xFF
                if key_ascii == 27:
                    break
                elif key_ascii in (ord("q"), ord("Q")):
                    self.request_hide_window()
                elif key_ascii in (ord("g"), ord("G")):
                    self.toggle_correction()
                    self.logger.log(
                        f"Gaze correction: {'enabled' if self.gaze_correction_enabled else 'disabled'}"
                    )
                elif key_ascii in (ord("c"), ord("C")):
                    self.calibration_mode = not self.calibration_mode
                elif key_ascii in (ord("t"), ord("T")):
                    self.open_training_window()
                elif key_ascii in (ord("d"), ord("D")):
                    self.open_read_diagnostics()
                elif key_ascii in (ord("a"), ord("A")):
                    self.start_smart_training_capture()
                elif key_ascii in (ord("o"), ord("O")):
                    self.bootstrap_offline_personal_ai()
                elif key_ascii in (ord("e"), ord("E")):
                    self.run_ai_personal_agent()
                elif key_ascii in (ord("s"), ord("S")):
                    self.open_settings_window()
                elif key_ascii in (ord("l"), ord("L")):
                    self.open_logs()
                continue

            frame_id, frame, frame_age, stream_failed_reads = stream.snapshot()
            if frame is None:
                failed_reads += 1
                if failed_reads <= 240:
                    if failed_reads == 1:
                        self.logger.log("Camera returned an empty frame; waiting briefly")
                    time.sleep(0.01)
                    continue
                self.logger.log("Failed to read frame after retries")
                recovered = self._recover_camera_stream(stream, "Failed to read frame after retries")
                if recovered is not None:
                    stream = recovered
                    failed_reads = 0
                    last_frame_id = 0
                    blank_frame_streak = 0
                    continue
                stream = None
                failed_reads = 0
                last_frame_id = 0
                blank_frame_streak = 0
                continue
            if frame_id == last_frame_id:
                if stream_failed_reads > 180 and frame_age > 4.0:
                    self.logger.log("Camera stream stopped returning fresh frames")
                    recovered = self._recover_camera_stream(stream, "Camera stream stopped returning fresh frames")
                    if recovered is not None:
                        stream = recovered
                        failed_reads = 0
                        last_frame_id = 0
                        blank_frame_streak = 0
                        continue
                    stream = None
                    failed_reads = 0
                    last_frame_id = 0
                    blank_frame_streak = 0
                    continue
                time.sleep(0.003)
                continue
            last_frame_id = frame_id
            failed_reads = 0
            if self._frame_looks_blank(frame):
                blank_frame_streak += 1
                if blank_frame_streak == 1:
                    self.logger.log("Camera is returning blank placeholder frames")
                stream_age = time.monotonic() - stream.started_at
                if stream_age < 10.0 and blank_frame_streak <= 300:
                    self._set_camera_status("Camera is warming up", 1.0)
                elif blank_frame_streak > 90:
                    recovered = self._recover_camera_stream(stream, "Camera returned blank frames")
                    if recovered is not None:
                        stream = recovered
                        failed_reads = 0
                        last_frame_id = 0
                        blank_frame_streak = 0
                        continue
                    stream = None
                    failed_reads = 0
                    last_frame_id = 0
                    blank_frame_streak = 0
                    continue
            else:
                blank_frame_streak = 0
                if self._camera_live_saved_for_id != self.camera_id:
                    self._save_selected_camera(open_camera_id=self.camera_id)
                    self._camera_live_saved_for_id = self.camera_id
            frame = self._prepare_pipeline_frame(frame)
            self._update_video_size_from_frame(frame)

            processing_started_at = time.monotonic()
            if self.gaze_correction_enabled:
                display_frame = self.process_frame(frame)
                self._record_pipeline_timing(time.monotonic() - processing_started_at)
            else:
                display_frame = frame.copy()
            self._virtual_camera_sink.write(display_frame)
            self._obs_mjpeg_bridge.update(display_frame)

            # Draw calibration overlay if enabled
            if self.calibration_mode:
                self.draw_calibration_overlay(display_frame)

            key = self._display_app_frame_and_get_key(display_frame)

            key_ascii = key & 0xFF
            if key_ascii == 27:
                break
            elif key_ascii in (ord("q"), ord("Q")):
                self.request_hide_window()
            elif key_ascii in (ord("g"), ord("G")):
                self.toggle_correction()
                self.logger.log(
                    f"Gaze correction: {'enabled' if self.gaze_correction_enabled else 'disabled'}"
                )
            elif key_ascii in (ord("c"), ord("C")):
                self.calibration_mode = not self.calibration_mode
                self.logger.log(
                    f"Calibration mode: {'enabled' if self.calibration_mode else 'disabled'}"
                )
            elif key_ascii in (ord("r"), ord("R")):
                self.reset_settings_panel()
                self.logger.log("Gaze tuning reset to default")
            elif key_ascii == ord("1"):
                self.set_ai_training_label("read")
            elif key_ascii == ord("2"):
                self.set_ai_training_label("live")
            elif key_ascii == ord("3"):
                self.set_ai_training_label("glance")
            elif key_ascii == ord("0"):
                self.set_ai_training_label(None)
            elif key_ascii in (ord("t"), ord("T")):
                self.open_training_window()
            elif key_ascii in (ord("d"), ord("D")):
                self.open_read_diagnostics()
            elif key_ascii in (ord("a"), ord("A")):
                self.start_smart_training_capture()
            elif key_ascii in (ord("o"), ord("O")):
                self.bootstrap_offline_personal_ai()
            elif key_ascii in (ord("e"), ord("E")):
                self.run_ai_personal_agent()
            elif key_ascii in (ord("s"), ord("S")):
                self.open_settings_window()
            elif key_ascii in (ord("l"), ord("L")):
                self.open_logs()
            elif key_ascii in (ord("f"), ord("F")):
                self.train_personal_ai()
            elif self.calibration_mode:
                self.handle_calibration_key(key)

        # Cleanup
        self.gaze_corrector.save_tuning_settings()
        if stream is not None:
            stream.release()
        self._virtual_camera_sink.close()
        self._obs_mjpeg_bridge.close()
        cv2.destroyAllWindows()
        self.gaze_corrector.close()
        self.logger.log("Shutdown complete")
