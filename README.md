# Lolleris

**Local gaze stabilization and READ-aware eye-contact correction for macOS.**

Lolleris is a local macOS camera app that stabilizes eye contact while you read, detects READ vs LIVE gaze motion, and exposes diagnostics so you can see what the model and READ agent are doing.

<img src="https://github.com/user-attachments/assets/66e2355a-20d7-4ac5-b711-cb1b2ff653d7" style="width: 160px; display: block;">

## Demo

<a href="https://www.youtube.com/watch?v=tOobANsNzOQ" target="_blank">
  <img src="https://img.youtube.com/vi/tOobANsNzOQ/0.jpg" style="width: 320px; display: block;">
</a>

## Build And Run

Use the project run script:

```bash
./script/build_and_run.sh --verify
```

It builds `/Users/stanislav/Desktop/Lolleris.app`, launches it, and verifies that the app process is running.

## Requirements

- macOS 14 (Sonoma) or later
- A connected webcam or built-in camera
- Camera access permission granted to the app

## Getting Started

1. **Download and open** the app from the link above.
2. **Grant camera access** when prompted by macOS.
3. **Select your camera** from the dropdown in the top-right corner of the app window.
4. **Enable gaze correction** using the toggle in the settings panel.
5. Open `READ LAB` when you want to see why the READ agent is locking, releasing, or tuning the model.

## Controls

| Key | Action |
| --- | ------ |
| `g` | Toggle gaze correction on / off |
| `c` | Toggle calibration panel |
| `t` | Open training window |
| `d` | Open READ diagnostics |
| `s` | Open settings |
| `l` | Open logs |
| `o` | Build/refresh the offline personal model |
| `a` | Start smart capture |
| `q` | Hide the main window |

## Calibration

Press `c` to open the calibration panel and fine-tune the correction for your setup:

| Control | Action |
| ------- | ------ |
| `↑` `↓` `←` `→` | Adjust camera position up/down/left/right |
| `+` / `-` | Adjust camera distance (closer/further) |
| `[` / `]` | Adjust focal length |
| `r` | Reset all values to default |

> **Tip:** Start with the defaults. Only calibrate if the gaze correction looks off for your specific desk setup.

---

## Advanced: Build from Source / Python CLI

If you want to run from source or use the Python CLI directly:

### Prerequisites

- [Python 3.12+](https://www.python.org/downloads/)
- [Poetry](https://python-poetry.org/docs/)
- [CMake](https://cmake.org/download/)
- [pkg-config](https://www.freedesktop.org/wiki/Software/pkg-config/)

### Install

```bash
brew install pkg-config cmake
poetry install
```

### Download model weights

Download from [GitHub Releases](https://github.com/WangWilly/gaze-correction-cam/releases) and place in the correct directories:

- `lm_feat/shape_predictor_68_face_landmarks.dat`
- `weights/warping_model/flx/12/L/` and `.../R/` — checkpoint + weight files
- *(Optional)* `models/face_landmarker.task` — for MediaPipe backend

### Run

```bash
# Default app backend
poetry run python bin_single_window.py --backend mediapipe

# Specific camera
poetry run python bin_single_window.py --camera 1
```

---

## How It Works

1. Captures your webcam feed in real-time
2. Detects your face and eye positions using computer vision
3. Calculates where your eyes need to point to look at the camera
4. Applies a learned neural network warp to redirect your gaze
5. Outputs the corrected video as a virtual camera device

---

*Looking for architecture details or module documentation? See [docs/architecture.md](docs/architecture.md).*
