# Lolleris

**Local READ-aware gaze stabilization for macOS, with a Windows RTX research path.**

Lolleris is a desktop camera app for experimenting with gaze correction while
reading. It runs locally, detects READ vs LIVE eye motion, exposes diagnostics,
and gives you a controlled place to test eye-contact stabilization without
sending camera frames to a cloud service.

![Lolleris preview](docs/assets/lolleris-hero.svg)

> Status: alpha research build. The macOS app is usable for local testing and
> diagnostics. The next major research target is a Windows RTX renderer for more
> realistic eye synthesis.

## Highlights

- Local camera preview and correction loop.
- READ-aware lock logic for reading sessions.
- RIT Replay diagnostics for lock quality, pupil jitter, and false READ risk.
- Local personal READ model and training samples.
- Camera selection, settings, logs, and diagnostics windows.
- OBS-friendly MJPEG bridge for local preview workflows.
- Clean macOS app bundle build script.
- Windows RTX prototype plan for the next renderer backend.

![Lolleris pipeline](docs/assets/read-pipeline.svg)

## Quick Start

```bash
./script/build_and_run.sh --verify
```

The script builds and launches:

```text
/Users/stanislav/Desktop/Lolleris.app
```

It also verifies that the Python camera engine is running.

## Requirements

- macOS 14 Sonoma or newer
- Built-in or external webcam
- Camera permission for `Lolleris`
- Python environment from the project setup
- Model weights in the expected local directories

## Model Files

Large model files are intentionally not stored in git. Place them locally:

```text
lm_feat/shape_predictor_68_face_landmarks.dat
weights/warping_model/flx/12/L/
weights/warping_model/flx/12/R/
models/face_landmarker.task
```

The repository ignores `weights/`, `lm_feat/`, and `models/` so the public repo
stays lightweight.

## Runtime Controls

| Key | Action |
| --- | ------ |
| `g` | Toggle gaze correction |
| `c` | Toggle calibration panel |
| `t` | Open training window |
| `d` | Open READ diagnostics |
| `s` | Open settings |
| `l` | Open logs |
| `o` | Build or refresh the offline personal model |
| `a` | Start smart capture |
| `q` | Hide the main window |

## Calibration Controls

| Key | Action |
| --- | ------ |
| `Up` / `Down` / `Left` / `Right` | Adjust camera position |
| `+` / `-` | Adjust camera distance |
| `[` / `]` | Adjust focal length |
| `r` | Reset calibration values |

## Project Structure

```text
bin_single_window.py              Main application entry point
displayers/                       UI, camera loop, face predictor integration
model_managers/                   Gaze model, READ detector, READ agent, diagnostics
script/build_and_run.sh           Build, sign, launch, and verify Lolleris.app
scripts/lolleris_launcher.m       Native macOS launcher wrapper
docs/                             Architecture notes and research docs
```

## Privacy

Lolleris is designed as a local-first app:

- Camera frames are processed on the machine.
- Personal READ data is stored under local Application Support.
- User settings and training databases are ignored by git.
- Public screenshots in this repository are synthetic diagrams, not private
  webcam captures.

## Research Notes

The macOS branch is the stable app shell and diagnostics environment. Some
realistic eye-fixation experiments are intentionally kept out of the live path
until they pass visual quality checks.

The next renderer work is tracked here:

- [Windows RTX Prototype Plan](docs/windows-rtx-prototype.md)
- [Windows RTX Exclusive Brief](docs/windows-rtx-exclusive-brief.md)
- [Codex Windows Handoff](docs/codex-windows-handoff.md)
- [Project Memory](docs/project-memory.md)
- [Architecture Documentation](docs/architecture.md)
- [Useful Research Links](docs/useful_links.md)

## Build From Source

Install system dependencies:

```bash
brew install pkg-config cmake
```

Install Python dependencies:

```bash
poetry install
```

Run from source:

```bash
poetry run python bin_single_window.py --backend mediapipe
```

Run with a specific camera index:

```bash
poetry run python bin_single_window.py --backend mediapipe --camera 1
```

## Roadmap

- Keep macOS app stable as the control surface.
- Improve READ diagnostics and failure reporting.
- Build a minimal Windows RTX proof of concept.
- Compare RTX neural rendering against the current macOS warp path.
- Integrate a renderer backend only after it passes visual quality tests.

## Credits

Lolleris builds on gaze-correction research and the original open-source
warping-model approach documented in [docs/orignal_doc.md](docs/orignal_doc.md).
