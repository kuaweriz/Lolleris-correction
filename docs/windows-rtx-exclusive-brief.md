# Windows RTX Exclusive Brief

This is the expanded brief for the Windows Codex session. The goal is to build a
small but serious RTX proof of concept for Lolleris, not another OpenCV iris
remap.

## Core Idea

Create a new renderer path called:

```text
Lolleris RTX READ Engine
```

The engine should prove whether RTX/neural rendering can make READ mode look
natural:

```text
webcam frame
  -> face / eye crop tracker
  -> READ state and last natural gaze target
  -> RTX neural eye renderer
  -> visual quality gate
  -> live preview
```

The Mac app remains the shell and diagnostic reference. The Windows prototype is
where we test the renderer that might eventually replace the current eye-warp
backend.

## Why This Must Be RTX / Neural

The Mac experiments showed that moving pixels by hand is not enough. The
problem is not only "where is the pupil"; it is also:

- eyelid occlusion;
- corneal highlights;
- iris texture;
- symmetry between two eyes;
- temporal stability;
- camera blur and low light;
- avoiding a pasted synthetic layer.

The RTX version should treat this as neural eye rendering, not image patching.

## Backend Tracks To Test

### Track A: NVIDIA Maxine / AR SDK Baseline

Goal:

```text
Can NVIDIA's gaze redirection produce natural eyes on this user's webcam?
```

Use it as a quality baseline, even if it only redirects toward the camera.

Acceptance:

- eyes look realistic;
- no grey/glassy pupil;
- no cross-eye drift;
- stable while reading text;
- latency is usable.

Known limitation:

```text
Camera eye contact is not the same as the user's desired READ behavior.
The user wants a subtler hold toward the screen/last natural gaze, not always a
hard camera stare.
```

### Track B: Controllable 2D Gaze-Angle Renderer

Goal:

```text
Find or build a backend that accepts an eye crop plus yaw/pitch target.
```

This is the most important track for Lolleris.

Desired API shape:

```python
output_eye = renderer.render(
    frame_bgr=frame,
    face=face_state,
    left_eye=left_eye_state,
    right_eye=right_eye_state,
    target_yaw=target_yaw,
    target_pitch=target_pitch,
    strength=strength,
)
```

READ mode then becomes:

```text
when READ starts:
  save last natural gaze target

while READ is active:
  keep target_yaw / target_pitch near that saved target
  do not force full camera stare
  suppress line-scanning micro-saccades
```

### Track C: TensorRT / ONNX Acceleration

Goal:

```text
If a suitable ONNX or PyTorch renderer exists, convert/accelerate it for RTX.
```

Prototype can start in Python, but the architecture should not trap the project
in slow Python copies forever. Keep a clean boundary so later versions can move
to TensorRT, CUDA, or a native plugin.

## Exclusive Lolleris Features

These are the "not just NVIDIA Broadcast" parts.

### 1. READ Target Composer

Purpose:

```text
Choose where the eyes should appear to look during reading.
```

Modes:

- `camera_contact`: classic eye contact, useful as baseline.
- `last_natural`: hold the gaze from just before READ lock.
- `screen_center`: subtle screen-facing gaze, less intense than camera contact.
- `manual_vector`: developer slider for yaw/pitch experiments.

The first prototype should expose these modes in a debug panel or config file,
not a full app UI.

### 2. Temporal Eye Lock

Purpose:

```text
Keep the rendered gaze stable across frames without freezing eyelids or face.
```

Rules:

- lock target slowly, not with frame-to-frame jumps;
- let blinks pass through naturally;
- release smoothly when READ ends;
- never re-anchor during active READ unless tracking was lost and reacquired.

### 3. RTX Quality Sentinel

Purpose:

```text
Automatically reject frames that look visually broken.
```

First metrics:

- eye crop sharpness;
- iris darkness/contrast range;
- left/right gaze symmetry;
- blink/eyelid openness;
- temporal jump distance;
- renderer confidence if backend provides it.

If quality fails:

```text
fall back to original frame or reduced-strength correction
```

Never show an obviously broken eye just because READ is active.

### 4. A/B Evidence Recorder

Purpose:

```text
Record short side-by-side clips for honest review.
```

Every prototype run should be able to save:

```text
original | rendered | diagnostics overlay
```

This prevents repeating the Mac problem where metrics looked acceptable but the
visual result was bad.

### 5. READ Repair Agent For Renderer Settings

Purpose:

```text
Let an agent tune renderer settings from reports, but only inside safe bounds.
```

It may adjust:

- correction strength;
- target mode;
- smoothing;
- confidence threshold;
- blink gating;
- fallback sensitivity.

It must not:

- retrain a model silently;
- push changes to `main`;
- apply large live changes mid-read;
- claim success without a saved A/B clip.

## Prototype Folder Shape

Suggested structure:

```text
prototypes/windows_rtx/
  README.md
  requirements.txt
  run_preview.py
  lolleris_rtx/
    __init__.py
    camera.py
    renderer_base.py
    maxine_backend.py
    onnx_backend.py
    read_target.py
    quality_sentinel.py
    recorder.py
```

The first commit does not need all backends working. It should create the
structure and one minimal preview path.

## Milestone 1: Windows Preview Spine

Build this first:

```text
OpenCV webcam preview + face/eye detection + side-by-side recorder
```

No RTX renderer yet. This proves:

- Windows camera access works;
- FPS and latency logging works;
- clips can be saved for review;
- the prototype environment is sane.

## Milestone 2: First RTX Renderer Backend

Add one renderer backend:

```text
Maxine/NIM/ONNX renderer -> preview -> quality sentinel -> recorder
```

Run it in `camera_contact` mode first. Do not build custom READ logic until the
renderer looks natural.

## Milestone 3: READ-Aware Modes

Add:

```text
last_natural
screen_center
manual_vector
```

Then test whether reading can be hidden without forcing an unnatural camera
stare.

## Success Report Format

The Windows Codex should report results like this:

```text
Backend tested:
Hardware:
FPS / latency:
Mode:
Saved A/B clip:
Visual result:
Known failures:
Next action:
```

## Links To Check On Windows

- NVIDIA Maxine AR SDK documentation:
  <https://docs.nvidia.com/maxine/ar/API/Architecture/using-ar-features.html>
- NVIDIA Eye Contact / Gaze Redirection NGC collection:
  <https://catalog.ngc.nvidia.com/orgs/nvidia/teams/maxine/collections/nvargazeredirection>
- NVIDIA eyecontact NIM model card:
  <https://build.nvidia.com/nvidia/eyecontact/modelcard>
- NVIDIA TensorRT Python API:
  <https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/python-api-docs.html>

## Copy-Paste Prompt For Windows Codex

```text
Мы продолжаем Lolleris. Сначала прочитай:
- docs/project-memory.md
- docs/codex-windows-handoff.md
- docs/windows-rtx-prototype.md
- docs/windows-rtx-exclusive-brief.md

Наша цель не "просто включить NVIDIA Broadcast", а сделать Lolleris RTX READ
Engine: RTX/neural renderer, который в READ режиме удерживает взгляд в последней
натуральной позиции или в screen-aware target, без серых/стеклянных зрачков и
без OpenCV-накладок.

Начни с feature branch codex/windows-rtx-poc. Не трогай main напрямую. Сначала
сделай минимальный Windows prototype folder:
prototypes/windows_rtx/

Первый milestone: OpenCV webcam preview + face/eye detection + side-by-side
recorder + latency/FPS logs. Потом уже подключай Maxine/NIM/ONNX/TensorRT
backend. Каждый визуальный успех доказывай A/B клипом original | rendered |
diagnostics.

Не обещай 100% успех. Если backend может только смотреть в камеру, честно скажи
это и используй его как baseline. Главный критерий: пользователь визуально не
видит чтение, а глаза выглядят естественно.
```
