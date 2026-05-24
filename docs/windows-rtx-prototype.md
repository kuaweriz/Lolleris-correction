# Windows RTX Prototype Plan

This branch keeps the macOS application stable while preparing a separate RTX
prototype for the eye-rendering backend.

## Why this exists

The current macOS implementation can run locally and expose useful READ
diagnostics, but high-quality pupil fixation is limited by the available
renderer. Hand-written OpenCV remaps and iris overlays can hide motion, but they
also risk visible artifacts on real webcam frames: muddy pupils, glassy eyes, or
cross-eye drift.

The Windows RTX prototype is meant to test whether a neural renderer can become
the new gaze engine while Lolleris keeps the app shell, settings, READ detection,
logs, and diagnostics.

## Prototype goals

- Capture webcam frames on Windows.
- Run an RTX-backed gaze or eye-contact backend.
- Show a live preview with latency and quality telemetry.
- Verify whether eye motion during reading can be reduced without visible iris
  overlays.
- Keep the prototype small until visual quality is proven.

## Candidate backends

- NVIDIA Maxine / Broadcast-style eye contact.
- NVIDIA eye-contact NIM or similar RTX/TensorRT path.
- ONNX/TensorRT neural gaze renderer, if a controllable gaze target is available.

## Acceptance criteria

- No pasted pupil look.
- No grey or glassy iris artifacts.
- No cross-eye drift when the user reads.
- Stable under low eyelid openness and normal desk lighting.
- Latency low enough for live camera use.
- Clear fallback when tracking confidence drops.

## Integration direction

If the prototype passes, Lolleris should treat the renderer as a swappable
backend:

```text
Lolleris UI + READ Agent + Settings + Logs
                |
                v
        macOS backend today
        Windows RTX backend next
```
