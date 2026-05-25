# Codex Windows Handoff

This file is the continuity note for a new Codex session on Windows.

## Project

Repository:

```text
https://github.com/kuaweriz/Lolleris-correction.git
```

Product name:

```text
Lolleris
```

User goal:

```text
Build a realistic READ-aware eye-contact / gaze-stabilization app.
When the user reads, pupils should appear fixed at the last natural gaze
position instead of visibly scanning lines.
```

## Current state

- The macOS app is the stable control surface.
- It has local camera preview, READ detection, diagnostics, logs, settings, and
  local training state.
- The repository `main` branch is the safe public baseline.
- Do not re-enable failed live elastic iris experiments by default.
- The next serious direction is a Windows RTX proof of concept for the eye
  renderer.

## Important history

The team already tried multiple macOS/OpenCV-style live approaches:

- synthetic pupil overlays;
- physical iris crop movement;
- inpainting the original iris and pasting it at the target;
- broad visual hold of the eye aperture;
- elastic remap of the live iris region.

These approaches reduced some pupil motion but produced unacceptable artifacts:

- muddy or grey pupils;
- glassy eyes;
- cross-eye drift;
- visible jumps during READ lock;
- fake pasted-iris appearance;
- poor behavior with partially closed eyelids and normal desk lighting.

Conclusion:

```text
Do not keep trying to solve the final visual quality with hand-written
OpenCV remaps on macOS. Use the macOS app as the shell and diagnostics layer,
then test a Windows RTX/neural renderer backend.
```

## What to do first on Windows

1. Clone the repository.

```powershell
git clone https://github.com/kuaweriz/Lolleris-correction.git
cd Lolleris-correction
```

2. Create a new branch for Windows work.

```powershell
git checkout -b codex/windows-rtx-poc
```

3. Read these files first.

```text
README.md
docs/windows-rtx-prototype.md
docs/windows-rtx-exclusive-brief.md
docs/architecture.md
docs/codex-windows-handoff.md
docs/project-memory.md
```

4. Build a minimal prototype before touching the macOS app shell.

The first Windows prototype should be small:

```text
webcam input -> RTX / neural gaze backend -> preview window -> metrics/logs
```

Do not start by rebuilding all UI.

## RTX prototype acceptance criteria

The prototype is only worth integrating into Lolleris if it passes these checks:

- no grey/glassy iris;
- no pasted pupil look;
- no cross-eye drift;
- no obvious eye jumps during reading;
- stable under partially closed eyelids;
- latency acceptable for live camera use;
- clear fallback when tracking confidence drops.

## Candidate backend direction

Research and test, in this order:

1. NVIDIA Maxine / NVIDIA Broadcast-style eye contact.
2. NVIDIA eye-contact NIM or SDK path, if accessible.
3. ONNX/TensorRT neural gaze renderer with controllable pitch/yaw, if available.

Important limitation:

```text
Plain NVIDIA Broadcast-style Eye Contact usually redirects toward the camera.
The user wants something subtler: hold or redirect toward a screen/last-gaze
target during READ, not always direct camera stare.
```

## Do not repeat

- Do not promise that Windows RTX is guaranteed.
- Do not push broken visual experiments into `main`.
- Do not use private webcam screenshots in public README assets.
- Do not commit local model weights, camera databases, or user settings.
- Do not treat low replay jitter as proof of visual quality. The user's visual
  test is the real acceptance gate.

## How to keep continuity with the Mac session

If the new Windows Codex cannot see the old chat, paste this prompt:

```text
We are continuing Lolleris from the Mac Codex session. Read
docs/project-memory.md, docs/codex-windows-handoff.md, and
docs/windows-rtx-exclusive-brief.md first. The Mac app is a stable shell; do not
repeat OpenCV iris overlay/remap attempts. Build a minimal Windows RTX proof of
concept for realistic READ-aware eye rendering. Keep main safe, use a feature
branch, and push work to https://github.com/kuaweriz/Lolleris-correction.git.
```

## Communication style

The user prefers direct Russian explanations, honest technical assessment, and
fast iteration, but does not want broken visual experiments presented as
finished results. Be clear when something is a prototype, and show evidence
before recommending integration.
