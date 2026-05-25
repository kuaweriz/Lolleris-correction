# Lolleris Project Memory

This document preserves the important context from the Mac Codex session so the
project can continue on another machine even if the original chat is not
available.

## Current owner goal

The user wants Lolleris to make reading look natural on camera:

- while the user reads, visible pupil motion should be hidden;
- pupils should stay in the last natural gaze position before READ lock;
- the result must not look like pasted pupils, grey glass, or cross-eye drift;
- the app should remain local-first and understandable;
- Windows RTX is being explored because the macOS renderer hit quality limits.

## Repository state

GitHub repository:

```text
https://github.com/kuaweriz/Lolleris-correction.git
```

Safe public branch:

```text
main
```

Important local history from the Mac:

```text
main/master safe baseline: 9244e07 Stabilize Lolleris READ gaze lock
repo polish commit: 3ff269c Polish repository presentation
handoff commit: fe69387 Add Windows Codex handoff
```

Failed elastic live experiment was intentionally parked in a local stash on the
Mac and should not be treated as production work.

## What worked

- The app can build and launch on macOS via:

```bash
./script/build_and_run.sh --verify
```

- Lolleris was renamed and separated from the original `spec3` identity.
- The app has a more complete UI direction, logs, settings, diagnostics, and
  READ training concepts.
- RIT Replay and READ Agent diagnostics can report lock quality, jitter, risk,
  and events.
- The GitHub repository is now public, has a polished README, SVG hero images,
  and a Windows RTX handoff file.

## What failed visually

Several live eye-fixation approaches were tried on macOS:

- black-square/debug overlay cleanup;
- synthetic pupil overlays;
- moving the iris as a crop;
- inpainting the old iris location and pasting the iris at a target;
- broad eye-aperture visual hold;
- elastic remap of the real eye region.

The failure modes were unacceptable:

- pupils still visibly moved while reading;
- pupils jumped sharply;
- grey/glassy iris;
- muddy pupil center;
- cross-eye drift;
- fake pasted layer;
- distorted eye aperture;
- very bad behavior when eyelids were partially closed.

Important conclusion:

```text
Do not keep trying to reach final visual quality using hand-written OpenCV iris
movement on macOS. It can make metrics look better while still looking terrible
to the user.
```

## Why Windows RTX is next

The Mac path lacks a strong neural eye renderer. The likely solution is not
another mask or remap, but a renderer that can synthesize realistic eye detail
under motion and eyelid occlusion.

Windows with NVIDIA RTX is being explored because it may allow:

- NVIDIA Maxine / Broadcast-style eye contact;
- NVIDIA eye-contact NIM or SDK paths;
- TensorRT / ONNX neural gaze rendering;
- lower latency for video inference;
- better quality than manual OpenCV image manipulation.

This is not guaranteed. It is a proof of concept, not a promise.

## Next technical step

On Windows, start small:

```text
webcam input -> RTX/neural gaze backend -> preview window -> quality metrics
```

Do not begin by rebuilding the whole app UI.

Recommended first branch:

```powershell
git checkout -b codex/windows-rtx-poc
```

Files to read first:

```text
README.md
docs/codex-windows-handoff.md
docs/windows-rtx-prototype.md
docs/windows-rtx-exclusive-brief.md
docs/architecture.md
docs/project-memory.md
```

## Acceptance criteria for a Windows prototype

The prototype is only useful if it passes visual review:

- no grey/glassy iris;
- no pasted pupil look;
- no cross-eye drift;
- no obvious pupil jumps;
- no visible reading scan;
- stable under normal desk lighting;
- stable when eyelids are partly closed;
- latency low enough for live camera preview;
- clear fallback when tracking confidence drops.

## Important communication context

The user is Russian-speaking and prefers direct, honest answers. They are
frustrated by broken visual experiments being presented as progress. Be clear:

- say when a result is only a prototype;
- do not overpromise;
- show evidence before integration;
- keep `main` safe;
- push experiments to feature branches;
- explain what the agent is doing in normal human language.

## Prompt for a new Windows Codex chat

Paste this when starting a new Codex session on Windows:

```text
Мы продолжаем Lolleris после Mac-сессии. Прочитай docs/project-memory.md и
docs/codex-windows-handoff.md, затем docs/windows-rtx-exclusive-brief.md. Наша
цель: минимальный Windows RTX proof of concept для реалистичного READ-aware eye
rendering. Не повторяй OpenCV эксперименты с накладками/ремапами зрачков. main
держим безопасным, работаем в feature branch, пушим в
https://github.com/kuaweriz/Lolleris-correction.git.
```

## What not to lose

The most important lesson from the Mac session:

```text
Metrics are not enough. The only real acceptance gate is whether the user's
eyes look natural in live reading video.
```
