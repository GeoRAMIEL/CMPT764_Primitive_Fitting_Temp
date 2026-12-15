# Slide deck editing rules

This directory contains the audience deck and Presenter View for a four-speaker talk.
Keep both views usable offline by double-clicking their HTML files.

## File map

- `index.html` defines audience slides, order, timing, steps, and media.
- `presenter.html` shows the speaker clock, cues, beat cards, and controls.
- `styles.css` sets the palette, type, layout, and transitions.
- `app.js` controls navigation, timing, notes, video cues, and scene changes.
- `webgpu_engine.js` renders live 3D views through `window.Slide3D`.
- `notes_data.js` defines slide order, speaker times, and spoken beats.
- `assets/meshes/mesh_data.js` bundles model data for offline use.
- `assets/meshes/dog_part_flow.js` bundles the dog part demonstration.
- `assets/manim/` holds videos and posters. Edit animation sources in `manim_src/`.
- `serve.py` runs an optional local server.
- `../README.md` records controls, timing, and the click and animation audit.

## Edit scope

- Edit only inside `deliverables/slides/`. Update `../README.md` only when
  slide counts, beat counts, or cue frames change.
- Never change tracked algorithm code or submodules, including `PartField` and `superfit`.
- Fix one slide or issue at a time. Preserve all other verified slides.
- Remove temporary capture and verification scripts and stale compressed packages.
- Never commit secrets or large files that the deck does not use.

## Running order and timing

Keep 20 slides and 63 click beats, including Step 0 on each slide.
Slide numbers come from the order; each slide keeps its `data-id`. Slides 2–5 are ids
`3`–`6`, Slides 6, 7, 8 are ids `9`, `7`, `10` and Slides 9–12 are ids `11`–`14`
(ids `2` and `8` were removed). Ids, not numbers,
key `cueFrames`, `stepHooks` and the notes.
Keep the two Apple-style openings at `0:00` each, in order `orbit`, then `title`.
Leave the timer paused until the Part 1 index (`idx01`). Press `P` there to start exactly `10:00`.
Number only the 12 content slides from `1/12` through `12/12`.
Each section index takes `0:05` within the incoming speaker's time.

| Speaker | Time | Slides in order |
| --- | --- | --- |
| S1 | 2:15 | `idx01`, 1–3 |
| S2 | 2:30 | `idx12`, 4–5 |
| S3 | 2:30 | `idx23`, 6–8 |
| S4 | 2:45 | `idx34`, 9–12 |

End with untimed Q&A backups B1 and B2 (`b1`, `b2`).
Keep the exact Opening 2 title `Adaptive Shape Fitting with Spherical Harmonic Primitives` and team order.

1. Hebin Yao
2. Yueyang Li
3. Eric Liu
4. Yuehai Zhou

On `idx01`, highlight Problem & Primitive beside the assembled dog. Only a drag turns it.
Part 1 must explain why the problem matters, what goes in, and what comes out.
Use live 3D examples on Slide 2 (id `3`) to show why fitting is hard. Avoid bullet-only explanations.

## Visual rules

- Use only `#FFFFFF` (background), `#181C24` (ink), `#2166AC` (steel blue),
  `#B2182B` (crimson), and their alpha tints across HTML, CSS, SVG, WebGPU,
  WebGL2, Canvas2D, Manim, and Presenter View.
- Use the same `Inter` sans-serif stack everywhere. No monospace or serif overrides.
- Keep each audience slide under 100 visible words at every step.
  Let 3D views, diagrams, and layout explain the point. Omit redundant labels.
- Keep Apple Keynote spacing with generous empty space and spring deceleration
  using `cubic-bezier(0.16, 1, 0.3, 1)`. Fit `1280x720` (16:9) without overflow or scrollbars.
- Keep the Fullscreen toggle and `F` shortcut accessible at all times.
  Call `stopPropagation()` on the toggle click so it never advances the deck.

## Motion and 3D

Start every story animation, Manim video, and state or degree morph paused at Step 0.
Never autoplay on entry. Each click plays one segment and holds the next cue frame.
Back seeks to the previous cue and pauses there. Keep `cueFrames` in `app.js` in sync.
The four Manim videos have 17 segments at 30 frames per second across
Slide 6 (4), Slide 7 (2), Slide 8 (6), and Slide 11 (5) (ids `9`, `7`, `10`, `13`).

Allow only these two continuous ambient loops without a click.

1. Keep a gentle turntable orbit across both openings for the five generated models
   `dog`, `hand`, `pot`, `rod`, and `sofa`. Start at 64° looking down in Opening 1.
   Next lowers the camera smoothly to 8° near eye level in 1.15 seconds on Opening 2.
   Back reverses the move.
2. In the left viewport of `SPEAKER 3 · 3 Fitting & Split` (`idx23`), rotate through
   an 8-second cycle. Start with an ellipsoid, apply spherical harmonic (SH)
   deformation, show a crimson cut plane, then split into two fitted child SH primitives.

Respect `prefers-reduced-motion`. Pause GPU and video loops when their slide is inactive.
Every 3D viewport must work on WebGPU, then fall back to WebGL2 and Canvas2D.

## Notes and offline sync

- In `notes_data.js`, write one spoken sentence per line. Start the first line
  of every beat with `step > 0` with the literal marker `(click)`.
- Require `beats.length === maxSteps + 1` on each slide. Every click must update
  the audience visual, the active Presenter View beat card (`S`), and the notes drawer (`N`).
  Keep the `On Screen` cue, `Up Next (click)` preview, and smooth auto-scroll in sync.
- Speak rounded numbers with at most two decimal places, such as “around 0.87”,
  “about 0.09”, or “below 95 percent”. Keep exact benchmark decimals only in audience tables.
- Load only classic `<script>` tags and bundled data from both mesh scripts and
  `notes_data.js`. Never require `fetch()`, a network connection, or a server.
- Use `window.postMessage` for two-way sync between `index.html` and `presenter.html` over `file://`.

## Required checks before finishing any edit

- Open `index.html` over `file://` in headless Chromium. Verify WebGPU, `?renderer=webgl2`,
  and `?renderer=canvas2d` with zero console errors, page errors, or failed requests.
- Check all steps for the four colors, Inter, fewer than 100 visible words, and exact
  `1280x720` fit with no overflow. Test Fullscreen and `F` without advancing.
- Verify 20 slides, exactly `10:00`, and all four speaker times. Check all 17 segments
  forward and back. Confirm zero videos play at Step 0.
- Check all 63 beats against slide steps in both directions and in both notes views.
  Require zero matches for `\d+\.\d{3,}` in spoken lines.
- Capture and visually inspect PNGs of changed slides at each affected step.
- Remove temporary files. Check `git status --short` for a clean tree apart from intended edits.
