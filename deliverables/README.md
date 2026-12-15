# Final Deliverables

This directory holds the final presentation and report materials for the CMPT 464/764 primitive-fitting project.

## Structure

- `slides/` — Presentation draft, the HTML slide deck, and slide-ready figures.
  - `slide-draft.md`: Grounded page-by-page 10-minute (4-speaker) slide outline, timing table, backup Q&A slides, and pre-talk asset checklist.
  - HTML deck (20 slides and 59 beats, including 2 untimed openings, 4 five-second section indexes, 12 content slides and 2 untimed Q&A backups):
    - `index.html`: The running order is `orbit`, `title`, `idx01`, 1–3, `idx12`, 4–5, `idx23`, 6–8, `idx34`, 9–12, `b1`, `b2`. Slide numbers are counted from the order, while each slide keeps its `data-id`: Slides 2–5 are ids `3`–`6`, Slides 6, 7, 8 are ids `9`, `7`, `10` (the loss-mask slide, id `7`, follows the fitting slide), and Slides 9–12 are ids `11`–`14`. Ids `2` (fitting failures) and `8` (part-wise ResFit) were removed. The ids in `app.js` and `notes_data.js` are unchanged.
    - `presenter.html`: Presenter View, a second window for the speaker (key `S`). It also opens alone by double-click.
    - `notes_data.js` groups the speaker notes for all 20 slides by click step in `window.SLIDE_NOTES`. Each line holds one sentence. The four speakers have 2:15, 2:30, 2:30 and 2:45, including their five-second indexes. Speaker 1 spends 5 seconds on `idx01`, then 55, 20 and 55 seconds on Slides 1–3.
    - `styles.css`: Layout and the four deck colours (`#FFFFFF`, `#181C24`, `#2166AC`, `#B2182B`); one font stack.
    - `app.js`: Classic script (no `import`, no `fetch`). Navigation, click steps, footer progress strip, speaker timer, link to the Presenter View, notes drawer, video control, Slide 9 table (id `11`, two views), 3D scenes.
    - `webgpu_engine.js`: Classic script; exposes `window.Slide3D`. Live 3D viewports. WebGPU (WGSL) first; WebGL2, then Canvas 2D, only when WebGPU is not available. Both shader sets have the same look: floor grid with contact shadow, three-point light with rim light and highlight, wireframe overlay, and parts that move apart and join again. The spherical-harmonic (SH) basis `Y_lm`, degrees 2..4, is evaluated in the vertex shader. A viewport can also draw a grid of scenes (`setGrid`) in one canvas with one camera for all cells; Slide 12 uses a 5 × 2 grid. On a software WebGL2 renderer (no GPU) the engine does not use multisampling, so the views stay at 60 frames per second.
    - `serve.py`: Optional local server (Python 3 standard library) with Range support for the `.mp4` files.
  - `assets/`: Ready slide figures. Names are lowercase, hyphen-separated, and describe the content.
    - `mesh-to-part-sdfs-dog.jpg`: 6-step mesh → part SDFs walk-through (`dog`, 8-part cut); the dog node 29 crop is on Slide 7 (id `7`).
    - `dog_pipeline_opt.png`: one SH primitive fitted to the dog, PCA init and the four degree stages; Slide 6 (id `9`).
    - `sh-primitive-construction.jpg`: 4-step SH primitive construction; Slide 4.
    - `sh-parameters-per-primitive.png`: Parameters per primitive at `L = 4` (9 + 21 = 30); Slide 4.
    - `sh-basis-pyramid.jpg`: Real spherical harmonics `Y_lm`, degrees 0..4; Slide 4 (button) and Backup B2.
    - `manim/`: Four animations (`.mp4` + poster `.png`); three are on slides (ids `7`, `10`, `13`). `degree_schedule.mp4` is no longer used. Source: `manim_src/`.
    - `renders/`: Multi-view sheets from `tools/render_compare.py` (short-schedule fits; not on a slide since Slide 12 became a live 3D comparison) and the sanity cross-sections (Backup B2). `manifest.json` records every command.
    - `meshes/`: 15 datasets as JSON, for the live 3D viewports, all in the SuperFit frame (`[-0.9, 0.9]`): the 5 original course meshes (`dog`, `hand`, `pot`, `rod`, `sofa`), the 5 reconstructed union meshes (`<shape>_recon`, 2200 triangles each), and the 5 fitted `L = 4` SH primitive assemblies (`<shape>_sh_prims`: `primitives[{t, R, rot6d, s, c}]`, `iou`, `n_prims`, `fit`, `check`). `mesh_data.js` (1.19 MB) holds the same 15 datasets as `window.SLIDE_MESHES`, so the deck needs no `fetch`; generate it again when a `.json` file changes.

      | Shape | IoU@128 | Primitives |
      |---|---|---|
      | `dog` | 0.9701 | 17 |
      | `hand` | 0.9239 | 12 |
      | `pot` | 0.9513 | 23 |
      | `rod` | 0.9257 | 1 |
      | `sofa` | 0.9569 | 17 |
- `report/` — Final written report, tables, and report figures (currently initialized with `.gitkeep`).

## Grounding & Verification

All method descriptions, module paths, and experimental metrics in this directory trace directly to the repository source and logged results (`sh_fitting/RESULTS.md`, `sh_fitting/README.md`, `part_sdf/partfield_sdf/README.md`, `tools/PARTWISE_RESFIT.md`, and `outputs/sh_fitting/best_L4_refine_2026-12-15`). Unrendered figures and pending experiments are marked explicitly as `[TODO]`.

## Slide Deck

**Double-click `deliverables/slides/index.html`.** The deck opens from the file (`file://`) in Chrome or Edge, with no server and no network. The 3D views, the videos, the figures, the click steps, and the Presenter View all work. The 3D views try WebGPU, then WebGL2, then Canvas2D.

Optional local server (the address `127.0.0.1` is a secure context, which some browsers need for WebGPU):

```sh
cd deliverables/slides && python3 serve.py
```

Then open `http://127.0.0.1:8764/`. Add `--open` to open the browser from the script, `--port N` for another port. To force a renderer for a test, add `?renderer=webgl2` or `?renderer=canvas2d` to the address.

### Click steps

Most slides show their content in steps. One key press shows the next step; after the last step of a slide, the same key opens the next slide. A step can show a text element, move a spotlight, or change the live 3D view (camera move, parts apart, wireframe).

| Key | Action |
|---|---|
| `→` / `Space` / `PageDown` / mouse click | Next click step, then next slide |
| `←` / `PageUp` | Previous click step, then previous slide (at its last step) |
| `Shift` + `→` / `←` | Next / previous slide, all steps skipped |
| `Home` / `End` | First slide / Slide 12 (press `End` again for Backup B2) |
| `1`–`4` | First content slide of Part 1–4 |
| `B` | Backup B1 |
| `S` | Open the Presenter View in a second window (also: the `Presenter` button, top left) |
| `N` | Show or hide the notes drawer (rehearsal on one screen; hidden by default) |
| `P` | Start or pause the `10:00` speaker timer; `R` sets it to zero; `T` shows or hides it |
| `O` | Slide overview grid (click a slide to open it) |
| `F` or the top-left arrows | Enter or exit fullscreen without changing the beat |
| `Esc` | Close the overview or the SH basis figure |

Drag a 3D viewport to turn the shape. Videos open paused on the first diagram. Each click, including a click on the video, plays one segment and holds its last frame. Back seeks to the previous cue. A quick second click skips to the start of the next segment. The address shows the position: `index.html#3.2` is Slide 3 at click step 2.

### Presenter View

The five models share a continuous orbit across `#orbit` and `#title`. Next lowers the camera from 64° to 8° in 1.15 seconds. Back reverses the move. Both are planned at `0:00`. Leave the manual timer paused through the opening and press `P` on the Part 1 index (`idx01`) to start the full `10:00`.

Press `S` on the deck. Put the deck window on the projector and the Presenter View on your own screen. The two windows stay in step in both directions (`window.postMessage`, which works from `file://`; with `serve.py`, a Presenter View in another tab links by `BroadcastChannel`).

- Top bar: `10:00` countdown, the speaker who owns the open slide with that speaker's time slot (red when the slot is used up), `Slide 5 / 13 · Beat 2 / 4`, and the buttons `Play`/`Pause`, `Reset`, `Prev`, `Next (click)`.
- Left: the open slide (title, speaker, planned time, what the audience sees now) and `Up Next` (what the next key press shows).
- Right: the notes, one sentence per line. A red `(click)` mark means: press the key, then say the line. The active beat has a blue left border, and the view scrolls to it. Click a beat to move the deck to that step.
- Keys in the Presenter View: `→` / `Space` next step, `←` previous step, `Shift` + arrow for a whole slide, `P` play or pause, `R` reset.

Opened alone (double-click `presenter.html`), the Presenter View keeps its own position and clock; use it to rehearse the notes without the deck.

### Click and animation audit

Each row starts at step 0. Each arrow takes one press. The opening orbit and gentle object rotation continue between presses. Dragging changes the view without changing the beat.

| Slide | Beats | What the audience sees |
|---|---:|---|
| Opening 1 | 1 | Five models orbit under a 64° camera |
| Opening 2 | 1 | Camera descends to 8° over 1.15 s with `cubic-bezier(0.16, 1, 0.3, 1)`. Back reverses the move |
| Index 1 | 1 | Highlight Problem & Primitive beside the assembled dog. Drag to turn it. |
| 1 | 3 | Mesh and fit with a stationary arrow → separate primitives → reassemble the dog |
| 2 (`3`) | 4 | Quiet preview → dog and sofa → dog tail → pot with 12 and 24 primitives |
| 3 (`4`) | 5 | Ellipsoid → degree 2 → degree 3 → degree 4 → parameter count |
| Index 1 → 2 | 1 | Dog wireframe and fixed section highlight |
| 4 (`5`) | 4 | Mesh → labelled parts → separate parts → joined fit |
| 5 (`6`) | 6 | Mesh → surface labels → seeds → one geodesic fill → node 29 → exploded parts |
| Index 2 → 3 | 2 | Only the left viewport loops automatically. Over 8 seconds the ellipsoid fits a bent target, splits into two SH primitives and resets. Reduced motion holds the split. The two presenter beats stay manual. |
| 6 (`9`) | 1 | Static fitting figure of the dog (`dog_pipeline_opt.png`) and three bullets |
| 7 (`7`) | 3 | Optimization Loss: labels 1 / 0 / −1 → gap if −1 were 0 → free overhang; loss and regularizer terms stay on screen |
| 8 (`10`) | 7 | Root → tree split → missed tail → tail recovered → plane → undo weak split → joint refinement |
| Index 3 → 4 | 2 | Assembled dog → separated primitives |
| 9 (`11`) | 2 | Static baseline table → ResFit table |
| 10 (`12`) | 3 | Union meshes → coloured primitives → separated primitives |
| 11 (`13`) | 6 | Fixed cut → adaptive fit → degree 4 → refinement → coverage → no coverage |
| 12 (`14`) | 5 | Rod → target overlay → cube → both shapes → steady closing view |
| B1 | 1 | Static attribution and command |
| B2 | 1 | Static basis, tests and defaults |

The three videos on slides use the following frame numbers, starting at zero. Divide by 30 for exact cue times in seconds. The first cue skips the blank leader. The last cue precedes the fade to white. Slide 11 follows the order of the charts in the video.

| Slide | File | Frames |
|---|---|---|
| 7 (`7`) | `cutface_dontcare.mp4` | 75, 193, 310 |
| 8 (`10`) | `adaptive_tree_split.mp4` | 46, 87, 131, 164, 210, 263, 325 |
| 11 (`13`) | `ablation_bars.mp4` | 48, 71, 94, 160, 205, 320 |

### Verification

Headless Chromium opened `slides/index.html` over `file://` with WebGPU (Vulkan SwiftShader), WebGL2 and Canvas2D. Each renderer passed all 68 beats across 22 slides in both directions with zero console errors, page errors or failed requests.

- Presenter View and the notes drawer matched every spoken line and next cue. Selecting a beat in either view updated the deck. Opening 2 previews the Part 1 index, which previews Slide 1 in both linked and standalone Presenter View.
- The opening camera moved from 64° to 8° and back. The 17 primitives on `idx01` stayed still until a drag. The eight-second fit-and-split loop on `idx23` returned to its starting shape.
- The fullscreen button stayed visible throughout. Both the button and `F` entered and exited fullscreen without advancing the deck.
- Slide 3 kept its three independent drag controls. All six stages on Slide 6 and all three modes of the 5 × 2 comparison on Slide 12 passed.
- All four videos stayed paused at entry. All 17 segments played forward and stopped within 2 ms of their cues. Back returned to each previous cue and paused.
- The plan totals 600 seconds. The deck uses four base colours with alpha tints and one Inter-first font stack. Every beat fit 1280 × 720 with at most 92 visible words. None of the 117 spoken lines contains a number with three or more decimal places.

### Previews

- [Part 1 index](slides/previews/index1-problem.png)
- [Part 1 index in Presenter View](slides/previews/index1-presenter.png)
- [Opening with fullscreen control](slides/previews/fullscreen-btn-opening1.png)
- [Slide 3 before the first click](slides/previews/tensions-s3-step0.png)
- [Slide 3 after three clicks](slides/previews/tensions-s3-step3-all.png)
- [Slide 3 in Presenter View](slides/previews/tensions-s3-presenter.png)

Earlier captures use the previous slide numbering.

- [Overhead opening](slides/previews/polish-opening-1-topdown.png)
- [Eye-level title](slides/previews/polish-opening-2-horizontal.png)
- [Slide 9 at entry](slides/previews/polish-s8-step0-paused.png)
- [Slide 9 after two clicks](slides/previews/polish-s8-step2-click.png)
- [Presenter at the tail recovery beat](slides/previews/polish-presenter-click-sync.png)

### Live 3D views

In this list, slides are named by `data-id`.

- Slides 1, 5, `idx01` and `idx34` use the 17 fitted primitives of the `dog` in `assets/meshes/dog_sh_prims.json` (`--geometric_only --L 4 --refine --max_prims 20 --threshold 0.90 --cov_threshold 0.98`, full schedule, IoU 0.9701; see `slideFits` in `assets/renders/manifest.json`). This is not the `SH-L4_refine` run of `sh_fitting/RESULTS.md` (12 primitives, IoU 0.9654), which needs the PartField checkpoint. The numbers on Slide 5 (`0.9654 IoU`, `127 s`) and the tables on Slide 11 are from that `RESULTS.md` run.
- Slide 3: drag each panel independently. The dog and sofa are original meshes. Crimson marks the short tail on the dog mesh. The last panel shows the pot fitted with a 12-primitive budget (`pot_max12_sh_prims.json`, one run of `--max_prims 12`, IoU 0.9106) beside the 24-primitive fit (IoU 0.9642). The tail panel does not measure the error from removing the tail.
- Slide 4 uses the fitted `dog` primitive with the strongest degree-3 terms, with a separate click for each degree. Blue is a dent and red is a bulge against the ellipsoid.
- Slide 5: the coloured parts of the `dog` mesh are the faces grouped by the nearest fitted primitive. They are a picture of the part idea, not PartField labels.
- Slide 11: one table with two views, `vs. Baseline (Random ellipsoids)` and `vs. SOTA (ResFit)`; a click or the two buttons change the view. Our row is from `outputs/sh_fitting/best_L4_refine_2026-12-15`; the baseline (`sh_fitting/random_baseline.py`) and ResFit rows are from `sh_fitting/RESULTS.md`. The deck computes the Mean row.
- Slide 12: all five shapes in one canvas, 5 columns × 2 rows, with one camera for all 10 cells (a drag turns all of them). Row 1 is the original mesh. Row 2 is the reconstruction from the same full-schedule geometric-only fits, in three modes: `Union mesh` (`<shape>_recon`), `SH primitives` (`<shape>_sh_prims`, evaluated in the vertex shader), and `Explode 3D` (the 70 primitives of the five shapes apart). The caption under each column gives the IoU and the primitive count of that fit. From the browser console: `deck.viewports.compareAll5.setMode('union' | 'prims' | 'explode')`.
- Slide 13: `rod` and a cube. The blue shape is the least-squares projection of the target onto degrees ≤ 4, computed in the browser; the wire lines are the sharp edges of the target. It shows the band limit; it is not a `sh_fitting` optimizer run.
