// notes_data.js: speaker notes of the deck, as one classic script (works from file://).
// Source of the facts: slide-draft.md. Used by index.html (notes drawer, key N) and presenter.html.
//
// Format rules:
//   - one entry per slide, keyed by the slide's data-id; SLIDE_ORDER gives the slide order;
//   - beats[k] is what the speaker says at click step k of that slide (step 0 = slide just opened);
//   - every line is exactly one spoken sentence;
//   - the first line of every beat with step > 0 starts with "(click)": press the key, then say the line;
//   - cue: what the click shows on the audience screen.
// Timing: 10:00 for 4 speakers (2:15, 2:30, 2:30, 2:45). durationSec is the plan per slide:
//   5 + 40 + 25 + 20 + 45 | 5 + 45 + 50 + 50 | 5 + 45 + 50 + 50 | 5 + 45 + 40 + 35 + 40 = 135 + 150 + 150 + 165 = 600 s.
// Parts: 1 = Slides 1-4 (problem, our primitive), 2 = Slides 5-7 (pipeline, part SDFs, masks),
//        3 = Slides 8-10 (fixed-cut lesson, fitting, split), 4 = Slides 11-14 (results, limits).

window.SLIDE_ORDER = ['orbit', 'title', 'idx01', '1', '2', '3', '4', 'idx12', '5', '6', '7', 'idx23', '8', '9', '10', 'idx34', '11', '12', '13', '14', 'b1', 'b2'];

window.SPEAKER_SPLITS = [
  { speaker: 'Speaker 1', seconds: 135 },
  { speaker: 'Speaker 2', seconds: 150 },
  { speaker: 'Speaker 3', seconds: 150 },
  { speaker: 'Speaker 4', seconds: 165 },
];

window.SLIDE_NOTES = {
  orbit: {
    label: 'Opening 1', title: 'Five reconstructions', speaker: 'Pre-roll', durationSec: 0,
    beats: [{ step: 0, cue: 'Overhead view of the five fitted shapes', lines: [
      'Each of these five shapes is built from the same kind of primitive.',
    ] }],
  },
  title: {
    label: 'Opening 2', title: 'CMPT764-SH-Primitive-Fitting', speaker: 'Pre-roll', durationSec: 0,
    beats: [{ step: 0, cue: 'Camera descends to eye level above the title and credits', lines: [
      'We are Hebin Yao, Yueyang Li, Eric Liu and Yuehai Zhou.',
      'We will show how we fit spherical harmonic primitives to a mesh.',
    ] }],
  },
  'idx01': {
    label: 'Index 1',
    title: '1 Problem & Primitive',
    speaker: 'Speaker 1',
    durationSec: 5,
    beats: [{ step: 0, cue: 'Four parts with Part 1 highlighted beside the fitted dog', lines: [
      'We’ll cover four parts.',
      'First, let’s define the problem and our primitive.',
    ] }],
  },
  '1': {
    label: 'Slide 1',
    title: 'Dense mesh in, compact primitives out',
    speaker: 'Speaker 1',
    durationSec: 40,
    beats: [
      { step: 0, cue: 'Input mesh and SH fit turn together', lines: [
        'Imagine editing this dog one triangle at a time.',
        'We want to edit whole parts, like a leg or the head, without training a model on dogs.',
        'On the left is the original mesh from an OBJ file, which can have gaps.',
      ] },
      { step: 1, click: true, cue: 'Separate the 12 primitives', lines: [
        '(click) On the right, you can see all 12 spherical harmonic primitives as they move apart.',
        'We can change the size, position and shape of each piece independently.',
      ] },
      { step: 2, click: true, cue: 'Reassemble the fitted dog', lines: [
        '(click) The parts now form one dog, but look at the seams where they meet.',
      ] },
    ],
  },

  '2': {
    label: 'Slide 2',
    title: 'Global and fixed-partition fitting fail',
    speaker: 'Speaker 1',
    durationSec: 25,
    beats: [
      { step: 0, cue: 'Outer surface in blue · exposed cuts in red', lines: [
        'Blue marks the outer surface and red marks internal cuts.',
        'Stopping at each cut leaves gaps across 3 to 15 percent of the surface.',
      ] },
      { step: 1, click: true, cue: 'Join the parts, close the seam and reveal the costs', lines: [
        '(click) Letting parts overlap hides the cuts and shrinks the gap to at most 1.6 percent.',
        'Global fitting takes minutes, while a fixed partition triples the primitive count on this dog.',
      ] },
    ],
  },

  '3': {
    label: 'Slide 3',
    title: 'Three tensions make fitting hard',
    speaker: 'Speaker 1',
    durationSec: 20,
    beats: [
      { step: 0, cue: 'Preview the three comparisons', lines: [
        'Three tensions make this hard.',
      ] },
      { step: 1, click: true, cue: 'Compare the curved dog with the flat sofa faces', lines: [
        '(click) Organic parts are curved, but man-made parts have sharp flat faces.',
      ] },
      { step: 2, click: true, cue: 'Highlight the short tail in crimson', lines: [
        '(click) Thin parts like the tail barely change the volume, yet they dominate the Chamfer error.',
      ] },
      { step: 3, click: true, cue: 'Compare one rod primitive with 24 pot primitives', lines: [
        '(click) And accuracy fights against a compact primitive count on shapes we have never seen.',
      ] },
    ],
  },

  '4': {
    label: 'Slide 4',
    title: 'Low-degree SH star-domain primitive',
    speaker: 'Speaker 1',
    durationSec: 45,
    beats: [
      { step: 0, cue: 'Ellipsoid with all shape coefficients at zero', lines: [
        'Our primitive is a star-shaped solid in a local affine frame.',
        'With all coefficients at zero we get an ellipsoid, set by a centre, a rotation and three scales.',
      ] },
      { step: 1, click: true, cue: 'Ellipsoid → degree 2', lines: [
        '(click) We add degree 2 spherical harmonics to the log of the radius.',
      ] },
      { step: 2, click: true, cue: 'Degree 2 → 3', lines: [
        '(click) Degree 3 lets the two sides differ.',
        'Blue shows dents and red shows bulges.',
      ] },
      { step: 3, click: true, cue: 'Degree 3 → 4', lines: [
        '(click) Degree 4 adds finer detail.',
        'The exponential keeps the radius positive for any coefficients.',
      ] },
      { step: 4, click: true, cue: 'Parameter count and basis button', lines: [
        '(click) We skip degrees 0 and 1 because scale and translation already cover them.',
        'That leaves 9 frame numbers plus 21 shape coefficients, or 30 floats per primitive.',
        'Speaker 2 will show how we fit these primitives to parts.',
      ] },
    ],
  },

  'idx12': {
    label: 'Index 1 → 2',
    title: 'Part 2: Pipeline, part SDFs, and cut-face masks',
    speaker: 'Speaker 2',
    durationSec: 5,
    beats: [
      { step: 0, cue: 'Part 2 · dog wireframe', lines: [
        'Part one is done: next are the pipeline, the part SDFs, and the masks.',
      ] },
    ],
  },

  '5': {
    label: 'Slide 5',
    title: 'One pipeline, three stages',
    speaker: 'Speaker 2',
    durationSec: 45,
    beats: [
      { step: 0, cue: 'Raw mesh and three stages', lines: [
        'Our pipeline has three stages: blue is our own code, and red is a small fork.',
      ] },
      { step: 1, click: true, cue: 'Orbit the labelled mesh', lines: [
        '(click) Stage one, part_sdf, is ours and wraps the unmodified PartField.',
        'It builds a dense 128 cubed signed distance field and a 39-node part tree, with one volume SDF per node.',
      ] },
      { step: 2, click: true, cue: 'Separate the parts', lines: [
        '(click) Stage two is the care mask: a 57-line hook in our SuperFit fork that ignores the cut faces between parts.',
      ] },
      { step: 3, click: true, cue: 'Join the SH primitives and show the result', lines: [
        '(click) Stage three, sh_fitting, is fully ours: one low-degree SH primitive per part, adaptive splits, and a joint refinement.',
        'On the dog it reaches about 0.97 IoU in 126 seconds, against about 0.95 in 265 seconds for ResFit.',
      ] },
    ],
  },

  '6': {
    label: 'Slide 6',
    title: 'Mesh → part SDFs',
    speaker: 'Speaker 2',
    durationSec: 50,
    beats: [
      { step: 0, cue: 'Input mesh', lines: [
        'We start with a watertight dog and sample its signed distance on a 128-cubed grid.',
      ] },
      { step: 1, click: true, cue: 'Surface labels', lines: [
        '(click) We cluster PartField features into a tree and choose eight regions to label the surface.',
      ] },
      { step: 2, click: true, cue: 'Seeds', lines: [
        '(click) In this slice, each coloured boundary voxel inherits the nearest face’s label, leaving the grey interior unlabelled.',
      ] },
      { step: 3, click: true, cue: 'Geodesic fill', lines: [
        '(click) Dijkstra spreads labels along paths inside the dog, so they cannot jump between legs, then we smooth the result.',
      ] },
      { step: 4, click: true, cue: 'Node 29', lines: [
        '(click) Taking the maximum of the shape and region distances preserves the head’s surface and closes the neck in red.',
      ] },
      { step: 5, click: true, cue: 'Exploded part SDFs', lines: [
        '(click) Here are the eight closed solids, with zero partition errors across all five test shapes.',
      ] },
    ],
  },

  '7': {
    label: 'Slide 7',
    title: "Cut-face don't-care masks",
    speaker: 'Speaker 2',
    durationSec: 50,
    beats: [
      { step: 0, cue: 'Three mask zones beside the slice of dog node 29', lines: [
        'The final shape is the union of all parts.',
        'A part can extend into its neighbour because only the outer surface constrains it.',
        'The slice on the right shows the cut face of dog node 29.',
      ] },
      { step: 1, click: true, cue: 'Version 1 leaves a gap at the cut · mask rules', lines: [
        '(click) The first mask left a thin gap along the cut.',
        'We need to ignore occupancy samples inside the neighbour and surface samples on the cut face.',
      ] },
      { step: 2, click: true, cue: 'Overhang closes the gap · bug and code changes', lines: [
        '(click) A one-voxel margin closes that gap.',
        'The old bug left hollow pockets on 18 percent of the sofa surface.',
        'The mask changes three SuperFit files and leaves the original behaviour intact when switched off.',
        'Speaker 3 will test the mask in ResFit.',
      ] },
    ],
  },

  'idx23': {
    label: 'Index 2 → 3',
    title: 'Part 3: Fixed-cut lesson, fitting, and adaptive split',
    speaker: 'Speaker 3',
    durationSec: 5,
    beats: [
      { step: 0, cue: 'Part 3 · ellipsoid', lines: [
        'Now we turn to fitting.',
      ] },
      { step: 1, click: true, cue: 'Reveal the fitted SH surface', lines: [
        '(click) We’ll fit each part, then decide where to split.',
      ] },
    ],
  },

  '8': {
    label: 'Slide 8',
    title: 'Masks win, fixed cuts bloat',
    speaker: 'Speaker 3',
    durationSec: 45,
    beats: [
      { step: 0, cue: 'Compare whole, plain and masked fits', lines: [
        'First we tested the mask inside ResFit on fixed cuts of 4 and 8 parts.',
        'The mask beats plain fitting in 10 out of 10 runs, and the seam gap drops from 3 to 15 percent down to at most 1.6 percent.',
        'Against whole-shape ResFit it also raises IoU, for example from about 0.93 to about 0.96 on the hand.',
      ] },
      { step: 1, click: true, cue: 'Reveal primitive counts and cost', lines: [
        '(click) But fixed cuts are expensive: the primitive count grows 2 to 4 times, from 16 to 49 on the dog and from 19 to 55 on the pot, and the runtime on the dog doubles.',
      ] },
      { step: 2, click: true, cue: 'Introduce the adaptive split', lines: [
        '(click) So the mask is essential, but a fixed cut wastes primitives.',
        'Next, the fit itself decides where to cut, with our SH primitive in every part.',
      ] },
    ],
  },

  '9': {
    label: 'Slide 9',
    title: 'PCA init, masked loss, degree schedule',
    speaker: 'Speaker 3',
    durationSec: 50,
    beats: [
      { step: 0, cue: 'Masked target · empty degree schedule', lines: [
        'We fit all parts in one GPU batch, each against its own masked target.',
      ] },
      { step: 1, click: true, cue: 'Fit the affine ellipsoid · PCA init', lines: [
        '(click) We use principal component analysis of the inside voxels to set the initial ellipsoid.',
        'We keep its centre inside the part.',
      ] },
      { step: 2, click: true, cue: 'Affine → degree 2 · masked loss', lines: [
        '(click) Degree 2 starts to bend the contour toward the target.',
        'The masked loss measures occupancy on the grid and near the surface, plus squared distance on the surface.',
      ] },
      { step: 3, click: true, cue: 'Degree 2 → 3 · 250 steps per stage', lines: [
        '(click) At degree 3 the fit can follow the uneven outline.',
        'Each stage gets 250 Adam steps.',
      ] },
      { step: 4, click: true, cue: 'Degree 3 → 4 · highlight the tip', lines: [
        '(click) Degree 4 picks up finer details.',
        'We keep positive samples near distant tips so the fit cannot ignore them.',
        'Small penalties keep the surface smooth and the centre inside.',
      ] },
    ],
  },

  '10': {
    label: 'Slide 10',
    title: 'Adaptive tree split, joint refinement',
    speaker: 'Speaker 3',
    durationSec: 50,
    beats: [
      { step: 0, cue: 'One primitive at the root', lines: [
        'We start with one primitive and let the fit tell us where to cut.',
      ] },
      { step: 1, click: true, cue: 'Split the root along the PartField tree', lines: [
        '(click) We split when IoU falls below 0.8 or surface coverage falls below 95 percent.',
      ] },
      { step: 2, click: true, cue: 'Highlight the missed tail', lines: [
        '(click) The volume score passes even though the fit misses the thin tail.',
      ] },
      { step: 3, click: true, cue: 'Recover the tail · compare Chamfer distance', lines: [
        '(click) The coverage rule brings the tail back.',
        'The dog’s Chamfer distance drops from about 1.52 to about 0.09.',
      ] },
      { step: 4, click: true, cue: 'Split with a 2-means plane', lines: [
        '(click) Below the PartField tree we use a plane between two clusters.',
      ] },
      { step: 5, click: true, cue: 'Undo a split with too little gain', lines: [
        '(click) We undo splits that gain less than 0.02 IoU and stop at 24 primitives.',
      ] },
      { step: 6, click: true, cue: 'Refine the union and close the seams', lines: [
        '(click) Joint refinement fits all primitives together through a hard-min union in 3 to 23 seconds.',
        'Speaker 4 will show the results.',
      ] },
    ],
  },

  'idx34': {
    label: 'Index 3 → 4',
    title: 'Part 4: Results and limits',
    speaker: 'Speaker 4',
    durationSec: 5,
    beats: [
      { step: 0, cue: 'Part 4 · assembled dog', lines: [
        'Now for the results.',
      ] },
      { step: 1, click: true, cue: 'Separate the fitted primitives', lines: [
        '(click) How well do these parts fit together?',
      ] },
    ],
  },

  '11': {
    label: 'Slide 11',
    title: '5-shape benchmark',
    speaker: 'Speaker 4',
    durationSec: 45,
    beats: [
      { step: 0, cue: 'Compare Rand-K8 and SH-L4_refine', lines: [
        'Here are all five course shapes, scored with three accuracy metrics: volume IoU, surface IoU, and Chamfer distance.',
        'The baseline is a fixed 8-part cut with random init, and bold marks the winner of each pair.',
        'On average we reach about 0.94 IoU against 0.89, and about 0.87 surface IoU against 0.78, with half the Chamfer distance.',
        'We also win all three on 4 of 5 shapes, and the rod is the exception.',
      ] },
      { step: 1, click: true, cue: 'Switch to ResFit and show runtime', lines: [
        '(click) On the dog we beat ResFit with about 0.97 IoU against 0.95 and about 0.91 surface IoU against 0.86.',
        'The hand needs 6 primitives instead of 12, and our mean time is 114 seconds against 201.',
        'On the hand, the rod and the sofa ResFit wins, and flat faces and sharp edges do not suit a low-degree SH.',
      ] },
    ],
  },

  '12': {
    label: 'Slide 12',
    title: 'All 5 shapes: original vs. reconstructed',
    speaker: 'Speaker 4',
    durationSec: 40,
    beats: [
      { step: 0, cue: 'Five originals above their union meshes', lines: [
        'Here are all five shapes at once: the original meshes on top, and our reconstructions directly below.',
        'The bottom row is the union mesh of each degree-4 fit, the same runs as the table.',
        'One shared camera turns all ten views together.',
      ] },
      { step: 1, click: true, cue: 'Raise the camera and show coloured primitives', lines: [
        '(click) Now the bottom row shows the fitted SH primitives themselves, one colour per primitive.',
        'Organic multi-part shapes work best: the dog, the fingers of the hand, and the handles of the pot each get smooth primitives of their own.',
      ] },
      { step: 2, click: true, cue: 'Separate all 53 primitives', lines: [
        '(click) Pulled apart, all 53 primitives float free in 3D.',
        'The rod and the sofa show the limit: a low-degree SH rounds their flat faces, where ResFit keeps sharp edges.',
      ] },
    ],
  },

  '13': {
    label: 'Slide 13',
    title: 'Ablations: what drives accuracy?',
    speaker: 'Speaker 4',
    durationSec: 35,
    beats: [
      { step: 0, cue: 'Fixed eight-part baseline', lines: [
        'Which design choices matter?',
      ] },
      { step: 1, click: true, cue: 'Add the adaptive fit', lines: [
        '(click) Adaptive splitting beats a fixed eight-part cut on four shapes, with the rod as the exception.',
      ] },
      { step: 2, click: true, cue: 'Add degree 4', lines: [
        '(click) Degree 4 adds about 0.3 to 3 percentage points of IoU.',
      ] },
      { step: 3, click: true, cue: 'Add joint refinement · highlight winners and mixed results', lines: [
        '(click) Refinement adds about 0.3 to 2 more points.',
        'PartField gives mixed results against two-means, and PCA ties random initialization.',
      ] },
      { step: 4, click: true, cue: 'Dog Chamfer distance with coverage', lines: [
        '(click) With coverage, the dog’s Chamfer distance is about 0.09.',
      ] },
      { step: 5, click: true, cue: 'Remove coverage · show the 17-fold increase', lines: [
        '(click) Without it we lose the tail and snout, and the distance jumps to about 1.52.',
      ] },
    ],
  },

  '14': {
    label: 'Slide 14',
    title: 'Limits, unseen shapes, close',
    speaker: 'Speaker 4',
    durationSec: 40,
    beats: [
      { step: 0, cue: 'Rod fitted at degree 4', lines: [
        'Now the limits, shown live on the rod with one SH primitive of degree 4.',
      ] },
      { step: 1, click: true, cue: 'Overlay the sharp target', lines: [
        '(click) Lay the sharp target over it: a band-limited SH rounds every edge, so the rod stops at about 0.91 IoU against 0.97 for one SuperFrustum.',
      ] },
      { step: 2, click: true, cue: 'Move to the cube', lines: [
        '(click) The cube sanity test shows the same pillow shape and stops at 0.89.',
      ] },
      { step: 3, click: true, cue: 'Compare both shapes · overlap and rerun limits', lines: [
        '(click) Two more limits: primitive overlap is high, and runs are not bit-reproducible, so we report the best of 4 runs per shape.',
      ] },
      { step: 4, click: true, cue: 'Lower the camera and show the command and takeaways', lines: [
        '(click) An unseen shape needs one command and a few minutes, with default settings.',
        'Our takeaway: organic parts suit SH, CAD parts suit SuperFrusta, and a hybrid is the next step.',
        'Thank you, and we welcome your questions.',
      ] },
    ],
  },

  'b1': {
    label: 'Backup B1',
    title: 'Attribution and unseen-shape path',
    speaker: 'Q&A',
    durationSec: 0,
    beats: [
      { step: 0, cue: 'Attribution cards and the unseen-shape command', lines: [
        'PartField and the SuperFit evaluation, sampling, and meshing code are used unmodified.',
        'Our SuperFit fork touches 4 files with 57 added and 2 removed lines, on commit 0e58a63.',
        'The part_sdf, sh_fitting, and tools folders are fully our own code.',
        'For an unseen shape, one command runs PartField in about 35 seconds, fits in under 4 minutes, and writes the meshes, the primitives, and a summary.',
      ] },
    ],
  },

  'b2': {
    label: 'Backup B2',
    title: 'SH basis, sanity tests, defaults',
    speaker: 'Q&A',
    durationSec: 0,
    beats: [
      { step: 0, cue: 'SH basis figure, sanity IoU bars, default settings', lines: [
        'The sanity tests at degree 4 reach nearly perfect IoU on the sphere and ellipsoid, about 0.98 on the peanut, and about 0.89 on the cube.',
        'A U-shape is not star-shaped, so one primitive gets about 0.39, and the split brings it to about 0.86 with 8 primitives.',
        'All settings are fixed defaults and are not tuned per shape.',
        'All runs use seed 0, but GPU runs are not bit-reproducible and reruns move the IoU by about 0.01, so smaller gaps count as ties.',
        'The planned next step is a cost-aware choice between SH and SuperFrustum per part.',
      ] },
    ],
  },
};

// Both views announce the roadmap and the first content title before describing visuals.
window.slideEntryCue = (note) => {
  if (note === window.SLIDE_NOTES.idx01) return `(click) ${note.speaker.toUpperCase()} · ${note.title}`;
  const cue = note === window.SLIDE_NOTES['1'] ? note.title : note.beats[0].cue;
  return `(click) ${note.label} · ${cue}`;
};
