// app.js: slide and click-step navigation, Presenter View sync, notes drawer, speaker timer,
// footer progress strip, videos, the Slide 8 chart, the Slide 11 table, and the 3D scenes.
// Colours come from styles.css classes only; no colour value is written here.

(() => {
'use strict';

const {
  createEngine, makeItem, meshGeometry, wireGeometry, boxGeometry, sphereGeometry,
  projectStarToSH, meshRadialDistance, shLogR, shSurfacePoint, eulerDeg, VIEW_HALF_HEIGHT,
} = window.Slide3D;

const NOTES = window.SLIDE_NOTES || {};
const PARTS = ['Problem', 'Part SDFs', 'Fitting', 'Results']; // footer strip: Part 1..4
const TALK_SECONDS = 600;
const STAGE = { width: 1280, height: 720 };
const LEAVE_MS = 460; // a slide keeps its 3D views alive while it glides out

const stage = document.getElementById('stage');
const slides = [...stage.querySelectorAll('.slide')];
const mainSlides = slides.filter((s) => !s.dataset.kind); // the 14 content slides
let index = 0;
let step = 0;
let engine = null;
const viewports = {}; // name -> viewport
const stepHooks = {}; // slide id -> (step, snap) => void; moves the 3D scene of that slide

const maxStepOf = (slide) => Number(slide.dataset.steps || 0);
const slideIndex = (id) => slides.findIndex((s) => s.dataset.id === id);
const lastMain = () => slides.indexOf(mainSlides[mainSlides.length - 1]);

/* ------------------------------------------------------------ footer progress strip */

function buildProgress(slide) {
  if (['index', 'opening'].includes(slide.dataset.kind)) return;
  const footer = document.createElement('footer');
  footer.className = 'progress';
  slide.append(footer);
  fillProgress(slide, slide.dataset.kind === 'backup');
}

// closing: every part shows a check mark (backup slides, and the last step of the last slide).
function fillProgress(slide, closing) {
  const footer = slide.querySelector('footer.progress');
  if (footer.dataset.closing === String(closing)) return;
  footer.dataset.closing = closing;
  footer.textContent = '';
  const part = Number(slide.dataset.part);
  const list = document.createElement('ol');
  PARTS.forEach((name, i) => {
    const n = i + 1;
    const done = closing || n < part;
    const item = document.createElement('li');
    item.className = [done ? 'done' : '', n === part && !closing ? 'now' : ''].join(' ').trim();
    const mark = document.createElement('i');
    mark.textContent = done ? '✓' : String(n);
    const label = document.createElement('span');
    label.textContent = name;
    item.append(mark, label);
    list.append(item);
  });
  footer.append(list);
  const add = (className, text) => {
    const el = document.createElement('span');
    el.className = className;
    el.textContent = text;
    footer.append(el);
  };
  if (closing) add('qa', '→ Q&A');
  if (slide.dataset.kind === 'backup') add('who', slide.dataset.id.toUpperCase());
  else {
    add('who', `S${part}`);
    add('count', `${mainSlides.indexOf(slide) + 1}/${mainSlides.length}`);
  }
}

/* ------------------------------------------------------------ slides and click steps */

// Show what belongs to step s of a slide. snap: the 3D scene jumps to its state (no easing).
function applyStep(slide, s, snap = false) {
  slide.dataset.cur = s;
  for (const el of slide.querySelectorAll('[data-step]')) el.classList.toggle('is-on', s >= Number(el.dataset.step));
  for (const el of slide.querySelectorAll('[data-at]')) el.classList.toggle('is-on', el.dataset.at.split(' ').includes(String(s)));
  if (slide.dataset.closeStep) fillProgress(slide, s >= Number(slide.dataset.closeStep));
  stepHooks[slide.dataset.id]?.(s, snap);
}

function go(target, atStep = 0) {
  const next = Math.min(Math.max(target, 0), slides.length - 1);
  const from = slides[index], to = slides[next];
  const moved = next !== index;
  if (moved) {
    from.classList.remove('active');
    leave(from);
  }
  index = next;
  step = Math.min(Math.max(atStep, 0), maxStepOf(to));
  slides.forEach((slide, i) => slide.classList.toggle('past', i < index));
  to.classList.add('active');
  applyStep(to, step, moved);
  if (moved) enter(to);
  publish();
}

function setStep(value) {
  step = value;
  applyStep(slides[index], step);
  publish();
}

// One click forward: the next step of this slide; after its last step, the next slide.
function next() {
  if (step < maxStepOf(slides[index])) setStep(step + 1);
  else if (index < slides.length - 1) go(index + 1);
}

// One click back: the step before; from step 0, the last step of the slide before.
function prev() {
  if (step > 0) setStep(step - 1);
  else if (index > 0) go(index - 1, maxStepOf(slides[index - 1]));
}

function enter(slide) {
  clearTimeout(slide.leaveTimer);
  if (slide.dataset.id === 'idx23') return viewports.idx23?.playLoop();
  if (slide.dataset.kind === 'opening') viewports.orbit?.compose(slide);
  for (const el of slide.querySelectorAll('.vp')) viewports[el.dataset.vp]?.start();
}

function leave(slide) {
  slide.querySelector('video')?.pause();
  for (const modal of slide.querySelectorAll('.modal')) modal.hidden = true;
  if (slide.dataset.id === 'idx23') return viewports.idx23?.stop();
  slide.leaveTimer = setTimeout(() => {
    if (slide.classList.contains('active')) return;
    for (const el of slide.querySelectorAll('.vp')) viewports[el.dataset.vp]?.stop();
  }, LEAVE_MS);
}

function fit() {
  const k = Math.min(window.innerWidth / STAGE.width, window.innerHeight / STAGE.height);
  document.documentElement.style.setProperty('--k', k);
  engine?.setPixelScale(k);
}

const fullscreenButton = document.getElementById('fullscreenButton');
const isFullscreen = () => Boolean(document.fullscreenElement || document.webkitFullscreenElement);

function syncFullscreen() {
  const active = isFullscreen();
  const label = active ? 'Exit fullscreen (F)' : 'Fullscreen (F)';
  fullscreenButton.title = label;
  fullscreenButton.setAttribute('aria-label', label);
  fullscreenButton.setAttribute('aria-pressed', String(active));
  requestAnimationFrame(fit);
}

async function toggleFullscreen() {
  const root = document.documentElement;
  try {
    if (isFullscreen()) await (document.exitFullscreen || document.webkitExitFullscreen)?.call(document);
    else await (root.requestFullscreen || root.webkitRequestFullscreen)?.call(root);
  } catch {
    // The browser can deny fullscreen. Keep the button in sync with the actual window.
    syncFullscreen();
  }
}
fullscreenButton.addEventListener('click', event => {
  event.stopPropagation();
  if (event.detail) fullscreenButton.blur();
  toggleFullscreen();
});
document.addEventListener('fullscreenchange', syncFullscreen);
document.addEventListener('webkitfullscreenchange', syncFullscreen);

function setOverview(on) {
  stage.classList.toggle('overview', on);
  if (!on) return;
  slides.forEach((slide, i) => {
    slide.style.setProperty('--ox', `${8 + (i % 6) * 211}px`);
    slide.style.setProperty('--oy', `${43 + Math.floor(i / 6) * 166}px`);
  });
}

/* ------------------------------------------------------------ mouse and keyboard */

stage.addEventListener('click', (event) => {
  if (!stage.classList.contains('overview')) return;
  event.stopPropagation();
  const slide = event.target.closest('.slide');
  setOverview(false);
  if (slide) go(slides.indexOf(slide));
}, true);

// A click on the slide is one click forward. A drag on a 3D view turns the shape and is not a click.
let pressAt = null;
stage.addEventListener('pointerdown', (event) => { pressAt = [event.clientX, event.clientY]; });
stage.addEventListener('click', (event) => {
  if (event.target.closest('button, a, .modal')) return;
  const moved = pressAt ? Math.hypot(event.clientX - pressAt[0], event.clientY - pressAt[1]) : 0;
  if (event.target.closest('canvas') && moved > 5) return;
  next();
});

window.addEventListener('keydown', (event) => {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  if (event.target.isContentEditable || event.target.closest?.('input, textarea, select')) return;
  if (key === 'f') {
    if (event.shiftKey || event.repeat) return;
    event.preventDefault();
    toggleFullscreen();
    return;
  }
  if (key === ' ' && event.target === fullscreenButton) return;
  const openModal = slides[index].querySelector('.modal:not([hidden])');
  if (key === 'Escape') {
    if (openModal) openModal.hidden = true;
    setOverview(false);
    return;
  }
  const forward = () => (event.shiftKey ? go(index + 1) : next());   // Shift: whole slide
  const back = () => (event.shiftKey ? go(index - 1) : prev());
  const actions = {
    ArrowRight: forward,
    ' ': forward,
    PageDown: forward,
    ArrowLeft: back,
    PageUp: back,
    Home: () => go(0),
    End: () => go(index === lastMain() ? slides.length - 1 : lastMain()),
    o: () => setOverview(!stage.classList.contains('overview')),
    p: () => { hud.hidden = false; timerToggle(); },
    r: timerReset,
    t: () => { hud.hidden = !hud.hidden; updateHud(); },
    s: openPresenter,
    n: toggleDrawer,
    b: () => go(slideIndex('b1')),
    1: () => go(slideIndex('1')),
    2: () => go(slideIndex('5')),
    3: () => go(slideIndex('8')),
    4: () => go(slideIndex('11')),
  };
  if (!actions[key]) return;
  event.preventDefault();
  if (openModal) openModal.hidden = true;
  actions[key]();
});

/* ------------------------------------------------------------ speaker timer (P, R, T) */

const hud = document.getElementById('hud');
const hudClock = document.getElementById('hudClock');
const hudSlide = document.getElementById('hudSlide');
const timer = { running: false, base: 0, since: 0 }; // base: seconds counted before the last start

const elapsed = () => timer.base + (timer.running ? (Date.now() - timer.since) / 1000 : 0);

const clock = (seconds) => {
  const s = Math.abs(Math.round(seconds));
  return `${seconds < 0 ? '+' : ''}${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
};

function timerToggle() {
  if (timer.running) timer.base = elapsed();
  else timer.since = Date.now();
  timer.running = !timer.running;
  publish();
}

function timerReset() {
  timer.base = 0;
  timer.since = Date.now();
  publish();
}

function updateHud() {
  if (hud.hidden) return;
  const left = TALK_SECONDS - elapsed();
  hudClock.textContent = clock(left);
  hud.classList.toggle('late', left < 30);
  hud.classList.toggle('paused', !timer.running);
  const slide = slides[index];
  if (slide.dataset.kind === 'backup') {
    hudSlide.textContent = 'Q&A';
    return;
  }
  // Planned time left on the clock when this slide ends.
  const due = slides.slice(index + 1).reduce((sum, s) => sum + Number(s.dataset.time || 0), 0);
  hudSlide.textContent = `slide ${clock(Number(slide.dataset.time))} · leave at ${clock(due)}`;
}

/* ------------------------------------------------------------ Presenter View sync (S) */

// The presenter window and the deck talk with postMessage, which also works from file://.
// On http:// a BroadcastChannel carries the same messages, so a presenter tab opened by hand links too.
let presenterWin = null;
const channel = 'BroadcastChannel' in window ? new BroadcastChannel('cmpt764-deck' + (location.protocol === 'file:' ? location.pathname.replace(/[^/]+$/, '') : '')) : null;

function deckState() {
  const slide = slides[index], id = slide.dataset.id, notes = NOTES[id] || {};
  const after = slides[index + 1] && NOTES[slides[index + 1].dataset.id];
  let nextCue = 'End of the deck';
  if (step < maxStepOf(slide)) nextCue = `(click) ${notes.beats?.[step + 1]?.cue || 'next step'}`;
  else if (after) nextCue = window.slideEntryCue(after);
  return {
    type: 'cmpt764-state',
    slideIdx: index,
    slideId: id,
    step,
    maxStep: maxStepOf(slide),
    timerSec: elapsed(),
    timerRunning: timer.running,
    slideTitle: notes.title || slide.querySelector('h1')?.textContent || '',
    speaker: notes.speaker || '',
    nextCue,
  };
}

function sendState() {
  const state = deckState();
  if (presenterWin && !presenterWin.closed) presenterWin.postMessage(state, '*');
  channel?.postMessage(state);
}

// Call after every change of slide, step or timer.
function publish() {
  const id = slides[index].dataset.id, hash = step ? `#${id}.${step}` : `#${id}`;
  try { history.replaceState(null, '', hash); } catch (_) { location.hash = hash; }
  updateHud();
  renderDrawer();
  sendState();
}

function onCommand(data, source) {
  if (!data || data.type !== 'cmpt764-cmd') return;
  if (source && source !== window) presenterWin = source; // also links a presenter window that was reloaded
  const commands = {
    hello: () => {},
    next,
    prev,
    nextSlide: () => go(index + 1),
    prevSlide: () => go(index - 1),
    goto: () => { const at = slideIndex(data.slideId); if (at >= 0) go(at, Number(data.step) || 0); },
    timerToggle,
    timerReset,
  };
  if (!commands[data.cmd]) return;
  commands[data.cmd]();
  if (data.cmd === 'hello') sendState();
}

window.addEventListener('message', (event) => onCommand(event.data, event.source));
channel?.addEventListener('message', (event) => onCommand(event.data, null));

function openPresenter() {
  presenterWin = window.open('presenter.html', 'cmpt764-presenter', 'width=1200,height=780');
  // The new window sends "hello" when it has loaded; the answer is the current state.
}

document.getElementById('presenterButton').addEventListener('click', openPresenter);

setInterval(() => {
  updateHud();
  if (timer.running) sendState(); // keeps the presenter clock in step
}, 500);

/* ------------------------------------------------------------ notes drawer for rehearsal (N) */

const drawer = document.getElementById('drawer');
const drawerNotes = document.getElementById('drawerNotes');

// One <p> per sentence; "(click)" becomes a badge.
function noteLine(text) {
  const p = document.createElement('p');
  if (text.startsWith('(click) ')) {
    const badge = document.createElement('b');
    badge.className = 'click';
    badge.textContent = '(click)';
    p.append(badge, ` ${text.slice(8)}`);
  } else p.textContent = text;
  return p;
}

function renderDrawer() {
  if (drawer.hidden) return;
  const id = slides[index].dataset.id, notes = NOTES[id];
  if (!notes) return;
  if (drawerNotes.dataset.id !== id) {
    drawerNotes.dataset.id = id;
    drawerNotes.textContent = '';
    for (const beat of notes.beats) {
      const block = document.createElement('div');
      block.className = 'beat';
      const cue = document.createElement('strong');
      cue.textContent = beat.cue;
      block.append(cue, ...beat.lines.map(noteLine));
      block.addEventListener('click', () => go(index, beat.step));
      drawerNotes.append(block);
    }
  }
  document.getElementById('drawerTitle').textContent = `${notes.label} · ${notes.speaker}`;
  document.getElementById('drawerBeat').textContent = `Beat ${step + 1} / ${notes.beats.length}`;
  [...drawerNotes.children].forEach((block, i) => {
    block.classList.toggle('now', i === step);
    block.classList.toggle('done', i < step);
  });
  document.getElementById('drawerNext').textContent = deckState().nextCue;
  drawerNotes.children[step]?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
}

function toggleDrawer() {
  drawer.hidden = !drawer.hidden;
  renderDrawer();
}

/* ------------------------------------------------------------ videos, buttons, modal */

// Frame numbers in the 30 fps Manim exports. Hold the first diagram instead of
// the blank leader, and stop before the fade to white at the end of each clip.
const cueFrames = {
  7: [75, 193, 310],                       // zones, gap, overhang
  9: [54, 96, 147, 198, 300],             // target, affine, degrees 2, 3, 4
  10: [46, 87, 131, 164, 210, 263, 325],   // root, split, miss, tail, plane, undo, refine
  13: [48, 71, 94, 160, 205, 320],        // fixed, adaptive, L4, refine, covered, uncovered
};
const cuePoints = Object.fromEntries(Object.entries(cueFrames).map(([id, frames]) => [id, frames.map(f => f / 30)]));
for (const video of document.querySelectorAll('video')) {
  const id = video.closest('.slide').dataset.id;
  const cues = cuePoints[id];
  let current = 0, target = cues[0], raf;
  const hold = () => {
    cancelAnimationFrame(raf);
    video.pause();
    video.currentTime = target;
  };
  const check = () => {
    if (!video.paused && video.currentTime >= target - 1 / 30) hold();
  };
  const monitor = () => {
    check();
    if (!video.paused) raf = requestAnimationFrame(monitor);
  };
  video.addEventListener('timeupdate', check);
  video.addEventListener('pause', () => { if (video.paused) cancelAnimationFrame(raf); });
  stepHooks[id] = (s, snap) => {
    const forward = !snap && s === current + 1;
    current = s;
    target = cues[s];
    if (!forward) return hold();
    cancelAnimationFrame(raf);
    // A rapid second click completes the old segment before starting the new one.
    if (Math.abs(video.currentTime - cues[s - 1]) > .001) video.currentTime = cues[s - 1];
    video.play().catch(error => {
      if (error.name !== 'AbortError' && current === s) hold();
    });
    monitor();
  };
}

const segHandlers = {};    // group -> (value) => void
const toggleHandlers = {}; // name -> (on) => void

function selectSeg(group, value) {
  const box = document.querySelector(`.seg[data-group="${group}"]`);
  for (const button of box.querySelectorAll('button')) button.classList.toggle('on', button.dataset.value === String(value));
}

function setToggle(name, on) {
  const button = document.querySelector(`[data-toggle="${name}"]`);
  button.classList.toggle('on', on);
  button.setAttribute('aria-pressed', on);
}

document.addEventListener('click', (event) => {
  const button = event.target.closest('button');
  if (button) button.blur(); // keep Space for "one click forward"
  const seg = event.target.closest('.seg button');
  if (seg) {
    const group = seg.parentElement.dataset.group;
    selectSeg(group, seg.dataset.value);
    segHandlers[group]?.(seg.dataset.value);
    return;
  }
  const toggle = event.target.closest('[data-toggle]');
  if (toggle) {
    const on = !toggle.classList.contains('on');
    setToggle(toggle.dataset.toggle, on);
    toggleHandlers[toggle.dataset.toggle]?.(on);
    return;
  }
  const opener = event.target.closest('[data-modal]');
  if (opener) {
    slides[index].querySelector(`[data-modal-id="${opener.dataset.modal}"]`).hidden = false;
    return;
  }
  const modal = event.target.closest('.modal');
  if (modal) modal.hidden = true;
});

/* ------------------------------------------------------------ slide 8 chart (tools/PARTWISE_RESFIT.md) */

const PARTWISE = [
  // shape, IoU@128 and #prims for: whole-shape ResFit, K=8 plain, K=8 don't-care
  { shape: 'dog', iou: [0.9500, 0.9564, 0.9623], prims: [16, 70, 49] },
  { shape: 'hand', iou: [0.9301, 0.9369, 0.9554], prims: [12, 56, 46] },
  { shape: 'pot', iou: [0.9634, 0.9557, 0.9642], prims: [19, 68, 55] },
];

function buildPartwiseChart(svg) {
  const NS = 'http://www.w3.org/2000/svg';
  const add = (parent, tag, attrs, text) => {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (text !== undefined) el.textContent = text;
    parent.append(el);
    return el;
  };
  const runs = ['whole', 'plain', 'care'];
  const base = 372, top = 92, barWidth = 34, gap = 38, groupStep = 120;
  const panels = [
    // labelled: the runs whose value is printed on the bar
    { x: 44, title: 'IoU@128', key: 'iou', min: 0.92, max: 0.99, label: (v) => v.toFixed(3).slice(1), ticks: [0.92, 0.95, 0.98], labelled: [2] },
    { x: 436, title: '#prims', key: 'prims', min: 0, max: 72, label: String, ticks: [], labelled: [0, 2], step: 1 },
  ];
  for (const panel of panels) {
    let order = 0;
    const group = add(svg, 'g', panel.step ? { 'data-step': panel.step } : {});
    add(group, 'text', { class: 'title', x: panel.x - 30, y: 62 }, panel.title);
    const y = (v) => base - ((v - panel.min) / (panel.max - panel.min)) * (base - top);
    for (const tick of panel.ticks) {
      add(group, 'path', { class: 'grid', d: `M${panel.x - 6} ${y(tick)}H${panel.x + 352}` });
      add(group, 'text', { class: 'tick', x: panel.x - 10, y: y(tick) + 4 }, tick.toFixed(2).slice(1));
    }
    PARTWISE.forEach((row, g) => {
      const gx = panel.x + 4 + g * groupStep;
      row[panel.key].forEach((value, r) => {
        const h = Math.max(base - y(value), 2);
        const bar = add(group, 'rect', { class: `bar ${runs[r]}`, x: gx + r * gap, y: base - h, width: barWidth, height: h, rx: 3 });
        bar.style.setProperty('--i', order++);
        if (panel.labelled.includes(r)) add(group, 'text', { class: `val ${runs[r]}`, x: gx + r * gap + barWidth / 2, y: base - h - 7 }, panel.label(value));
      });
      add(group, 'text', { class: 'shape', x: gx + gap + barWidth / 2, y: base + 28 }, row.shape);
    });
    add(group, 'path', { class: 'axis', d: `M${panel.x - 6} ${base}H${panel.x + 352}` });
  }
  [['whole', 'whole'], ['plain', 'K8 plain'], ['care', "K8 don't-care"]].forEach(([cls, label], i) => {
    const x = 250 + i * 150;
    add(svg, 'rect', { class: cls, x, y: 428, width: 16, height: 16, rx: 3 });
    add(svg, 'text', { class: 'key', x: x + 24, y: 441 }, label);
  });
}

/* ------------------------------------------------------------ slide 11 table (best_L4_refine_2026-12-15 + RESULTS.md) */

// Per shape: [IoU@128, BiSurfIoU, CD@2048, #prims, overlap, time in s]. Ours: summary.json of
// outputs/sh_fitting/best_L4_refine_2026-12-15/<shape> (time = total_fit_s); the others: sh_fitting/RESULTS.md.
const BENCH = {
  shapes: ['dog', 'hand', 'pot', 'rod', 'sofa'],
  ours: [ // SH-L4_refine, best of 4 runs on 2026-12-15
    [0.9658, 0.9081, 0.0840, 12, 0.364, 126],
    [0.9217, 0.8502, 0.0486, 6, 0.322, 71],
    [0.9642, 0.9010, 0.0760, 24, 0.483, 238],
    [0.9066, 0.8207, 0.1007, 1, 0.000, 12],
    [0.9513, 0.8896, 0.0913, 10, 0.518, 123],
  ],
  views: {
    base: { // SH-random_init_K8: fixed PartField 8-part cut, random init
      name: 'Rand-K8',
      columns: [0, 1, 2, 3, 4],
      rows: [
        [0.8969, 0.7735, 0.1420, 8, 0.478, 20],
        [0.8963, 0.8110, 0.0530, 8, 0.451, 18],
        [0.8745, 0.7186, 0.2433, 8, 0.416, 21],
        [0.9734, 0.9146, 0.0319, 8, 0.754, 16],
        [0.8017, 0.6579, 0.3241, 5, 0.509, 30],
      ],
    },
    sota: { // whole-shape ResFit (SuperFit)
      name: 'ResFit',
      columns: [0, 1, 2, 3, 5],
      rows: [
        [0.9500, 0.8635, 0.0809, 16, 0.227, 265],
        [0.9301, 0.8739, 0.0452, 12, 0.285, 266],
        [0.9634, 0.9023, 0.0718, 19, 0.060, 332],
        [0.9705, 0.9465, 0.0308, 1, 0.000, 49],
        [0.9795, 0.9666, 0.0820, 9, 0.036, 94],
      ],
    },
  },
};
const BENCH_VIEWS = Object.keys(BENCH.views); // one view per click step of Slide 11

// Every value is kept as a whole number of `unit`, so the mean and the rounding are exact.
// higher: true when a larger value is better. show: text of a value v = (whole number) / unit / rows.
const thousandths = (v) => (Math.round(v * 1000) / 1000).toFixed(3);
const BENCH_COLUMNS = [
  { label: 'IoU↑', unit: 1e4, higher: true, show: thousandths },
  { label: 'BiSurf↑', unit: 1e4, higher: true, show: thousandths },
  { label: 'CD↓', unit: 1e4, higher: false, show: thousandths },
  { label: '#P', unit: 1, higher: false, show: (v) => (Number.isInteger(v) ? String(v) : v.toFixed(1)) },
  { label: 'Ov↓', unit: 1e3, higher: false, show: thousandths },
  { label: 'Time↓', unit: 1, higher: false, show: (v) => `${Math.round(v)}s` },
];

// Rows of one method -> per shape the whole-number values, plus their sums (the Mean row = sum / 5).
function benchValues(rows) {
  const whole = rows.map((row) => row.map((v, c) => Math.round(v * BENCH_COLUMNS[c].unit)));
  return { whole, sum: BENCH_COLUMNS.map((_, c) => whole.reduce((acc, row) => acc + row[c], 0)) };
}

/** Fill the Slide 11 table: per shape and for the mean, the method of `view` above our run. */
function renderBench(view) {
  const table = document.getElementById('benchTable'), spec = BENCH.views[view];
  if (table.dataset.view === view) return;
  table.dataset.view = view;
  document.getElementById('benchOther').textContent = spec.name;
  const make = (tag, className, text) => {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined) el.textContent = text;
    return el;
  };
  const other = benchValues(spec.rows), ours = benchValues(BENCH.ours), count = BENCH.shapes.length;
  table.textContent = '';
  const cols = make('colgroup');
  cols.append(make('col', 'shape'), make('col', 'mark'));
  const head = make('tr');
  head.append(make('th'), make('th'), ...spec.columns.map((c) => make('th', '', BENCH_COLUMNS[c].label)));
  const thead = make('thead');
  thead.append(head);
  table.append(cols, thead);
  let order = 0;
  [...BENCH.shapes, 'Mean'].forEach((shape, k) => {
    const mean = k === count, body = make('tbody', mean ? 'mean' : '');
    // a, b: whole-number values of the other method and of our run; n: what they are divided by.
    const a = mean ? other.sum : other.whole[k], b = mean ? ours.sum : ours.whole[k];
    [['other', a, b], ['ours', b, a]].forEach(([who, mine, theirs], r) => {
      const row = make('tr', who);
      if (r === 0) {
        const name = make('th', '', shape);
        name.rowSpan = 2;
        row.append(name);
      }
      row.append(make('td', 'mark'));
      for (const c of spec.columns) {
        const column = BENCH_COLUMNS[c];
        const win = column.higher ? mine[c] > theirs[c] : mine[c] < theirs[c];
        const cell = make('td', win ? 'win' : '');
        const value = make('span', '', column.show(mine[c] / column.unit / (mean ? count : 1)));
        value.style.setProperty('--i', order);
        cell.append(value);
        row.append(cell);
      }
      body.append(row);
    });
    order++;
    table.append(body);
  });
}

/* ------------------------------------------------------------ 3D scenes */

// Mesh data: assets/meshes/mesh_data.js, a classic script, so the deck needs no network request (works from file://).
const loadJSON = (name) => Promise.resolve(window.SLIDE_MESHES[name]);

// Rotation that puts each course mesh upright in front of the camera.
const UPRIGHT = {
  dog: eulerDeg(-90, 0, 0),
  hand: eulerDeg(0, 0, 0),
  pot: eulerDeg(0, 0, 0),
  rod: eulerDeg(0, 0, 0),
  sofa: eulerDeg(0, 0, 0),
};

const CLAY = { colA: 'ink', tint: 0.22, lo: 0.4 };
const SH_TINTS = [1, 0.7, 0.46];
const EXPLODE_REACH = 0.55; // an SH primitive moves this far from the centre of the shape
const SH_WIRE = 0.6;         // strength of the wire grid on the Slide 4 primitive
const SHAPES = ['dog', 'hand', 'pot', 'rod', 'sofa']; // the five course shapes, in the column order of Slide 12
const COMPARE_MODES = ['union', 'prims', 'explode'];  // row 2 of Slide 12, one mode per click step
const CUT_MARGIN = 0.04; // Slide 2: a surface point is a cut face when it is this far inside another primitive (radial measure)

const clay = (geom, extra = {}) => makeItem(geom, { ...CLAY, ...extra });

// Fitted SH primitives as items. push: away from the mean of the primitive centres, `reach` far.
function shAssembly(prims, level, extra = {}, reach = EXPLODE_REACH) {
  const centre = [0, 1, 2].map((k) => prims.reduce((sum, p) => sum + p.t[k], 0) / prims.length);
  return prims.map((p, i) => {
    const d = p.t.map((v, k) => v - centre[k]), len = Math.hypot(...d) || 1;
    return makeItem(sphereGeometry(level), {
      t: p.t, R: p.R, s: p.s, c: p.c,
      colA: i % 2 ? 'red' : 'blue',
      tint: SH_TINTS[(i >> 1) % 3],
      push: d.map((v) => (v / len) * reach),
      ...extra,
    });
  });
}

// Size of a model on the turntable after `orient`: largest distance from the turn axis, and largest |y|.
function turntableExtent(vertexLists, orient) {
  let radius = 0, half = 0;
  for (const P of vertexLists) {
    for (let i = 0; i < P.length; i += 3) {
      const x = orient[0] * P[i] + orient[4] * P[i + 1] + orient[8] * P[i + 2];
      const y = orient[1] * P[i] + orient[5] * P[i + 1] + orient[9] * P[i + 2];
      const z = orient[2] * P[i] + orient[6] * P[i + 1] + orient[10] * P[i + 2];
      radius = Math.max(radius, Math.hypot(x, z));
      half = Math.max(half, Math.abs(y));
    }
  }
  return { radius, half };
}

// Radial measure of the point x for the primitive p: rho / r(d). Below 1: inside, 1: on the surface, above 1: outside.
function radialMeasure(p, x) {
  const v = [x[0] - p.t[0], x[1] - p.t[1], x[2] - p.t[2]], R = p.R;
  const q = [0, 1, 2].map((j) => (R[j] * v[0] + R[3 + j] * v[1] + R[6 + j] * v[2]) / p.s[j]); // R^T v / s
  const rho = Math.hypot(...q) || 1e-9;
  return rho / Math.exp(shLogR(p.c, q[0] / rho, q[1] / rho, q[2] / rho, 4));
}

/**
 * Slide 2: every fitted primitive as two meshes. `outer`: the part of its surface that is on the outside
 * of the shape. `cut`: the part that is inside another primitive, i.e. the face at an internal cut, which
 * the union hides. The border between the two follows the line where g = 0 (triangles are cut along it),
 * g(x) = min over the other primitives of radialMeasure(x) - 1 + CUT_MARGIN.
 */
function cutFaceMeshes(prims, level) {
  const { dirs, indices } = sphereGeometry(level), count = dirs.length / 3;
  return prims.map((prim, k) => {
    const P = new Float64Array(count * 3), N = new Float64Array(count * 3), g = new Float64Array(count);
    for (let i = 0; i < count; i++) {
      const x = shSurfacePoint(prim, [dirs[i * 3], dirs[i * 3 + 1], dirs[i * 3 + 2]]);
      P.set(x, i * 3);
      let least = Infinity;
      prims.forEach((other, j) => { if (j !== k) least = Math.min(least, radialMeasure(other, x)); });
      g[i] = least - 1 + CUT_MARGIN;
    }
    // Vertex normals: the sum of the face normals around a vertex, turned away from the centre.
    for (let f = 0; f < indices.length; f += 3) {
      const [a, b, c] = [indices[f] * 3, indices[f + 1] * 3, indices[f + 2] * 3];
      const u = [P[b] - P[a], P[b + 1] - P[a + 1], P[b + 2] - P[a + 2]], w = [P[c] - P[a], P[c + 1] - P[a + 1], P[c + 2] - P[a + 2]];
      const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
      for (const v of [a, b, c]) for (let j = 0; j < 3; j++) N[v + j] += n[j];
    }
    for (let i = 0; i < count; i++) {
      const n = [N[i * 3], N[i * 3 + 1], N[i * 3 + 2]];
      const out = n[0] * (P[i * 3] - prim.t[0]) + n[1] * (P[i * 3 + 1] - prim.t[1]) + n[2] * (P[i * 3 + 2] - prim.t[2]);
      const len = (Math.hypot(...n) || 1) * (out < 0 ? -1 : 1);
      for (let j = 0; j < 3; j++) N[i * 3 + j] = n[j] / len;
    }
    const sides = [{ vertices: [], normals: [] }, { vertices: [], normals: [] }]; // 0: outer, 1: cut
    const corner = (i) => ({ p: [P[i * 3], P[i * 3 + 1], P[i * 3 + 2]], n: [N[i * 3], N[i * 3 + 1], N[i * 3 + 2]], g: g[i] });
    const cross = (a, b) => { // the point of the edge a-b where g = 0
      const t = a.g / (a.g - b.g), mix = (u, w) => u.map((v, j) => v + (w[j] - v) * t);
      return { p: mix(a.p, b.p), n: mix(a.n, b.n), g: 0 };
    };
    const emit = (side, ...tri) => {
      for (const v of tri) {
        sides[side].vertices.push(...v.p);
        sides[side].normals.push(...v.n);
      }
    };
    for (let f = 0; f < indices.length; f += 3) {
      const tri = [corner(indices[f]), corner(indices[f + 1]), corner(indices[f + 2])];
      const isCut = tri.map((v) => v.g < 0), cutCount = isCut.filter(Boolean).length;
      if (cutCount === 0 || cutCount === 3) {
        emit(cutCount ? 1 : 0, ...tri);
        continue;
      }
      // One corner is alone on its side: it keeps a small triangle, the other two corners keep a quad.
      const lone = isCut.indexOf(cutCount === 1), [a, b, c] = [tri[lone], tri[(lone + 1) % 3], tri[(lone + 2) % 3]];
      const ab = cross(a, b), ac = cross(a, c), side = isCut[lone] ? 1 : 0;
      emit(side, a, ab, ac);
      emit(1 - side, ab, b, c);
      emit(1 - side, ab, c, ac);
    }
    const geometry = ({ vertices, normals }) => meshGeometry({ vertices, normals, indices: vertices.map((_, i) => i).filter((i) => i % 3 === 0).map((i) => i / 3) });
    return { outer: geometry(sides[0]), cut: sides[1].vertices.length ? geometry(sides[1]) : null };
  });
}

// The primitive with the strongest degree-3 terms: the clearest one to show how the SH degrees change a shape.
const mostDegree3 = (prims) => prims.reduce((best, p) => {
  const energy = (q) => q.c.slice(5, 12).reduce((sum, v) => sum + v * v, 0);
  return energy(p) > energy(best) ? p : best;
});

// Face number -> the fitted primitive that is nearest in its own radial measure (rho / r(d)).
// This is a display split of the mesh along the fitted primitives, not a PartField output.
function partLabels(mesh, prims) {
  const P = mesh.vertices, I = mesh.indices, labels = [];
  for (let f = 0; f < I.length; f += 3) {
    const x = [0, 1, 2].map((k) => (P[I[f] * 3 + k] + P[I[f + 1] * 3 + k] + P[I[f + 2] * 3 + k]) / 3);
    let best = 0, bestValue = Infinity;
    prims.forEach((p, k) => {
      const value = radialMeasure(p, x);
      if (value < bestValue) {
        bestValue = value;
        best = k;
      }
    });
    labels.push(best);
  }
  // Smooth the borders: a face takes the label that at least two of its three neighbours share.
  const byEdge = new Map(), near = labels.map(() => []);
  for (let f = 0; f < labels.length; f++) {
    for (let k = 0; k < 3; k++) {
      const a = I[f * 3 + k], b = I[f * 3 + ((k + 1) % 3)], key = a < b ? `${a},${b}` : `${b},${a}`;
      if (byEdge.has(key)) {
        near[f].push(byEdge.get(key));
        near[byEdge.get(key)].push(f);
      } else byEdge.set(key, f);
    }
  }
  for (let pass = 0; pass < 6; pass++) {
    labels.forEach((label, f) => {
      const [a, b, c] = near[f].map((n) => labels[n]);
      if (a !== undefined && a !== label && (a === b || a === c)) labels[f] = a;
      else if (b !== undefined && b !== label && b === c) labels[f] = b;
    });
  }
  return labels;
}

/**
 * The dog as two sets of items in one viewport: the mesh cut into part shells, and the SH primitives.
 * set({ sh, apart, colour, wire }) gives the goal; the sets change places only while the shape is apart.
 *   sh: 0 = mesh parts, 1 = SH primitives   apart: 0 joined, 1 apart
 *   colour: 0 = clay, 1 = part colours   wire: strength of the triangle lines on the mesh parts
 */
function dogStage(viewport, mesh, prims, level, scale) {
  const sh = shAssembly(prims, level, { alpha: 0 });
  const labels = partLabels(mesh, prims);
  const parts = [];
  sh.forEach((prim, k) => {
    const faces = labels.flatMap((label, f) => (label === k ? [f] : []));
    if (!faces.length) return;
    parts.push(makeItem(wireGeometry(mesh, { faces }), { ...CLAY, colB: prim.colA, tintB: prim.tint, push: prim.push, wireWidth: 1.1 }));
  });
  const scene = { items: [...parts, ...sh], orient: UPRIGHT.dog, scale };
  const goal = { sh: 0, apart: 0, colour: 0, wire: 0 };
  const now = { sh: 0, colour: 0, wire: 0 };
  const paint = () => {
    for (const part of parts) Object.assign(part, { alpha: 1 - now.sh, morph: now.colour, wire: now.wire * (1 - now.sh) });
    for (const prim of sh) prim.alpha = now.sh;
  };
  viewport.setScene(scene);
  return {
    scene,
    set(target, snap = false) {
      Object.assign(goal, target);
      if (!snap) return;
      Object.assign(now, { sh: goal.sh, colour: goal.colour, wire: goal.wire });
      viewport.explodeTo(goal.apart, true);
      paint();
    },
    frame(dt) {
      const swapping = Math.abs(goal.sh - now.sh) > 0.01;
      viewport.explodeTo(swapping ? 1 : goal.apart);
      if (!swapping) now.sh = goal.sh;
      else if (viewport.explode > 0.8) now.sh += Math.sign(goal.sh - now.sh) * Math.min(dt * 4, Math.abs(goal.sh - now.sh));
      const k = Math.min(dt * 5, 1);
      now.colour += (goal.colour - now.colour) * k;
      now.wire += (goal.wire - now.wire) * k;
      paint();
    },
  };
}

// Largest |log r| and largest radius of one primitive, to set the colour range and the zoom.
function shExtent(prim) {
  let maxLog = 0, maxRadius = 0;
  for (let i = 0; i < 800; i++) {
    const z = 1 - (2 * (i + 0.5)) / 800, r = Math.sqrt(1 - z * z), a = 2.399963 * i;
    const d = [r * Math.cos(a), r * Math.sin(a), z];
    const logR = shLogR(prim.c, d[0], d[1], d[2], 4);
    maxLog = Math.max(maxLog, Math.abs(logR));
    maxRadius = Math.max(maxRadius, Math.exp(logR) * Math.hypot(prim.s[0] * d[0], prim.s[1] * d[1], prim.s[2] * d[2]));
  }
  return { maxLog, maxRadius };
}

// A single canvas moves between the two openings. Its camera, phase and momentum survive the move.
function buildOrbit(vp, fits) {
  const { mat, CAMERA_DIST } = window.Slide3D;
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const stageView = vp.canvas.parentElement;
  const units = VIEW_HALF_HEIGHT / (STAGE.height / 2);
  // Angle slot, material, tint, radius in stage pixels, initial yaw, roll.
  const styles = {
    dog:  [0, 'blue', 1, 132, 1.12, 0],
    hand: [1, 'ink', .29, 119, -.32, -.22],
    pot:  [2, 'red', .94, 116, -.42, .08],
    rod:  [3, 'blue', .68, 119, .4, -.63],
    sofa: [4, 'ink', .80, 139, 2.64, .05],
  };
  const models = SHAPES.map((name, k) => {
    const [slot, colA, tint, radius, yaw, roll] = styles[name];
    const level = vp.engine.backend === 'canvas2d' ? 2 : 3;
    const items = shAssembly(fits[k].primitives, name === 'rod' ? level + 1 : level, { colA, tint, lo: .26, rim: .98 });
    const cell = vp.prepare({ items, floor: false });
    const shadow = document.createElement('i');
    stageView.append(shadow);
    return { cell, shadow, radius, yaw, roll, ground: name === 'sofa' ? .62 : .99, upright: UPRIGHT[name], angle: slot * Math.PI * 2 / 5 };
  });
  vp.cells = models.map(model => model.cell);

  let phase = -.12, time = 0, velocity = 0, pointer = null;
  let blend = 0, start = 0, target = 0, move;
  vp.compose = slide => {
    const through = vp.running && stageView.parentElement !== slide;
    slide.prepend(stageView);
    start = blend;
    target = Number(slide.dataset.id === 'title');
    move?.cancel();
    move = through ? stageView.animate([], { duration: 1150, fill: 'both', easing: 'cubic-bezier(0.16, 1, 0.3, 1)' }) : null;
    vp.onFrame(0);
    vp.render();
  };
  vp.canvas.addEventListener('pointerdown', e => {
    if (pointer || !e.isPrimary) return;
    vp.canvas.setPointerCapture(e.pointerId);
    pointer = e;
    velocity = 0;
  });
  vp.canvas.addEventListener('pointermove', e => {
    if (pointer?.pointerId !== e.pointerId) return;
    const delta = (e.clientX - pointer.clientX) / (360 * vp.engine.pixelScale);
    const speed = delta * 1000 / Math.max(8, e.timeStamp - pointer.timeStamp);
    phase += delta;
    velocity = .55 * velocity + .45 * Math.max(-3, Math.min(3, speed));
    pointer = e;
  });
  vp.canvas.addEventListener('lostpointercapture', e => {
    if (pointer?.pointerId !== e.pointerId) return;
    velocity *= Math.exp(-Math.max(0, e.timeStamp - pointer.timeStamp) / 100);
    pointer = null;
  });

  vp.onFrame = dt => {
    const progress = motion.matches ? 1 : move?.effect.getComputedTiming().progress ?? 1;
    blend = start + (target - start) * progress;
    const mix = (a, b) => a + (b - a) * blend;
    if (!motion.matches) {
      time += dt * mix(1, .38);
      if (!pointer) {
        velocity += (mix(.216, .052) - velocity) * (1 - Math.exp(-3.1 * dt));
        phase += velocity * dt;
      }
    }
    // The engine turns each model with this same camera on all three backends.
    // Cell translations are in view space, so project the ring centre offsets here.
    const pitch = mix(64, 8) * Math.PI / 180;
    vp.cam.pitch = vp.goal.pitch = pitch;
    for (const { cell, shadow, angle, radius, yaw, roll, ground, upright } of models) {
      const a = phase + angle, front = Math.cos(a);
      const ring = mix(247, 456);
      const z = ring * units * front * Math.cos(pitch) * mix(1, .31);
      const perspective = CAMERA_DIST / (CAMERA_DIST - z);
      const x = ring * Math.sin(a);
      // Spread the two lanes at eye level so passing silhouettes stay distinct.
      const depth = mix(front, Math.tanh(1.6 * front) / Math.tanh(1.6));
      const y = mix(322, 182) + ring * Math.sin(pitch) * depth * mix(1, 1.4);
      cell.pos = [x * units / perspective, (360 - y) * units / perspective, z];
      cell.scale = radius * units * mix(.74, .5) * (1 - .15 * blend * (1 - front ** 2));
      const spin = yaw + .55 * Math.sin(.41 * time + angle) + time * .07;
      cell.orient = mat.mul(mat.rotZ(roll), mat.mul(mat.rotY(spin), upright));
      const r = cell.scale * perspective / units;
      shadow.style.transform = `translate(${640+x}px, ${y+r*ground*Math.cos(pitch)}px) scale(${r/100}, ${r/100*mix(4, 1)})`;
    }
  };
  vp.onFrame(0);
  vp.render();
}

// A latitude grid lets the residual follow two exact rings. Each triangle's
// two outer edges also identify the cage lines for the software renderer.
function fitSphere(steps, band = false) {
  const dirs = [], indices = [], cage = [];
  const cols = 24 * steps, rows = band ? 2 : 12 * steps;
  for (let j = 0; j <= rows; j++) {
    const lat = band ? (j / rows - .5) * .13 : (j / rows - .5) * Math.PI;
    for (let i = 0; i < cols; i++) {
      const lon = i / cols * Math.PI * 2;
      dirs.push(Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat));
      if (!j) continue;
      const a = (j-1)*cols + i, b = (j-1)*cols + (i+1)%cols;
      indices.push(a, b, a+cols, b+cols, a+cols, b);
      cage.push(i % steps === 0, (j-1) % steps === 0, (i+1) % steps === 0, j % steps === 0);
    }
  }
  return { sh: true, dirs: Float32Array.from(dirs), indices: Uint32Array.from(indices), cage, cols };
}

// Speaker 3 only. Local z runs between the lobes, normal to the cutting plane.
function buildFitSplit(vp) {
  const { mat } = window.Slide3D;
  const orient = eulerDeg(0, 90, 31);
  const normal = mat.turn(orient, [0, 0, 1]);
  const sphere = fitSphere(4);
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const sides = [1, -1];
  const cos = Math.cos(.52), sin = Math.sin(.52);
  // Project the farthest intersection with the two tilted lobes onto a single
  // radial surface. At the bend this necessarily fills in part of the gap.
  function radius([x, y, z], side) {
    const u = (cos * y - side * sin * z) / .39;
    const v = (side * sin * y + cos * z) / .64;
    const a = (x / .37) ** 2 + u * u + v * v;
    const p = (cos * -.12 + sin * .47) / .39;
    const q = side * (-sin * .12 - cos * .47) / .64;
    const b = u * p + v * q;
    return (Math.sqrt(b * b - a * (p * p + q * q - 1)) - b) / a;
  }
  const root = projectStarToSH(d => Math.max(radius(d, 1), radius(d, -1)), [.35, .35, .75]);
  const parent = makeItem(sphere, { ...root, t: [0, -.12, 0], lo: .48, wireWidth: 1.15 });
  const lobe = projectStarToSH(([x,y,z]) => 1 / Math.hypot(x/.37, y/.39, z/.64), [.4, .4, .52]);
  const children = sides.map(side => makeItem(sphere, {
    ...lobe, R: [1, 0, 0, 0, cos, side * sin, 0, -side * sin, cos],
    t: [0, 0, side * .47], colA: side > 0 ? 'blue' : 'red', lo: .45, wireWidth: 1,
  }));
  const shell = vp.engine.backend === 'canvas2d' ? fitSphere(2) : sphere;
  const target = children.map(item => ({ ...item, geom: shell, ghost: true, colA: 'blue', tint: .5 }));
  // A narrow patch of the same SH surface marks the residual around the waist.
  const residual = makeItem(fitSphere(4, true), {
    ...root, t: parent.t, s: root.s.map(x => x * 1.006), colA: 'red', mode: 4, ghost: true,
  });
  function rectangle(x, y, w, h) {
    const geom = meshGeometry({
      vertices: [x,y,0, x+w,y,0, x+w,y+h,0, x,y+h,0],
      normals: [0,0,1, 0,0,1, 0,0,1, 0,0,1], indices: [0,1,2, 0,2,3],
    });
    return makeItem(geom, { mode: 4, colA: 'red', ghost: true });
  }
  const plane = [rectangle(-.55,-.67,1.1,1.1)];
  for (const edge of [-.55, .54]) {
    plane.push(rectangle(edge,-.67,.01,1.1), rectangle(-.55,edge-.12,1.1,.01));
  }
  const items = [parent, ...children, ...target, residual, ...plane];
  const spring = new KeyframeEffect(null, [], { duration: 1, fill: 'both', easing: 'cubic-bezier(0.16, 1, 0.3, 1)' });
  const easing = new Animation(spring);
  function pose(t) {
    const ramp = (a, b) => Math.max(0, Math.min(1, (t - a) / (b - a)));
    const smooth = (a, b) => {
      const x = ramp(a, b);
      return x*x*(3-2*x);
    };
    const reset = smooth(.88, 1);
    const fit = smooth(.18, .48) * (1 - reset);
    const split = smooth(.515, .565) * (1 - reset);
    parent.degree = 1 + (smooth(.18,.32) + 2*smooth(.32,.48)) * (1 - reset);
    parent.tint = .34 + .59 * fit;
    parent.alpha = 1 - split;
    parent.wire = .56 * parent.alpha;
    residual.degree = parent.degree;
    residual.alpha = .64 * smooth(.39,.47) * (1 - smooth(.5,.54));
    easing.currentTime = ramp(.53,.61);
    const gap = .165 * spring.getComputedTiming().progress * (1 - smooth(.61,.70));
    children.forEach((item, i) => {
      item.pos = normal.map(v => v * sides[i] * gap);
      item.alpha = split;
      item.wire = .41 * split;
      target[i].alpha = .065 * (1 - split);
      target[i].wire = .18 * (1 - split);
    });
    const cut = smooth(.48,.52) * (1 - smooth(.60,.68));
    plane.forEach((item, i) => {
      item.alpha = (i ? .94 : .17) * cut;
      item.pos = normal.map(v => v * .22 * (1 - smooth(.48,.54)));
    });
  }
  let last, start;
  vp.onFrame = () => {
    const now = performance.now();
    const dt = (now - last) / 8000;
    last = now;
    vp.time = (now - start) / 1000;
    vp.cam.yaw += dt * 2 * Math.PI;
    vp.goal.yaw = vp.cam.yaw;
    pose((vp.time / 8) % 1);
  };
  vp.playLoop = () => {
    vp.stop();
    vp.time = 0;
    const phase = motion.matches ? .58 : 0;
    vp.goal.yaw = vp.cam.yaw = -.27 + phase * 2 * Math.PI;
    pose(phase);
    vp.render();
    last = start = performance.now();
    if (!motion.matches) vp.start();
  };
  motion.addEventListener('change', () => {
    if (slides[index].dataset.id === 'idx23') vp.playLoop();
  });
  pose(0);
  vp.setScene({ items, orient, scale: .94, floor: { y: -.69, shadows: [
    { x: -.21, z: 0, rx: 1.15, rz: .6, alpha: .8 },
  ] } });
}

async function buildScenes() {
  engine = await createEngine();
  const [dog, hand, pot, rod, sofa] = await Promise.all(SHAPES.map(loadJSON));
  const recon = await Promise.all(SHAPES.map((name) => loadJSON(`${name}_recon`)));     // union mesh of each fit
  const fits = await Promise.all(SHAPES.map((name) => loadJSON(`${name}_sh_prims`)));   // fitted SH primitives
  const geoms = {
    dog: meshGeometry(dog), hand: meshGeometry(hand), pot: meshGeometry(pot), sofa: meshGeometry(sofa),
    rod: meshGeometry(rod),
  };
  const level = engine.sphereLevel;
  const prims = fits[0].primitives; // the dog
  const canvasOf = (name) => document.querySelector(`.vp[data-vp="${name}"] canvas`);
  const viewport = (name, options) => (viewports[name] = engine.createViewport(canvasOf(name), options));
  const ease = (item, key, target, dt, rate = 6) => { item[key] += (target - item[key]) * Math.min(dt * rate, 1); };

  buildOrbit(viewport('orbit', { orbit: true, yaw: 0, pitch: 0, spin: 0 }), fits);

  /* Slide 1: input mesh -> fitted SH primitives, one shared camera. Click 1 moves the primitives apart. */
  const heroMesh = viewport('heroMesh', { yaw: 0.7, pitch: 0.22 });
  heroMesh.setScene({ items: [clay(geoms.dog)], orient: UPRIGHT.dog, scale: 0.94 });
  const heroSH = viewport('heroSH', { follow: heroMesh });
  heroSH.setScene({ items: shAssembly(prims, level.many), orient: UPRIGHT.dog, scale: 0.94 });
  stepHooks['1'] = (s, snap) => {
    heroSH.explodeTo(s === 1 ? 1 : 0, snap);
    heroMesh.flyTo(s === 1 ? { pitch: 0.46, zoom: 0.7, shift: [0, 0.14] } : { pitch: 0.22, zoom: 1, shift: [0, 0] }, snap);
  };

  /* Slide 2: the fitted primitives of the dog, apart. Blue: outer surface. Red: the faces at the internal cuts.
     Click 1: the parts join, and the union hides every red face. */
  const cutCentre = [0, 1, 2].map((k) => prims.reduce((sum, p) => sum + p.t[k], 0) / prims.length);
  const cutItems = cutFaceMeshes(prims, level.many).flatMap(({ outer, cut }, k) => {
    const d = prims[k].t.map((v, j) => v - cutCentre[j]), len = Math.hypot(...d) || 1;
    const push = d.map((v) => (v / len) * 0.46);
    const items = [makeItem(outer, { colA: 'blue', tint: SH_TINTS[k % 3], push })];
    if (cut) items.push(makeItem(cut, { colA: 'red', tint: 0.96, lo: 0.34, push }));
    return items;
  });
  const failDog = viewport('failDog', { yaw: 0.7, pitch: 0.3 });
  failDog.setScene({ items: cutItems, orient: UPRIGHT.dog, scale: 0.94 });
  stepHooks['2'] = (s, snap) => {
    failDog.explodeTo(s === 0 ? 1 : 0, snap);
    failDog.flyTo([
      { pitch: 0.42, zoom: 0.7, shift: [0, 0.06] }, // room for the parts apart
      { pitch: 0.24, zoom: 0.98, shift: [0, -0.08] },
    ][s], snap);
  };

  // Slide 3. Stationary cameras let the presenter turn each comparison independently.
  const surfaces = viewport('surfaces', { yaw: -2.09, pitch: .22, spin: 0 });
  surfaces.setGrid({ cols: 2, rows: 1, cells: [
    { items: [makeItem(geoms.dog, { colA: 'blue' })], orient: UPRIGHT.dog, scale: .64, floor: false },
    { items: [clay(geoms.sofa, { tint: .83 })], orient: eulerDeg(0, -25), scale: .61, floor: false },
  ] });

  // In the source frame the short tail extends along negative Y, between the hind legs.
  // Partition triangle indices only, preserving the original positions and smooth normals.
  const bodyFaces = [], tailFaces = [];
  for (let i = 0; i < dog.indices.length; i += 3) {
    const face = dog.indices.slice(i, i + 3);
    const onTail = face.some(v => dog.vertices[3*v + 1] < -.775 && dog.vertices[3*v + 2] > -.02);
    (onTail ? tailFaces : bodyFaces).push(...face);
  }
  const tail = viewport('tail', { yaw: -1.06, pitch: .18, spin: 0 });
  tail.setScene({ orient: UPRIGHT.dog, scale: .99, floor: false, items: [
    makeItem({ ...geoms.dog, indices: Uint32Array.from(bodyFaces) }, { colA: 'blue', tint: .57 }),
    makeItem({ ...geoms.dog, indices: Uint32Array.from(tailFaces) }, { colA: 'red', lo: .75 }),
  ] });

  const budget = viewport('budget', { yaw: -.48, pitch: .26, spin: 0 });
  budget.setGrid({ cols: 2, rows: 1, cells: [
    { items: shAssembly(fits[3].primitives, level.many), orient: eulerDeg(0, 0, -18), scale: .89, floor: false },
    { items: shAssembly(fits[2].primitives, level.many), orient: eulerDeg(0, 28), scale: .87, floor: false },
  ] });

  /* Slide 5: mesh -> parts -> parts apart -> SH primitives joined, next to the three stage cards. */
  const pipeline = viewport('pipeline', { yaw: 0.7, pitch: 0.2 });
  const pipeDog = dogStage(pipeline, dog, prims, level.many, 0.98);
  pipeline.onFrame = pipeDog.frame;
  stepHooks['5'] = (s, snap) => {
    pipeDog.set([
      { sh: 0, apart: 0, colour: 0, wire: 0 },
      { sh: 0, apart: 0, colour: 1, wire: 0.45 },
      { sh: 0, apart: 1, colour: 1, wire: 0.45 },
      { sh: 1, apart: 0, colour: 1, wire: 0.45 },
    ][s], snap);
    pipeline.flyTo([
      { yaw: 0.7, pitch: 0.2, zoom: 1, shift: [0, 0] },         // overview
      { yaw: -0.75, pitch: 0.12, zoom: 1.1, shift: [0, 0] },    // side profile
      { yaw: 0.25, pitch: 0.55, zoom: 0.64, shift: [0, 0.16] }, // from above, room for the parts
      { yaw: 0.95, pitch: 0.26, zoom: 1.02, shift: [0, 0] },    // three-quarter view
    ][s], snap);
  };

  /* Section index slides. The first dog moves only on drag. */
  const idx01 = viewport('idx01', { yaw: 2.15, pitch: 0.22, spin: 0 });
  idx01.setScene({ items: shAssembly(prims, level.many, { wire: 0.4, wireWidth: 1.1 }), orient: UPRIGHT.dog, scale: 0.86 });

  const idx12 = viewport('idx12', { yaw: 0.6, pitch: 0.24, spin: 0.55 });
  idx12.setScene({ items: [clay(wireGeometry(dog), { wire: 0.55, wireWidth: 1.1 })], orient: UPRIGHT.dog, scale: 0.98 });

  const shape = mostDegree3(prims);
  const shapeExtent = shExtent(shape);
  const centred = { t: [0, 0, 0], R: [1, 0, 0, 0, 1, 0, 0, 0, 1], s: shape.s, c: shape.c, logRange: Math.max(shapeExtent.maxLog, 0.12) };
  buildFitSplit(viewport('idx23', { yaw: -.27, pitch: .22, spin: 0 }));

  const idx34 = viewport('idx34', { yaw: 0.7, pitch: 0.3, spin: 0.55 });
  idx34.setScene({ items: shAssembly(prims, level.many, { wire: 0.4, wireWidth: 1.1 }), orient: UPRIGHT.dog, scale: 0.7 });
  idx34.flyTo({ shift: [0, 0.1] }, true);
  stepHooks.idx34 = (s, snap) => idx34.explodeTo(s * .8, snap);

  /* Slide 4: ellipsoid, degrees 2, 3 and 4, then the parameter count. */
  const morph = makeItem(sphereGeometry(level.single), { ...centred, mode: 2, lo: 0.55, degree: 1, wire: SH_WIRE, wireWidth: 1.4 });
  const shMorph = viewport('shMorph', { yaw: 0.5, pitch: 0.3, spin: 0.35 });
  shMorph.setScene({ items: [morph], orient: UPRIGHT.dog, scale: 0.98 / shapeExtent.maxRadius });
  const sh3 = { degree: 1, wire: SH_WIRE };
  shMorph.onFrame = (dt) => {
    ease(morph, 'degree', sh3.degree, dt, 5);
    ease(morph, 'wire', sh3.wire, dt);
  };
  segHandlers.shDegree = value => setStep(Number(value) - 1);
  toggleHandlers.shWire = (on) => { sh3.wire = on ? SH_WIRE : 0; };
  stepHooks['4'] = (s, snap) => {
    sh3.degree = Math.min(s + 1, 4);
    selectSeg('shDegree', sh3.degree);
    shMorph.flyTo([
      { yaw: 0.5, pitch: 0.3, zoom: 0.94 },
      { yaw: 1.5, pitch: 0.2, zoom: 1.04 },
      { yaw: 1.8, pitch: 0.25, zoom: 1.04 },
      { yaw: 2.1, pitch: 0.3, zoom: 1.04 },
      { yaw: 2.6, pitch: 0.48, zoom: 1 },
    ][s], snap);
    if (snap) Object.assign(morph, { degree: sh3.degree, wire: sh3.wire });
  };

  /* Slide 12: all five shapes in one canvas, 5 columns x 2 rows, one shared camera.
     Row 1: the original meshes. Row 2: the reconstruction of the shape above it, in one of three modes:
     union (union mesh of the fit), prims (the fitted SH primitives), explode (the primitives apart). */
  const compare = viewport('compareAll5', { yaw: 2.2, pitch: 0.2 }); // the fronts of the shapes turn into view
  const cellAspect = (compare.canvas.clientWidth / SHAPES.length) / (compare.canvas.clientHeight / 2);
  const columns = SHAPES.map((name, k) => {
    const orient = UPRIGHT[name], list = fits[k].primitives;
    // One scale for both cells of a column: the shape stays inside its cell at every turn angle.
    const { radius, half } = turntableExtent([geoms[name].positions, recon[k].vertices], orient);
    const scale = Math.min((0.84 * VIEW_HALF_HEIGHT * Math.min(cellAspect, 1.2)) / radius, (0.74 * VIEW_HALF_HEIGHT) / half);
    // A shape with one primitive (the rod) has room for a finer sphere; the other cells use the light grid level.
    const sh = shAssembly(list, list.length === 1 ? level.many : level.grid, { alpha: 0 }, 0.34);
    if (sh.length === 1) sh[0].push = [0, 0.16, 0]; // a single primitive cannot come apart: it rises from the floor
    return {
      union: makeItem(meshGeometry(recon[k]), { colA: 'blue', tint: 0.92, lo: 0.3 }),
      sh,
      scale,
      original: { items: [clay(geoms[name])], orient, scale, floor: { lines: 7 } },
    };
  });
  compare.setGrid({
    cols: SHAPES.length,
    rows: 2,
    cells: [
      ...columns.map((c) => c.original),
      ...columns.map((c, k) => ({ items: [c.union, ...c.sh], orient: UPRIGHT[SHAPES[k]], scale: c.scale, floor: { lines: 7 } })),
    ],
  });
  // mix: 0 = union meshes, 1 = SH primitives. While mix changes, the union mesh fades over the solid primitives.
  const row2 = { mode: 'union', mix: 0 };
  const paintCompare = () => {
    for (const column of columns) {
      column.union.alpha = 1 - row2.mix;
      for (const prim of column.sh) prim.alpha = row2.mix > 0.004 ? 1 : 0;
    }
  };
  compare.onFrame = (dt) => {
    const goal = row2.mode === 'union' ? 0 : 1;
    row2.mix += Math.sign(goal - row2.mix) * Math.min(dt / 0.45, Math.abs(goal - row2.mix));
    paintCompare();
  };
  /** Row 2 of the grid: 'union', 'prims' or 'explode'. snap: no fade and no spring. */
  compare.setMode = (mode, snap = false) => {
    if (!COMPARE_MODES.includes(mode)) throw new Error(`compareAll5: unknown mode "${mode}"`);
    row2.mode = mode;
    compare.explodeTo(mode === 'explode' ? 1 : 0, snap);
    if (snap) {
      row2.mix = mode === 'union' ? 0 : 1;
      paintCompare();
      if (!compare.running) compare.render();
    }
  };
  Object.defineProperty(compare, 'mode', { get: () => row2.mode });
  segHandlers.compare = (value) => {
    const at = slideIndex('12'), k = COMPARE_MODES.indexOf(value);
    if (index === at) setStep(k);
    else go(at, k);
  };
  stepHooks['12'] = (s, snap) => {
    selectSeg('compare', COMPARE_MODES[s]);
    compare.setMode(COMPARE_MODES[s], snap);
    compare.spin = s === 0 ? 0.3 : 0.12; // step 0 turns; the later steps stay near the three-quarter view
    compare.flyTo([
      { pitch: 0.2, zoom: 1, shift: [0, 0] },
      { yaw: -2.4, pitch: 0.42, zoom: 1, shift: [0, 0.03] },     // three-quarter view from above, on the front of each shape
      { yaw: -2.4, pitch: 0.46, zoom: 0.74, shift: [0, 0.07] },  // room for the primitives apart
    ][s], snap);
  };

  /* Slide 14: rod and cube, each as its band-limited l <= 4 SH projection with the sharp target as wire lines. */
  const rodHalf = Math.max(...rod.vertices.filter((_, i) => i % 3 === 1));
  const cubeHalf = 0.44;
  const cube = boxGeometry(cubeHalf);
  const rodAt = [-0.66, 0, 0], cubeAt = [0.66, cubeHalf - rodHalf, 0]; // both stand on the same floor
  const fit13 = (prim, pos) => makeItem(sphereGeometry(level.single), { ...prim, pos, tint: 0.9 });
  const target = (geom, pos) => makeItem(wireGeometry(geom, { crease: 20, flat: true }), {
    colA: 'ink', tint: 0.5, pos, ghost: true, alpha: 0, wire: 0, wireWidth: 2.2,
  });
  const limitItems = {
    rodFit: fit13(projectStarToSH(meshRadialDistance(geoms.rod), [0.17, 1.16, 0.17]), rodAt),
    cubeFit: fit13(projectStarToSH((u) => cubeHalf / Math.max(Math.abs(u[0]), Math.abs(u[1]), Math.abs(u[2])), [0.53, 0.53, 0.53]), cubeAt),
    rodTarget: target(geoms.rod, rodAt),
    cubeTarget: target(cube, cubeAt),
  };
  const shadows13 = [
    { x: rodAt[0], z: 0, rx: 0.34, rz: 0.34, alpha: 1 },
    { x: cubeAt[0], z: 0, rx: 0.8, rz: 0.8, alpha: 0 },
  ];
  const limits = viewport('limits', { yaw: 0.6, pitch: 0.25, spin: 0.35 });
  limits.setScene({ items: Object.values(limitItems), scale: 0.95, floor: { y: -rodHalf, shadows: shadows13 } });
  const show13 = { rod: 1, cube: 0, rodWire: 0, cubeWire: 0 };
  const paint13 = (dt) => {
    ease(limitItems.rodFit, 'alpha', show13.rod, dt);
    ease(limitItems.cubeFit, 'alpha', show13.cube, dt);
    ease(limitItems.rodTarget, 'wire', show13.rodWire, dt);
    ease(limitItems.cubeTarget, 'wire', show13.cubeWire, dt);
    limitItems.rodTarget.alpha = 0.08 * limitItems.rodTarget.wire;
    limitItems.cubeTarget.alpha = 0.08 * limitItems.cubeTarget.wire;
    shadows13[0].alpha = limitItems.rodFit.alpha;
    shadows13[1].alpha = limitItems.cubeFit.alpha;
  };
  limits.onFrame = paint13;
  stepHooks['14'] = (s, snap) => {
    Object.assign(show13, {
      rod: s !== 2 ? 1 : 0,
      cube: s >= 2 ? 1 : 0,
      rodWire: s === 1 || s >= 3 ? 1 : 0,
      cubeWire: s >= 2 ? 1 : 0,
    });
    limits.spin = s >= 3 ? 0 : 0.35;
    limits.flyTo([
      { pitch: 0.25, zoom: 1, pivot: rodAt },
      { pitch: 0.34, zoom: 1.18, pivot: [rodAt[0], 0.34, 0] },        // close on the upper end of the rod
      { pitch: 0.42, zoom: 1.22, pivot: cubeAt },
      { yaw: 0.1, pitch: 0.5, zoom: 0.8, pivot: [0, 0.02, 0] },      // both shapes, from above
      { yaw: 0.45, pitch: 0.3, zoom: 0.8, pivot: [0, 0.02, 0] },   // rod and cube together
    ][s], snap);
    if (snap) paint13(1);
  };

  // Slide 6 uses the same step state for direct selection, navigation and Presenter View.
  const flow = window.Slide3D.partFlow(viewport('partFlow'), geoms.dog, window.SLIDE_DOG_PART_FLOW, UPRIGHT.dog);
  const buttons = [...document.querySelectorAll('.s5-flow button')];
  buttons.forEach((button, i) => button.addEventListener('click', () => setStep(i)));
  stepHooks['6'] = (s, snap) => {
    buttons.forEach((button, i) => button.setAttribute('aria-current', s === i ? 'step' : 'false'));
    flow(s, snap);
  };

  fit();
  for (const slide of slides) stepHooks[slide.dataset.id]?.(slide === slides[index] ? step : 0, true);
  enter(slides[index]); // the active slide starts its viewports now that they exist
}

/* ------------------------------------------------------------ start */

slides.forEach(buildProgress);
buildPartwiseChart(document.getElementById('partwiseChart'));
// Slide 11: a click step and the header buttons select the same two views of the table.
stepHooks['11'] = (s) => {
  selectSeg('bench', BENCH_VIEWS[s]);
  renderBench(BENCH_VIEWS[s]);
};
segHandlers.bench = (value) => {
  const at = slideIndex('11'), k = BENCH_VIEWS.indexOf(value);
  if (index === at) setStep(k);
  else go(at, k);
};
fit();
window.addEventListener('resize', fit);

// Address: index.html#8 opens Slide 8; index.html#8.2 opens it at click step 2.
const [hashId, hashStep] = location.hash.slice(1).split('.');
index = Math.max(slideIndex(hashId), 0);
step = Math.min(Math.max(Number(hashStep) || 0, 0), maxStepOf(slides[index]));
slides.forEach((slide, i) => {
  slide.classList.toggle('past', i < index);
  applyStep(slide, i === index ? step : 0, true);
});
slides[index].classList.add('active');
enter(slides[index]);
publish();

const ready = buildScenes().catch((error) => console.error('3D scenes failed to start:', error));

window.deck = {
  slides,
  ready,
  go,
  next,
  prev,
  state: deckState,
  get index() { return index; },
  get step() { return step; },
  get engine() { return engine; },
  viewports,
  cuePoints,
};
})();
