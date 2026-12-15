// webgpu_engine.js: the live 3D stages of the deck.
//
// Renderer order: WebGPU (WGSL) first. Only when WebGPU is unavailable (no navigator.gpu,
// no adapter, or the shaders do not compile) the engine falls back to WebGL2, and then to
// Canvas 2D. WebGPU and WebGL2 draw the same scene with the same shading rule; Canvas 2D
// draws the solid shapes only (no floor, no wire lines, no ghost shapes).
// `index.html?renderer=webgl2` or `?renderer=canvas2d` skips the renderers before the named one.
//
// What a stage shows:
//   - a floor grid in perspective and a soft contact shadow under the model,
//   - three-point studio light: key light, cool fill light, rim light, plus a specular highlight,
//   - wire lines (triangle edges or crease edges on a mesh, a latitude/longitude grid on an SH primitive),
//   - explode: every item moves along its own `push` vector, eased by a spring,
//   - a camera (yaw, pitch, zoom, pivot) that eases to a goal; drag to orbit works at any time.
//
// Grid: a viewport can draw one scene per cell of a cols x rows grid (Viewport.setGrid). All cells
// are in ONE canvas and ONE GPU context, and all cells use the one camera of the viewport, so a drag
// turns every cell together. WebGPU and WebGL2 set one viewport and one scissor rectangle per cell;
// Canvas 2D clips to the cell rectangle. The floor of a cell fades out before the edge of the cell.
//
// Colour rule: every output colour is a mix of the four deck colours, which are read from
// the CSS custom properties --c-bg, --c-ink, --c-blue, --c-red. No colour literal lives here.
//
// SH primitive (sh_fitting/sh_prim): surface point = t + R (s * d * r(d)),
// r(d) = exp(clamp(sum_{l=2..4} c_lm Y_lm(d), -3, 3)), d = unit direction in the local frame.

(() => {
'use strict';

const TAU = Math.PI * 2;
const UNIFORM_FLOATS = 112; // 448 bytes, see struct U in the shaders
const KEY_LIGHT = [0.45, 0.6, 0.66];
const FILL_LIGHT = [-0.72, 0.12, 0.44];
const RIM_LIGHT = [-0.42, 0.5, -0.76];
const FOV = 0.62;       // vertical field of view [rad]
const CAMERA_DIST = 3.35;
const VIEW_HALF_HEIGHT = CAMERA_DIST * Math.tan(FOV / 2); // half of the view height at the pivot, in view units
const SH_MERIDIANS = 24, SH_PARALLELS = 12; // wire grid on an SH primitive

/* ------------------------------------------------------------------ SH basis (CPU) */

// Normalisation K(l, m), index l*l + l + m. The sqrt(2) of the m != 0 terms is folded in.
const SH_K = (() => {
  const k = new Float64Array(25);
  const fact = (n) => (n <= 1 ? 1 : n * fact(n - 1));
  for (let l = 0; l <= 4; l++) {
    for (let m = 0; m <= l; m++) {
      const v = Math.sqrt(((2 * l + 1) / (4 * Math.PI)) * (fact(l - m) / fact(l + m)));
      if (m === 0) k[l * l + l] = v;
      else k[l * l + l + m] = k[l * l + l - m] = Math.SQRT2 * v;
    }
  }
  return k;
})();

/** Real orthonormal SH Y_lm(d), l = 0..4, from the unit vector (x, y, z). Same recurrence as sh_basis.py. */
function shBasis(x, y, z, out = new Float64Array(25)) {
  let re = 1, im = 0, qmm = 1; // (x + iy)^m and Q(m, m) = (2m - 1)!!
  for (let m = 0; m <= 4; m++) {
    if (m > 0) {
      const nre = re * x - im * y;
      im = re * y + im * x;
      re = nre;
      qmm *= 2 * m - 1;
    }
    let q2 = 0, q1 = qmm;
    for (let l = m; l <= 4; l++) {
      let q = q1;
      if (l > m) {
        q = ((2 * l - 1) * z * q1 - (l + m - 1) * q2) / (l - m);
        q2 = q1;
        q1 = q;
      }
      const b = l * l + l;
      if (m === 0) out[b] = SH_K[b] * q;
      else {
        out[b + m] = SH_K[b + m] * q * re;
        out[b - m] = SH_K[b - m] * q * im;
      }
    }
  }
  return out;
}

const basisScratch = new Float64Array(25);

/** log r(d) for 21 coefficients (l = 2..4). `degree` is a float: 1 = ellipsoid, 2.5 = l<=2 plus half of l=3. */
function shLogR(c, x, y, z, degree = 4) {
  const Y = shBasis(x, y, z, basisScratch);
  let acc = 0;
  for (let l = 2; l <= 4; l++) {
    const w = Math.min(Math.max(degree - (l - 1), 0), 1);
    if (w === 0) continue;
    for (let i = l * l; i < (l + 1) * (l + 1); i++) acc += w * c[i - 4] * Y[i];
  }
  return Math.min(Math.max(acc, -3), 3);
}

/** World surface point of one SH primitive along the local unit direction d. */
function shSurfacePoint(prim, d, degree = 4) {
  const r = Math.exp(shLogR(prim.c, d[0], d[1], d[2], degree));
  const q = [prim.s[0] * d[0] * r, prim.s[1] * d[1] * r, prim.s[2] * d[2] * r];
  const R = prim.R;
  return [
    prim.t[0] + R[0] * q[0] + R[1] * q[1] + R[2] * q[2],
    prim.t[1] + R[3] * q[0] + R[4] * q[1] + R[5] * q[2],
    prim.t[2] + R[6] * q[0] + R[7] * q[1] + R[8] * q[2],
  ];
}

function fibonacciSphere(n) {
  const pts = new Float64Array(n * 3);
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i++) {
    const z = 1 - (2 * (i + 0.5)) / n;
    const r = Math.sqrt(1 - z * z);
    pts[i * 3] = r * Math.cos(golden * i);
    pts[i * 3 + 1] = r * Math.sin(golden * i);
    pts[i * 3 + 2] = z;
  }
  return pts;
}

/**
 * Band-limited (l <= 4) least-squares projection of a star-shaped target into the SH primitive model.
 * rho(u) = distance from the centre to the target surface along the unit direction u.
 * The l = 0 term goes into the scale s; the l = 1 terms are dropped (they are a shift of the centre).
 */
function projectStarToSH(rho, s0, samples = 6000) {
  const pts = fibonacciSphere(samples);
  const acc = new Float64Array(25);
  const Y = new Float64Array(25);
  for (let i = 0; i < samples; i++) {
    const x = pts[i * 3], y = pts[i * 3 + 1], z = pts[i * 3 + 2];
    const w = [s0[0] * x, s0[1] * y, s0[2] * z];
    const len = Math.hypot(w[0], w[1], w[2]);
    const logR = Math.log(rho([w[0] / len, w[1] / len, w[2] / len]) / len);
    shBasis(x, y, z, Y);
    for (let k = 0; k < 25; k++) acc[k] += logR * Y[k];
  }
  for (let k = 0; k < 25; k++) acc[k] *= (4 * Math.PI) / samples;
  const gain = Math.exp(acc[0] * SH_K[0]);
  return {
    t: [0, 0, 0],
    R: [1, 0, 0, 0, 1, 0, 0, 0, 1],
    s: s0.map((v) => v * gain),
    c: Array.from(acc.slice(4)),
  };
}

/** rho(u) of a closed triangle mesh centred on the origin: the farthest ray hit. */
function meshRadialDistance(geom) {
  const P = geom.positions, I = geom.indices;
  return (u) => {
    let best = 0;
    for (let f = 0; f < I.length; f += 3) {
      const a = I[f] * 3, b = I[f + 1] * 3, c = I[f + 2] * 3;
      const e1 = [P[b] - P[a], P[b + 1] - P[a + 1], P[b + 2] - P[a + 2]];
      const e2 = [P[c] - P[a], P[c + 1] - P[a + 1], P[c + 2] - P[a + 2]];
      const h = [u[1] * e2[2] - u[2] * e2[1], u[2] * e2[0] - u[0] * e2[2], u[0] * e2[1] - u[1] * e2[0]];
      const det = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2];
      if (Math.abs(det) < 1e-12) continue;
      const tv = [-P[a], -P[a + 1], -P[a + 2]];
      const bu = (tv[0] * h[0] + tv[1] * h[1] + tv[2] * h[2]) / det;
      if (bu < -1e-6 || bu > 1 + 1e-6) continue;
      const q = [tv[1] * e1[2] - tv[2] * e1[1], tv[2] * e1[0] - tv[0] * e1[2], tv[0] * e1[1] - tv[1] * e1[0]];
      const bv = (u[0] * q[0] + u[1] * q[1] + u[2] * q[2]) / det;
      if (bv < -1e-6 || bu + bv > 1 + 1e-6) continue;
      const dist = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) / det;
      if (dist > best) best = dist;
    }
    return best;
  };
}
/* ------------------------------------------------------------------ geometry (CPU side) */

/** Indexed triangle mesh with its own normals. It carries no wire lines. */
function meshGeometry({ vertices, normals, indices }) {
  const positions = Float32Array.from(vertices);
  return {
    sh: false,
    positions,
    normals: Float32Array.from(normals),
    indices: Uint32Array.from(indices),
    bary: new Float32Array(positions.length).fill(1),
  };
}

/**
 * Copy of a mesh that can draw its edges as wire lines (item.wire sets how strong).
 * crease = 0: every triangle edge. crease > 0: only edges whose two faces meet at more than
 * `crease` degrees, and open edges. flat: use face normals. faces: use only these face numbers.
 * The fragment shader finds the lines from the barycentric coordinates stored per vertex.
 */
function wireGeometry(mesh, { crease = 0, flat = false, faces = null } = {}) {
  const P = mesh.positions || mesh.vertices, N = mesh.normals, I = mesh.indices;
  const faceCount = I.length / 3;
  // Weld by position, so faces that share only coordinates are still neighbours.
  const weld = new Map(), id = new Uint32Array(P.length / 3);
  for (let i = 0; i < id.length; i++) {
    const key = `${Math.round(P[i * 3] * 1e4)},${Math.round(P[i * 3 + 1] * 1e4)},${Math.round(P[i * 3 + 2] * 1e4)}`;
    if (!weld.has(key)) weld.set(key, weld.size);
    id[i] = weld.get(key);
  }
  const edgeKey = (a, b) => (a < b ? a * weld.size + b : b * weld.size + a);
  const faceNormal = new Float32Array(faceCount * 3);
  const edgeFaces = new Map();
  for (let f = 0; f < faceCount; f++) {
    const a = I[f * 3] * 3, b = I[f * 3 + 1] * 3, c = I[f * 3 + 2] * 3;
    const e1 = [P[b] - P[a], P[b + 1] - P[a + 1], P[b + 2] - P[a + 2]];
    const e2 = [P[c] - P[a], P[c + 1] - P[a + 1], P[c + 2] - P[a + 2]];
    const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    const len = Math.hypot(n[0], n[1], n[2]) || 1;
    faceNormal.set([n[0] / len, n[1] / len, n[2] / len], f * 3);
    for (let k = 0; k < 3; k++) {
      const key = edgeKey(id[I[f * 3 + k]], id[I[f * 3 + ((k + 1) % 3)]]);
      if (!edgeFaces.has(key)) edgeFaces.set(key, []);
      edgeFaces.get(key).push(f);
    }
  }
  const limit = Math.cos((crease * Math.PI) / 180);
  const isDrawn = (key) => {
    const pair = edgeFaces.get(key);
    if (crease <= 0 || pair.length !== 2) return true;
    const a = pair[0] * 3, b = pair[1] * 3;
    return faceNormal[a] * faceNormal[b] + faceNormal[a + 1] * faceNormal[b + 1] + faceNormal[a + 2] * faceNormal[b + 2] < limit;
  };
  const list = faces || Array.from({ length: faceCount }, (_, f) => f);
  const positions = new Float32Array(list.length * 9), normals = new Float32Array(list.length * 9);
  const bary = new Float32Array(list.length * 9), indices = new Uint32Array(list.length * 3);
  list.forEach((f, at) => {
    // hide[j]: the edge opposite corner j is not a wire line; then coordinate j never reaches 0.
    const hide = [0, 1, 2].map((j) => !isDrawn(edgeKey(id[I[f * 3 + ((j + 1) % 3)]], id[I[f * 3 + ((j + 2) % 3)]])));
    for (let k = 0; k < 3; k++) {
      const v = I[f * 3 + k] * 3, o = at * 9 + k * 3;
      positions.set([P[v], P[v + 1], P[v + 2]], o);
      normals.set(flat ? faceNormal.subarray(f * 3, f * 3 + 3) : [N[v], N[v + 1], N[v + 2]], o);
      for (let j = 0; j < 3; j++) bary[o + j] = hide[j] || j === k ? 1 : 0;
      indices[at * 3 + k] = at * 3 + k;
    }
  });
  return { sh: false, positions, normals, indices, bary };
}

/** Axis-aligned box with flat faces, as a target mesh. */
function boxGeometry(half) {
  const vertices = [], normals = [], indices = [];
  for (let axis = 0; axis < 3; axis++) {
    for (const sign of [-1, 1]) {
      const u = (axis + 1) % 3, v = (axis + 2) % 3, base = vertices.length / 3;
      for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
        const p = [0, 0, 0];
        p[axis] = sign * half;
        p[u] = a * half;
        p[v] = b * half;
        vertices.push(...p);
        const n = [0, 0, 0];
        n[axis] = sign;
        normals.push(...n);
      }
      indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
  }
  return meshGeometry({ vertices, normals, indices });
}

const sphereCache = new Map();

/** Icosphere of unit directions. level 2: 162 vertices, 3: 642, 4: 2562, 5: 10242. */
function sphereGeometry(level) {
  if (sphereCache.has(level)) return sphereCache.get(level);
  const g = (1 + Math.sqrt(5)) / 2;
  let verts = [
    [-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g],
    [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1],
  ].map((p) => { const l = Math.hypot(...p); return p.map((c) => c / l); });
  let faces = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
    [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
    [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];
  for (let step = 0; step < level; step++) {
    const mid = new Map(), next = [];
    const midpoint = (a, b) => {
      const key = a < b ? a * 1e6 + b : b * 1e6 + a;
      if (!mid.has(key)) {
        const p = [0, 1, 2].map((k) => verts[a][k] + verts[b][k]);
        const l = Math.hypot(...p);
        verts.push(p.map((c) => c / l));
        mid.set(key, verts.length - 1);
      }
      return mid.get(key);
    };
    for (const [a, b, c] of faces) {
      const ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
      next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    faces = next;
  }
  const geom = { sh: true, dirs: Float32Array.from(verts.flat()), indices: Uint32Array.from(faces.flat()) };
  sphereCache.set(level, geom);
  return geom;
}

// Unit square in the floor plane (y = 0). The plane coordinates sit in the `bary` slot.
const FLOOR_QUAD = {
  sh: false,
  positions: Float32Array.from([-1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1]),
  normals: Float32Array.from([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]),
  bary: Float32Array.from([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]),
  indices: Uint32Array.from([0, 1, 2, 0, 2, 3]),
};

/* ------------------------------------------------------------------ 4x4 matrices (column-major) */

const mat = {
  mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
    return o;
  },
  identity: () => Float32Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
  translate: (x, y, z) => Float32Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]),
  scale: (x, y = x, z = x) => Float32Array.from([x, 0, 0, 0, 0, y, 0, 0, 0, 0, z, 0, 0, 0, 0, 1]),
  rotX(a) { const c = Math.cos(a), s = Math.sin(a); return Float32Array.from([1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1]); },
  rotY(a) { const c = Math.cos(a), s = Math.sin(a); return Float32Array.from([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]); },
  rotZ(a) { const c = Math.cos(a), s = Math.sin(a); return Float32Array.from([c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]); },
  /** Rotate (and scale) the vector p; the translation of m is not used. */
  turn: (m, p) => [m[0] * p[0] + m[4] * p[1] + m[8] * p[2], m[1] * p[0] + m[5] * p[1] + m[9] * p[2], m[2] * p[0] + m[6] * p[1] + m[10] * p[2]],
  // depthZeroToOne: WebGPU clip space; otherwise the -1..1 clip space of WebGL.
  perspective(fovY, aspect, near, far, depthZeroToOne) {
    const f = 1 / Math.tan(fovY / 2), d = near - far;
    return Float32Array.from([
      f / aspect, 0, 0, 0, 0, f, 0, 0,
      0, 0, depthZeroToOne ? far / d : (far + near) / d, -1,
      0, 0, depthZeroToOne ? (near * far) / d : (2 * far * near) / d, 0,
    ]);
  },
};

/** Rotation from Euler angles in degrees, applied in the order x, then y, then z. */
function eulerDeg(x = 0, y = 0, z = 0) {
  const r = Math.PI / 180;
  return mat.mul(mat.rotZ(z * r), mat.mul(mat.rotY(y * r), mat.rotX(x * r)));
}

/* ------------------------------------------------------------------ shaders */

const vec3Literal = (v) => v.map((c) => c.toFixed(4)).join(', ');

/**
 * Shader source of shLogR(d) = clamp(sum c_lm Y_lm(d), -3, 3) for l = 2..4, as WGSL or as GLSL.
 * It is the recurrence of shBasis (Legendre recurrence in z, (x + iy)^m for the azimuth; no angles,
 * so no pole singularity), with the two loops written out line by line. Every array index and every
 * K(l, m) is then a constant, which makes the vertex shader several times faster on a software renderer.
 * Degree l fades in with the live degree u.s.w.
 */
function shLogRSource(wgsl) {
  const define = (name, value) => `  ${wgsl ? 'let' : 'float'} ${name} = ${value};`;
  const coef = (i) => `u.c[${i >> 2}][${i & 3}]`;
  const K = (i) => SH_K[i].toFixed(9);
  const lines = [], terms = [];
  for (let l = 2; l <= 4; l++) lines.push(define(`w${l}`, `clamp(u.s.w - ${l - 1}.0, 0.0, 1.0)`));
  let qmm = 1; // Q(m, m) = (2m - 1)!!
  for (let m = 0; m <= 4; m++) {
    if (m === 1) lines.push(define('re1', 'd.x'), define('im1', 'd.y'));
    if (m > 1) lines.push(define(`re${m}`, `re${m - 1} * d.x - im${m - 1} * d.y`), define(`im${m}`, `re${m - 1} * d.y + im${m - 1} * d.x`));
    if (m > 0) qmm *= 2 * m - 1;
    for (let l = m; l <= 4; l++) {
      const q = `q${l}${m}`;
      if (l === m) lines.push(define(q, `${qmm}.0`));
      else lines.push(define(q, `(${2 * l - 1}.0 * d.z * q${l - 1}${m}${l - m > 1 ? ` - ${l + m - 1}.0 * q${l - 2}${m}` : ''}) / ${l - m}.0`));
      if (l < 2) continue;
      const b = l * l + l;
      terms.push(m === 0
        ? `w${l} * ${coef(b - 4)} * ${K(b)} * ${q}`
        : `w${l} * ${q} * (${coef(b + m - 4)} * ${K(b + m)} * re${m} + ${coef(b - m - 4)} * ${K(b - m)} * im${m})`);
    }
  }
  const head = wgsl ? 'fn shLogR(d : vec3f) -> f32' : 'float shLogR(vec3 d)';
  return `${head} {\n${lines.join('\n')}\n  return clamp(\n    ${terms.join('\n    + ')},\n    -3.0, 3.0);\n}`;
}

// One uniform block per draw. Same memory layout in WGSL and in GLSL std140.
const WGSL = /* wgsl */ `
struct U {
  mvp : mat4x4f,     // clip from model
  view : mat4x4f,    // view-space rotation, for normals
  t : vec4f,         // SH: primitive centre t, explode shift included   mesh: explode shift   w: time [s]
  r0 : vec4f,        // xyz: rows of the primitive rotation R (row-major)   w: left edge of the grid cell [px]
  r1 : vec4f,        //                                                     w: first pixel row of the grid cell [px]
  r2 : vec4f,
  s : vec4f,         // xyz: primitive scale s       w: live SH degree (1 = ellipsoid .. 4)
  params : vec4f,    // x: colour mode  y: tint of colA  z: colA -> colB morph  w: log-radius range
  colA : vec4f,
  colB : vec4f,
  ink : vec4f,
  bg : vec4f,
  light : vec4f,     // xyz: key light direction (view space)   w: rim light strength
  fill : vec4f,      // rgb: colour of the fill light and of the rim light   w: fill light strength
  fx : vec4f,        // x: wire strength  y: opacity  z: kind (0 mesh, 1 SH, 2 floor grid, 3 contact shadow)
                     // w: wire width [px]; floor grid: number of cells from the centre to the edge
  misc : vec4f,      // xy: size of the grid cell [px] (the canvas, without a grid)  z: tint of colB
                     // w: darkest shade (0 = ink, 1 = no shading)
  c : array<vec4f, 6>, // 21 SH coefficients, degrees 2..4
};
@group(0) @binding(0) var<uniform> u : U;

struct VOut {
  @builtin(position) pos : vec4f,
  @location(0) nrm : vec3f,
  @location(1) aux : f32,     // SH: log r(d)
  @location(2) wire : vec3f,  // mesh: barycentric coordinates   SH: local direction d   floor: plane coordinates
};

const TAU = 6.283185307;
const FILL_DIR = vec3f(${vec3Literal(FILL_LIGHT)});
const RIM_DIR = vec3f(${vec3Literal(RIM_LIGHT)});

// Cartesian real spherical harmonics Y_lm(d), l = 2..4, evaluated on the GPU. Source: shLogRSource.
${shLogRSource(true)}

// x = t + R (s * d * r(d))
fn shPoint(d : vec3f, logR : f32) -> vec3f {
  let q = u.s.xyz * d * exp(logR);
  return u.t.xyz + vec3f(dot(u.r0.xyz, q), dot(u.r1.xyz, q), dot(u.r2.xyz, q));
}

@vertex
fn vsMesh(@location(0) pos : vec3f, @location(1) nrm : vec3f, @location(2) bary : vec3f) -> VOut {
  var o : VOut;
  o.pos = u.mvp * vec4f(pos + u.t.xyz, 1.0);
  o.nrm = (u.view * vec4f(nrm, 0.0)).xyz;
  o.aux = 0.0;
  o.wire = bary;
  return o;
}

@vertex
fn vsSH(@location(0) dir : vec3f) -> VOut {
  let d = normalize(dir);
  let logR = shLogR(d);
  let p0 = shPoint(d, logR);
  // Surface normal from two neighbour directions on the sphere.
  var a = cross(d, vec3f(0.0, 0.0, 1.0));
  if (dot(a, a) < 0.0001) {
    a = cross(d, vec3f(1.0, 0.0, 0.0));
  }
  a = normalize(a);
  let b = cross(d, a);
  let d1 = normalize(d + 0.02 * a);
  let d2 = normalize(d + 0.02 * b);
  var n = cross(shPoint(d1, shLogR(d1)) - p0, shPoint(d2, shLogR(d2)) - p0);
  if (dot(n, p0 - u.t.xyz) < 0.0) {
    n = -n;
  }
  var o : VOut;
  o.pos = u.mvp * vec4f(p0, 1.0);
  o.nrm = (u.view * vec4f(normalize(n), 0.0)).xyz;
  o.aux = logR;
  o.wire = d;
  return o;
}

// 1 on a line of the given width [px], 0 away from it. dist: distance to the line [px].
fn lineMask(dist : f32, width : f32) -> f32 {
  return 1.0 - smoothstep(0.5 * width - 0.5, 0.5 * width + 0.5, dist);
}

@fragment
fn fs(in : VOut) -> @location(0) vec4f {
  // Screen-space derivatives first: WGSL does not allow them after a branch.
  let wireStep = fwidth(in.wire);
  let kind = i32(u.fx.z + 0.5);
  let bg = u.bg.rgb;
  let ink = u.ink.rgb;
  let uv = (in.pos.xy - vec2f(u.r0.w, u.r1.w)) / u.misc.xy;
  let border = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
  let vignette = smoothstep(0.0, 0.16, border); // floor and shadow fade out before the edge of the cell

  if (kind == 2) {            // floor grid: thin ink lines, faded with the distance from the centre
    let g = in.wire.xy * u.fx.w;
    let gw = max(wireStep.xy * u.fx.w, vec2f(0.00001));
    let dist = abs(fract(g - 0.5) - 0.5) / gw;
    let cells = lineMask(min(dist.x, dist.y), 1.2) * (1.0 - smoothstep(0.3, 0.6, max(gw.x, gw.y)));
    let fade = 1.0 - smoothstep(0.2, 1.0, length(in.wire.xy));
    return vec4f(ink, u.fx.y * cells * fade * vignette);
  }
  if (kind == 3) {            // contact shadow: soft radial disc
    let soft = 1.0 - smoothstep(0.0, 1.0, length(in.wire.xy));
    return vec4f(ink, u.fx.y * soft * soft * vignette);
  }

  var wireLine = 0.0;
  if (kind == 1) {            // SH primitive: latitude and longitude lines of the local direction
    let d = normalize(in.wire);
    let rxy = max(length(d.xy), 0.0001);
    let lon = atan2(d.y, d.x) * (${SH_MERIDIANS}.0 / TAU);
    let lat = acos(clamp(d.z, -1.0, 1.0)) * (${SH_PARALLELS * 2}.0 / TAU);
    let lonStep = max(length(wireStep.xy) / rxy * (${SH_MERIDIANS}.0 / TAU), 0.00001);
    let latStep = max(wireStep.z / rxy * (${SH_PARALLELS * 2}.0 / TAU), 0.00001);
    let lonLine = lineMask(abs(fract(lon - 0.5) - 0.5) / lonStep, u.fx.w) * (1.0 - smoothstep(0.2, 0.45, lonStep));
    let latLine = lineMask(abs(fract(lat - 0.5) - 0.5) / latStep, u.fx.w) * (1.0 - smoothstep(0.2, 0.45, latStep));
    wireLine = max(lonLine, latLine);
  } else {                    // mesh: distance to the triangle edges from the barycentric coordinates
    let b = in.wire / max(wireStep, vec3f(0.000001));
    wireLine = lineMask(min(b.x, min(b.y, b.z)), u.fx.w);
  }

  var n = normalize(in.nrm);
  let back = n.z < 0.0;
  if (back) {
    n = -n;
  }
  let mode = i32(u.params.x + 0.5);
  var base = mix(mix(bg, u.colA.rgb, u.params.y), mix(bg, u.colB.rgb, u.misc.z), u.params.z);
  if (mode == 3) {            // Slide 6: negative distance marks a boundary seed
    let reached = smoothstep(-0.48, 0.0, u.params.w - in.wire.z);
    let edge = (vec2f(1.0) - abs(in.wire.xy)) / max(wireStep.xy, vec2f(0.00001));
    let grid = 0.48 * lineMask(min(edge.x, edge.y), 0.95);
    let tile = mix(mix(bg, ink, 0.12), base, reached);
    return vec4f(mix(tile, mix(ink, bg, reached), grid * (0.38 + 0.62 * reached)), 1.0);
  }
  if (mode == 4) { return vec4f(base, u.fx.y); }
  if (mode == 2) {            // diverging log-radius: colA dent, bg neutral, colB bulge
    let v = clamp(in.aux / u.params.w, -1.0, 1.0);
    if (v >= 0.0) {
      base = mix(bg, u.colB.rgb, v);
    } else {
      base = mix(bg, u.colA.rgb, -v);
    }
  }

  // Three-point studio light in view space. Every colour is a mix of the four deck colours.
  let key = normalize(u.light.xyz);
  let wrap = 0.5 + 0.5 * dot(n, key);
  var col = mix(mix(ink, base, u.misc.w), u.fill.rgb, u.fill.w * max(dot(n, normalize(FILL_DIR)), 0.0)); // shadow side + cool fill
  col = mix(col, base, pow(wrap, 1.6));                                                        // key light
  col = mix(col, bg, 0.14 * pow(max(dot(n, key), 0.0), 4.0));                                   // soft sheen
  let spec = pow(max(dot(n, normalize(key + vec3f(0.0, 0.0, 1.0))), 0.0), 72.0);
  col = mix(col, bg, 0.62 * spec);                                                              // specular highlight
  let fresnel = 1.0 - n.z;
  let lit = smoothstep(-0.25, 0.55, dot(n, normalize(RIM_DIR)));
  col = mix(col, mix(bg, u.fill.rgb, 0.3), u.light.w * pow(fresnel, 3.0) * lit);                // rim light from behind
  col = mix(col, ink, 0.5 * pow(fresnel, 5.0) * (1.0 - lit));                                   // crisp edge on the far side

  var wireAlpha = u.fx.x * wireLine;
  if (back) {
    wireAlpha = wireAlpha * 0.4;
  }
  col = mix(col, ink, 0.82 * wireAlpha);
  return vec4f(col, u.fx.y + (1.0 - u.fx.y) * wireAlpha);
}
`;

const GLSL_COMMON = `#version 300 es
precision highp float;
precision highp int;
layout(std140) uniform U {
  mat4 mvp; mat4 view;
  vec4 t; vec4 r0; vec4 r1; vec4 r2; vec4 s; vec4 params;
  vec4 colA; vec4 colB; vec4 ink; vec4 bg; vec4 light; vec4 fill; vec4 fx; vec4 misc;
  vec4 c[6];
} u;
`;

const GLSL_SH = `
// Same Cartesian real SH recurrence as the WGSL shader (l = 2..4). Source: shLogRSource.
${shLogRSource(false)}
vec3 shPoint(vec3 d, float logR) {
  vec3 q = u.s.xyz * d * exp(logR);
  return u.t.xyz + vec3(dot(u.r0.xyz, q), dot(u.r1.xyz, q), dot(u.r2.xyz, q));
}
`;

const GLSL_VS_MESH = `${GLSL_COMMON}
layout(location = 0) in vec3 pos;
layout(location = 1) in vec3 nrm;
layout(location = 2) in vec3 bary;
out vec3 vNrm;
out float vAux;
out vec3 vWire;
void main() {
  gl_Position = u.mvp * vec4(pos + u.t.xyz, 1.0);
  vNrm = (u.view * vec4(nrm, 0.0)).xyz;
  vAux = 0.0;
  vWire = bary;
}`;

const GLSL_VS_SH = `${GLSL_COMMON}${GLSL_SH}
layout(location = 0) in vec3 dir;
out vec3 vNrm;
out float vAux;
out vec3 vWire;
void main() {
  vec3 d = normalize(dir);
  float logR = shLogR(d);
  vec3 p0 = shPoint(d, logR);
  vec3 a = cross(d, vec3(0.0, 0.0, 1.0));
  if (dot(a, a) < 0.0001) a = cross(d, vec3(1.0, 0.0, 0.0));
  a = normalize(a);
  vec3 b = cross(d, a);
  vec3 d1 = normalize(d + 0.02 * a);
  vec3 d2 = normalize(d + 0.02 * b);
  vec3 n = cross(shPoint(d1, shLogR(d1)) - p0, shPoint(d2, shLogR(d2)) - p0);
  if (dot(n, p0 - u.t.xyz) < 0.0) n = -n;
  gl_Position = u.mvp * vec4(p0, 1.0);
  vNrm = (u.view * vec4(normalize(n), 0.0)).xyz;
  vAux = logR;
  vWire = d;
}`;

// Same rules as the WGSL fragment shader, line by line.
const GLSL_FS = `${GLSL_COMMON}
in vec3 vNrm;
in float vAux;
in vec3 vWire;
out vec4 outColor;
const float TAU = 6.283185307;
const vec3 FILL_DIR = vec3(${vec3Literal(FILL_LIGHT)});
const vec3 RIM_DIR = vec3(${vec3Literal(RIM_LIGHT)});
float lineMask(float dist, float width) {
  return 1.0 - smoothstep(0.5 * width - 0.5, 0.5 * width + 0.5, dist);
}
void main() {
  vec3 wireStep = fwidth(vWire);
  int kind = int(u.fx.z + 0.5);
  vec3 bg = u.bg.rgb, ink = u.ink.rgb;
  vec2 uv = (gl_FragCoord.xy - vec2(u.r0.w, u.r1.w)) / u.misc.xy;
  float border = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
  float vignette = smoothstep(0.0, 0.16, border);

  if (kind == 2) {
    vec2 g = vWire.xy * u.fx.w;
    vec2 gw = max(wireStep.xy * u.fx.w, vec2(0.00001));
    vec2 dist = abs(fract(g - 0.5) - 0.5) / gw;
    float cells = lineMask(min(dist.x, dist.y), 1.2) * (1.0 - smoothstep(0.3, 0.6, max(gw.x, gw.y)));
    float fade = 1.0 - smoothstep(0.2, 1.0, length(vWire.xy));
    outColor = vec4(ink, u.fx.y * cells * fade * vignette);
    return;
  }
  if (kind == 3) {
    float soft = 1.0 - smoothstep(0.0, 1.0, length(vWire.xy));
    outColor = vec4(ink, u.fx.y * soft * soft * vignette);
    return;
  }

  float wireLine = 0.0;
  if (kind == 1) {
    vec3 d = normalize(vWire);
    float rxy = max(length(d.xy), 0.0001);
    float lon = atan(d.y, d.x) * (${SH_MERIDIANS}.0 / TAU);
    float lat = acos(clamp(d.z, -1.0, 1.0)) * (${SH_PARALLELS * 2}.0 / TAU);
    float lonStep = max(length(wireStep.xy) / rxy * (${SH_MERIDIANS}.0 / TAU), 0.00001);
    float latStep = max(wireStep.z / rxy * (${SH_PARALLELS * 2}.0 / TAU), 0.00001);
    float lonLine = lineMask(abs(fract(lon - 0.5) - 0.5) / lonStep, u.fx.w) * (1.0 - smoothstep(0.2, 0.45, lonStep));
    float latLine = lineMask(abs(fract(lat - 0.5) - 0.5) / latStep, u.fx.w) * (1.0 - smoothstep(0.2, 0.45, latStep));
    wireLine = max(lonLine, latLine);
  } else {
    vec3 b = vWire / max(wireStep, vec3(0.000001));
    wireLine = lineMask(min(b.x, min(b.y, b.z)), u.fx.w);
  }

  vec3 n = normalize(vNrm);
  bool back = n.z < 0.0;
  if (back) n = -n;
  int mode = int(u.params.x + 0.5);
  vec3 base = mix(mix(bg, u.colA.rgb, u.params.y), mix(bg, u.colB.rgb, u.misc.z), u.params.z);
  if (mode == 3) {
    float reached = smoothstep(-0.48, 0.0, u.params.w - vWire.z);
    vec2 edge = (vec2(1.0) - abs(vWire.xy)) / max(wireStep.xy, vec2(0.00001));
    float grid = 0.48 * lineMask(min(edge.x, edge.y), 0.95);
    vec3 tile = mix(mix(bg, ink, 0.12), base, reached);
    outColor = vec4(mix(tile, mix(ink, bg, reached), grid * (0.38 + 0.62 * reached)), 1.0);
    return;
  }
  if (mode == 4) { outColor = vec4(base, u.fx.y); return; }
  if (mode == 2) {
    float v = clamp(vAux / u.params.w, -1.0, 1.0);
    base = v >= 0.0 ? mix(bg, u.colB.rgb, v) : mix(bg, u.colA.rgb, -v);
  }

  vec3 key = normalize(u.light.xyz);
  float wrap = 0.5 + 0.5 * dot(n, key);
  vec3 col = mix(mix(ink, base, u.misc.w), u.fill.rgb, u.fill.w * max(dot(n, normalize(FILL_DIR)), 0.0));
  col = mix(col, base, pow(wrap, 1.6));
  col = mix(col, bg, 0.14 * pow(max(dot(n, key), 0.0), 4.0));
  float spec = pow(max(dot(n, normalize(key + vec3(0.0, 0.0, 1.0))), 0.0), 72.0);
  col = mix(col, bg, 0.62 * spec);
  float fresnel = 1.0 - n.z;
  float lit = smoothstep(-0.25, 0.55, dot(n, normalize(RIM_DIR)));
  col = mix(col, mix(bg, u.fill.rgb, 0.3), u.light.w * pow(fresnel, 3.0) * lit);
  col = mix(col, ink, 0.5 * pow(fresnel, 5.0) * (1.0 - lit));

  float wireAlpha = u.fx.x * wireLine;
  if (back) wireAlpha *= 0.4;
  col = mix(col, ink, 0.82 * wireAlpha);
  outColor = vec4(col, u.fx.y + (1.0 - u.fx.y) * wireAlpha);
}`;

const FILL_STRENGTH = 0.34;

/** The solid-surface part of the fragment shader on the CPU, for the Canvas 2D renderer. n: view-space normal. */
function shadeCPU(pal, item, n, aux) {
  const mix = (a, b, k) => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const unit = (a) => { const l = Math.hypot(a[0], a[1], a[2]); return [a[0] / l, a[1] / l, a[2] / l]; };
  if (n[2] < 0) n = [-n[0], -n[1], -n[2]];
  const colA = pal[item.colA], colB = pal[item.colB];
  let base = mix(mix(pal.bg, colA, item.tint), mix(pal.bg, colB, item.tintB), item.morph);
  if (item.mode === 4) return base;
  if (item.mode === 3) {
    const k = Math.max(0, Math.min(1, 1 + (item.logRange - aux) / 0.48));
    return mix(mix(pal.bg, pal.ink, 0.12), base, k * k * (3 - 2 * k));
  }
  if (item.mode === 2) {
    const v = Math.min(Math.max(aux / item.logRange, -1), 1);
    base = v >= 0 ? mix(pal.bg, colB, v) : mix(pal.bg, colA, -v);
  }
  const key = unit(KEY_LIGHT);
  const wrap = 0.5 + 0.5 * dot(n, key);
  let col = mix(mix(pal.ink, base, item.lo), pal.blue, FILL_STRENGTH * Math.max(dot(n, unit(FILL_LIGHT)), 0));
  col = mix(col, base, Math.pow(Math.max(wrap, 0), 1.6));
  col = mix(col, pal.bg, 0.14 * Math.pow(Math.max(dot(n, key), 0), 4));
  const spec = Math.pow(Math.max(dot(n, unit([key[0], key[1], key[2] + 1])), 0), 72);
  col = mix(col, pal.bg, 0.62 * spec);
  const fresnel = 1 - n[2];
  const edge = dot(n, unit(RIM_LIGHT));
  const lit = Math.min(Math.max((edge + 0.25) / 0.8, 0), 1);
  col = mix(col, mix(pal.bg, pal.blue, 0.3), item.rim * Math.pow(fresnel, 3) * lit);
  return mix(col, pal.ink, 0.5 * Math.pow(fresnel, 5) * (1 - lit));
}

/* ------------------------------------------------------------------ uniform packing */

// draw: { item, mvp, view, shift, rect, size, origin } as made by Viewport.render.
// rect: the grid cell [x, y, width, height] in canvas pixels, y down. size: its width and height.
// origin: the corner of the cell where the fragment coordinate of the renderer starts.
function packUniforms(out, pal, draw) {
  const item = draw.item, shift = draw.shift;
  out.set(draw.mvp, 0);
  out.set(draw.view, 16);
  const t = item.t || [0, 0, 0], R = item.R || [1, 0, 0, 0, 1, 0, 0, 0, 1], s = item.s || [1, 1, 1];
  out.set([t[0] + shift[0], t[1] + shift[1], t[2] + shift[2], draw.time], 32);
  out.set([R[0], R[1], R[2], draw.origin[0], R[3], R[4], R[5], draw.origin[1], R[6], R[7], R[8], 0], 36);
  out.set([s[0], s[1], s[2], item.degree], 48);
  out.set([item.mode, item.tint, item.morph, item.logRange], 52);
  out.set([...pal[item.colA], 1, ...pal[item.colB], 1, ...pal.ink, 1, ...pal.bg, 1], 56);
  out.set([...KEY_LIGHT, item.rim], 72);
  out.set([...pal.blue, FILL_STRENGTH], 76);
  out.set([item.wire, item.alpha, item.kind, item.wireWidth], 80);
  out.set([draw.size[0], draw.size[1], item.tintB, item.lo], 84);
  out.fill(0, 88, UNIFORM_FLOATS);
  if (item.c) out.set(item.c, 88);
}

/* ------------------------------------------------------------------ WebGPU renderer */

class WebGPURenderer {
  static async create(pal) {
    if (!navigator.gpu) return null;
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return null;
    const device = await adapter.requestDevice();
    const format = navigator.gpu.getPreferredCanvasFormat();

    const module = device.createShaderModule({ code: WGSL });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length) throw new Error('WGSL: ' + errors.map((m) => `${m.lineNum}: ${m.message}`).join(' | '));

    const layout = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }],
    });
    const blend = {
      color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    };
    const pipeline = (entryPoint, buffers, depthWriteEnabled) => device.createRenderPipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      vertex: { module, entryPoint, buffers },
      fragment: { module, entryPoint: 'fs', targets: [{ format, blend }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled, depthCompare: 'less' },
      multisample: { count: 4 },
    });
    const meshBuffers = [{
      arrayStride: 36,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x3' },
      ],
    }];
    const shBuffers = [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }];
    // [solid, no depth write] for each vertex kind. Floor, shadow and ghost shapes do not write depth.
    const [meshSolid, meshGhost, shSolid, shGhost] = await Promise.all([
      pipeline('vsMesh', meshBuffers, true), pipeline('vsMesh', meshBuffers, false),
      pipeline('vsSH', shBuffers, true), pipeline('vsSH', shBuffers, false),
    ]);
    return new WebGPURenderer({ pal, device, format, layout, pipelines: { mesh: [meshSolid, meshGhost], sh: [shSolid, shGhost] } });
  }

  constructor(parts) {
    Object.assign(this, parts);
    this.name = 'webgpu';
    this.depthZeroToOne = true;
    this.fragYUp = false;                             // fragment coordinate: y down
    this.sphereLevel = { single: 5, many: 4, grid: 3 }; // grid: many small SH primitives in grid cells
    this.geomCache = new WeakMap();
    this.itemCache = new WeakMap();
    this.scratch = new Float32Array(UNIFORM_FLOATS);
  }

  buffer(data, usage) {
    const buf = this.device.createBuffer({ size: Math.ceil(data.byteLength / 4) * 4, usage, mappedAtCreation: true });
    new data.constructor(buf.getMappedRange()).set(data);
    buf.unmap();
    return buf;
  }

  geometry(geom) {
    let g = this.geomCache.get(geom);
    if (!g) {
      let vertexData = geom.dirs;
      if (!geom.sh) {
        const count = geom.positions.length / 3;
        vertexData = new Float32Array(count * 9);
        for (let i = 0; i < count; i++) {
          vertexData.set(geom.positions.subarray(i * 3, i * 3 + 3), i * 9);
          vertexData.set(geom.normals.subarray(i * 3, i * 3 + 3), i * 9 + 3);
          vertexData.set(geom.bary.subarray(i * 3, i * 3 + 3), i * 9 + 6);
        }
      }
      g = {
        vertex: this.buffer(vertexData, GPUBufferUsage.VERTEX),
        index: this.buffer(geom.indices, GPUBufferUsage.INDEX),
        count: geom.indices.length,
      };
      this.geomCache.set(geom, g);
    }
    return g;
  }

  attach(canvas) {
    const { device, format } = this;
    const context = canvas.getContext('webgpu');
    context.configure({ device, format, alphaMode: 'opaque' });
    let color = null, depth = null;
    return {
      resize: (width, height) => {
        color?.destroy();
        depth?.destroy();
        const size = [width, height];
        color = device.createTexture({ size, format, sampleCount: 4, usage: GPUTextureUsage.RENDER_ATTACHMENT });
        depth = device.createTexture({ size, format: 'depth24plus', sampleCount: 4, usage: GPUTextureUsage.RENDER_ATTACHMENT });
      },
      draw: (draws) => {
        const [r, g, b] = this.pal.bg;
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginRenderPass({
          colorAttachments: [{
            view: color.createView(),
            resolveTarget: context.getCurrentTexture().createView(),
            clearValue: { r, g, b, a: 1 },
            loadOp: 'clear',
            storeOp: 'discard',
          }],
          depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
        });
        let rect = null;
        for (const draw of draws) {
          if (draw.rect !== rect) { // next grid cell: same pass, same depth texture, new viewport and scissor
            rect = draw.rect;
            pass.setViewport(rect[0], rect[1], rect[2], rect[3], 0, 1);
            pass.setScissorRect(rect[0], rect[1], rect[2], rect[3]);
          }
          const item = draw.item;
          let slot = this.itemCache.get(item);
          if (!slot) {
            const buffer = device.createBuffer({ size: UNIFORM_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
            slot = { buffer, group: device.createBindGroup({ layout: this.layout, entries: [{ binding: 0, resource: { buffer } }] }) };
            this.itemCache.set(item, slot);
          }
          packUniforms(this.scratch, this.pal, draw);
          device.queue.writeBuffer(slot.buffer, 0, this.scratch);
          const g = this.geometry(item.geom);
          pass.setPipeline(this.pipelines[item.geom.sh ? 'sh' : 'mesh'][draw.depthWrite ? 0 : 1]);
          pass.setBindGroup(0, slot.group);
          pass.setVertexBuffer(0, g.vertex);
          pass.setIndexBuffer(g.index, 'uint32');
          pass.drawIndexed(g.count);
        }
        pass.end();
        device.queue.submit([encoder.finish()]);
      },
    };
  }
}

/* ------------------------------------------------------------------ WebGL2 fallback */

class WebGL2Renderer {
  static create(pal) {
    const probe = document.createElement('canvas').getContext('webgl2');
    if (!probe) return null;
    // A software renderer (no GPU) pays for 4x multisampling on the CPU: measured 30 to 45 frames
    // per second with it and 60 without it. So multisampling is on only when a GPU draws.
    const info = probe.getExtension('WEBGL_debug_renderer_info');
    const name = String(probe.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : probe.RENDERER));
    probe.getExtension('WEBGL_lose_context')?.loseContext();
    return new WebGL2Renderer(pal, /swiftshader|llvmpipe|softpipe|software/i.test(name));
  }

  constructor(pal, software) {
    this.pal = pal;
    this.software = software;
    this.name = 'webgl2';
    this.depthZeroToOne = false;
    this.fragYUp = true;                              // gl_FragCoord: y up
    this.sphereLevel = { single: 5, many: 4, grid: software ? 2 : 3 }; // grid level 2: 162 vertices per SH primitive
    this.scratch = new Float32Array(UNIFORM_FLOATS);
  }

  attach(canvas) {
    const gl = canvas.getContext('webgl2', { antialias: !this.software, alpha: false, depth: true });
    const compile = (type, source) => {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error('GLSL: ' + gl.getShaderInfoLog(shader));
      return shader;
    };
    const link = (vsSource) => {
      const program = gl.createProgram();
      gl.attachShader(program, compile(gl.VERTEX_SHADER, vsSource));
      gl.attachShader(program, compile(gl.FRAGMENT_SHADER, GLSL_FS));
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error('GLSL link: ' + gl.getProgramInfoLog(program));
      gl.uniformBlockBinding(program, gl.getUniformBlockIndex(program, 'U'), 0);
      return program;
    };
    const meshProgram = link(GLSL_VS_MESH), shProgram = link(GLSL_VS_SH);
    const ubo = gl.createBuffer();
    gl.bindBuffer(gl.UNIFORM_BUFFER, ubo);
    gl.bufferData(gl.UNIFORM_BUFFER, UNIFORM_FLOATS * 4, gl.DYNAMIC_DRAW);
    gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, ubo);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const cache = new WeakMap();

    const geometry = (geom) => {
      let g = cache.get(geom);
      if (!g) {
        const vao = gl.createVertexArray();
        gl.bindVertexArray(vao);
        const attribute = (location, data, size) => {
          gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
          gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
          gl.enableVertexAttribArray(location);
          gl.vertexAttribPointer(location, size, gl.FLOAT, false, 0, 0);
        };
        if (geom.sh) attribute(0, geom.dirs, 3);
        else {
          attribute(0, geom.positions, 3);
          attribute(1, geom.normals, 3);
          attribute(2, geom.bary, 3);
        }
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, geom.indices, gl.STATIC_DRAW);
        g = { vao, count: geom.indices.length };
        cache.set(geom, g);
      }
      return g;
    };

    let canvasHeight = 1;
    return {
      resize: (width, height) => {
        canvasHeight = height;
        gl.viewport(0, 0, width, height);
      },
      draw: (draws) => {
        const [r, g, b] = this.pal.bg;
        gl.disable(gl.SCISSOR_TEST);
        gl.depthMask(true);
        gl.clearColor(r, g, b, 1);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.SCISSOR_TEST);
        let rect = null;
        for (const draw of draws) {
          if (draw.rect !== rect) { // next grid cell; WebGL counts y from the bottom row of the canvas
            rect = draw.rect;
            const bottom = canvasHeight - rect[1] - rect[3];
            gl.viewport(rect[0], bottom, rect[2], rect[3]);
            gl.scissor(rect[0], bottom, rect[2], rect[3]);
            gl.depthMask(true);
            gl.clear(gl.DEPTH_BUFFER_BIT); // the scissor keeps this clear inside the cell
          }
          packUniforms(this.scratch, this.pal, draw);
          gl.bindBuffer(gl.UNIFORM_BUFFER, ubo);
          gl.bufferSubData(gl.UNIFORM_BUFFER, 0, this.scratch);
          const geom = geometry(draw.item.geom);
          gl.depthMask(draw.depthWrite);
          gl.useProgram(draw.item.geom.sh ? shProgram : meshProgram);
          gl.bindVertexArray(geom.vao);
          gl.drawElements(gl.TRIANGLES, geom.count, gl.UNSIGNED_INT, 0);
        }
      },
    };
  }
}

/* ------------------------------------------------------------------ Canvas 2D fallback */

// Shade the divider's regular grid at its vertices so highlights move smoothly
// across the cage. Use the next ring for the tangent at either pole.
function fitLighting(pal, item, points) {
  const stride = 3 * item.geom.cols, last = points.length - stride;
  const light = new Float32Array(points.length);
  for (let i = 0; i < points.length; i += 3) {
    const j = i < stride ? i + stride : i >= last ? i - stride : i;
    const left = j % stride ? j - 3 : j + stride - 3;
    const right = (j + 3) % stride ? j + 3 : j - stride + 3;
    const top = i >= last ? i : i + stride, bottom = i < stride ? i : i - stride;
    const x = points[right] - points[left], y = points[right+1] - points[left+1], z = points[right+2] - points[left+2];
    const u = points[top] - points[bottom], v = points[top+1] - points[bottom+1], w = points[top+2] - points[bottom+2];
    const nx = y*w - z*v, ny = z*u - x*w, nz = x*v - y*u;
    const len = Math.hypot(nx, ny, nz);
    light.set(shadeCPU(pal, item, [nx/len, ny/len, nz/len], 0), i);
  }
  return light;
}

class Canvas2DRenderer {
  constructor(pal) {
    this.pal = pal;
    this.name = 'canvas2d';
    this.depthZeroToOne = false;
    this.fragYUp = false;
    this.sphereLevel = { single: 4, many: 3, grid: 2 };
  }

  // Software rasteriser with a depth buffer: correct where primitives cut through each other.
  // Supersample to smooth edges. The animated divider uses a smaller buffer
  // and skips back faces to keep its software turntable responsive.
  attach(canvas) {
    const ctx = canvas.getContext('2d');
    const fit = canvas.dataset.vp === 'idx23';
    const samples = fit ? 1.5 : 2;
    const flow = fit || canvas.dataset.vp === 'partFlow';
    const work = document.createElement('canvas'), workCtx = work.getContext('2d');
    const bg = this.pal.bg.map((v) => Math.round(v * 255));
    const shCache = new WeakMap();
    let width = 1, height = 1, W = 2, H = 2, image = null, depth = null;
    return {
      resize: (w, h) => {
        width = w;
        height = h;
        W = work.width = Math.round(w * samples);
        H = work.height = Math.round(h * samples);
        image = workCtx.createImageData(W, H);
        depth = new Float32Array(W * H);
      },
      draw: (draws) => {
        const px = image.data;
        for (let i = 0; i < px.length; i += 4) {
          px[i] = bg[0];
          px[i + 1] = bg[1];
          px[i + 2] = bg[2];
          px[i + 3] = flow ? 0 : 255;
        }
        depth.fill(0); // holds 1 / w; larger is nearer
        for (const { item, mvp, view, shift, depthWrite, rect } of draws) {
          if (item.kind > 1 || (!flow && (!depthWrite || item.alpha < 0.5))) continue;
          // The grid cell in work pixels. Triangles are mapped into it and clipped to it.
          const cx = rect[0] * samples, cy = rect[1] * samples;
          const cw2 = Math.round(rect[2] * samples), ch2 = Math.round(rect[3] * samples);
          const geom = item.geom, count = (geom.sh ? geom.dirs : geom.positions).length / 3;
          let pos = geom.positions, aux = null;
          if (geom.sh) {
            // SH surface on the CPU; kept until the primitive or the live degree changes.
            let made = shCache.get(item);
            if (!made || made.degree !== item.degree || made.c !== item.c) {
              made = { degree: item.degree, c: item.c, pos: new Float32Array(count * 3), aux: new Float32Array(count) };
              for (let i = 0; i < count; i++) {
                const d = [geom.dirs[i * 3], geom.dirs[i * 3 + 1], geom.dirs[i * 3 + 2]];
                made.aux[i] = shLogR(item.c, d[0], d[1], d[2], item.degree);
                made.pos.set(shSurfacePoint(item, d, item.degree), i * 3);
              }
              shCache.set(item, made);
            }
            pos = made.pos;
            aux = made.aux;
          }
          // Screen position, 1 / w, and view-space rotation of every vertex.
          const sx = new Float32Array(count), sy = new Float32Array(count), sw = new Float32Array(count);
          const vw = new Float32Array(count * 3);
          for (let i = 0; i < count; i++) {
            const x = pos[i * 3] + shift[0], y = pos[i * 3 + 1] + shift[1], z = pos[i * 3 + 2] + shift[2];
            const cw = mvp[3] * x + mvp[7] * y + mvp[11] * z + mvp[15];
            sx[i] = cx + ((mvp[0] * x + mvp[4] * y + mvp[8] * z + mvp[12]) / cw * 0.5 + 0.5) * cw2;
            sy[i] = cy + (0.5 - (mvp[1] * x + mvp[5] * y + mvp[9] * z + mvp[13]) / cw * 0.5) * ch2;
            sw[i] = 1 / cw;
            vw[i * 3] = view[0] * x + view[4] * y + view[8] * z;
            vw[i * 3 + 1] = view[1] * x + view[5] * y + view[9] * z;
            vw[i * 3 + 2] = view[2] * x + view[6] * y + view[10] * z;
          }
          const I = geom.indices;
          const light = fit && geom.sh && !item.ghost ? fitLighting(this.pal, item, vw) : null;
          for (let f = 0; f < I.length; f += 3) {
            const a = I[f], b = I[f + 1], c = I[f + 2];
            const area = (sx[b] - sx[a]) * (sy[c] - sy[a]) - (sx[c] - sx[a]) * (sy[b] - sy[a]);
            if (Math.abs(area) < 1e-6 || (fit && geom.sh && area > 0)) continue;
            let colour;
            if (!light) {
              const e1 = [vw[b * 3] - vw[a * 3], vw[b * 3 + 1] - vw[a * 3 + 1], vw[b * 3 + 2] - vw[a * 3 + 2]];
              const e2 = [vw[c * 3] - vw[a * 3], vw[c * 3 + 1] - vw[a * 3 + 1], vw[c * 3 + 2] - vw[a * 3 + 2]];
              const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
              const len = Math.hypot(n[0], n[1], n[2]);
              if (len < 1e-12) continue;
              const value = item.mode === 3 ? geom.bary[a * 3 + 2] : aux ? (aux[a] + aux[b] + aux[c]) / 3 : 0;
              colour = shadeCPU(this.pal, item, [n[0] / len, n[1] / len, n[2] / len], value);
            }
            const wire = !fit && flow && item.ghost && item.wire;
            // On the index sphere the first vertex is the grid corner. The
            // opposite edge is the diagonal and never belongs to the cage.
            const cage = fit && item.wire && geom.cage;
            const edge = f / 3 * 2;
            const line = cage ? .5 * samples * item.wireWidth / Math.abs(area) : 0;
            const meridian = cage && cage[edge] ? line * Math.hypot(sx[c]-sx[a], sy[c]-sy[a]) : 0;
            const parallel = cage && cage[edge+1] ? line * Math.hypot(sx[b]-sx[a], sy[b]-sy[a]) : 0;
            const edgeScale = wire ? item.wireWidth / Math.abs(area) : 0;
            let r = 0, g = 0, bl = 0;
            if (!light) {
              r = Math.round(colour[0] * 255);
              g = Math.round(colour[1] * 255);
              bl = Math.round(colour[2] * 255);
            }
            const x0 = Math.max(Math.floor(Math.min(sx[a], sx[b], sx[c])), cx), x1 = Math.min(Math.ceil(Math.max(sx[a], sx[b], sx[c])), cx + cw2 - 1);
            const y0 = Math.max(Math.floor(Math.min(sy[a], sy[b], sy[c])), cy), y1 = Math.min(Math.ceil(Math.max(sy[a], sy[b], sy[c])), cy + ch2 - 1);
            for (let y = y0; y <= y1; y++) {
              for (let x = x0; x <= x1; x++) {
                const qx = x + 0.5, qy = y + 0.5;
                const wa = ((sx[b] - qx) * (sy[c] - qy) - (sx[c] - qx) * (sy[b] - qy)) / area;
                const wb = ((sx[c] - qx) * (sy[a] - qy) - (sx[a] - qx) * (sy[c] - qy)) / area;
                const wc = 1 - wa - wb;
                if (wa < 0 || wb < 0 || wc < 0) continue;
                const near = wa * sw[a] + wb * sw[b] + wc * sw[c];
                const at = y * W + x;
                if (near <= depth[at]) continue;
                if (light) {
                  r = 255 * (wa * light[3*a] + wb * light[3*b] + wc * light[3*c]);
                  g = 255 * (wa * light[3*a+1] + wb * light[3*b+1] + wc * light[3*c+1]);
                  bl = 255 * (wa * light[3*a+2] + wb * light[3*b+2] + wc * light[3*c+2]);
                }
                if (fit && (item.alpha < 1 || wb < meridian || wc < parallel)) {
                  const ink = cage && (wb < meridian || wc < parallel) ? item.wire : 0;
                  const off = at * 4, opacity = item.alpha + (1 - item.alpha) * ink;
                  const under = (1 - opacity) * px[off + 3] / 255, total = opacity + under;
                  const tone = .82 * ink;
                  px[off] = ((r + (24-r)*tone) * opacity + px[off] * under) / total;
                  px[off+1] = ((g + (28-g)*tone) * opacity + px[off+1] * under) / total;
                  px[off+2] = ((bl + (36-bl)*tone) * opacity + px[off+2] * under) / total;
                  px[off+3] = total * 255;
                  if (depthWrite) depth[at] = near;
                  continue;
                }
                if (flow && !depthWrite) {
                  // Distance to each projected edge in work pixels, using triangle altitudes.
                  if (wire && wa > edgeScale * Math.hypot(sx[b]-sx[c], sy[b]-sy[c])
                      && wb > edgeScale * Math.hypot(sx[c]-sx[a], sy[c]-sy[a])
                      && wc > edgeScale * Math.hypot(sx[a]-sx[b], sy[a]-sy[b])) continue;
                  const opacity = wire || item.alpha, off = at * 4;
                  const under = (1 - opacity) * px[off + 3] / 255, total = opacity + under;
                  px[off] = (r * opacity + px[off] * under) / total;
                  px[off + 1] = (g * opacity + px[off + 1] * under) / total;
                  px[off + 2] = (bl * opacity + px[off + 2] * under) / total;
                  px[off + 3] = 255 * total;
                  continue;
                }
                depth[at] = near;
                if (flow) px[at * 4 + 3] = 255;
                px[at * 4] = r;
                px[at * 4 + 1] = g;
                px[at * 4 + 2] = bl;
              }
            }
          }
        }
        if (flow) partFlowFloor(ctx, draws, width, height);
        workCtx.putImageData(image, 0, 0);
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(work, 0, 0, W, H, 0, 0, width, height);
      },
    };
  }
}

/* ------------------------------------------------------------------ items and scenes */

const ITEM_DEFAULTS = {
  mode: 0,          // 0: colA -> colB mix   2: diverging log-radius (SH only)
  colA: 'blue', colB: 'red',
  tint: 1, tintB: 1, // how far colA / colB is from the background colour
  morph: 0,         // 0: colA .. 1: colB
  logRange: 0.45,
  lo: 0.2,          // darkest shade: 0 = ink, 1 = no shading
  rim: 0.8,         // rim light strength
  degree: 4,        // live SH degree
  alpha: 1,         // opacity
  wire: 0,          // wire line strength
  wireWidth: 1.3,   // wire line width [px]
  ghost: false,     // true: drawn last and does not hide what is behind it
  push: null,       // model-space vector; the item moves by explode * push
  pos: null,        // position of the item on the turntable, in scene units
  kind: 0,          // set by makeItem: 0 mesh, 1 SH primitive (2, 3: floor parts, made by the viewport)
};

/** One drawable: a mesh, or one SH primitive (geom = sphereGeometry + t, R, s, c). */
function makeItem(geom, fields = {}) {
  return { ...ITEM_DEFAULTS, ...fields, geom, kind: geom.sh ? 1 : 0 };
}

/** Bounding box of the solid items after `orient`, in scene units. */
function sceneBounds(items, orient) {
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  const add = (p, pos) => {
    const q = mat.turn(orient, p);
    for (let k = 0; k < 3; k++) {
      const v = q[k] + (pos ? pos[k] : 0);
      if (v < min[k]) min[k] = v;
      if (v > max[k]) max[k] = v;
    }
  };
  const dirs = fibonacciSphere(240);
  for (const item of items) {
    if (item.ghost) continue;
    if (item.geom.sh) {
      for (let i = 0; i < 240; i++) add(shSurfacePoint(item, [dirs[i * 3], dirs[i * 3 + 1], dirs[i * 3 + 2]]), item.pos);
    } else {
      const P = item.geom.positions, step = Math.max(Math.floor(P.length / 3 / 1500), 1) * 3;
      for (let i = 0; i < P.length; i += step) add([P[i], P[i + 1], P[i + 2]], item.pos);
    }
  }
  return { min, max };
}

/* ------------------------------------------------------------------ viewport */

const angleNear = (angle, reference) => angle + TAU * Math.round((reference - angle) / TAU);

class Viewport {
  constructor(engine, canvas, options = {}) {
    this.engine = engine;
    this.canvas = canvas;
    this.surface = engine.renderer.attach(canvas);
    this.cells = [];                        // one scene, or one scene per grid cell (row by row)
    this.grid = { cols: 1, rows: 1 };
    // The camera eases from `cam` to `goal`. pivot: the scene point the camera looks at.
    // shift: moves the picture sideways and up, in view units (the view is about 2.1 units high).
    this.cam = { yaw: options.yaw ?? 0.6, pitch: options.pitch ?? 0.25, zoom: options.zoom ?? 1, pivot: [0, 0, 0], shift: [0, 0] };
    this.goal = { ...this.cam, pivot: [0, 0, 0], shift: [0, 0] };
    this.spin = options.spin ?? 0.3;        // slow auto-rotation [rad/s]
    this.explode = 0;                       // 0 assembled .. 1 apart; follows explodeGoal with a spring
    this.explodeGoal = 0;
    this.explodeSpeed = 0;
    this.onFrame = null;                    // (dt, time) => void, for scene animation
    this.follow = options.follow || null;   // another viewport whose camera this one shares
    this.running = false;
    this.dragging = false;
    this.lastDrag = -Infinity;
    this.time = 0;

    // The opening carousel handles drag as angular momentum around its own axis.
    if (options.orbit) {
      this.resize();
      return;
    }
    const badge = document.createElement('span');
    badge.className = 'vp-badge';
    badge.textContent = engine.label;
    canvas.parentElement.append(badge);

    canvas.addEventListener('pointerdown', (event) => {
      this.dragging = true;
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener('pointermove', (event) => {
      if (!this.dragging) return;
      const k = 0.009 / engine.pixelScale;
      const lead = this.follow || this;
      lead.goal.yaw = lead.cam.yaw += event.movementX * k;
      lead.goal.pitch = lead.cam.pitch = Math.min(Math.max(lead.cam.pitch + event.movementY * k, -1.3), 1.3);
      if (!this.running) this.render();
    });
    const release = () => {
      this.dragging = false;
      (this.follow || this).lastDrag = performance.now();
    };
    canvas.addEventListener('pointerup', release);
    canvas.addEventListener('pointercancel', release);
    this.resize();
  }

  /**
   * scene: { items, orient?, scale?, roll?, floor? }.
   * orient turns the model upright. roll [rad/s] turns the model around its own y axis.
   * floor: false = none; omitted = under the bounding box; or { y, drop, shadows: [{ x, z, rx, rz, alpha? }], lines }.
   * A floor without y takes y, drop and shadows from the bounding box and keeps its other fields.
   * drop: how far the floor goes down when the scene is apart. A shadow's alpha can change per frame.
   * lines: number of floor grid squares from the centre to the edge.
   */
  prepare(scene) {
    const orient = scene.orient || mat.identity(), scale = scene.scale || 1;
    const cell = { items: scene.items, orient, scale, roll: scene.roll || 0, rollAngle: 0, floor: null, floorItems: [] };
    if (scene.floor === false) return cell;
    let floor = scene.floor || {};
    if (floor.y === undefined) {
      const { min, max } = sceneBounds(scene.items, orient);
      let drop = 0; // how far the lowest item goes down when the scene is apart
      for (const item of scene.items) if (item.push) drop = Math.max(drop, -mat.turn(orient, item.push)[1]);
      floor = {
        y: min[1],
        drop,
        shadows: [{ x: (min[0] + max[0]) / 2, z: (min[2] + max[2]) / 2, rx: (max[0] - min[0]) * 0.72, rz: (max[2] - min[2]) * 0.72 }],
        ...floor,
      };
    }
    cell.floor = { drop: 0, lines: 11, ...floor };
    const flat = { ghost: true, colA: 'ink' };
    cell.floorItems.push({ ...makeItem(FLOOR_QUAD, { ...flat, alpha: 0.085, wireWidth: cell.floor.lines }), kind: 2, radius: 2.9 / scale });
    for (const shadow of cell.floor.shadows) {
      cell.floorItems.push({ ...makeItem(FLOOR_QUAD, { ...flat, alpha: 0.2 }), kind: 3, shadow });
    }
    return cell;
  }

  /** One scene that fills the canvas. */
  setScene(scene) {
    this.grid = { cols: 1, rows: 1 };
    this.cells = [this.prepare(scene)];
    if (!this.running) this.render();
  }

  /**
   * grid: { cols, rows, cells }. cells: cols * rows scenes, row by row from the top left.
   * Every cell has its own items, orient, scale and floor. All cells use the camera and the explode
   * value of this viewport. An item must be in one cell only.
   */
  setGrid(grid) {
    this.grid = { cols: grid.cols, rows: grid.rows };
    this.cells = grid.cells.map((scene) => this.prepare(scene));
    if (!this.running) this.render();
  }

  /** Ease the camera to { yaw, pitch, zoom, pivot, shift }; a missing field keeps its goal. snap: no easing. */
  flyTo(target, snap = false) {
    if (target.yaw !== undefined) this.goal.yaw = angleNear(target.yaw, this.goal.yaw);
    if (target.pitch !== undefined) this.goal.pitch = target.pitch;
    if (target.zoom !== undefined) this.goal.zoom = target.zoom;
    if (target.pivot) this.goal.pivot = [...target.pivot];
    if (target.shift) this.goal.shift = [...target.shift];
    if (snap) this.cam = { ...this.goal, pivot: [...this.goal.pivot], shift: [...this.goal.shift] };
    if (!this.running) this.render();
  }

  /** 0 = assembled, 1 = every item moved by its push vector. snap: no spring. */
  explodeTo(value, snap = false) {
    this.explodeGoal = value;
    if (snap) {
      this.explode = value;
      this.explodeSpeed = 0;
    }
  }

  resize() {
    const ratio = Math.max(this.engine.pixelScale * (window.devicePixelRatio || 1), 1);
    const width = Math.max(Math.round(this.canvas.clientWidth * ratio), 2);
    const height = Math.max(Math.round(this.canvas.clientHeight * ratio), 2);
    if (width === this.canvas.width && height === this.canvas.height && this.sized) return;
    this.sized = true;
    this.canvas.width = width;
    this.canvas.height = height;
    this.surface.resize(width, height);
    this.render();
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.engine.wake();
  }

  stop() {
    this.running = false;
  }

  tick(dt) {
    this.time += dt;
    if (!this.follow) {
      if (!this.dragging && performance.now() - this.lastDrag > 1200) this.goal.yaw += this.spin * dt;
      const k = 1 - Math.exp(-dt * 4.2);
      const { cam, goal } = this;
      cam.yaw += (goal.yaw - cam.yaw) * k;
      cam.pitch += (goal.pitch - cam.pitch) * k;
      cam.zoom += (goal.zoom - cam.zoom) * k;
      for (let i = 0; i < 3; i++) cam.pivot[i] += (goal.pivot[i] - cam.pivot[i]) * k;
      for (let i = 0; i < 2; i++) cam.shift[i] += (goal.shift[i] - cam.shift[i]) * k;
    }
    // Explode spring, a little under-damped: the parts overshoot by a few percent and settle.
    for (let left = dt; left > 1e-6; left -= 1 / 120) {
      const h = Math.min(left, 1 / 120);
      this.explodeSpeed += (110 * (this.explodeGoal - this.explode) - 13 * this.explodeSpeed) * h;
      this.explode += this.explodeSpeed * h;
    }
    for (const cell of this.cells) cell.rollAngle += cell.roll * dt;
    this.onFrame?.(dt, this.time);
    this.render();
  }

  render() {
    if (!this.cells.length) return;
    const { renderer } = this.engine;
    const width = this.canvas.width, height = this.canvas.height;
    const { cols, rows } = this.grid;
    const cam = (this.follow || this).cam;
    const turn = mat.mul(mat.rotX(cam.pitch), mat.rotY(cam.yaw));
    const e = this.explode, time = this.time, none = [0, 0, 0];
    const draws = [];
    // Order: solid items, then items that fade (they still hide what is behind them), then ghosts.
    const order = (item) => (item.ghost ? 2 : item.alpha < 0.999 ? 1 : 0);

    this.cells.forEach((cell, k) => {
      // A positioned cell shares the full depth buffer with the other orbiting objects.
      const col = cell.pos ? 0 : k % cols, row = cell.pos ? 0 : Math.floor(k / cols);
      const x0 = Math.round((col * width) / cols), x1 = Math.round(((col + 1) * width) / cols);
      const y0 = Math.round((row * height) / rows), y1 = Math.round(((row + 1) * height) / rows);
      const rect = [x0, y0, x1 - x0, y1 - y0], size = [rect[2], rect[3]];
      const origin = [x0, renderer.fragYUp ? height - y1 : y0];
      const projection = mat.perspective(FOV, size[0] / size[1], 0.2, 30, renderer.depthZeroToOne);
      const orient = cell.roll ? mat.mul(cell.orient, mat.rotY(cell.rollAngle)) : cell.orient;
      // clip <- view <- turntable (scene units, pivot in the centre)
      const offset = cell.pos || none;
      const table = mat.mul(projection, mat.mul(mat.translate(cam.shift[0] + offset[0], cam.shift[1] + offset[1], offset[2] - CAMERA_DIST), mat.mul(turn, mat.mul(
        mat.scale(cell.scale * cam.zoom), mat.translate(-cam.pivot[0], -cam.pivot[1], -cam.pivot[2]),
      ))));
      const view = mat.mul(turn, orient);
      const upright = mat.mul(table, orient);
      const add = (item, mvp, depthWrite, shift = none) => draws.push({ item, mvp, view, shift, rect, size, origin, time, depthWrite });

      if (cell.floor) {
        const y = cell.floor.y - e * cell.floor.drop;
        for (const item of cell.floorItems) {
          const s = item.shadow, grow = 1 + 0.35 * e;
          if (s) item.alpha = 0.2 * (s.alpha ?? 1) * (1 - 0.4 * Math.min(Math.max(e, 0), 1));
          const place = s
            ? mat.mul(mat.translate(s.x, y, s.z), mat.scale(s.rx * grow, 1, s.rz * grow))
            : mat.mul(mat.translate(0, y, 0), mat.scale(item.radius));
          add(item, mat.mul(table, place), false);
        }
      }
      const visible = cell.items.filter((item) => item.alpha > 0.004 || item.wire > 0.004);
      for (const item of visible.sort((a, b) => order(a) - order(b))) {
        const mvp = item.pos ? mat.mul(table, mat.mul(mat.translate(item.pos[0], item.pos[1], item.pos[2]), orient)) : upright;
        const p = item.push;
        add(item, mvp, !item.ghost, p ? [p[0] * e, p[1] * e, p[2] * e] : none);
      }
    });
    this.surface.draw(draws);
  }
}

// Project the same floor quads behind the Slide 6 software depth buffer.
function partFlowFloor(ctx, draws, width, height) {
  ctx.save();
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, width, height);
  for (const { item, mvp: m } of draws) {
    if (item.kind < 2) continue;
    const project = (x, z) => {
      const w = m[3] * x + m[11] * z + m[15];
      return [(1 + (m[0] * x + m[8] * z + m[12]) / w) * width / 2,
              (1 - (m[1] * x + m[9] * z + m[13]) / w) * height / 2];
    };
    const [x, y] = project(0, 0);
    if (item.kind === 2) {
      const fade = ctx.createRadialGradient(x, y, 0, x, y, height);
      fade.addColorStop(0, 'rgba(24,28,36,0.1)');
      fade.addColorStop(1, 'rgba(24,28,36,0)');
      ctx.strokeStyle = fade;
      ctx.beginPath();
      for (let i = -item.wireWidth; i <= item.wireWidth; i++) {
        const t = i / item.wireWidth;
        ctx.moveTo(...project(t, -1)); ctx.lineTo(...project(t, 1));
        ctx.moveTo(...project(-1, t)); ctx.lineTo(...project(1, t));
      }
      ctx.stroke();
    } else {
      const a = project(1, 0), b = project(0, 1);
      ctx.save();
      ctx.transform(a[0] - x, a[1] - y, b[0] - x, b[1] - y, x, y);
      const shadow = ctx.createRadialGradient(0, 0, 0, 0, 0, 1);
      shadow.addColorStop(0, '#181C24');
      shadow.addColorStop(1, 'rgba(24,28,36,0)');
      ctx.globalAlpha = item.alpha;
      ctx.fillStyle = shadow;
      ctx.fillRect(-1, -1, 2, 2);
      ctx.restore();
    }
  }
  ctx.restore();
}

/* Slide 6. The three renderers share the same world-space geometry and camera.
 * Mode 3 carries geodesic distance in the spare bary.z channel and the frontier
 * in params.w. Mode 4 draws unlit cage lines, contour bands and the neck cap. */
function partFlow(viewport, dog, flow, orient) {
  const { parts, sliceAxis: axis, sliceValue, sliceVoxels: vox, nodeId, frame } = flow;
  const u = (axis + 1) % 3, v = (axis + 2) % 3;
  const tones = [
    ['blue', 1], ['red', 0.85], ['ink', 0.94], ['blue', 0.43],
    ['blue', 0.62], ['ink', 0.65], ['red', 0.45], ['red', 1],
  ].map(([colA, tint]) => ({ colA, tint, lo: 0.45 }));
  const outer = parts.map(p => meshGeometry(p.outer));
  const cuts = parts.map(p => meshGeometry(p.cut));
  const assembled = parts.map(p => makeItem(outer[p.id], tones[p.id]));
  // The tail and pelvis point almost the same way, so give the tail more travel.
  const travel = [0.64, 0.4, 0.51, 0.69, 0.78, 1.32, 0.56, 0.84];
  const exploded = parts.flatMap(p => {
    const push = p.explodeDir.map(x => x * travel[p.id]);
    return [
      makeItem(outer[p.id], { ...tones[p.id], push }),
      makeItem(cuts[p.id], { colA: tones[p.id].colA === 'red' ? 'ink' : 'red', tint: 0.88, lo: 0.52, push }),
    ];
  });

  // Batch each set of coplanar tiles or line strips into a single indexed draw.
  function quads() {
    const vertices = [], indices = [], bary = [];
    return {
      add(a, b, c, d, dist = 0) {
        const i = vertices.length / 3;
        vertices.push(...a, ...b, ...c, ...d);
        indices.push(i, i + 1, i + 2, i, i + 2, i + 3);
        bary.push(-1, -1, dist, 1, -1, dist, 1, 1, dist, -1, 1, dist);
      },
      item(fields) {
        const normals = new Float32Array(vertices.length);
        for (let j = axis; j < normals.length; j += 3) normals[j] = 1;
        const geom = meshGeometry({ vertices, indices, normals });
        geom.bary.set(bary);
        return makeItem(geom, { mode: 4, ...fields });
      },
    };
  }
  // True 128-cell divisions. Emphasise every eighth grid line and the frame.
  const cage = [quads(), quads(), quads()];
  const [low, high] = frame, delta = (high - low) / 128;
  for (let k = 0; k < 3; k++) for (const side of frame) {
    for (let i = 0; i <= 128; i++) {
      const group = i === 0 || i === 128 ? 2 : i % 8 === 0 ? 1 : 0;
      const w = [0.0012, 0.0026, 0.005][group];
      const a = [side, side, side], b = [...a], c = [...a], d = [...a];
      a[k] = d[k] = low;
      b[k] = c[k] = high;
      for (const j of [(k + 1) % 3, (k + 2) % 3]) {
        a[j] = b[j] = low + i * delta - w;
        c[j] = d[j] = low + i * delta + w;
        cage[group].add(a, b, c, d);
        a[j] = b[j] = c[j] = d[j] = side;
      }
    }
  }
  const input = [
    makeItem(dog, { colA: 'blue', tint: 0.56, lo: 0.26 }),
    ...cage.map((batch, i) => batch.item({ ghost: true, alpha: [0.09, 0.28, 0.68][i] })),
  ];

  // GPU edge coverage comes from screen-space derivatives. Leave a small
  // physical gap on the supersampled software renderer instead.
  const radius = vox.voxelSize * (viewport.engine.backend === 'canvas2d' ? 0.467 : 0.501);
  const tiles = new Map();
  for (let i = 0; i < vox.partId.length; i++) {
    const id = vox.partId[i];
    if (!tiles.has(id)) tiles.set(id, quads());
    const corner = (x, y) => {
      const p = [0, 0, 0];
      p[axis] = sliceValue + 0.001;
      p[u] = vox.centers[3 * i + u] + x * radius;
      p[v] = vox.centers[3 * i + v] + y * radius;
      return p;
    };
    tiles.get(id).add(corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1),
      vox.isSeed[i] === 1 ? -1 : vox.dist[i]);
  }
  const cells = Array.from(tiles, ([id, batch]) => batch.item({ ...tones[id], mode: 3, logRange: 0 }));
  const section = [makeItem(meshGeometry(flow.halfShell), { colA: 'ink', tint: 0.38, lo: 0.46 }), ...cells];

  const contours = flow.node29Contours.map(({ level, isCut, points }) => {
    const strip = quads();
    let previous;
    points.forEach((p, i) => {
      const a = points[Math.max(i - 1, 0)], b = points[Math.min(i + 1, points.length - 1)];
      const du = b[u] - a[u], dv = b[v] - a[v];
      const r = (level === 0 ? 0.0045 : 0.0028) / (Math.hypot(du, dv) || 1);
      const pair = [-r, r].map(t => {
        const q = [...p];
        q[u] -= dv * t;
        q[v] += du * t;
        return q;
      });
      if (previous) strip.add(...previous, pair[1], pair[0]);
      previous = pair;
    });
    return strip.item({ colA: isCut ? 'red' : 'blue', tint: level === 0 ? 1 : 0.64, ghost: true });
  });
  const head = [
    makeItem(outer[nodeId], { colA: 'blue', tint: 0.82 }),
    makeItem(cuts[nodeId], { colA: 'red', mode: 4 }),
  ];
  // Keep the whole wireframe in view and rotate its enlarged SDF detail in sync.
  const ghost = makeItem(wireGeometry(dog), { colA: 'ink', alpha: 0, wire: 0.24, wireWidth: 1, ghost: true });
  const offset = mat.turn(orient, parts[nodeId].centroid).map(x => -x * 0.88);
  const detail = [...head, ...contours].map(item => ({ ...item, pos: offset }));
  const scenes = [input, assembled, section, section, null, exploded];
  const normal = mat.turn(orient, [0, 1, 2].map(k => Number(k === axis)));
  const sliceYaw = Math.atan2(-normal[0], normal[2]) + 0.29;
  const cameras = [
    [-1.12, 0.13, 0.71, [0, -0.09, 0]], [-2.04, 0.16, 0.98],
    [sliceYaw, 0.1, 1.1], [sliceYaw - 0.14, 0.065, 1.1],
    [-0.94, -0.16, 1],
    [-0.98, 0.23, 0.665, [0, 0.02, 0.29]],
  ];
  let stage, elapsed;
  const opacity = input.map(item => item.alpha);
  viewport.onFrame = dt => {
    elapsed += dt;
    // Give the camera room to pull back before the frame or loose parts appear.
    if (stage === 0) {
      const reveal = Math.min(1, Math.max(0, (elapsed - 0.25) * 3));
      for (let i = 1; i < input.length; i++) input[i].alpha = opacity[i] * reveal;
    }
    if (stage === 5 && elapsed >= 0.24 && !viewport.explodeGoal) viewport.explodeTo(1);
    if (stage !== 3) return;
    const frontier = vox.maxDist * Math.min(1, elapsed / 3.45);
    for (const cell of cells) cell.logRange = frontier;
  };
  return (step, snap) => {
    stage = step;
    elapsed = snap ? 3.45 : 0;

    for (const cell of cells) cell.logRange = 0;
    const [yaw, pitch, zoom, pivot = [0, 0, 0]] = cameras[step];
    viewport.spin = [0.14, 0.024, 0, 0, 0, 0][step];
    viewport.explodeTo(step === 5 && snap ? 1 : 0, true);
    viewport.onFrame(0);
    viewport.flyTo({ yaw, pitch, zoom, pivot }, snap);
    if (step === 4) {
      viewport.setGrid({ cols: 2, rows: 1, cells: [
        { items: [...head, ghost], orient, scale: 0.9, floor: { y: flow.bbox.min[2], shadows: [{ x: 0, z: 0, rx: 0.82, rz: 1.32 }] } },
        { items: detail, orient, scale: 1.52, floor: false },
      ] });
      return;
    }
    viewport.setScene({
      items: scenes[step], orient,
      floor: { y: flow.bbox.min[2], drop: 0.63, lines: 13,
        shadows: [{ x: 0, z: 0, rx: 0.82, rz: 1.32 }] },
    });
  };
}

/* ------------------------------------------------------------------ engine */

function readPalette() {
  const style = getComputedStyle(document.documentElement);
  const read = (name) => {
    const value = style.getPropertyValue(name).trim().replace('#', '');
    return [0, 2, 4].map((i) => parseInt(value.slice(i, i + 2), 16) / 255);
  };
  return { bg: read('--c-bg'), ink: read('--c-ink'), blue: read('--c-blue'), red: read('--c-red') };
}

async function createEngine() {
  const pal = readPalette();
  const wanted = new URLSearchParams(location.search).get('renderer'); // webgl2 or canvas2d: skip the ones before it
  let renderer = null;
  if (!wanted) {
    try {
      renderer = await WebGPURenderer.create(pal);
    } catch (error) {
      console.warn('WebGPU is present but could not start; using the fallback renderer.', error);
    }
  }
  // Fallbacks: only reached when WebGPU is unavailable.
  if (!renderer && wanted !== 'canvas2d') {
    try {
      renderer = WebGL2Renderer.create(pal);
    } catch (error) {
      console.warn('WebGL2 could not start; using the Canvas 2D renderer.', error);
    }
  }
  if (!renderer) renderer = new Canvas2DRenderer(pal);

  const engine = {
    renderer,
    backend: renderer.name,
    label: renderer.name === 'webgpu' ? 'WebGPU' : '3D',
    palette: pal,
    pixelScale: 1,
    viewports: [],
    sphereLevel: renderer.sphereLevel,
    createViewport(canvas, options) {
      const viewport = new Viewport(engine, canvas, options);
      engine.viewports.push(viewport);
      return viewport;
    },
    /** The stage is scaled with a CSS transform; pass that factor so canvases stay sharp. */
    setPixelScale(scale) {
      engine.pixelScale = scale;
      for (const viewport of engine.viewports) viewport.resize();
    },
    wake() {
      if (engine.looping) return;
      engine.looping = true;
      let last = performance.now();
      const loop = (now) => {
        const running = engine.viewports.filter((v) => v.running);
        if (!running.length) {
          engine.looping = false; // nothing on screen: stop asking for frames
          return;
        }
        const dt = Math.min((now - last) / 1000, 0.1);
        last = now;
        for (const viewport of running) viewport.tick(dt);
        requestAnimationFrame(loop);
      };
      requestAnimationFrame(loop);
    },
  };
  return engine;
}

window.Slide3D = {
  createEngine, partFlow, mat, CAMERA_DIST, makeItem, meshGeometry, wireGeometry, boxGeometry, sphereGeometry,
  projectStarToSH, meshRadialDistance, shLogR, shSurfacePoint, eulerDeg, VIEW_HALF_HEIGHT,
};
})();
