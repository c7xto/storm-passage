// Distant sea traffic: a container ship, a tanker, a trawler and a yacht (plus a second container
// ship far off) crossing the horizon 3-24 km from our ship, as on a real voyage.
//  - procedural hulls with real proportions (stacked containers, aft deckhouse, funnel, masts)
//  - motion on straight routes (they steer clear of us), riding the sea from the sea state
//  - COLREG navigation lights at night (masthead, side, stern, trawling green-over-white), pixel sized
//  - funnel smoke carried by the relative wind, foam skirts and long thin turbulent wakes
//  - hull-down at the horizon (earth curvature with refraction), aerial perspective and sea mist
//    exactly as on the ocean surface. One tiny draw per ship, ~10k vertices in all.
import { TRAFFIC_MESH, TRAFFIC_SPRITE } from './wgsl/traffic.js';
import { landHeight } from './world.js';

const D2R = Math.PI / 180;
const NM = 1852;
const R_EFF = 7.3e6;                      // earth radius with standard refraction (m)
const MAX_INST = 480;
const wrapPi = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const yawOf = (dx, dz) => Math.atan2(-dz, dx);
const sm = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
function rng(seed) { let s = seed >>> 0; return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }

// ------------------------------------------------------------------ geometry
// vertex: pos(3) normal(3) colour(3) material(1). Materials: 0 hull paint, 1 container, 2 house
// with windows, 3 deck steel, 4 sail cloth, 5 dark gear, 7 bridge glass band.
function MB() {
  const v = [], idx = [];
  const vert = (p, n, c, m) => { v.push(p[0], p[1], p[2], n[0], n[1], n[2], c[0], c[1], c[2], m); return v.length / 10 - 1; };
  const quad = (a, b, c, d, n, col, m) => {
    const i = vert(a, n, col, m); vert(b, n, col, m); vert(c, n, col, m); vert(d, n, col, m);
    idx.push(i, i + 1, i + 2, i, i + 2, i + 3);
  };
  const box = (x0, x1, y0, y1, z0, z1, col, m = 0) => {
    quad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [-1, 0, 0], col, m);
    quad([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1], [1, 0, 0], col, m);
    quad([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [0, 1, 0], col, m);
    quad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [0, -1, 0], col, m);
    quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0, 0, 1], col, m);
    quad([x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0], [0, 0, -1], col, m);
  };
  // vertical (or slightly tapered) cylinder with radial smooth normals, elliptic section
  const cyl = (cx, y0, cz, rx, rz, h, n, col, m, top = 1) => {
    const b = v.length / 10;
    for (let i = 0; i <= n; i++) {
      const a = i / n * Math.PI * 2, c = Math.cos(a), s = Math.sin(a);
      vert([cx + c * rx, y0, cz + s * rz], [c, 0, s], col, m);
      vert([cx + c * rx * top, y0 + h, cz + s * rz * top], [c, 0, s], col, m);
    }
    for (let i = 0; i < n; i++) { const k = b + i * 2; idx.push(k, k + 1, k + 3, k, k + 3, k + 2); }
    const t = vert([cx, y0 + h, cz], [0, 1, 0], col, m);
    for (let i = 0; i < n; i++) {
      const a0 = i / n * Math.PI * 2, a1 = (i + 1) / n * Math.PI * 2;
      const p0 = vert([cx + Math.cos(a0) * rx * top, y0 + h, cz + Math.sin(a0) * rz * top], [0, 1, 0], col, m);
      const p1 = vert([cx + Math.cos(a1) * rx * top, y0 + h, cz + Math.sin(a1) * rz * top], [0, 1, 0], col, m);
      idx.push(t, p0, p1);
    }
  };
  // thin pole between two points (as a square section)
  const pole = (a, b, w, col, m = 5) => {
    const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2], l = Math.hypot(dx, dy, dz) || 1;
    let ux = dx / l, uy = dy / l, uz = dz / l;
    let rx = uy, ry = -ux, rz = 0;                     // any perpendicular
    if (Math.abs(ux) < 0.05 && Math.abs(uz) < 0.05) { rx = 1; ry = 0; rz = 0; }
    let rl = Math.hypot(rx, ry, rz); rx /= rl; ry /= rl; rz /= rl;
    const sx = uy * rz - uz * ry, sy = uz * rx - ux * rz, sz = ux * ry - uy * rx;
    const P = (p, k1, k2) => [p[0] + (rx * k1 + sx * k2) * w, p[1] + (ry * k1 + sy * k2) * w, p[2] + (rz * k1 + sz * k2) * w];
    const ring = [[1, 1], [-1, 1], [-1, -1], [1, -1]];
    for (let i = 0; i < 4; i++) {
      const [a1, b1] = ring[i], [a2, b2] = ring[(i + 1) % 4];
      const n = [rx * (a1 + a2) + sx * (b1 + b2), ry * (a1 + a2) + sy * (b1 + b2), rz * (a1 + a2) + sz * (b1 + b2)];
      quad(P(a, a1, b1), P(a, a2, b2), P(b, a2, b2), P(b, a1, b1), n, col, m);
    }
  };
  // a cloth triangle with a belly (leeward offset), subdivided so it can curve
  const sail = (T, H, C, nrm, belly, col) => {
    const S = 6, b = v.length / 10;
    const rows = [];
    for (let i = 0; i <= S; i++) for (let j = 0; j <= S - i; j++) {
      const a = i / S, c = j / S, t = 1 - a - c;
      const off = belly * 27 * a * c * t;
      vert([T[0] * t + H[0] * a + C[0] * c + nrm[0] * off, T[1] * t + H[1] * a + C[1] * c + nrm[1] * off, T[2] * t + H[2] * a + C[2] * c + nrm[2] * off], nrm, col, 4);
    }
    const id = (i, j) => b + i * (S + 1) - (i * (i - 1)) / 2 + j;
    for (let i = 0; i < S; i++) for (let j = 0; j < S - i; j++) {
      idx.push(id(i, j), id(i + 1, j), id(i, j + 1));
      if (j < S - i - 1) idx.push(id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
    }
  };
  return { v, idx, vert, quad, box, cyl, pole, sail };
}

// Hull lofted from stern (t = 0) to bow (t = 1). Half-beam fractions follow a full parallel body
// with a rounded stern and a bow that tapers with flare; draft shallows toward the bow.
function addHull(mb, o) {
  const { L, B, D, fb } = o;
  const hullW = (t) => {
    if (t < o.st) { const u = t / o.st; return o.sw + (1 - o.sw) * Math.sin(u * Math.PI / 2); }
    if (t > o.bo) { const u = (t - o.bo) / (1 - o.bo); return Math.pow(Math.max(0, 1 - Math.pow(u, o.p)), 1 / o.q); }
    return 1;
  };
  const keel = (t) => 1 - 0.9 * sm(o.bo + 0.05, 1.0, t) - 0.25 * (1 - sm(0, 0.12, t));
  const deckY = (t) => fb + o.sheerBow * t * t * t + o.sheerSt * Math.pow(1 - t, 6);
  const ts = o.ts || [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.78, 0.84, 0.89, 0.93, 0.96, 0.98, 0.995, 1];
  const P = [];
  for (const t of ts) {
    const x = -L / 2 + L * t, w = hullW(t) * B / 2, wl = w * (1 - o.flare * sm(o.bo - 0.12, 1, t)), d = D * keel(t), y = deckY(t);
    const half = [[w, y], [wl, 0], [wl * 0.98, -d * 0.4], [wl * 0.86, -d * 0.78], [wl * 0.45, -d * 0.97]];
    const ring = [];
    for (let i = 0; i < half.length; i++) ring.push([x, half[i][1], -half[i][0]]);
    ring.push([x, -d, 0]);
    for (let i = half.length - 1; i >= 0; i--) ring.push([x, half[i][1], half[i][0]]);
    P.push(ring);
  }
  const R = P[0].length, Nn = P.map((r) => r.map(() => [0, 0, 0]));
  for (let i = 0; i < P.length - 1; i++) for (let j = 0; j < R - 1; j++) {
    const a = P[i][j], b = P[i + 1][j], c = P[i][j + 1];
    const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    const l = Math.hypot(...n) || 1; n = [n[0] / l, n[1] / l, n[2] / l];
    for (const [ii, jj] of [[i, j], [i + 1, j], [i, j + 1], [i + 1, j + 1]]) { const q = Nn[ii][jj]; q[0] += n[0]; q[1] += n[1]; q[2] += n[2]; }
  }
  const base = mb.v.length / 10;
  for (let i = 0; i < P.length; i++) for (let j = 0; j < R; j++) {
    const p = P[i][j]; let n = Nn[i][j];
    const out = [0, p[1] + D * 0.3, p[2]];                       // away from the hull axis
    if (n[0] * out[0] + n[1] * out[1] + n[2] * out[2] < 0) n = [-n[0], -n[1], -n[2]];
    const l = Math.hypot(...n) || 1;
    mb.vert(p, [n[0] / l, n[1] / l, n[2] / l], o.hull, 0);
  }
  for (let i = 0; i < P.length - 1; i++) for (let j = 0; j < R - 1; j++) {
    const a = base + i * R + j, b = base + (i + 1) * R + j;
    mb.idx.push(a, b, a + 1, b, b + 1, a + 1);
  }
  // deck: one strip across the top edge of every station
  for (let i = 0; i < P.length - 1; i++) {
    const a = P[i][0], b = P[i][R - 1], c = P[i + 1][R - 1], d = P[i + 1][0];
    mb.quad(a, b, c, d, [0, 1, 0], o.deck, 3);
  }
  // transom plate
  const t0 = P[0], c0 = mb.vert([t0[5][0], (t0[0][1] - D * 0.4) / 2, 0], [-1, 0, 0], o.hull, 0);
  for (let j = 0; j < R - 1; j++) {
    const a = mb.vert(t0[j], [-1, 0, 0], o.hull, 0), b = mb.vert(t0[j + 1], [-1, 0, 0], o.hull, 0);
    mb.idx.push(c0, a, b);
  }
  return { w: (t) => hullW(t) * B / 2, deckY };
}

const WHITE = [0.62, 0.63, 0.62], GREY = [0.17, 0.18, 0.19], DARK = [0.025, 0.027, 0.03];
const LIGHT_W = [1.0, 0.93, 0.8], RED = [1.0, 0.04, 0.02], GREEN = [0.05, 1.0, 0.18];

// -- container ship, 300 m: stacks forward of the deckhouse, funnel behind it, bow rake
function buildContainer(seed, hullCol, funnelCol) {
  const L = 300, B = 45, D = 12.5, fb = 11.2, mb = MB(), rnd = rng(seed);
  const hull = addHull(mb, { L, B, D, fb, st: 0.1, sw: 0.62, bo: 0.78, p: 2.2, q: 1.7, sheerBow: 3.5, sheerSt: 1.0, flare: 0.4, hull: hullCol, deck: [0.11, 0.04, 0.032] });
  const rows = 13, rw = 2.72;
  const stackAt = (x0, x1, tierFn) => {
    for (let x = x0; x + 12.2 <= x1 + 0.01; x += 12.2) {
      const t = (x + 6.1 + L / 2) / L, wHull = hull.w(t) - 1.0, y0 = hull.deckY(t);
      for (let r = 0; r < rows; r++) {
        const z0 = -rows * rw / 2 + r * rw, zc = z0 + rw / 2;
        if (Math.abs(zc) + rw / 2 > wHull) continue;
        let n = tierFn(x, r);
        n -= (r < 2 || r > rows - 3) ? 1 : 0;
        n -= rnd() < 0.22 ? 1 : 0;
        n = Math.max(2, Math.round(n));
        mb.box(x + 0.15, x + 12.05, y0, y0 + n * 2.59, z0 + 0.08, z0 + rw - 0.08, [y0, rnd(), 0], 1);
      }
    }
  };
  stackAt(-141, -103, () => 5 + rnd() * 1.5);
  stackAt(-48, 128, (x) => 9 - 5 * sm(30, 130, x) + rnd() * 0.8);
  const y1 = fb + 0.2;
  // deckhouse tiers, bridge deck with wings, mast, funnel
  mb.box(-83, -59, y1, y1 + 24, -15.5, 15.5, WHITE, 2);
  mb.box(-78, -62, y1 + 24, y1 + 27.4, -22, 22, WHITE, 7);          // bridge, wings to the full beam
  mb.box(-76, -64, y1 + 27.4, y1 + 29.4, -10, 10, WHITE, 0);
  mb.pole([-70, y1 + 29.4, 0], [-70, y1 + 46, 0], 0.45, DARK);
  mb.box(-70.6, -69.4, y1 + 41, y1 + 41.9, -5.2, 5.2, DARK, 5);     // yard with the lights
  mb.box(-71.5, -68.5, y1 + 36, y1 + 36.6, -1.8, 1.8, [0.4, 0.4, 0.4], 5);   // radar
  mb.cyl(-93, y1, 0, 8, 10, 17, 14, funnelCol, 0, 0.9);
  mb.cyl(-93, y1 + 17, 0, 7.2, 9, 5, 14, DARK, 0, 1.0);
  mb.box(-100, -86, y1, y1 + 16, -12, 12, WHITE, 0);                // engine casing
  mb.pole([123, y1, 0], [123, y1 + 15, 0], 0.4, DARK);              // foremast
  mb.box(122.4, 123.6, y1 + 11, y1 + 11.6, -2.5, 2.5, DARK, 5);
  const top = y1 + 46;
  return {
    mesh: mb, L, B, name: 'container', speed: 11, roll: 20, rollGain: 0.6,
    stacks: [{ p: [-93, y1 + 22, 0], a: 0.2, r0: 4.5 }],
    skirt: 0.2, wakeA: 0.55, wakeLen: 19,
    lights: [
      { p: [123, y1 + 15, 0], k: 'mast', c: LIGHT_W, range: 6 * NM },
      { p: [-70, top - 3.5, 0], k: 'mast', c: LIGHT_W, range: 6 * NM },
      { p: [-70, y1 + 26.5, -22.4], k: 'port', c: RED, range: 3 * NM },
      { p: [-70, y1 + 26.5, 22.4], k: 'stbd', c: GREEN, range: 3 * NM },
      { p: [-149, y1 + 5, 0], k: 'stern', c: LIGHT_W, range: 3 * NM },
    ],
  };
}

// -- product tanker, 250 m: house and funnel aft, long flat deck of pipes, low freeboard
function buildTanker(seed, hullCol) {
  const L = 250, B = 42, D = 14, fb = 7.5, mb = MB(), rnd = rng(seed);
  addHull(mb, { L, B, D, fb, st: 0.07, sw: 0.7, bo: 0.86, p: 2.6, q: 1.5, sheerBow: 2.5, sheerSt: 0.5, flare: 0.3, hull: hullCol, deck: [0.05, 0.075, 0.06] });
  const y1 = fb + 0.2, pipe = [0.07, 0.07, 0.065];
  mb.box(-120, -96, y1, y1 + 21, -13.5, 13.5, WHITE, 2);
  mb.box(-116, -99, y1 + 21, y1 + 24.2, -16.5, 16.5, WHITE, 7);
  mb.box(-114, -101, y1 + 24.2, y1 + 26, -9, 9, WHITE, 0);
  mb.pole([-108, y1 + 26, 0], [-108, y1 + 38, 0], 0.4, DARK);
  mb.box(-108.6, -107.4, y1 + 34, y1 + 34.6, -4.5, 4.5, DARK, 5);
  mb.cyl(-118, y1 + 21, 0, 4.6, 6, 12, 12, [0.30, 0.04, 0.03], 0, 0.9);
  mb.cyl(-118, y1 + 33, 0, 4.1, 5.4, 3, 12, DARK, 0, 1.0);
  // cargo deck: catwalk, two pipe lines, manifold, hose cranes, vents
  mb.box(-92, 100, y1, y1 + 1.5, -0.7, 0.7, [0.08, 0.075, 0.06], 5);
  for (const s of [-1, 1]) mb.box(-92, 100, y1 + 0.6, y1 + 1.5, s * 6 - 0.45, s * 6 + 0.45, pipe, 5);
  for (let x = -85; x < 95; x += 24) mb.box(x, x + 0.8, y1, y1 + 1.4, -16, 16, pipe, 5);
  for (const x of [-8, 6]) { mb.pole([x, y1, 14], [x, y1 + 9, 14], 0.4, [0.35, 0.3, 0.1]); mb.pole([x, y1 + 9, 14], [x, y1 + 8, 6], 0.25, [0.35, 0.3, 0.1]); }
  for (const x of [70, 79, 88]) mb.pole([x, y1, 0], [x, y1 + 9, 0], 0.35, [0.5, 0.5, 0.48]);
  mb.box(112, 125, y1, y1 + 3.5, -9, 9, [0.1, 0.08, 0.06], 3);       // forecastle deck gear
  mb.pole([113, y1, 0], [113, y1 + 16, 0], 0.4, DARK);               // foremast
  mb.box(112.4, 113.6, y1 + 12, y1 + 12.6, -2.5, 2.5, DARK, 5);
  return {
    mesh: mb, L, B, name: 'tanker', speed: 7.2, roll: 15, rollGain: 0.8,
    stacks: [{ p: [-118, y1 + 36, 0], a: 0.3, r0: 3.2 }],
    skirt: 0.24, wakeA: 0.4, wakeLen: 14,
    lights: [
      { p: [113, y1 + 16, 0], k: 'mast', c: LIGHT_W, range: 6 * NM },
      { p: [-108, y1 + 38, 0], k: 'mast', c: LIGHT_W, range: 6 * NM },
      { p: [-107, y1 + 23, -16.6], k: 'port', c: RED, range: 3 * NM },
      { p: [-107, y1 + 23, 16.6], k: 'stbd', c: GREEN, range: 3 * NM },
      { p: [-124, y1 + 4, 0], k: 'stern', c: LIGHT_W, range: 3 * NM },
    ],
  };
}

// -- stern trawler, 32 m: high bow, wheelhouse forward, gantry and net drum aft; trawling lights
function buildTrawler(seed) {
  const L = 32, B = 8.6, D = 3.4, fb = 2.2, mb = MB();
  addHull(mb, { L, B, D, fb, st: 0.12, sw: 0.7, bo: 0.6, p: 1.9, q: 1.4, sheerBow: 1.4, sheerSt: 0.2, flare: 0.35, hull: [0.025, 0.07, 0.12], deck: [0.09, 0.075, 0.06], ts: [0, 0.03, 0.07, 0.15, 0.3, 0.45, 0.58, 0.68, 0.78, 0.88, 0.95, 1] });
  const y1 = fb + 0.2;
  mb.box(4, 12.5, y1, y1 + 3.2, -3.6, 3.6, WHITE, 2);
  mb.box(5, 11, y1 + 3.2, y1 + 5.6, -3.3, 3.3, WHITE, 7);
  mb.pole([8, y1 + 5.6, 0], [8, y1 + 12.5, 0], 0.16, DARK);
  mb.box(7.7, 8.3, y1 + 8, y1 + 8.3, -1.4, 1.4, DARK, 5);
  mb.box(0.5, 3.2, y1, y1 + 4.4, -1.1, 1.1, [0.35, 0.05, 0.04], 0);     // exhaust casing
  mb.cyl(1.8, y1 + 4.4, 0, 0.55, 0.55, 1.4, 8, DARK, 0, 1);
  for (const s of [-1, 1]) { mb.pole([-13.2, y1, s * 3.1], [-13.2, y1 + 6.4, s * 2.0], 0.22, [0.55, 0.12, 0.05]); }
  mb.pole([-13.2, y1 + 6.4, -2.0], [-13.2, y1 + 6.4, 2.0], 0.22, [0.55, 0.12, 0.05]);
  mb.box(-8, -4.5, y1, y1 + 1.6, -3, 3, [0.3, 0.3, 0.28], 5);           // net drum
  mb.box(-3.5, -2.2, y1, y1 + 2.6, -2.2, 2.2, DARK, 5);
  return {
    mesh: mb, L, B, name: 'trawler', speed: 2.0, roll: 7, rollGain: 1.6,
    stacks: [{ p: [1.8, y1 + 5.8, 0], a: 0.3, r0: 0.9 }],
    skirt: 0.25, wakeA: 0.45, wakeLen: 18,
    lights: [
      { p: [8, y1 + 12.5, 0], k: 'all', c: GREEN, range: 2 * NM },
      { p: [8, y1 + 11.2, 0], k: 'all', c: LIGHT_W, range: 2 * NM },
      { p: [9, y1 + 8, 0], k: 'mast', c: LIGHT_W, range: 4 * NM },
      { p: [6, y1 + 4, -3.7], k: 'port', c: RED, range: 2 * NM },
      { p: [6, y1 + 4, 3.7], k: 'stbd', c: GREEN, range: 2 * NM },
      { p: [-15.6, y1 + 3.2, 0], k: 'stern', c: LIGHT_W, range: 2 * NM },
      // working floodlights over the stern deck: broad, warm white
      { p: [-9, y1 + 4.6, -2.4], k: 'all', c: [1, 0.95, 0.85], range: 2.6 * NM, flood: 1 },
      { p: [-9, y1 + 4.6, 2.4], k: 'all', c: [1, 0.95, 0.85], range: 2.6 * NM, flood: 1 },
      { p: [-13.2, y1 + 6.6, 0], k: 'all', c: [1, 0.95, 0.85], range: 2.6 * NM, flood: 1 },
    ],
  };
}

// -- sloop, 14 m, heeled on a close reach (main and genoa on the leeward side, set at build time)
function buildYacht(lee) {
  const L = 14, B = 4.2, D = 1.9, fb = 0.9, mb = MB();
  addHull(mb, { L, B, D, fb, st: 0.1, sw: 0.5, bo: 0.55, p: 1.6, q: 1.2, sheerBow: 0.35, sheerSt: 0.1, flare: 0.3, hull: [0.55, 0.56, 0.55], deck: [0.45, 0.42, 0.36], ts: [0, 0.04, 0.1, 0.2, 0.35, 0.5, 0.62, 0.74, 0.85, 0.94, 1] });
  mb.box(-2.5, 2.2, fb, fb + 0.7, -1.2, 1.2, [0.55, 0.55, 0.52], 0);   // coachroof
  mb.pole([1.0, fb, 0], [1.0, 16.4, 0], 0.09, [0.5, 0.5, 0.52]);
  mb.pole([-3.2, 1.4, 0], [1.0, 1.4, 0], 0.07, [0.5, 0.5, 0.52]);      // boom
  const s = lee;                                                     // +1: sails out to starboard
  const nrm = [0, 0.3, s], nl = Math.hypot(...nrm);
  const n = [nrm[0] / nl, nrm[1] / nl, nrm[2] / nl];
  mb.sail([1.0, 1.6, 0], [1.0, 16.0, 0], [-3.2 * 0.88, 1.5, s * 1.5], n, 0.5, [0.85, 0.85, 0.82]);
  mb.sail([6.2, 1.1, 0], [1.2, 14.5, 0], [-0.6, 1.9, s * 2.4], n, 0.45, [0.88, 0.88, 0.85]);
  return {
    mesh: mb, L, B, name: 'yacht', speed: 3.2, roll: 5, rollGain: 1.0, sailing: true,
    stacks: [], skirt: 0.12, wakeA: 0.35, wakeLen: 8,
    lights: [
      { p: [1.0, 17.0, 0], k: 'stbd', c: GREEN, range: 2 * NM },
      { p: [1.0, 17.0, 0], k: 'port', c: RED, range: 2 * NM },
      { p: [1.0, 17.0, 0], k: 'stern', c: LIGHT_W, range: 2 * NM },
    ],
  };
}

// ------------------------------------------------------------------ the module
export async function makeTraffic(device, R) {
  const none = { update() {}, drawHulls() {}, drawFx() {}, vessels: [], disabled: true };
  try { return await build(device, R); } catch (e) { console.error('[traffic] disabled:', e); return none; }
}

async function build(device, R) {
  const GU = GPUBufferUsage;
  const mod = async (code, label) => {
    const m = device.createShaderModule({ code, label });
    const info = await m.getCompilationInfo();
    let bad = false;
    for (const x of info.messages) if (x.type === 'error') { bad = true; console.error(`[${label}] ${x.lineNum}:${x.linePos} ${x.message}\n    ${code.split('\n')[x.lineNum - 1]}`); }
    if (bad) throw new Error('shader ' + label);
    return m;
  };
  const meshMod = await mod(TRAFFIC_MESH, 'traffic mesh');
  const spriteMod = await mod(TRAFFIC_SPRITE, 'traffic sprite');
  const depthFmt = 'depth32float';
  const meshPipe = await device.createRenderPipelineAsync({
    label: 'traffic mesh', layout: 'auto',
    vertex: { module: meshMod, entryPoint: 'vs', buffers: [{ arrayStride: 40, attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' },
      { shaderLocation: 2, offset: 24, format: 'float32x3' }, { shaderLocation: 3, offset: 36, format: 'float32' }] }] },
    fragment: { module: meshMod, entryPoint: 'fs', targets: [{ format: R.HDR }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: depthFmt, depthWriteEnabled: true, depthCompare: 'greater' },
    multisample: { count: R.MSAA },
  });
  const blend = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } };
  const spritePipe = await device.createRenderPipelineAsync({
    label: 'traffic sprite', layout: 'auto',
    vertex: { module: spriteMod, entryPoint: 'vs', buffers: [{ arrayStride: 64, stepMode: 'instance', attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x4' }, { shaderLocation: 1, offset: 16, format: 'float32x4' },
      { shaderLocation: 2, offset: 32, format: 'float32x4' }, { shaderLocation: 3, offset: 48, format: 'float32x4' }] }] },
    fragment: { module: spriteMod, entryPoint: 'fs', targets: [{ format: R.HDR, blend }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: depthFmt, depthWriteEnabled: false, depthCompare: 'greater-equal' },
    multisample: { count: R.MSAA },
  });
  const common = (i) => [
    { binding: 0, resource: { buffer: R.frameUBO } }, { binding: 1, resource: R.transView }, { binding: 2, resource: R.skyView },
    { binding: 3, resource: R.samp }, { binding: 4, resource: R.envView }, { binding: 5, resource: { buffer: R.sunVisBuf } }, ...i];
  const spriteBG = device.createBindGroup({ layout: spritePipe.getBindGroupLayout(0), entries: common([]) });
  const instBuf = device.createBuffer({ size: MAX_INST * 64, usage: GU.VERTEX | GU.COPY_DST, label: 'traffic inst' });
  const inst = new Float32Array(MAX_INST * 16);
  let nInst = 0;

  const upload = (b) => {
    const vb = device.createBuffer({ size: Math.ceil(b.v.length * 4 / 4) * 4, usage: GU.VERTEX | GU.COPY_DST, label: 'traffic vb' });
    device.queue.writeBuffer(vb, 0, new Float32Array(b.v));
    const ib = device.createBuffer({ size: Math.ceil(b.idx.length * 4 / 4) * 4, usage: GU.INDEX | GU.COPY_DST, label: 'traffic ib' });
    device.queue.writeBuffer(ib, 0, new Uint32Array(b.idx));
    return { vb, ib, count: b.idx.length };
  };

  // ---- the fleet: spec (geometry + dynamics) and initial placement relative to our ship
  const r = rng(20261216);
  const specs = {
    cont1: buildContainer(11, [0.012, 0.022, 0.05], [0.03, 0.06, 0.2]),
    cont2: buildContainer(23, [0.20, 0.025, 0.02], [0.03, 0.03, 0.04]),
    tank: buildTanker(5, [0.17, 0.028, 0.025]),
    trawl: buildTrawler(3),
    yachtP: buildYacht(-1),
  };
  for (const s of Object.values(specs)) s.gpu = upload(s.mesh);
  // a = bearing off our bow (+ starboard), d = km, c = course relative to our heading (deg)
  const plan = [
    // all inside the ~10 km daytime haze so they are actually seen (5-9 km)
    { id: 'cont1', spec: 'cont1', a: 34, d: 7.6, c: 112, spd: 11.2, seed: 1 },
    { id: 'tank', spec: 'tank', a: -52, d: 8.6, c: -158, spd: 7.0, seed: 2 },
    { id: 'trawl', spec: 'trawl', a: 74, d: 5.4, c: 20, spd: 2.1, seed: 3 },
    { id: 'yacht', spec: 'yachtP', a: -24, d: 4.3, c: 0, spd: 3.1, seed: 4 },
    { id: 'cont2', spec: 'cont2', a: 8, d: 6.8, c: 172, spd: 9.8, seed: 5 },
  ];
  const vessels = plan.map((p) => {
    const sp = specs[p.spec];
    const ubo = device.createBuffer({ size: 96, usage: GU.UNIFORM | GU.COPY_DST, label: 'traffic ubo ' + p.id });
    const bg = device.createBindGroup({ layout: meshPipe.getBindGroupLayout(0), entries: common([{ binding: 6, resource: { buffer: ubo } }]) });
    return { ...p, sp, ubo, bg, u: new Float32Array(24), x: 0, z: 0, hdg: 0, vis: false, init: false, heave: 0, pitch: 0, roll: 0,
      ph: [r() * 6.28, r() * 6.28, r() * 6.28, r() * 6.28], side: p.id === 'yacht' ? 1 : (r() < 0.5 ? 1 : -1), dist: 0, hidden: false };
  });
  const sprite = (a, b, c, d) => {
    if (nInst >= MAX_INST) return;
    inst.set(a, nInst * 16); inst.set(b, nInst * 16 + 4); inst.set(c, nInst * 16 + 8); inst.set(d, nInst * 16 + 12); nInst++;
  };

  function place(v, ship, az, dkm, crs) {
    const fx = Math.cos(ship.heading), fz = -Math.sin(ship.heading), px = Math.sin(ship.heading), pz = Math.cos(ship.heading);
    const d = dkm * 1000;
    // open water with a clear sight line from us: swing the bearing 10 deg at a time away from islands that would hide it
    const clear = (x, z) => { for (let k = 1; k <= 64; k++) { const f = k / 64; if (landHeight(ship.x + (x - ship.x) * f, ship.z + (z - ship.z) * f) > -2) return false; } return true; };
    for (let k = 0; k < 36; k++) {
      const a = (az + (k % 2 ? 1 : -1) * Math.ceil(k / 2) * 10) * D2R;
      v.x = ship.x + (fx * Math.cos(a) + px * Math.sin(a)) * d;
      v.z = ship.z + (fz * Math.cos(a) + pz * Math.sin(a)) * d;
      if (clear(v.x, v.z)) break;
    }
    v.hdg = ship.heading - crs * D2R;
    v.init = true;
  }
  // a vessel that has gone over the horizon comes back from ahead of us on a course that passes 4-9 km off
  function respawn(v, ship) {
    const az = (r() - 0.5) * 220, d = 11 + r() * 1.5;   // just beyond the haze: it fades in as it closes
    place(v, ship, az, d, 0);
    const toShip = yawOf(ship.x - v.x, ship.z - v.z), cpa = (4.5 + r() * 4.5) * 1000;
    v.hdg = toShip + (r() < 0.5 ? 1 : -1) * Math.asin(Math.min(0.9, cpa / (d * 1000)));
    if (!v.sp.sailing) v.side = r() < 0.5 ? 1 : -1;
  }

  const motion = (v, t, env) => {
    const L = v.sp.L, sinks = { h: 0, p: 0, rr: 0 };
    const U = env.wind;
    const comps = [
      { a: 0.4 * 0.0214 * U * U, T: Math.max(3.5, 0.8 * U), dir: env.windDir },
      { a: 0.4 * env.swellHs, T: 12, dir: env.swellDir },
    ];
    for (const c of comps) {
      if (c.a < 0.01) continue;
      const lam = 1.56 * c.T * c.T, eff = lam / (lam + 0.9 * L), w = 2 * Math.PI / c.T;
      const mu = wrapPi(c.dir - v.hdg);                              // 0: waves travel the way we steer
      const we = Math.max(0.25 * w, w * (1 - v.spd * Math.cos(mu) / (1.56 * c.T)));
      const ph = we * t + v.ph[0] * 2.1 + c.T;
      const slope = 2 * Math.PI * c.a / lam * eff;
      sinks.h += c.a * eff * Math.sin(ph);
      sinks.p += -slope * Math.cos(mu) * Math.cos(ph) * 1.2;
      sinks.rr += slope * Math.sin(mu) * Math.sin(ph + 0.8) * v.sp.rollGain * 1.5;
    }
    const wob = v.sp.rollGain * 0.0045 * Math.hypot(0.0214 * U * U, env.swellHs) * Math.sin(2 * Math.PI * t / v.sp.roll + v.ph[1]);
    let heel = 0;
    if (v.sp.sailing) heel = -0.2 * v.side;                          // heeled to leeward under sail
    return { h: sinks.h, p: Math.max(-0.07, Math.min(0.07, sinks.p)), rr: Math.max(-0.2, Math.min(0.2, sinks.rr + wob)) + heel };
  };

  const toWorld = (v, m, p) => [v.px + m[0] * p[0] + m[3] * p[1] + m[6] * p[2], v.py + m[1] * p[0] + m[4] * p[1] + m[7] * p[2], v.pz + m[2] * p[0] + m[5] * p[1] + m[8] * p[2]];

  function update(t, dt, ship, cam, env) {
    nInst = 0;
    dt = Math.min(Math.max(dt || 0, 0), 0.1);
    const nk = env.nk, lightsOn = Math.max(sm(0.04, 0.5, nk), env.storm > 0.55 ? 0.7 : 0);
    const wx = Math.cos(env.windDir), wz = Math.sin(env.windDir);
    const wind = env.wind;
    const camFx = cam.fx, camFz = cam.fz;
    for (const v of vessels) {
      if (!v.init) place(v, ship, v.a, v.d, v.c);
      const sp = v.sp;
      // hidden in weather it would not sail in
      v.hidden = (sp.name === 'yacht' && wind > 15) || (sp.name === 'trawler' && wind > 23);
      // course: the yacht holds a close reach to the wind, the others keep their heading
      if (sp.sailing) {
        const from = yawOf(-wx, -wz), want = from + v.side * 70 * D2R;
        v.hdg += wrapPi(want - v.hdg) * Math.min(1, dt * 0.05);
        v.spd = Math.min(4.4, 0.9 + 0.26 * wind);
      } else v.spd = v.spd0 || (v.spd0 = plan.find((q) => q.id === v.id).spd);
      let dx = v.x - ship.x, dz = v.z - ship.z, d = Math.hypot(dx, dz);
      if (d < 3300) {                                                 // keep clear of our ship
        const away = yawOf(dx, dz), df = wrapPi(away - v.hdg);
        v.hdg += Math.sign(df) * Math.min(Math.abs(df), 0.04 * dt);
      }
      let hd = v.hdg;
      if (sp.name === 'trawler') hd += 0.1 * Math.sin(t * 0.04 + v.ph[2]);  // working back and forth
      v.yaw = hd;
      v.x += Math.cos(hd) * v.spd * dt; v.z -= Math.sin(hd) * v.spd * dt;
      dx = v.x - ship.x; dz = v.z - ship.z; d = Math.hypot(dx, dz);
      if (d > 14000) respawn(v, ship);   // gone into the haze: bring it back
      v.dist = d;
      // behind us: nothing to draw
      const vis = (dx * camFx + dz * camFz) / (d || 1) > -0.15 || d < 1500;
      v.vis = !v.hidden && vis && d < 28000;
      const mo = motion(v, t, env);
      v.heave += (mo.h - v.heave) * Math.min(1, dt * 3); v.pitch += (mo.p - v.pitch) * Math.min(1, dt * 3); v.roll += (mo.rr - v.roll) * Math.min(1, dt * 3);
      if (!v.vis) continue;
      // pose
      const fx = Math.cos(hd), fz = -Math.sin(hd), px = Math.sin(hd), pz = Math.cos(hd);
      const cp = Math.cos(v.pitch), sp_ = Math.sin(v.pitch), cr = Math.cos(v.roll), sr = Math.sin(v.roll);
      const x1 = [fx * cp, sp_, fz * cp], y1 = [-fx * sp_, cp, -fz * sp_], z1 = [px, 0, pz];
      const m = [x1[0], x1[1], x1[2], y1[0] * cr + z1[0] * sr, y1[1] * cr + z1[1] * sr, y1[2] * cr + z1[2] * sr, z1[0] * cr - y1[0] * sr, z1[1] * cr - y1[1] * sr, z1[2] * cr - y1[2] * sr];
      // the horizon hides the hull first: drop from earth curvature seen from the camera
      const dc = Math.hypot(v.x - cam.x, v.z - cam.z), drop = dc * dc / (2 * R_EFF);
      v.px = v.x; v.pz = v.z; v.py = v.heave - drop;
      const u = v.u;
      u.set([m[0], m[1], m[2], 0, m[3], m[4], m[5], 0, m[6], m[7], m[8], 0, v.px, v.py, v.pz, 1, v.seed * 3.7, env.mist, nk, 0, 0, 0, 0, 0]);
      device.queue.writeBuffer(v.ubo, 0, u, 0, 20);

      // ---- sea sprites: skirt and wake on the surface
      const hs = Math.hypot(0.0214 * wind * wind, env.swellHs), wy = 0.18 + 0.22 * hs;
      const yaw = hd, L = sp.L, B = sp.B;
      const mist = env.mist;
      if (v.spd > 0.3) {
        sprite([v.x, wy, v.z, L * 0.54], [0.8, 0.82, 0.84, sp.skirt], [3, yaw, B * 0.62, v.seed * 1.7], [sp.skirt, 0, mist, 0]);
        let e = L * 0.5, seg = 0.45 * L, wLen = sp.wakeLen * L, tot = 0;
        for (let i = 0; i < 11; i++) {
          const s0 = e, s1 = e + seg, mid = (s0 + s1) / 2;
          const a0 = sp.wakeA * Math.exp(-(s0 - L * 0.5) / (wLen * 0.28)), a1 = sp.wakeA * Math.exp(-(s1 - L * 0.5) / (wLen * 0.28));
          const wdt = B * 0.5 * (0.75 + 0.55 * Math.sqrt(mid / L));
          sprite([v.x - fx * mid, wy, v.z - fz * mid, (s1 - s0) * 0.5 * 1.04], [0.75, 0.78, 0.8, a0], [2, yaw, wdt, v.seed * 2.3 + i * 0.7], [a1, 0, mist, 0]);
          e = s1; seg *= 1.25;
        }
      }
      // ---- funnel smoke: puffs released at the stack, carried by the wind, relative to the moving ship
      for (const s of sp.stacks) {
        const rp = toWorld(v, m, s.p);
        const gust = 1 + 0.15 * Math.sin(t * 0.37 + v.ph[3]);
        for (let k = 0; k < 18; k++) {
          const tau = 2.5 + k * 4.2 + k * k * 0.12;
          const ux = wx * wind * 1.25 * gust - Math.cos(hd) * v.spd, uz = wz * wind * 1.25 * gust + Math.sin(hd) * v.spd;
          const rise = 5 * (1 - Math.exp(-tau / 3)) + 0.32 * tau;
          const mer = Math.sin(tau * 0.31 + v.ph[1]) * 0.06 * tau;
          const sx = rp[0] + ux * tau - uz * mer / (Math.hypot(ux, uz) || 1);
          const sz = rp[2] + uz * tau + ux * mer / (Math.hypot(ux, uz) || 1);
          const trav = Math.hypot(ux, uz) * tau;
          const rad = s.r0 + 0.075 * trav + 1.5 * (1 - Math.exp(-tau / 6));
          const al = s.a * Math.exp(-tau / 36) * Math.min(1, tau / 2.5);
          sprite([sx, rp[1] + rise - drop, sz, rad], [0.1, 0.095, 0.09, al], [1, 0, 0, v.seed * 5.1 + k * 0.93], [0, 0, mist, 0]);
        }
      }
      // ---- navigation lights (COLREGs sectors from where the camera is)
      if (lightsOn > 0.02) {
        const cdx = cam.x - v.x, cdz = cam.z - v.z;
        const beta = Math.atan2(cdx * px + cdz * pz, cdx * fx + cdz * fz);       // + starboard side
        const LIM = 112.5 * D2R, ab = Math.abs(beta);
        const vis2 = {
          mast: sm(LIM + 0.04, LIM - 0.04, ab), all: 1, stern: sm(LIM - 0.04, LIM + 0.04, ab),
          stbd: sm(-0.02, 0.02, beta) * sm(LIM + 0.04, LIM - 0.04, beta), port: sm(-0.02, 0.02, -beta) * sm(LIM + 0.04, LIM - 0.04, -beta),
        };
        // yacht tricolour (all three share one spot): flicker-free hand-over between the sectors
        sp.lights.forEach((l, i) => {
          const w = vis2[l.k];
          if (w < 0.01) return;
          const p = toWorld(v, m, l.p);
          const dd = Math.hypot(p[0] - cam.x, p[1] - cam.y, p[2] - cam.z);
          const thr = env.lightThr || 1.6;
          let I = thr * Math.pow(l.range / dd, 2) * w * lightsOn * (0.94 + 0.06 * Math.sin(t * 7 + i * 2.3 + v.seed));
          I = Math.min(I, l.flood ? 30 : 22);
          if (I < 0.003) return;
          sprite([p[0], p[1] - drop, p[2], 0.4], [l.c[0] * I, l.c[1] * I, l.c[2] * I, 0], [0, 0, 0, 0], [0, 0, 0, 0]);
        });
      }
    }
  }

  function drawHulls(rp) {
    let first = true;
    for (const v of vessels) {
      if (!v.vis) continue;
      if (first) { rp.setPipeline(meshPipe); first = false; }
      rp.setBindGroup(0, v.bg);
      rp.setVertexBuffer(0, v.sp.gpu.vb);
      rp.setIndexBuffer(v.sp.gpu.ib, 'uint32');
      rp.drawIndexed(v.sp.gpu.count);
    }
  }
  let uploaded = 0;
  function drawFx(rp) {
    if (!nInst) return;
    device.queue.writeBuffer(instBuf, 0, inst, 0, nInst * 16);
    rp.setPipeline(spritePipe);
    rp.setBindGroup(0, spriteBG);
    rp.setVertexBuffer(0, instBuf);
    rp.draw(6, nInst);
  }
  const api = { update, drawHulls, drawFx, vessels, info: () => vessels.map((v) => ({ id: v.id, km: +(v.dist / 1000).toFixed(1), vis: v.vis, hidden: v.hidden })) };
  if (typeof window !== 'undefined') window.TRAFFIC = api;
  return api;
}
