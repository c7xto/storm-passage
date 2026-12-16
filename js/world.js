// The world around the ship: islands (terrain meshes + a land height map the ocean reads
// for shallow water and surf).
// Everything is generated from fixed seeds, so the world is the same on every visit.

import { LIGHT, lighthouseGeom } from './lighthouse.js';   // [swarm:coast]

// ---- noise ----
function hash2(i, j, s) {
  const h = Math.sin(i * 127.1 + j * 311.7 + s * 74.7) * 43758.5453;
  return h - Math.floor(h);
}
function vnoise(x, z, s) {
  const i = Math.floor(x), j = Math.floor(z), fx = x - i, fz = z - j;
  const u = fx * fx * (3 - 2 * fx), v = fz * fz * (3 - 2 * fz);
  const a = hash2(i, j, s), b = hash2(i + 1, j, s), c = hash2(i, j + 1, s), d = hash2(i + 1, j + 1, s);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
function fbm(x, z, s, oct = 5) {
  let a = 0, w = 0.5, f = 1, n = 0;
  for (let o = 0; o < oct; o++) { a += w * vnoise(x * f, z * f, s + o * 17); n += w; w *= 0.5; f *= 2.03; }
  return a / n;
}
function ridged(x, z, s, oct = 5) {
  let a = 0, w = 0.5, f = 1, n = 0;
  for (let o = 0; o < oct; o++) { const v = 1 - Math.abs(vnoise(x * f, z * f, s + o * 31) * 2 - 1); a += w * v * v; n += w; w *= 0.5; f *= 2.1; }
  return a / n;
}

// ---- islands ----
// x, z: centre (m); r: mean shore radius (m); h: peak height (m); cliff: 0 gentle .. 1 sheer
export const ISLANDS = [
  { x: -2350, z: -700, r: 1450, h: 240, cliff: 0.75, seed: 3 },    // the two walls of the passage
  { x: 2450, z: -1000, r: 1500, h: 270, cliff: 0.8, seed: 7 },
  { x: 350, z: -3300, r: 260, h: 38, cliff: 0.35, seed: 11, light: true },   // small islet at the end of the passage, with the lighthouse
  { x: -900, z: 1900, r: 380, h: 55, cliff: 0.2, seed: 19 },       // low wooded island astern
  { x: -6500, z: -7200, r: 2600, h: 520, cliff: 0.5, seed: 23 },   // distant high islands
  { x: 7600, z: -4800, r: 1900, h: 380, cliff: 0.6, seed: 29 },
  { x: 3800, z: 6500, r: 1300, h: 160, cliff: 0.3, seed: 31 },
  // skerries: bare rock outcrops just off the passage walls (cliff 0.7 = steep sides)
  { x: -1030, z: -60, r: 62, h: 9, cliff: 0.7, seed: 41 },
  { x: -1150, z: -520, r: 52, h: 7, cliff: 0.7, seed: 43 },
  { x: -985, z: -1240, r: 85, h: 12, cliff: 0.7, seed: 47 },
  { x: 1130, z: 140, r: 58, h: 8, cliff: 0.7, seed: 53 },
  { x: 1250, z: -640, r: 78, h: 11, cliff: 0.7, seed: 59 },
  { x: 1330, z: -1480, r: 66, h: 8, cliff: 0.7, seed: 61 },
  { x: -420, z: -2650, r: 48, h: 6, cliff: 0.8, seed: 67 },        // stacks near the lighthouse islet
  { x: 90, z: -3560, r: 54, h: 8, cliff: 0.8, seed: 71 },
  { x: 700, z: -3150, r: 44, h: 5, cliff: 0.8, seed: 73 },
];
const SEA_FLOOR = -60;

function shoreRadius(isl, ang) {
  // the coastline wanders with angle: bays and headlands
  const c = Math.cos(ang), s = Math.sin(ang);
  return isl.r * (0.72 + 0.56 * fbm(c * 1.6 + isl.seed, s * 1.6, isl.seed, 4));
}
function islandH(isl, x, z) {
  const dx = x - isl.x, dz = z - isl.z, d = Math.hypot(dx, dz);
  if (d > isl.r * 2.2) return SEA_FLOOR;
  const ang = Math.atan2(dz, dx);
  const rr = shoreRadius(isl, ang);
  const t = d / rr;
  if (t >= 1) return Math.max(SEA_FLOOR, -5 - (t - 1) * rr * 0.09);
  // steeper coast where the island is cliffy (varies around the island)
  const cl = isl.cliff * (0.5 + fbm(Math.cos(ang) * 2.3, Math.sin(ang) * 2.3 + isl.seed, isl.seed + 5, 3));
  const p = 1.6 + 7 * cl;
  const s = 1 - t;
  const shape = 1 - Math.pow(1 - s, p);
  const k = 1 / isl.r;
  const relief = 0.55 + 0.75 * fbm(x * k * 1.4, z * k * 1.4, isl.seed + 2) + 0.35 * (ridged(x * k * 3, z * k * 3, isl.seed + 9) - 0.5);
  return isl.h * shape * relief * Math.min(1, s * 6 + 0.2) - 5 + 5 * Math.min(1, s * 40);
}
export function landHeight(x, z) {
  let h = SEA_FLOOR;
  for (const isl of ISLANDS) h = Math.max(h, islandH(isl, x, z));
  return h;
}

// Terrain mesh for one island, same 13-float vertex layout as the other meshes.
export function islandMesh(isl, res = 220) {
  if (isl.r < 150) res = Math.min(res, 56);   // [swarm:coast] skerries need few vertices
  const ext = isl.r * 1.75, x0 = isl.x - ext, z0 = isl.z - ext, step = (2 * ext) / res;
  const W = res + 1, H = new Float32Array(W * W);
  for (let j = 0; j < W; j++) for (let i = 0; i < W; i++) H[j * W + i] = islandH(isl, x0 + i * step, z0 + j * step);
  const V = new Float32Array(W * W * 13);
  for (let j = 0; j < W; j++) {
    for (let i = 0; i < W; i++) {
      const k = j * W + i;
      const hl = H[j * W + Math.max(0, i - 1)], hr = H[j * W + Math.min(res, i + 1)];
      const hd = H[Math.max(0, j - 1) * W + i], hu = H[Math.min(res, j + 1) * W + i];
      let nx = hl - hr, ny = 2 * step, nz = hd - hu;
      const l = Math.hypot(nx, ny, nz); nx /= l; ny /= l; nz /= l;
      // colour.b = 1: bare, windswept ground (grass and rock, no forest) on the small islets and skerries
      const clr = isl.r < 300 ? 1 : 0;
      V.set([x0 + i * step, H[k], z0 + j * step, nx, ny, nz, 0.5, 0.5, clr, 0.92, 0, 0, 0], k * 13);
    }
  }
  // skip quads that are entirely on the sea floor far out
  const I = [];
  for (let j = 0; j < res; j++) {
    for (let i = 0; i < res; i++) {
      const a = j * W + i, b = a + 1, c = a + W, d = c + 1;
      if (Math.max(H[a], H[b], H[c], H[d]) < -25) continue;
      I.push(a, c, b, b, c, d);
    }
  }
  if (isl.light) {   // [swarm:coast] lighthouse tower + keeper's house merged into this mesh
    const g = lighthouseGeom((x, z) => islandH(isl, x, z)), n0 = V.length / 13;
    const V2 = new Float32Array(V.length + g.V.length); V2.set(V); V2.set(g.V, V.length);
    return { verts: V2, idx: Uint32Array.from([...I, ...g.I.map((v) => v + n0)]), bounds: { min: [x0, SEA_FLOOR, z0], max: [x0 + 2 * ext, isl.h * 1.6 + 40, z0 + 2 * ext] } };
  }
  return { verts: V, idx: new Uint32Array(I), bounds: { min: [x0, SEA_FLOOR, z0], max: [x0 + 2 * ext, isl.h * 1.6, z0 + 2 * ext] } };
}
// [swarm:coast] world position of the lighthouse lamp
export function lampPos() {
  const isl = ISLANDS.find((i) => i.light);
  return [LIGHT.x, islandH(isl, LIGHT.x, LIGHT.z) - 2.0 + LIGHT.lampH, LIGHT.z];
}

// Land height map for the ocean shader: LAND_RES² texels covering LAND_SIZE metres around (0, 0).
export const LAND_SIZE = 24000, LAND_RES = 2048;
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
function toHalf(v) {
  f32[0] = v; const x = u32[0];
  const sign = (x >>> 16) & 0x8000, e = ((x >>> 23) & 0xff) - 112, m = x & 0x7fffff;
  if (e <= 0) return sign;
  if (e >= 31) return sign | 0x7bff;
  return sign | (e << 10) | (m >>> 13);
}
export function landHeightMap() {
  const out = new Uint16Array(LAND_RES * LAND_RES), step = LAND_SIZE / LAND_RES;
  for (let j = 0; j < LAND_RES; j++) {
    const z = -LAND_SIZE / 2 + (j + 0.5) * step;
    for (let i = 0; i < LAND_RES; i++) {
      const x = -LAND_SIZE / 2 + (i + 0.5) * step;
      let h = SEA_FLOOR;
      for (const isl of ISLANDS) {
        if (Math.abs(x - isl.x) > isl.r * 2.2 || Math.abs(z - isl.z) > isl.r * 2.2) continue;
        h = Math.max(h, islandH(isl, x, z));
      }
      out[j * LAND_RES + i] = toHalf(h);
    }
  }
  return out;
}

// ---- trees ----
// One record per tree: x, ground y, z, type + random (type 0 broadleaf, 1 conifer, 2 palm; fraction = per-tree random).
// Placed on a jittered grid where the island shader paints forest: gentle enough slopes, above the beach,
// below the bare tops, with clearings from low-frequency noise.
export function treeSites() {
  const out = [];
  ISLANDS.forEach((isl, k) => {
    if (isl.r < 300) return;   // [swarm:coast] islets and skerries are bare rock and grass
    const sp = isl.r > 2000 ? 15 : isl.r > 1700 ? 13 : 10;
    const R = isl.r * 1.3;
    for (let z = isl.z - R; z < isl.z + R; z += sp) {
      for (let x = isl.x - R; x < isl.x + R; x += sp) {
        const jx = x + (hash2(x, z, 1 + k) - 0.5) * sp * 0.9, jz = z + (hash2(x, z, 2 + k) - 0.5) * sp * 0.9;
        const y = islandH(isl, jx, jz);
        if (y < 3.5 || y > 250) continue;
        if (isl.light && Math.hypot(jx - LIGHT.x, jz - LIGHT.z) < 36) continue;   // [swarm:coast] clearing round the lighthouse
        const r = hash2(jx, jz, 9);
        const dens = fbm(jx * 0.004, jz * 0.004, 41 + k, 3);                   // forest patches and clearings
        if (dens < 0.36 + 0.25 * Math.max(0, (y - 150) / 100) || r > 0.8 + dens) continue;
        const gx = islandH(isl, jx + 3, jz) - islandH(isl, jx - 3, jz), gz = islandH(isl, jx, jz + 3) - islandH(isl, jx, jz - 3);
        if (6 / Math.hypot(gx, 6, gz) < 0.74) continue;
        let type = r < 0.2 ? 1 : 0;
        if (y > 150 && r < 0.6) type = 1;
        if (y < 16 && hash2(jx, jz, 13) < 0.75) type = hash2(jx, jz, 14) < 0.55 ? 1 : 0;   // [swarm:coast] no palms on a North Atlantic coast: Scots pine and birch
        out.push(jx, y - 0.5, jz, type + hash2(jx, jz, 17) * 0.999);
      }
    }
  });
  return new Float32Array(out);
}
