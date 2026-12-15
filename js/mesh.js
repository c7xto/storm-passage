// Opaque meshes (ship, cliffs) for the WebGPU ocean renderer.
// Geometry is flattened on the CPU into one interleaved buffer per object:
// position(3) normal(3) linear albedo(3) roughness metalness(2) uv(2) = 13 floats.
import { FRAME_WGSL, ATMO_CORE_WGSL, ENV_MIPS } from './wgsl/common.js';
import { SKY_RENDER_FUNCS } from './wgsl/sky.js';

export const STRIDE = 13;

export const MESH_WGSL = FRAME_WGSL + ATMO_CORE_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var transLUT: texture_2d<f32>;
@group(0) @binding(2) var skyLUT: texture_2d<f32>;
@group(0) @binding(3) var sampC: sampler;
@group(0) @binding(4) var envCube: texture_cube<f32>;
@group(0) @binding(5) var<storage, read> sunVis: array<f32, 4>;
@group(0) @binding(6) var shadowTex: texture_depth_2d;
@group(0) @binding(7) var shadowSamp: sampler_comparison;
struct Mesh {
  model: mat4x4f,     // camera-relative model matrix
  rot: mat4x4f,       // model rotation (+ scale) only
  shadowVP: mat4x4f,  // light view-projection applied to rot * position
  p: vec4f,           // use shadow, rock detail, flash, mist
  q: vec4f,           // flash position (camera relative) xyz, flash radius
  r: vec4f,           // has textures, recolour, recolour deck height (model units), -
  s: vec4f,           // vertex animation: kind (1 swim sideways, 2 swim up-down, 3 flap), phase, amplitude, length
};
@group(0) @binding(8) var<uniform> M: Mesh;
@group(0) @binding(9) var texBase: texture_2d<f32>;
@group(0) @binding(10) var texMR: texture_2d<f32>;
@group(0) @binding(11) var texNrm: texture_2d<f32>;
@group(0) @binding(12) var sampT: sampler;
` + SKY_RENDER_FUNCS + /* wgsl */ `
const ENV_MAXMIP: f32 = ${ENV_MIPS - 1}.0;

struct VO {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) n: vec3f,
  @location(2) col: vec3f,
  @location(3) rm: vec2f,
  @location(4) ls: vec4f,
  @location(5) lp: vec3f,
  @location(6) uv: vec2f,
};

// body flex for swimming animals (head at +x) and wing beats for birds (wings along z)
fn animate(pos: vec3f) -> vec3f {
  var p = pos;
  let L = max(M.s.w, 1e-3);
  if (M.s.x > 0.5 && M.s.x < 2.5) {
    let u = clamp(0.5 - p.x / L, 0.0, 1.0);          // 0 at the head, 1 at the tail
    let b = sin(M.s.y - u * 5.5) * M.s.z * L * (0.15 + u * u);
    if (M.s.x < 1.5) { p.z += b; } else { p.y += b; }
  } else if (M.s.x > 2.5) {
    let s = clamp(abs(p.z) / (0.5 * L), 0.0, 1.0);
    p.y += sin(M.s.y) * M.s.z * 0.5 * L * s * s;
  }
  return p;
}
@vertex fn vs(@location(0) pos: vec3f, @location(1) nrm: vec3f, @location(2) col: vec3f, @location(3) rm: vec2f, @location(4) uv: vec2f) -> VO {
  var o: VO;
  let p = animate(pos);
  let r = M.rot * vec4f(p, 1.0);
  o.rel = (M.model * vec4f(p, 1.0)).xyz;
  o.pos = F.viewProj * vec4f(o.rel, 1.0);
  o.n = (M.rot * vec4f(nrm, 0.0)).xyz;
  o.col = col;
  o.rm = rm;
  o.ls = M.shadowVP * r;
  o.lp = pos;
  o.uv = uv;
  return o;
}

fn shadowAt(ls: vec4f, ndl: f32) -> f32 {
  let s = ls.xyz / ls.w;
  let uv = s.xy * vec2f(0.5, -0.5) + 0.5;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || s.z > 1.0) { return 1.0; }
  let texel = 1.0 / f32(textureDimensions(shadowTex).x);
  let bias = 0.0006 + 0.0025 * (1.0 - ndl);
  var acc = 0.0;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      acc += textureSampleCompareLevel(shadowTex, shadowSamp, uv + vec2f(f32(i), f32(j)) * texel * 1.2, s.z - bias);
    }
  }
  return acc / 9.0;
}

fn rockNoise(p: vec3f) -> f32 {
  let a = gnoise(p.xz * 0.05 + p.y * 0.031) + gnoise(p.xy * 0.11 + vec2f(3.1, p.z * 0.07)) * 0.5;
  let b = gnoise(p.zy * 0.37 + vec2f(1.3, 7.7)) * 0.25 + gnoise(p.xz * 1.3 + p.y * 0.9) * 0.12;
  return a + b;
}

fn hue(c: vec3f) -> vec2f {   // (hue 0..1, saturation)
  let mx = max(c.r, max(c.g, c.b)); let mn = min(c.r, min(c.g, c.b));
  let d = mx - mn;
  if (d < 1e-5) { return vec2f(0.0, 0.0); }
  var h = 0.0;
  if (mx == c.r) { h = (c.g - c.b) / d; } else if (mx == c.g) { h = 2.0 + (c.b - c.r) / d; } else { h = 4.0 + (c.r - c.g) / d; }
  return vec2f(fract(h / 6.0), d / max(mx, 1e-5));
}

@fragment fn fs(in: VO, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
  var N = normalize(in.n);
  if (!ff) { N = -N; }
  let dist = length(in.rel);
  let V = -in.rel / dist;
  let L = F.sunDir.xyz;
  var albedo = in.col;
  var rough = clamp(in.rm.x, 0.06, 1.0);
  var metal = in.rm.y;
  if (M.r.x > 0.5) {
    let b = textureSample(texBase, sampT, in.uv).rgb;
    let mr = textureSample(texMR, sampT, in.uv);
    var tb = b;
    if (M.r.y > 0.5) {
      // repaint the orange livery: dark hull below the deck, white-grey above it
      let hs = hue(pow(b, vec3f(1.0 / 2.2)));
      let orange = smoothstep(0.07, 0.24, hs.y) * (1.0 - smoothstep(0.11, 0.15, hs.x)) * smoothstep(-0.03, 0.01, hs.x + select(0.0, 1.0, hs.x > 0.9));
      let lum = dot(b, vec3f(0.2126, 0.7152, 0.0722));
      let hull = 1.0 - smoothstep(M.r.z - 0.01, M.r.z + 0.01, in.lp.y);
      let boot = 1.0 - smoothstep(-0.02, 0.0, in.lp.y + M.r.w);
      var paint = mix(vec3f(0.62, 0.64, 0.66) * (0.6 + 1.6 * lum), vec3f(0.035, 0.04, 0.045) * (0.7 + 2.0 * lum), hull);
      paint = mix(paint, vec3f(0.30, 0.04, 0.03), boot * hull);
      tb = mix(b, paint, orange);
    }
    albedo *= tb;
    rough *= mr.g;
    metal *= mr.b;
    // normal map with a derivative-based tangent frame (no tangents stored)
    let tn = textureSample(texNrm, sampT, in.uv).xyz * 2.0 - 1.0;
    let dp1 = dpdx(in.rel); let dp2 = dpdy(in.rel);
    let du1 = dpdx(in.uv); let du2 = dpdy(in.uv);
    let dp2p = cross(dp2, N); let dp1p = cross(N, dp1);
    let T = dp2p * du1.x + dp1p * du2.x;
    let B = dp2p * du1.y + dp1p * du2.y;
    let inv = inverseSqrt(max(max(dot(T, T), dot(B, B)), 1e-20));
    N = normalize(T * inv * tn.x + B * inv * tn.y + N * tn.z);
  }
  rough = clamp(rough, 0.06, 1.0);
  if (M.p.y > 1.5) {
    // island terrain: wet rock at the waterline, sand on gentle shores, forest on slopes, rock on steep faces
    let wp = in.rel + F.camPos.xyz;
    let n = rockNoise(wp);
    let rock = vec3f(0.15, 0.14, 0.12) * (0.6 + 0.8 * smoothstep(-0.6, 0.8, n));
    let canopy = gnoise(wp.xz * 0.09) * 0.6 + gnoise(wp.xz * 0.31 + vec2f(5.1, 2.7)) * 0.4;
    let patchN = gnoise(wp.xz * 0.004 + vec2f(1.7, 9.2));
    var forest = mix(vec3f(0.022, 0.04, 0.014), vec3f(0.06, 0.075, 0.025), smoothstep(-0.4, 0.6, patchN));
    forest *= 0.55 + 0.75 * smoothstep(-0.5, 0.7, canopy);
    let grassy = mix(vec3f(0.09, 0.1, 0.04), vec3f(0.16, 0.14, 0.07), smoothstep(-0.3, 0.7, patchN));
    let sand = vec3f(0.46, 0.40, 0.29) * (0.85 + 0.2 * n);
    let up = N.y;
    let veg = smoothstep(0.62, 0.8, up + n * 0.08) * (1.0 - smoothstep(220.0, 420.0, wp.y + n * 40.0));
    var t = mix(rock, mix(forest, grassy, smoothstep(140.0, 260.0, wp.y + n * 30.0)), veg);
    let beach = (1.0 - smoothstep(2.5, 7.0, wp.y + n * 2.5)) * smoothstep(0.8, 0.93, up);
    t = mix(t, sand, beach);
    t *= mix(0.45, 1.0, smoothstep(-0.5, 1.8, wp.y));       // wet, dark at the waterline
    albedo = t;
    rough = mix(0.95, 0.5, 1.0 - smoothstep(-0.5, 1.2, wp.y));
  } else if (M.p.y > 0.5) {
    // cliffs: layered rock with lighter weathered ledges and darker wet streaks
    let wp = in.rel + F.camPos.xyz;
    let n = rockNoise(wp);
    albedo *= 0.65 + 0.7 * smoothstep(-0.6, 0.8, n);
    albedo = mix(albedo, albedo * 1.6, smoothstep(0.55, 0.95, N.y) * 0.6);
    albedo *= mix(0.55, 1.0, smoothstep(0.0, 6.0, wp.y));
    rough = 0.9;
  }
  let NdL = max(dot(N, L), 0.0);
  let NdV = max(dot(N, V), 1e-3);
  var sh = 1.0;
  if (M.p.x > 0.5) { sh = shadowAt(in.ls, NdL); }
  let sunE = sunIlluminance() * sunVis[0] * sh;
  let F0 = mix(vec3f(0.04), albedo, metal);
  let H = normalize(V + L);
  let NdH = max(dot(N, H), 0.0);
  let a = rough * rough;
  let a2 = a * a;
  let dd = NdH * NdH * (a2 - 1.0) + 1.0;
  let D = a2 / (PI * dd * dd);
  let k = a * 0.5;
  let Vis = 0.25 / ((NdL * (1.0 - k) + k) * (NdV * (1.0 - k) + k));
  let Fs = F0 + (1.0 - F0) * pow(1.0 - max(dot(V, H), 0.0), 5.0);
  let direct = (albedo * (1.0 - metal) / PI * (1.0 - Fs) + D * Vis * Fs) * NdL * sunE;
  // ambient: average sky radiance around the normal, crude hemisphere occlusion
  let ao = mix(0.45, 1.0, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  let irr = textureSampleLevel(envCube, sampC, N, ENV_MAXMIP).rgb;
  let ambD = albedo * (1.0 - metal) * irr * ao * 1.1;
  let R = reflect(-V, N);
  var Rr = R;
  Rr.y = max(Rr.y, -0.2);
  let pref = textureSampleLevel(envCube, sampC, normalize(Rr), rough * ENV_MAXMIP).rgb;
  let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022);
  let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
  let rr = rough * c0 + c1;
  let a004 = min(rr.x * rr.x, exp2(-9.28 * NdV)) * rr.x + rr.y;
  let AB = vec2f(-1.04, 1.04) * a004 + rr.zw;
  let ambS = pref * (F0 * AB.x + AB.y) * mix(0.5, 1.0, ao);
  var col = direct + ambD + ambS;
  // lightning: point light at the strike
  if (M.p.z > 0.0) {
    let dl = M.q.xyz - in.rel;
    let d2 = dot(dl, dl);
    let ld = dl * inverseSqrt(d2);
    col += albedo * max(dot(N, ld), 0.0) * M.p.z * vec3f(0.75, 0.82, 1.0) / (1.0 + d2 / (M.q.w * M.q.w));
  }
  // aerial perspective + low sea mist (same as the ocean)
  let T = exp(-max(F.fogExt.rgb, vec3f(F.fogExt.w)) * dist);
  let fogCol = skyAtmo(normalize(vec3f(-V.x, 0.002, -V.z)));
  col = col * T + fogCol * (1.0 - T);
  if (M.p.w > 0.0) {
    let wy = in.rel.y + F.camPos.y;
    let m = (1.0 - exp(-max(dist - 250.0, 0.0) * M.p.w * 0.001)) * exp(-max(wy, 0.0) / 140.0);
    col = mix(col, fogCol * 1.05, clamp(m, 0.0, 0.96));
  }
  return vec4f(col, 1.0);
}

@vertex fn vsShadow(@location(0) pos: vec3f) -> @builtin(position) vec4f {
  return M.shadowVP * (M.rot * vec4f(pos, 1.0));
}
`;

// sRGB -> linear for authored colours
export const lin = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));

// Flatten a three.js scene into the interleaved format. Returns { verts, idx, bounds }.
export function flattenThree(THREE, root) {
  root.updateMatrixWorld(true);
  const parts = [];
  let vCount = 0, iCount = 0;
  const nm = new THREE.Matrix3();
  root.traverse((o) => {
    if (!o.isMesh || !o.geometry || !o.visible) return;
    let g = o.geometry;
    if (!g.attributes.normal) { g = g.clone(); g.computeVertexNormals(); }
    const mats = Array.isArray(o.material) ? o.material : [o.material];
    const groups = g.groups && g.groups.length ? g.groups : [{ start: 0, count: g.index ? g.index.count : g.attributes.position.count, materialIndex: 0 }];
    parts.push({ o, g, mats, groups });
    vCount += g.attributes.position.count;
    for (const gr of groups) iCount += gr.count;
  });
  const verts = new Float32Array(vCount * STRIDE);
  const idx = new Uint32Array(iCount);
  // per-vertex material: vertices shared between groups take the last group's material (rare)
  let vb = 0, ib = 0;
  const v = new THREE.Vector3(), n = new THREE.Vector3();
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (const { o, g, mats, groups } of parts) {
    const P = g.attributes.position, Nn = g.attributes.normal, Cc = g.attributes.color, UV = g.attributes.uv;
    nm.getNormalMatrix(o.matrixWorld);
    const base = vb;
    for (let i = 0; i < P.count; i++) {
      v.fromBufferAttribute(P, i).applyMatrix4(o.matrixWorld);
      n.fromBufferAttribute(Nn, i).applyMatrix3(nm).normalize();
      const k = (vb + i) * STRIDE;
      verts[k] = v.x; verts[k + 1] = v.y; verts[k + 2] = v.z;
      verts[k + 3] = n.x; verts[k + 4] = n.y; verts[k + 5] = n.z;
      for (let a = 0; a < 3; a++) { min[a] = Math.min(min[a], [v.x, v.y, v.z][a]); max[a] = Math.max(max[a], [v.x, v.y, v.z][a]); }
      if (Cc) { verts[k + 6] = Cc.getX(i); verts[k + 7] = Cc.getY(i); verts[k + 8] = Cc.getZ(i); }
      else { verts[k + 6] = verts[k + 7] = verts[k + 8] = 1; }
      if (UV) { verts[k + 11] = UV.getX(i); verts[k + 12] = UV.getY(i); }
    }
    for (const gr of groups) {
      const m = mats[gr.materialIndex || 0] || mats[0];
      const col = m.color ? [m.color.r, m.color.g, m.color.b] : [0.8, 0.8, 0.8];
      const rough = m.roughness !== undefined ? m.roughness : 0.6;
      const metal = m.metalness !== undefined ? m.metalness : 0.0;
      for (let j = gr.start; j < gr.start + gr.count; j++) {
        const vi = g.index ? g.index.getX(j) : j;
        idx[ib++] = base + vi;
        const k = (base + vi) * STRIDE;
        if (verts[k + 9] === 0 && verts[k + 10] === 0) {
          verts[k + 6] *= col[0]; verts[k + 7] *= col[1]; verts[k + 8] *= col[2];
          verts[k + 9] = rough; verts[k + 10] = metal + 1e-6;
        }
      }
    }
    vb += P.count;
  }
  // first textured material's images (single-material models)
  const m0 = parts.length ? parts[0].mats[0] : null;
  const tex = m0 && m0.map ? { base: m0.map.image, mr: m0.metalnessMap ? m0.metalnessMap.image : null, nrm: m0.normalMap ? m0.normalMap.image : null } : null;
  return { verts, idx, bounds: { min, max }, tex };
}

// Orient the model: longest horizontal axis -> X (bow towards +X unless flip), scale to the
// target length, centre it, and put the waterline at y = 0 given the draft (m).
export function normalizeShip(mesh, { length = 60, draft = 4.0, flip = false, yaw = 0 } = {}) {
  const { verts, bounds } = mesh;
  const sx = bounds.max[0] - bounds.min[0], sz = bounds.max[2] - bounds.min[2];
  let rot = sz > sx ? Math.PI / 2 : 0;
  if (flip) rot += Math.PI;
  rot += yaw * Math.PI / 180;
  const c = Math.cos(rot), s = Math.sin(rot);
  const cx = (bounds.max[0] + bounds.min[0]) / 2, cz = (bounds.max[2] + bounds.min[2]) / 2;
  const scale = length / Math.max(sx, sz);
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (let k = 0; k < verts.length; k += STRIDE) {
    const x = (verts[k] - cx) * scale, y = verts[k + 1] * scale, z = (verts[k + 2] - cz) * scale;
    verts[k] = x * c + z * s; verts[k + 1] = y; verts[k + 2] = -x * s + z * c;
    const nx = verts[k + 3], nz = verts[k + 5];
    verts[k + 3] = nx * c + nz * s; verts[k + 5] = -nx * s + nz * c;
    for (let a = 0; a < 3; a++) { min[a] = Math.min(min[a], verts[k + a]); max[a] = Math.max(max[a], verts[k + a]); }
  }
  const y0 = min[1] + draft;
  for (let k = 0; k < verts.length; k += STRIDE) verts[k + 1] -= y0;
  min[1] -= y0; max[1] -= y0;
  mesh.bounds = { min, max };
  let ti = 0;
  for (let k = 0; k < verts.length; k += STRIDE) if (verts[k + 1] > verts[ti + 1]) ti = k;
  mesh.top = [verts[ti], verts[ti + 1], verts[ti + 2]];
  return mesh;
}

// Simple stand-in ship built from boxes (used until a real model is loaded).
export function placeholderShip() {
  const V = [], I = [];
  const box = (x0, y0, z0, x1, y1, z1, rgb, rough = 0.5, metal = 0.0, taperBow = 0) => {
    const b = V.length / STRIDE;
    const P = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]];
    if (taperBow) { for (const i of [1, 5]) { P[i][2] = (z0 + z1) / 2; } for (const i of [2, 6]) { P[i][2] = i === 2 ? z0 + (z1 - z0) * 0.25 : z1 - (z1 - z0) * 0.25; } }
    const faces = [[0, 3, 2, 1, 0, 0, -1], [4, 5, 6, 7, 0, 0, 1], [0, 4, 7, 3, -1, 0, 0], [1, 2, 6, 5, 1, 0, 0], [3, 7, 6, 2, 0, 1, 0], [0, 1, 5, 4, 0, -1, 0]];
    let vi = b;
    for (const f of faces) {
      const q = f.slice(0, 4).map((i) => P[i]);
      // face normal from geometry (handles the tapered bow)
      const ux = q[1][0] - q[0][0], uy = q[1][1] - q[0][1], uz = q[1][2] - q[0][2];
      const vx = q[3][0] - q[0][0], vy = q[3][1] - q[0][1], vz = q[3][2] - q[0][2];
      let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const l = Math.hypot(nx, ny, nz) || 1; nx /= -l; ny /= -l; nz /= -l;
      if (nx * f[4] + ny * f[5] + nz * f[6] < 0) { nx = -nx; ny = -ny; nz = -nz; }
      for (const p of q) V.push(p[0], p[1], p[2], nx, ny, nz, lin(rgb[0]), lin(rgb[1]), lin(rgb[2]), rough, metal, 0, 0);
      I.push(vi, vi + 1, vi + 2, vi, vi + 2, vi + 3);
      vi += 4;
    }
  };
  box(-28, -4, -6.5, 24, 3.2, 6.5, [0.12, 0.13, 0.14], 0.45, 0.2, 1);   // hull
  box(-28, -4, -6.55, 24, -0.4, 6.55, [0.45, 0.08, 0.06], 0.6);        // boot topping
  box(-6, 3.2, -5.5, 12, 7.5, 5.5, [0.86, 0.87, 0.86], 0.35, 0.1);     // superstructure
  box(-2, 7.5, -4.6, 10, 10.6, 4.6, [0.9, 0.9, 0.89], 0.3, 0.1);
  box(1, 10.6, -4.0, 9, 11.0, 4.0, [0.6, 0.12, 0.1], 0.5);             // red band
  box(2, 11.0, -3.6, 8, 13.2, 3.6, [0.9, 0.9, 0.9], 0.3, 0.1);         // bridge
  box(4.6, 13.2, -0.3, 5.2, 21, 0.3, [0.85, 0.85, 0.85], 0.4, 0.5);    // mast
  box(-16, 3.2, 3.5, -15, 14, 4.5, [0.8, 0.8, 0.78], 0.4, 0.4);        // crane post
  return { verts: new Float32Array(V), idx: new Uint32Array(I), bounds: { min: [-28, -4, -6.5], max: [24, 21, 6.5] }, top: [4.9, 21, 0] };
}

// Cliff wall: a long, steep, noisy ridge along a line (world units, metres).
export function cliffWall({ x0, z0, x1, z1, height = 160, depth = 120, seed = 1, segU = 220, segV = 60 }) {
  const rnd = (i) => { const s = Math.sin(i * 127.1 + seed * 311.7) * 43758.5453; return s - Math.floor(s); };
  const vn = (x) => { const i = Math.floor(x), f = x - i, u = f * f * (3 - 2 * f); return rnd(i) * (1 - u) + rnd(i + 1) * u; };
  const fbm = (x) => vn(x) * 0.5 + vn(x * 2.1 + 7) * 0.25 + vn(x * 4.3 + 3) * 0.125 + vn(x * 9.1 + 1) * 0.07;
  const dx = x1 - x0, dz = z1 - z0, len = Math.hypot(dx, dz);
  const tx = dx / len, tz = dz / len, ox = -tz, oz = tx;       // outward normal points to the +left side
  const V = [], I = [];
  const pos = [];
  for (let j = 0; j <= segV; j++) {
    for (let i = 0; i <= segU; i++) {
      const u = i / segU, v = j / segV;
      const along = u * len;
      const hTop = height * (0.55 + 0.6 * fbm(along * 0.006 + seed)) * (0.35 + 0.65 * Math.sin(Math.PI * Math.min(1, u * 1.15)) ** 0.4);
      const y = v * hTop - 8;
      // steep face that leans back near the top, with ledges and gullies
      const lean = Math.pow(v, 2.2) * depth;
      const rough = (fbm(along * 0.05 + v * 3 + seed * 3) - 0.5) * 18 + (fbm(along * 0.2 + v * 9) - 0.5) * 5;
      const off = -lean + rough;
      pos.push([x0 + tx * along + ox * off, y, z0 + tz * along + oz * off]);
    }
  }
  const W = segU + 1;
  const nrm = pos.map(() => [0, 0, 0]);
  for (let j = 0; j < segV; j++) {
    for (let i = 0; i < segU; i++) {
      const a = j * W + i, b = a + 1, c = a + W, d = c + 1;
      for (const [p, q, r] of [[a, c, b], [b, c, d]]) {
        const P = pos[p], Q = pos[q], R = pos[r];
        const ux = Q[0] - P[0], uy = Q[1] - P[1], uz = Q[2] - P[2], vx = R[0] - P[0], vy = R[1] - P[1], vz = R[2] - P[2];
        const n = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
        for (const t of [p, q, r]) { nrm[t][0] += n[0]; nrm[t][1] += n[1]; nrm[t][2] += n[2]; }
        I.push(p, q, r);
      }
    }
  }
  pos.forEach((p, k) => {
    const n = nrm[k], l = Math.hypot(n[0], n[1], n[2]) || 1;
    const g = 0.16 + 0.05 * rnd(k * 0.37);
    V.push(p[0], p[1], p[2], n[0] / l, n[1] / l, n[2] / l, g, g * 0.98, g * 0.95, 0.9, 0, 0, 0);
  });
  return { verts: new Float32Array(V), idx: new Uint32Array(I) };
}
