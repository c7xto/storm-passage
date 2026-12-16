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

fn h22(p: vec2f) -> vec2f {
  var q = fract(p * vec2f(0.1031, 0.1030));
  q += dot(q, q.yx + 33.33);
  return fract((q.xx + q.yx) * q.xy);
}
// One octave of tree crowns: Worley cells, each a dome. Returns (dome slope x, dome slope z, gap AO, per-tree random).
fn crowns(p: vec2f, s: f32) -> vec4f {
  let g = floor(p / s);
  var best = vec3f(1e9, 0.0, 0.0); var second = 1e9; var id = 0.0;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      let c = g + vec2f(f32(i), f32(j));
      let r = h22(c);
      let fp = (c + 0.15 + 0.7 * r) * s;
      let d = p - fp;
      let dd = dot(d, d);
      if (dd < best.x) { second = best.x; best = vec3f(dd, d); id = fract(r.x * 7.3 + r.y * 3.1); }
      else if (dd < second) { second = dd; }
    }
  }
  let rad = s * 0.62;
  let u = best.yz / rad;                              // position on the crown, 0 at its top
  let gap = sqrt(second) - sqrt(best.x);              // distance to the next crown's border
  // soft dome shading only: brighter tops, darker where crowns meet (no hard cell border)
  let ao = mix(0.55, 1.0, smoothstep(0.0, 0.5 * s, gap)) * (1.0 - 0.3 * smoothstep(0.3, 1.2, length(u)));
  return vec4f(u * (0.7 + 0.6 * id), ao, id);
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
    var rock = vec3f(0.11, 0.105, 0.09) * (0.6 + 0.8 * smoothstep(-0.6, 0.8, n));
    rock = mix(rock, vec3f(0.05, 0.06, 0.03), smoothstep(0.35, 0.6, N.y + n * 0.1) * 0.7);   // moss and scrub on ledges
    let canopy = gnoise(wp.xz * 0.09) * 0.6 + gnoise(wp.xz * 0.31 + vec2f(5.1, 2.7)) * 0.4;
    let patchN = gnoise(wp.xz * 0.004 + vec2f(1.7, 9.2));
    var forest = mix(vec3f(0.022, 0.04, 0.014), vec3f(0.06, 0.075, 0.025), smoothstep(-0.4, 0.6, patchN));
    forest *= 0.55 + 0.75 * smoothstep(-0.5, 0.7, canopy);
    let grassy = mix(vec3f(0.09, 0.1, 0.04), vec3f(0.16, 0.14, 0.07), smoothstep(-0.3, 0.7, patchN));
    let sand = vec3f(0.46, 0.40, 0.29) * (0.85 + 0.2 * n);
    let up = N.y;
    let veg = smoothstep(0.5, 0.72, up + n * 0.08) * (1.0 - smoothstep(220.0, 420.0, wp.y + n * 40.0));
    var t = mix(rock, mix(forest, grassy, smoothstep(140.0, 260.0, wp.y + n * 30.0)), veg);
    let beach = (1.0 - smoothstep(2.5, 7.0, wp.y + n * 2.5)) * smoothstep(0.8, 0.93, up);
    t = mix(t, sand, beach);
    t *= mix(0.45, 1.0, smoothstep(-0.5, 1.8, wp.y));       // wet, dark at the waterline
    albedo = t;
    rough = mix(0.95, 0.5, 1.0 - smoothstep(-0.5, 1.2, wp.y));
    // tree crowns: big crowns with smaller ones between, each lit as a dome, dark gaps, colour per tree.
    // Fades to the average look once a crown is smaller than a few pixels.
    let wood = veg * (1.0 - smoothstep(150.0, 260.0, wp.y + n * 30.0)) * (1.0 - beach) * smoothstep(3.0, 9.0, wp.y);
    let fw = length(fwidth(wp.xz));
    if (wood > 0.01) {
      let warp = vec2f(gnoise(wp.xz * 0.045), gnoise(wp.xz * 0.045 + vec2f(4.2, 8.1))) * 7.0;
      let cA = crowns(wp.xz + warp, 9.0);
      let cB = crowns(wp.xz * 1.0 + warp * 0.6 + vec2f(3.7, 1.3), 4.0);
      let leafN = gnoise(wp.xz * 1.7) * 0.5 + gnoise(wp.xz * 3.9 + vec2f(2.0, 5.0)) * 0.25;
      let wA = 1.0 - smoothstep(1.5, 4.5, fw);
      let wB = 1.0 - smoothstep(0.7, 2.0, fw);
      let tilt = (cA.xy * wA + cB.xy * wB * 0.5) * 0.12;
      let clump = gnoise(wp.xz * 0.16 + warp * 0.05) * 0.6 + gnoise(wp.xz * 0.42) * 0.4;
      let ao = mix(1.0, 0.55 + 0.55 * smoothstep(-0.55, 0.55, clump), wA) * (1.0 + 0.2 * leafN * wB);
      // per-tree colour: deep green, olive, blue-green, the odd yellow-green or autumn-dull crown
      var leaf = mix(vec3f(0.016, 0.038, 0.010), vec3f(0.046, 0.074, 0.016), smoothstep(0.1, 0.7, cA.w));
      leaf = mix(leaf, vec3f(0.024, 0.048, 0.034), smoothstep(0.55, 0.6, fract(cA.w * 3.7)) * 0.7);
      leaf = mix(leaf, vec3f(0.085, 0.090, 0.032), smoothstep(0.9, 0.97, cA.w));
      leaf = mix(leaf, leaf * vec3f(1.15, 1.1, 0.9), cB.w * 0.5);
      let leafAvg = vec3f(0.030, 0.056, 0.014);
      var lc = mix(leafAvg, leaf, wA) * (0.75 + 0.5 * smoothstep(-0.4, 0.6, patchN));
      albedo = mix(albedo, lc * ao, wood);
      // crown normal: the dome slope laid on the terrain normal
      let T1 = normalize(cross(N, vec3f(0.0, 0.0, 1.0)));
      let B1 = cross(T1, N);
      let Nc = normalize(N - T1 * tilt.x - B1 * tilt.y);
      N = normalize(mix(N, Nc, wood));
      rough = mix(rough, 0.9, wood);
    }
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
  let sunE = smoothstep(-0.012, 0.006, F.sunDir.y) * sunIlluminance() * select(sunVis[0], cloudShadow(in.rel + F.camPos.xyz), F.vcl.x > 0.5) * sh;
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
    let m = (1.0 - exp(-max(dist - 700.0, 0.0) * M.p.w * 0.001)) * exp(-max(wy, 0.0) / 140.0);
    col = mix(col, fogCol * 1.05, clamp(m, 0.0, 0.96));
  }
  return vec4f(col, 1.0);
}

// ---- island trees: one camera-facing card per tree, shaded as a 3D crown ----
struct TO {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) q: vec2f,        // metres: x across the card, y above the ground
  @location(2) info: vec4f,     // half width, height, type, random
  @location(3) right: vec3f,
};
const TREE_FAR: f32 = 3200.0;
@vertex fn vsTree(@builtin(vertex_index) vi: u32, @location(0) t: vec4f) -> TO {
  var o: TO;
  let ty = floor(t.w); let sd = fract(t.w);
  var h = 9.0 + 7.0 * sd; var w = 0.42 * h;
  if (ty > 1.5) { h = 8.0 + 7.0 * sd; w = 0.5 * h; } else if (ty > 0.5) { h = 12.0 + 11.0 * sd; w = 0.21 * h; }
  let rel0 = t.xyz - F.camPos.xyz;
  let d = length(rel0.xz);
  let tc = normalize(-rel0.xz + vec2f(1e-4, 0.0));
  let right = vec3f(tc.y, 0.0, -tc.x);
  var c = array<vec2f, 6>(vec2f(-1.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(-1.0, 0.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  let k = c[vi];
  let sway = sin(F.camPos.w * (1.1 + 0.4 * sd) + sd * 40.0) * 0.012 * F.windP[0].z * k.y * k.y;
  var p = t.xyz + right * k.x * w + vec3f(0.0, k.y * h, 0.0) + vec3f(F.windP[0].x, 0.0, F.windP[0].y) * sway;
  o.rel = p - F.camPos.xyz;
  o.pos = F.viewProj * vec4f(o.rel, 1.0);
  if (d > TREE_FAR) { o.pos = vec4f(0.0, 0.0, -1.0, 1.0); }
  o.q = vec2f(k.x * w, k.y * h);
  o.info = vec4f(w, h, ty, sd);
  o.right = right;
  return o;
}
@fragment fn fsTree(in: TO) -> @location(0) vec4f {
  let w = in.info.x; let h = in.info.y; let ty = in.info.z; let sd = in.info.w;
  let p = in.q;
  var sdf = -1.0;                 // > 0 inside the tree
  var n = vec3f(0.0, 0.0, 1.0);   // card space: x right, y up, z towards the camera
  var leaf = vec3f(0.035, 0.058, 0.018);
  var trunk = 0.0;
  var ao = 1.0;
  let bump = vec2f(gnoise(p * 1.6 + sd * 50.0), gnoise(p * 1.6 + vec2f(sd * 50.0 + 7.0, 3.0))) + 0.5 * vec2f(gnoise(p * 4.1 + sd * 9.0), gnoise(p * 4.1 + vec2f(2.0, sd * 9.0)));
  if (ty < 0.5) {
    // broadleaf: a main crown and two side lobes, lumpy edges, leaf clumps with shadowed pockets, sky holes
    let s1 = fract(sd * 5.3); let s2 = fract(sd * 11.7);
    var cs = array<vec2f, 3>(vec2f(0.0, 0.64 * h), vec2f(-0.42 * w, (0.48 + 0.1 * s1) * h), vec2f(0.42 * w, (0.5 + 0.1 * s2) * h));
    var rs = array<vec2f, 3>(vec2f(0.72 * w, 0.32 * h), vec2f((0.45 + 0.15 * s1) * w, 0.24 * h), vec2f((0.45 + 0.15 * s2) * w, 0.24 * h));
    var e = 9.0; var u = vec2f(0.0);
    for (var i = 0; i < 3; i++) {
      let c = p - cs[i];
      let ang = atan2(c.y, c.x);
      let rr = 1.0 + 0.16 * gnoise(vec2f(ang * 2.7 + sd * 20.0 + f32(i) * 5.0, sd * 7.0)) + 0.1 * gnoise(p * 0.9 + sd * 31.0);
      let ei = length(c / rs[i]) / rr;
      if (ei < e) { e = ei; u = c / (rs[i] * rr); }
    }
    let clumps = gnoise(p * 0.75 + sd * 17.0) * 0.6 + gnoise(p * 1.9 + sd * 3.0) * 0.4;
    let hole = smoothstep(0.6, 1.0, e) * smoothstep(0.05, 0.4, gnoise(p * 1.1 + sd * 13.0));
    sdf = (1.0 - e) * 0.3 * h - hole * 1.5;
    n = vec3f(u.x, u.y, sqrt(max(0.0, 1.0 - dot(u, u))) + 0.2);
    ao = mix(0.45, 1.0, smoothstep(-0.8, 0.6, u.y)) * (0.55 + 0.45 * smoothstep(-0.45, 0.35, clumps));
    leaf = mix(vec3f(0.028, 0.050, 0.015), vec3f(0.060, 0.075, 0.022), sd) * (0.85 + 0.3 * fract(sd * 9.7));
  } else if (ty < 1.5) {
    // conifer: cone with branch tiers
    let y = (p.y - 0.1 * h) / (0.9 * h);
    let tier = fract(y * (6.0 + 3.0 * sd) + sd * 3.0);
    let wc = w * (1.0 - y) * (0.72 + 0.28 * tier) * (1.0 + 0.1 * bump.x);
    sdf = min(wc - abs(p.x), min(p.y - 0.1 * h, h - p.y) * 0.5);
    let nx = clamp(p.x / max(wc, 0.1), -1.0, 1.0);
    n = vec3f(nx, 0.45 - 0.5 * tier, sqrt(max(0.0, 1.0 - nx * nx)));
    ao = mix(0.45, 1.0, tier) * mix(0.7, 1.0, y);
    leaf = mix(vec3f(0.016, 0.034, 0.024), vec3f(0.030, 0.048, 0.026), sd);
  } else {
    // palm: leaning trunk with a star of drooping fronds
    let lean = (sd - 0.5) * 0.06;
    let top = vec2f(lean * h * h * 0.5, 0.9 * h);
    let dd = p - top;
    let ang = atan2(dd.y, dd.x);
    let fr = pow(abs(cos(ang * 3.5 + sd * 9.0)), 3.0);
    let r = length(dd * vec2f(1.0, select(1.0, 2.2, dd.y > 0.0)));
    sdf = (w * (0.25 + 0.75 * fr) - r) * 0.5;
    n = vec3f(dd.x / w, 0.5, 0.6);
    ao = mix(0.55, 1.0, fr);
    leaf = mix(vec3f(0.060, 0.070, 0.020), vec3f(0.080, 0.078, 0.028), sd);
    let tx = p.x - lean * p.y * p.y * 0.5 / max(h, 1.0) * h;
    let tw = 0.22 + 0.06 * (1.0 - p.y / h);
    if (p.y < 0.9 * h && abs(tx) < tw) { trunk = 1.0; sdf = max(sdf, (tw - abs(tx)) * 4.0); }
  }
  if (ty < 1.5) {
    let tw = h * 0.025 * (1.3 - p.y / h);
    if (p.y < 0.45 * h && abs(p.x) < tw) { trunk = 1.0; sdf = max(sdf, (tw - abs(p.x)) * 4.0); }
  }
  // coverage with a soft edge one pixel wide; dissolve far trees into the canopy shading
  let dist = length(in.rel);
  var a = clamp(sdf / max(fwidth(sdf), 1e-4) + 0.5, 0.0, 1.0);
  a *= 1.0 - smoothstep(TREE_FAR * 0.72, TREE_FAR, dist);
  if (a < 0.02) { discard; }
  n = normalize(vec3f(n.xy + bump * 0.5 * (1.0 - trunk), n.z));
  let V = -in.rel / dist;
  let toCam = normalize(vec3f(V.x, 0.0, V.z));
  let N = normalize(in.right * n.x + vec3f(0.0, 1.0, 0.0) * n.y + toCam * n.z);
  let L = F.sunDir.xyz;
  let albedo = mix(leaf, vec3f(0.06, 0.05, 0.04), trunk);
  let sunE = smoothstep(-0.012, 0.006, F.sunDir.y) * sunIlluminance() * select(sunVis[0], cloudShadow(in.rel + F.camPos.xyz), F.vcl.x > 0.5);
  let wrap = max(dot(N, L) * 0.7 + 0.3, 0.0);
  let trans = pow(max(dot(L, -V), 0.0), 4.0) * 0.45 * (1.0 - trunk);
  let irr = textureSampleLevel(envCube, sampC, N, ENV_MAXMIP).rgb;
  var col = albedo / PI * sunE * (wrap + trans) * mix(0.75, 1.0, ao) + albedo * irr * ao * 1.1;
  let T = exp(-max(F.fogExt.rgb, vec3f(F.fogExt.w)) * dist);
  let fogCol = skyAtmo(normalize(vec3f(-V.x, 0.002, -V.z)));
  col = col * T + fogCol * (1.0 - T);
  if (M.p.w > 0.0) {
    let wy = in.rel.y + F.camPos.y;
    let m = (1.0 - exp(-max(dist - 700.0, 0.0) * M.p.w * 0.001)) * exp(-max(wy, 0.0) / 140.0);
    col = mix(col, fogCol * 1.05, clamp(m, 0.0, 0.96));
  }
  return vec4f(col, a);
}
// ---- spray: soft lit sheets of droplets ----
struct PO {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) uv: vec2f,
  @location(2) a: vec2f,     // alpha, random
};
@vertex fn vsSpray(@builtin(vertex_index) vi: u32, @location(0) ps: vec4f, @location(1) pa: vec4f) -> PO {
  var o: PO;
  var c = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  let k = c[vi];
  var R = normalize(F.camRight.xyz) * ps.w; var U = normalize(F.camUp.xyz) * ps.w;
  var hv = vec3f(pa.z, 0.0, pa.w);
  var base = ps.xyz;
  let refl = pa.y > 19.5;
  if (refl) { R *= 0.3; U *= 2.5; hv = vec3f(0.0); }   // a light's reflection: a tall flickering streak
  if (dot(hv, hv) > 0.01) {
    // spindrift: a low streak along the wind
    let toCam = normalize(F.camPos.xyz - ps.xyz);
    let a = normalize(hv);
    R = a * ps.w * (1.0 + length(hv) * 0.12);
    U = normalize(cross(a, toCam)) * ps.w * 0.35;
  }
  o.rel = base - F.camPos.xyz + R * k.x + U * k.y;
  o.pos = F.viewProj * vec4f(o.rel, 1.0);
  if (refl) {
    // drawn at the mirror image below the surface, but at the depth of the water in front of it
    let wpt = vec3f(base.x, 0.0, base.z);
    let wr = wpt + (F.camPos.xyz - wpt) * 0.04 - F.camPos.xyz;
    let wc = F.viewProj * vec4f(wr, 1.0);
    o.pos.z = o.pos.w * clamp(wc.z / wc.w, 0.0, 1.0);
  }
  o.uv = k;
  o.a = pa.xy;
  return o;
}
fn lightCol(i: f32) -> vec3f {
  if (i < 0.5) { return vec3f(1.0, 0.93, 0.8); }
  if (i < 1.5) { return vec3f(1.0, 0.07, 0.04); }
  if (i < 2.5) { return vec3f(0.08, 1.0, 0.35); }
  return vec3f(0.85, 0.9, 1.0);
}
@fragment fn fsSpray(in: PO) -> @location(0) vec4f {
  let r2 = dot(in.uv, in.uv);
  if (r2 > 1.0) { discard; }
  if (in.a.y > 9.5) {
    // ship lights (additive: alpha 0). 10+ = the lamp and its halo, 20+ = its reflection on the sea
    let refl = in.a.y > 19.5;
    let lc = lightCol(select(in.a.y - 10.0, in.a.y - 20.0, refl));
    var g = exp(-r2 * 60.0) * 12.0 + exp(-r2 * 7.0) * 0.5;
    if (refl) {
      let fl = 0.5 + 0.5 * gnoise(vec2f(in.uv.y * 9.0 - F.camPos.w * 2.0, in.a.y));
      g = exp(-in.uv.x * in.uv.x * 10.0) * (1.0 - abs(in.uv.y)) * fl * 0.9;
    }
    return vec4f(lc * g * in.a.x * 3.0, 0.0);
  }
  let dist = length(in.rel);
  let V = -in.rel / dist;
  let L = F.sunDir.xyz;
  let sunE = smoothstep(-0.012, 0.006, F.sunDir.y) * sunIlluminance() * sunVis[0];
  let amb0 = textureSampleLevel(envCube, sampC, vec3f(0.0, 1.0, 0.0), ENV_MAXMIP).rgb;
  if (in.a.y > 1.95) {
    // a water drop: a small hard bead, bright against the sky, glinting towards the sun
    let ad = in.a.x * (1.0 - smoothstep(0.45, 1.0, r2));
    if (ad < 0.01) { discard; }
    let glint = 1.0 + 3.0 * step(0.86, fract(in.a.y * 37.0 + F.camPos.w * 2.3));
    var cd = vec3f(0.92, 0.95, 1.0) * (sunE * (0.35 + 2.2 * pow(max(dot(L, -V), 0.0), 8.0)) * glint / PI + amb0 * 1.6);
    let Td = exp(-max(F.fogExt.rgb, vec3f(F.fogExt.w)) * dist);
    cd = cd * Td + skyAtmo(normalize(vec3f(-V.x, 0.002, -V.z))) * (1.0 - Td);
    return vec4f(cd * ad, ad);
  }
  // mist and spindrift: soft sheets, gently broken up (no dark holes)
  let clump = gnoise(in.uv * 2.3 + in.a.y * 40.0) * 0.6 + gnoise(in.uv * 5.1 + in.a.y * 17.0) * 0.4;
  let a = in.a.x * (1.0 - r2) * (1.0 - r2) * smoothstep(-0.8, 0.5, clump);
  if (a < 0.003) { discard; }
  // droplets scatter strongly forwards: bright when looking towards the sun
  let fwd = 0.25 + 1.6 * pow(max(dot(L, -V), 0.0), 6.0);
  var col = vec3f(0.93, 0.95, 0.98) * (sunE * fwd / PI * 0.8 + amb0 * 1.7);
  let T = exp(-max(F.fogExt.rgb, vec3f(F.fogExt.w)) * dist);
  let fogCol = skyAtmo(normalize(vec3f(-V.x, 0.002, -V.z)));
  col = col * T + fogCol * (1.0 - T);
  return vec4f(col * a, a);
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
