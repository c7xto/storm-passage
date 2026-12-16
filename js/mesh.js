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
    let fold = clamp(M.s.x - 3.0, 0.0, 1.0);          // 3.0 = wings spread, 4.0 = folded (sitting on the water)
    p.y += sin(M.s.y) * M.s.z * 0.5 * L * s * s - fold * 0.07 * L * s;
    p.z *= 1.0 - 0.7 * fold * s;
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

// Low cloud and mist clinging to the hills: ragged cloud base in storm weather (hill tops vanish into it),
// patchy valley mist at dawn and dusk (hill tops stand clear). [swarm:coast]
fn hillMist(wp: vec3f, dist: f32) -> f32 {
  let storm = F.storm.x;
  let dawn = (1.0 - smoothstep(0.03, 0.2, F.sunDir.y)) * smoothstep(-0.16, -0.02, F.sunDir.y) * (1.0 - storm) * 0.6;
  let wnd = F.camPos.w * 0.6;
  let nn = gnoise(wp.xz * 0.0017 + vec2f(wnd * 0.0011, 3.1)) * 0.6 + gnoise(wp.xz * 0.0063 + vec2f(1.7, wnd * 0.0023)) * 0.4;
  let cb = mix(260.0, 95.0, storm) + nn * 70.0;
  // a deep soft band: lower slopes clear, the cloud thickens upward and hides the tops (no hard edge)
  let cloud = smoothstep(cb - 140.0, cb + 60.0, wp.y) * storm;
  let top = 70.0 + nn * 45.0;
  let valley = (1.0 - smoothstep(top - 25.0, top + 45.0, wp.y)) * dawn * smoothstep(-0.55, 0.15, nn);
  let dens = max(cloud, valley);
  return clamp(dens * (1.0 - exp(-dist * 0.00085 * (0.6 + 0.8 * dens))), 0.0, 0.985);
}
// colour of that mist: the cloud-lit sky right behind the hill (env cube incl. the cloud deck), so a hidden
// hilltop melts into the sky instead of standing as a pale wall with a hard edge
fn hillMistCol(rd: vec3f, fogCol: vec3f) -> vec3f {
  let sk = textureSampleLevel(envCube, sampC, normalize(vec3f(rd.x, max(rd.y, 0.004), rd.z)), 3.0).rgb;
  return mix(fogCol, sk, smoothstep(0.0, 0.03, rd.y) * 0.4 + 0.6);
}

@fragment fn fs(in: VO, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
  var N = normalize(in.n);
  if (!ff) { N = -N; }
  let Ng = N;                                          // geometric normal (before the normal map)
  let dist = length(in.rel);
  let V = -in.rel / dist;
  let L = F.sunDir.xyz;
  var albedo = in.col;
  var rough = clamp(in.rm.x, 0.06, 1.0);
  var metal = in.rm.y;
  var paintK = 0.0;                                    // how much of the texel is repainted livery
  if (M.r.x > 0.5) {
    let b = textureSample(texBase, sampT, in.uv).rgb;
    let mr = textureSample(texMR, sampT, in.uv);
    var tb = b;
    if (M.r.y > 0.5) {
      // repaint the orange livery: dark hull below the deck, white-grey above it
      let hs = hue(pow(b, vec3f(1.0 / 2.2)));
      var orange = smoothstep(0.07, 0.24, hs.y) * (1.0 - smoothstep(0.11, 0.15, hs.x)) * smoothstep(-0.03, 0.01, hs.x + select(0.0, 1.0, hs.x > 0.9));
      let lum = dot(b, vec3f(0.2126, 0.7152, 0.0722));
      // the baked atlas carries big dark smudges: keep only its fine detail (ratio to a 16x blurred mip)
      let dimT = vec2f(textureDimensions(texBase));
      let lod0 = log2(max(max(length(dpdx(in.uv * dimT)), length(dpdy(in.uv * dimT))), 1.0));
      let bB = textureSampleLevel(texBase, sampT, in.uv, lod0 + 4.0).rgb;
      let lumB = dot(bB, vec3f(0.2126, 0.7152, 0.0722));
      // stray grey/dark texels inside the livery (bake noise) are repainted too
      let hsB = hue(pow(textureSampleLevel(texBase, sampT, in.uv, lod0 + 2.0).rgb, vec3f(1.0 / 2.2)));
      let orangeB = smoothstep(0.1, 0.3, hsB.y) * (1.0 - smoothstep(0.11, 0.15, hsB.x)) * smoothstep(-0.03, 0.01, hsB.x + select(0.0, 1.0, hsB.x > 0.9));
      let hull = 1.0 - smoothstep(M.r.z - 0.01, M.r.z + 0.01, in.lp.y);
      // below the deck line the bake's white smears are repainted with the hull colour as well
      orange = max(max(orange, orangeB * smoothstep(0.03, 0.12, lum)), hull * smoothstep(0.15, 0.35, lumB) * (1.0 - smoothstep(0.5, 0.8, abs(N.y))));
      paintK = orange;
      let det = mix(1.0, clamp(lum / max(lumB, 0.02), 0.75, 1.25), 0.7);
      let boot = 1.0 - smoothstep(-0.02, 0.0, in.lp.y + M.r.w);
      var paint = mix(vec3f(0.60, 0.62, 0.64) * det, vec3f(0.035, 0.04, 0.045) * 1.15 * det, hull);
      paint = mix(paint, vec3f(0.30, 0.04, 0.03), boot * hull);
      tb = mix(b, paint, orange);
    }
    albedo *= tb;
    // the bake's roughness is blotchy: repainted areas get an even semi-gloss marine paint
    rough *= mix(mr.g, 0.5, paintK);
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
  if (M.p.x > 0.5 && M.r.y > 0.5) {
    // ---- working-ship weathering and wetness (model space: metres, bow +x, waterline y = 0) ----
    let R3 = mat3x3f(M.rot[0].xyz, M.rot[1].xyz, M.rot[2].xyz);
    let nL = normalize(transpose(R3) * Ng);
    let lp = in.lp;
    let hl = max(F.shipP2.x, 1.0);
    let deck = M.r.z;
    let fu = clamp(lp.x / hl, -1.0, 1.0);                          // -1 stern .. 1 bow
    let side = 1.0 - smoothstep(0.35, 0.7, abs(nL.y));             // vertical faces
    let hullZ = 1.0 - smoothstep(deck - 0.05, deck + 0.05, lp.y);
    let a = select(lp.z, lp.x, abs(nL.z) > abs(nL.x));             // horizontal coordinate along the face
    let pxw = max(length(fwidth(lp)), 1e-4);                       // metres per pixel
    let nearK = 1.0 - smoothstep(0.03, 0.1, pxw);                  // fine detail fades out before it aliases
    let Tx = normalize(M.rot[0].xyz);
    // plating: shell plates dish in between the frames ("hungry horse"), strake seams and butt welds
    let plate = side * hullZ * step(0.3, abs(nL.z)) * (1.0 - smoothstep(0.02, 0.06, pxw));
    N = normalize(N + Tx * (0.035 * sin(6.2832 * lp.x / 0.65) * plate));
    let sv = (lp.y - 0.9) / 2.3;
    let dS = abs(fract(sv + 0.5) - 0.5) * 2.3;
    let dB = abs(fract((lp.x + floor(sv) * 3.1) / 6.2 + 0.5) - 0.5) * 6.2;
    let seam = (1.0 - smoothstep(0.012, 0.012 + 1.5 * pxw, min(dS, dB))) * plate;
    albedo *= 1.0 - 0.3 * seam;
    // big, faint tone variation: touched-up and faded paint
    albedo *= 0.93 + 0.14 * smoothstep(-0.5, 0.5, gnoise(lp.xy * vec2f(0.11, 0.23) + lp.z * 0.07));
    // rust: streaks bleeding from the scuppers under the deck edge, the hawse pipes, deck edges and
    // window frames of the house; heavier and browner where they start
    let below = deck - lp.y;
    let cell = floor(a / 4.6);
    let rs = h22(vec2f(cell, 3.0 + sign(lp.z) + sign(lp.x) * 2.0));
    let cx = (cell + 0.2 + 0.6 * rs.x) * 4.6;
    let wob = 0.04 * gnoise(vec2f(lp.y * 3.0, cell * 1.7));
    let wS = 0.1 + 0.14 * rs.y + 0.04 * max(below, 0.0);
    let scup = (1.0 - smoothstep(0.0, wS, abs(a - cx + wob))) * smoothstep(0.1, 0.35, below)
             * exp(-max(below - 0.3, 0.0) / (0.8 + 3.0 * rs.x * rs.y)) * (0.4 + 0.6 * rs.y);
    let haw = (1.0 - smoothstep(0.25, 0.45 + 0.06 * max(deck - 1.2 - lp.y, 0.0), abs(lp.x - 0.84 * hl + wob)))
            * smoothstep(0.0, 0.3, deck - 1.2 - lp.y) * exp(-max(deck - 1.2 - lp.y, 0.0) / 2.6) * step(0.3, abs(nL.z));
    let fine = smoothstep(0.22, 0.6, gnoise(vec2f(a * 3.3, lp.y * 0.12 + cell)) + 0.25 * nearK * gnoise(vec2f(a * 9.0, lp.y * 0.4)))
             * (1.0 - smoothstep(0.04, 0.15, pxw));
    let tier = fract((lp.y - deck) / 2.7) * 2.7;                    // distance under the deck level above (house)
    let edgeS = fine * mix(exp(-max(below, 0.0) / 1.3) * step(0.0, below), exp(-(2.7 - tier) / 0.9) * 0.6, 1.0 - hullZ);
    var rust = clamp(max(max(scup, haw), edgeS * 0.7), 0.0, 1.0) * side;
    // fender scuffs: supply vessels lie alongside rigs and quays; long horizontal scrapes through the
    // hull paint between the waterline and the deck edge, primer and rust showing
    let scuffN = gnoise(vec2f(lp.x * 0.35, lp.y * 2.6 + sign(lp.z) * 5.0)) + 0.4 * gnoise(vec2f(lp.x * 1.3, lp.y * 7.0));
    let scuff = smoothstep(0.32, 0.55, scuffN) * smoothstep(0.6, 1.2, lp.y) * (1.0 - smoothstep(deck - 0.6, deck - 0.2, lp.y))
              * side * hullZ * (1.0 - smoothstep(0.06, 0.2, pxw));
    rust = max(rust, scuff * 0.75);
    // worn edges: high curvature from the vertex normals (screen-space), broken up by noise
    let curv = length(fwidth(Ng)) / pxw;
    let wear = smoothstep(4.0, 14.0, curv) * smoothstep(0.0, 0.4, gnoise(lp.xy * 4.0 + lp.z * 3.0) + 0.2) * nearK;
    rust = max(rust, wear * 0.6);
    let rustC = vec3f(0.15, 0.05, 0.017) * (0.7 + 0.6 * smoothstep(-0.4, 0.4, gnoise(lp.xy * 6.0)));
    albedo = mix(albedo, rustC, rust * 0.9);
    rough = mix(rough, 0.85, rust);
    // salt: dried white bloom on the bow flare and in a band above the waterline; slime at the boot top
    let flare = smoothstep(0.35, 0.95, fu) * hullZ * side;
    let band = (1.0 - smoothstep(0.1, 1.0 + 0.8 * max(fu, 0.0), lp.y)) * smoothstep(-0.15, 0.1, lp.y) * side;
    let saltN = smoothstep(-0.3, 0.6, gnoise(lp.xy * vec2f(0.8, 2.4) + vec2f(lp.z * 0.3, 0.0)));
    albedo = mix(albedo, vec3f(0.2, 0.2, 0.19), clamp(flare * 0.28 + band * 0.35, 0.0, 1.0) * saltN);
    let slime = (1.0 - smoothstep(0.0, 0.22, abs(lp.y - 0.05))) * side;
    albedo = mix(albedo, vec3f(0.035, 0.045, 0.022), slime * 0.55 * (0.5 + 0.5 * saltN));
    // superstructure grime: faint vertical soot and dirt runs
    albedo *= 1.0 - 0.12 * (1.0 - hullZ) * side * smoothstep(-0.1, 0.5, gnoise(vec2f(a * 1.3, lp.y * 0.15 + 5.0)));
    // ---- wetness (Lagarde-style: water film = darker, much smoother, fills fine bumps) ----
    let up = Ng.y;
    let rainW = clamp(F.storm.y * 1.3, 0.0, 1.0) * mix(0.25, 1.0, smoothstep(-0.4, 0.3, up));
    let fwd = smoothstep(0.1, 0.6, nL.x);                          // faces looking forward (house front)
    let spray = M.s.y * smoothstep(-0.2, 0.6, fu) * mix(1.0, fwd + 0.4 * side, 1.0 - hullZ)
              * exp(-max(lp.y - deck, 0.0) / (3.0 + 9.0 * M.s.y));
    let seaK = clamp(F.shipP2.w / 5.0 + F.windP[0].z / 18.0, 0.0, 1.0);
    let bandW = seaK * (1.0 - smoothstep(0.2, 0.6 + 0.004 * F.windP[0].z * F.windP[0].z + 0.6 * max(fu, 0.0), lp.y)) * side;
    let wet = clamp(max(max(rainW, spray), bandW), 0.0, 1.0);
    let flatK = smoothstep(0.6, 0.9, up);
    let rv = gnoise(vec2f(a * 6.0, lp.y * 0.8 + F.camPos.w * 1.3)) + 0.5 * gnoise(vec2f(a * 13.0, lp.y * 0.3 + F.camPos.w * 0.9));
    let rivul = smoothstep(0.3, 0.6, rv) * side * wet * nearK;
    let puddle = smoothstep(0.05, 0.35, gnoise(lp.xz * 0.4) + 0.3 * gnoise(lp.xz * 1.7)) * flatK * wet;
    albedo *= mix(1.0, mix(0.8, 0.55, rust), wet) * (1.0 - 0.15 * rivul);
    rough = mix(rough, mix(0.2, 0.1, flatK), wet);
    rough = mix(rough, 0.04, max(rivul, puddle));
    N = normalize(mix(N, Ng, max(0.5 * wet, puddle)));
    metal *= 1.0 - 0.5 * wet;
  }
  if (M.p.y > 1.5) {
    // island terrain: tide-line bands, slope-based rock / scree / forest / heather, strata, wet and dry beach
    let wp = in.rel + F.camPos.xyz;
    let fwm = length(fwidth(wp.xz));                          // metres per pixel
    let n = rockNoise(wp);
    let clr = in.col.b;                                       // 1 = cleared round the lighthouse
    let slope = 1.0 - N.y;
    let bv = 1.0 - smoothstep(1.2, 6.0, fwm);                 // band detail fades into the average colour with distance
    // rock bump from the noise gradient (screen derivatives, no extra noise taps)
    let sx = dpdx(wp); let sy = dpdy(wp);
    let bR1 = cross(sy, N); let bR2 = cross(N, sx);
    let bDet = dot(sx, bR1);
    let bGrad = sign(bDet) * (dpdx(n) * bR1 + dpdy(n) * bR2);
    // strata: tilted bands across the faces, broken up by noise; vertical wet streaks below ledges
    let st = wp.y * 0.5 + wp.x * 0.06 + wp.z * 0.045 + n * 1.5;
    let band = 0.5 + 0.5 * sin(st * 6.2832) * (0.6 + 0.4 * sin(st * 2.3 + 1.1));
    let streak = smoothstep(0.1, 0.5, gnoise(vec2f(wp.x * 0.7 + wp.z * 0.55, wp.y * 0.045)));
    var rock = vec3f(0.115, 0.11, 0.100) * (0.6 + 0.8 * smoothstep(-0.6, 0.8, n));
    rock *= mix(1.0, 0.72 + 0.5 * band, smoothstep(0.25, 0.6, slope));
    rock *= mix(1.0, 0.6, streak * smoothstep(0.4, 0.75, slope) * 0.8);
    rock = mix(rock, vec3f(0.05, 0.06, 0.03), smoothstep(0.35, 0.6, N.y + n * 0.1) * 0.7);   // moss and scrub on ledges
    let canopy = gnoise(wp.xz * 0.09) * 0.6 + gnoise(wp.xz * 0.31 + vec2f(5.1, 2.7)) * 0.4;
    let patchN = gnoise(wp.xz * 0.004 + vec2f(1.7, 9.2));
    var forest = mix(vec3f(0.022, 0.04, 0.014), vec3f(0.06, 0.075, 0.025), smoothstep(-0.4, 0.6, patchN));
    forest *= 0.55 + 0.75 * smoothstep(-0.5, 0.7, canopy);
    var grassy = mix(vec3f(0.09, 0.1, 0.04), vec3f(0.16, 0.14, 0.07), smoothstep(-0.3, 0.7, patchN));
    let heath = mix(vec3f(0.075, 0.056, 0.03), vec3f(0.05, 0.034, 0.034), smoothstep(-0.2, 0.5, gnoise(wp.xz * 0.011 + vec2f(8.0, 2.0))));
    grassy = mix(grassy, heath, smoothstep(-0.1, 0.45, patchN) * smoothstep(90.0, 160.0, wp.y));   // heather moor higher up
    let up = N.y;
    let tw = wp.y + n * 0.6;
    var veg = smoothstep(0.5, 0.72, up + n * 0.08) * (1.0 - smoothstep(220.0, 420.0, wp.y + n * 40.0));
    veg *= smoothstep(2.2, 4.6, wp.y + n * 1.2) * (1.0 - clr);                                   // nothing grows in the splash zone
    var t = mix(rock, mix(forest, grassy, smoothstep(140.0, 260.0, wp.y + n * 30.0)), veg);
    t = mix(t, grassy * 0.8, clr * (1.0 - smoothstep(0.7, 0.95, slope)));                         // lighthouse grounds: short grass
    // scree: coarse pale talus on the middle slopes and below the cliffs
    let scree = smoothstep(0.26, 0.42, slope) * (1.0 - smoothstep(0.5, 0.64, slope)) * (1.0 - smoothstep(160.0, 330.0, wp.y)) * (1.0 - veg * 0.9);
    t = mix(t, vec3f(0.17, 0.16, 0.145) * (0.6 + 0.8 * smoothstep(-0.3, 0.6, gnoise(wp.xz * 2.3 + wp.y * 0.4))), scree * 0.75);
    // tide line on rock: kelp, dark wet rock, pale barnacles, black splash-zone lichen, orange lichen patches
    let kelp = 1.0 - smoothstep(-0.3, 0.55, tw);
    let wetB = 1.0 - smoothstep(1.0, 2.1, tw);
    let barn = smoothstep(1.0, 1.7, tw) * (1.0 - smoothstep(2.7, 3.9, tw)) * smoothstep(-0.5, 0.2, gnoise(wp.xz * 1.9 + wp.y * 1.1));
    let spl = smoothstep(2.6, 3.6, tw) * (1.0 - smoothstep(6.5, 9.0, tw));
    let orng = smoothstep(7.0, 9.0, tw) * (1.0 - smoothstep(16.0, 24.0, tw)) * smoothstep(0.25, 0.6, gnoise(wp.xz * 0.5 + wp.y * 0.3)) * smoothstep(0.2, 0.5, slope);
    var tide = mix(rock, vec3f(0.03, 0.028, 0.02), wetB * 0.9);                 // wet dark rock
    tide = mix(tide, vec3f(0.19, 0.185, 0.17), barn * 0.85);                    // barnacles
    tide = mix(tide, vec3f(0.028, 0.03, 0.028), spl * 0.8);                     // black lichen
    tide = mix(tide, vec3f(0.2, 0.09, 0.02), orng * 0.55);                      // orange lichen
    tide = mix(tide, vec3f(0.035, 0.03, 0.012), kelp);                          // brown kelp and wrack
    let tideM = (1.0 - smoothstep(9.0, 14.0, wp.y)) * mix(0.4, 1.0, bv);
    t = mix(t, tide, tideM * (1.0 - smoothstep(0.78, 0.92, up) * 0.0));
    // beach: pale dry sand above, dark glossy wet sand below, a wrack line between
    let sandN = 0.85 + 0.2 * n;
    let wetS = 1.0 - smoothstep(0.9, 1.7, tw);
    let wrack = (1.0 - smoothstep(0.0, 0.35, abs(tw - 1.7))) * smoothstep(-0.3, 0.4, gnoise(wp.xz * 0.8));
    var sand = vec3f(0.38, 0.35, 0.28) * sandN;
    sand = mix(sand, vec3f(0.12, 0.105, 0.085) * sandN, wetS);
    sand = mix(sand, vec3f(0.03, 0.025, 0.012), wrack * 0.8);
    let beach = (1.0 - smoothstep(2.5, 7.0, wp.y + n * 2.5)) * smoothstep(0.8, 0.93, up);
    t = mix(t, sand, beach);
    t *= mix(0.6, 1.0, smoothstep(-0.5, 1.2, wp.y));
    albedo = t;
    rough = mix(0.95, 0.5, 1.0 - smoothstep(-0.5, 1.2, wp.y));
    rough = mix(rough, 0.28, max(wetB * 0.8, kelp) * (1.0 - veg) * tideM * mix(0.4, 1.0, 1.0 - beach) + wetS * beach * 0.7);
    // rock surface bump (not on soft ground, fading with distance)
    let bump = (1.0 - veg) * (1.0 - beach) * (1.0 - clr) * (1.0 - smoothstep(2.0, 14.0, fwm)) * smoothstep(0.3, 0.6, slope);
    N = normalize(abs(bDet) * N - 0.6 * bump * bGrad);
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
  var emis = vec3f(0.0);
  if (M.p.y > 1.5 && in.uv.x > 0.5) {
    // lighthouse tower and keeper's house: painted by vertex colour; the lantern glass glows when the lamp is lit
    albedo = in.col; rough = 0.6; metal = 0.0;
    N = select(normalize(in.n), -normalize(in.n), !ff);
    if (in.uv.x > 1.5) {
      let on = max(smoothstep(0.0, 0.5, F.night.x), 0.55 * F.storm.x);
      emis = vec3f(1.0, 0.8, 0.45) * 30.0 * on;
      albedo = vec3f(0.03, 0.03, 0.03) + emis * 0.0;
      rough = 0.15;
    }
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
  var col = direct + ambD + ambS + emis;
  // lightning: point light at the strike
  if (M.p.z > 0.0) {
    let dl = M.q.xyz - in.rel;
    let d2 = dot(dl, dl);
    let ld = dl * inverseSqrt(d2);
    col += albedo * max(dot(N, ld), 0.0) * M.p.z * vec3f(0.75, 0.82, 1.0) / (1.0 + d2 / (M.q.w * M.q.w));
    if (M.p.x > 0.5) {
      // glossy highlight of the deck lamp (and lightning) on the ship: shows on wet paint at night
      let H2 = normalize(V + ld);
      let nl2 = max(dot(N, ld), 0.0);
      let dh = max(dot(N, H2), 0.0) * max(dot(N, H2), 0.0) * (a2 - 1.0) + 1.0;
      let F2 = F0 + (1.0 - F0) * pow(1.0 - max(dot(V, H2), 0.0), 5.0);
      let V2 = 0.25 / ((nl2 * (1.0 - k) + k) * (NdV * (1.0 - k) + k));
      col += min(a2 / (PI * dh * dh), 400.0) * V2 * F2 * nl2 * PI * M.p.z * vec3f(0.75, 0.82, 1.0) / (1.0 + d2 / (M.q.w * M.q.w));
    }
  }
  // aerial perspective + low sea mist (same as the ocean)
  let T = exp(-max(F.fogExt.rgb, vec3f(F.fogExt.w)) * dist);
  let fogCol = skyAtmo(normalize(vec3f(-V.x, 0.002, -V.z)));
  col = col * T + fogCol * (1.0 - T);
  if (M.p.w > 0.0) {
    let wy = in.rel.y + F.camPos.y;
    let m = (1.0 - exp(-max(dist - 700.0, 0.0) * M.p.w * 0.001)) * exp(-max(wy, 0.0) / 140.0);
    // in storm weather the island's low mist is rain-grey like the sky behind it, not pale horizon haze
    let mc = select(fogCol * 1.05, mix(fogCol * 1.05, hillMistCol(-V, fogCol), F.storm.x), M.p.y > 0.5);
    col = mix(col, mc, clamp(m, 0.0, 0.96));
  }
  if (M.p.y > 0.5) { col = mix(col, hillMistCol(-V, fogCol), hillMist(in.rel + F.camPos.xyz, dist)); }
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
  col = mix(col, hillMistCol(-V, fogCol), hillMist(in.rel + F.camPos.xyz, dist));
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
  let refl = pa.y > 19.5 && pa.y < 29.5;
  let isLamp = pa.y > 9.5 && pa.y < 29.5;
  if (refl) { R *= 0.3; U *= 2.5; hv = vec3f(0.0); }   // a light's reflection: a tall flickering streak
  if (isLamp && !refl) { let wg = 1.0 + 2.2 * fract(pa.y); R *= wg; U *= wg; }   // halo grows in wet air
  if (isLamp) { hv = vec3f(0.0); }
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
  if (in.a.y > 9.5 && in.a.y < 29.5) {
    // ship lights (additive: alpha 0). 10+ = the lamp and its halo, 20+ = its reflection on the sea; the fraction = wet air
    let refl = in.a.y > 19.5;
    let wet = fract(in.a.y);
    let lc = lightCol(floor(in.a.y) - select(10.0, 20.0, refl));
    let wg = 1.0 + 2.2 * wet;
    // core, a glare that widens in wet air, and a faint veil (droplets scatter the lamp all around it)
    var g = exp(-r2 * 60.0 * wg * wg) * 12.0 + exp(-r2 * 7.0) * (0.5 + 0.9 * wet) + wet * 0.22 * (1.0 - r2) * (1.0 - r2);
    if (refl) {
      // the reflection in a rippled sea: broken into dashes, slope-jittered sideways, wider and more broken with wind
      let t = F.camPos.w; let rough = clamp(F.windP[0].z / 20.0, 0.0, 1.0);
      let yy = in.uv.y;
      let xx = in.uv.x + gnoise(vec2f(yy * 7.0 - t * 1.5, in.a.y * 3.1)) * (0.15 + 0.6 * rough);
      let n = 0.5 + 0.5 * (gnoise(vec2f(yy * 11.0 - t * 2.4, in.a.y)) * 0.6 + gnoise(vec2f(yy * 27.0 + t * 3.7, in.a.y * 1.7)) * 0.4);
      let brk = mix(1.0, smoothstep(0.25, 0.75, n) * 1.7, 0.3 + 0.65 * rough);
      g = exp(-xx * xx * (10.0 - 6.0 * rough * abs(yy))) * pow(1.0 - abs(yy), 1.2) * brk * 0.9;
    }
    return vec4f(lc * g * in.a.x * 3.0, 0.0);
  }
  if (in.a.y > 29.5) {
    // funnel exhaust: a thin light-grey diesel haze, torn into wisps, lit by the sky and sun
    let clump = gnoise(in.uv * 2.1 + in.a.y * 31.0) * 0.6 + gnoise(in.uv * 4.7 + in.a.y * 13.0) * 0.4;
    let a = in.a.x * (1.0 - r2) * (1.0 - r2) * smoothstep(-0.25, 0.55, clump);
    if (a < 0.003) { discard; }
    let dist0 = length(in.rel);
    let V0 = -in.rel / dist0;
    let sunE0 = smoothstep(-0.012, 0.006, F.sunDir.y) * sunIlluminance() * sunVis[0];
    let amb1 = textureSampleLevel(envCube, sampC, vec3f(0.0, 1.0, 0.0), ENV_MAXMIP).rgb;
    var cs = vec3f(0.5, 0.49, 0.48) * (sunE0 * 0.35 / PI + amb1 * 1.3);
    // a thin haze mostly passes and scatters the light behind it: never darker than a light veil over the sky
    let bgS = textureSampleLevel(envCube, sampC, -V0, 3.0).rgb;
    cs = mix(cs, bgS * 0.97, 0.55);
    let Ts = exp(-max(F.fogExt.rgb, vec3f(F.fogExt.w)) * dist0);
    cs = cs * Ts + skyAtmo(normalize(vec3f(-V0.x, 0.002, -V0.z))) * (1.0 - Ts);
    return vec4f(cs * a, a);
  }
  let dist = length(in.rel);
  let V = -in.rel / dist;
  let L = F.sunDir.xyz;
  let sunE = smoothstep(-0.012, 0.006, F.sunDir.y) * sunIlluminance() * sunVis[0];
  let amb0 = textureSampleLevel(envCube, sampC, vec3f(0.0, 1.0, 0.0), ENV_MAXMIP).rgb;
  // [swarm:motion] spume: a clump of white water (slam sheets, green water, prop churn), soft broken edge
  if (in.a.y > 3.95) {
    let cl = gnoise(in.uv * 1.7 + in.a.y * 31.0) * 0.55 + gnoise(in.uv * 4.3 + in.a.y * 13.0) * 0.45;
    let spa = in.a.x * (1.0 - smoothstep(0.35, 1.0, r2)) * smoothstep(-0.55, 0.35, cl - r2 * 0.6);
    if (spa < 0.01) { discard; }
    let dists = length(in.rel);
    let Vs = -in.rel / dists;
    var cs = vec3f(0.94, 0.97, 0.98) * (sunE * (0.55 + 1.2 * pow(max(dot(L, -Vs), 0.0), 6.0)) / PI + amb0 * 1.9) * (0.8 + 0.25 * cl);
    let Ts = exp(-max(F.fogExt.rgb, vec3f(F.fogExt.w)) * dists);
    cs = cs * Ts + skyAtmo(normalize(vec3f(-Vs.x, 0.002, -Vs.z))) * (1.0 - Ts);
    return vec4f(cs * spa, spa);
  }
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
