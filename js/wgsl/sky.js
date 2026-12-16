// Physically based atmosphere (Hillaire 2020 style LUTs) + procedural cloud deck.
import { FRAME_WGSL, ATMO_CORE_WGSL, NOISE_WGSL, SKY_W, SKY_H, ENV_SIZE } from './common.js';

const ATMO_UNIFORM = /* wgsl */ `
struct AtmoP { haze: vec4f };   // x = mie multiplier
@group(0) @binding(0) var<uniform> A: AtmoP;
`;

export const TRANS_LUT = ATMO_CORE_WGSL + ATMO_UNIFORM + /* wgsl */ `
@group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= TRANS_W || f32(id.y) >= TRANS_H) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(TRANS_W, TRANS_H);
  let rm = transUVToRMu(uv);
  let ro = vec3f(0.0, rm.x, 0.0);
  let rd = vec3f(sqrt(max(0.0, 1.0 - rm.y * rm.y)), rm.y, 0.0);
  let tMax = raySphere(ro, rd, RT).y;
  var od = vec3f(0.0);
  let STEPS = 64u;
  let dt = tMax / f32(STEPS);
  for (var i = 0u; i < STEPS; i++) {
    let p = ro + rd * ((f32(i) + 0.5) * dt);
    od += medium(length(p) - RG, A.haze.x).ext * dt;
  }
  textureStore(dst, id.xy, vec4f(exp(-od), 1.0));
}
`;

export const MS_LUT = ATMO_CORE_WGSL + ATMO_UNIFORM + /* wgsl */ `
@group(0) @binding(1) var transLUT: texture_2d<f32>;
@group(0) @binding(2) var sampC: sampler;
@group(0) @binding(3) var dst: texture_storage_2d<rgba16float, write>;

fn sampleTrans(r: f32, mu: f32) -> vec3f {
  return textureSampleLevel(transLUT, sampC, transRMuToUV(r, mu), 0.0).rgb;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= MS_SIZE || f32(id.y) >= MS_SIZE) { return; }
  var uv = (vec2f(id.xy) + 0.5) / MS_SIZE;
  uv = vec2f(fromSubUvsToUnit(uv.x, MS_SIZE), fromSubUvsToUnit(uv.y, MS_SIZE));
  let cosSun = uv.x * 2.0 - 1.0;
  let h = max(uv.y * (RT - RG), 0.01);
  let r = RG + h;
  let ro = vec3f(0.0, r, 0.0);
  let sun = vec3f(sqrt(max(0.0, 1.0 - cosSun * cosSun)), cosSun, 0.0);
  var Lsum = vec3f(0.0);
  var Fsum = vec3f(0.0);
  let SQ = 8u;
  let STEPS = 20u;
  for (var a = 0u; a < SQ; a++) {
    for (var b = 0u; b < SQ; b++) {
      let th = acos(1.0 - 2.0 * (f32(b) + 0.5) / f32(SQ));
      let ph = 2.0 * PI * (f32(a) + 0.5) / f32(SQ);
      let rd = vec3f(sin(th) * cos(ph), cos(th), sin(th) * sin(ph));
      let tTop = raySphere(ro, rd, RT);
      let tGr = raySphere(ro, rd, RG);
      var tMax = tTop.y;
      let hitG = tGr.x > 0.0;
      if (hitG) { tMax = tGr.x; }
      let dt = tMax / f32(STEPS);
      var T = vec3f(1.0);
      var L = vec3f(0.0);
      var Fms = vec3f(0.0);
      for (var s = 0u; s < STEPS; s++) {
        let p = ro + rd * ((f32(s) + 0.5) * dt);
        let pr = length(p);
        let m = medium(pr - RG, A.haze.x);
        let scat = m.rayS + vec3f(m.mieS);
        let Ts = exp(-m.ext * dt);
        let smu = dot(p, sun) / pr;
        var sunT = sampleTrans(pr, smu);
        if (sunBelowHorizon(pr, smu)) { sunT = vec3f(0.0); }
        let ext = max(m.ext, vec3f(1e-9));
        let S = scat * sunT / (4.0 * PI);
        L += T * (S - S * Ts) / ext;
        Fms += T * (scat - scat * Ts) / ext;
        T *= Ts;
      }
      if (hitG) {
        let pg = ro + rd * tMax;
        let ng = normalize(pg);
        let smu = dot(ng, sun);
        L += T * sampleTrans(RG, smu) * max(smu, 0.0) * 0.06 / PI;
      }
      Lsum += L;
      Fsum += Fms;
    }
  }
  let invN = 1.0 / f32(SQ * SQ);
  let L2 = Lsum * invN;
  let fms = Fsum * invN;
  textureStore(dst, id.xy, vec4f(L2 / (1.0 - fms), 1.0));
}
`;

// Sky-view LUT, recomputed every frame (sun / camera altitude may change).
export const SKYVIEW_LUT = FRAME_WGSL + ATMO_CORE_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var transLUT: texture_2d<f32>;
@group(0) @binding(2) var msLUT: texture_2d<f32>;
@group(0) @binding(3) var sampC: sampler;
@group(0) @binding(4) var dst: texture_storage_2d<rgba16float, write>;
const SKY_W: f32 = ${SKY_W}.0;
const SKY_H: f32 = ${SKY_H}.0;

fn sampleTrans(r: f32, mu: f32) -> vec3f {
  return textureSampleLevel(transLUT, sampC, transRMuToUV(r, mu), 0.0).rgb;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= SKY_W || f32(id.y) >= SKY_H) { return; }
  var uv = (vec2f(id.xy) + 0.5) / vec2f(SKY_W, SKY_H);
  uv = vec2f(fromSubUvsToUnit(uv.x, SKY_W), fromSubUvsToUnit(uv.y, SKY_H));
  let haze = F.atmo.x;
  let r = RG + F.atmo.y;
  let vHorizon = rhoOf(r);
  let cosBeta = vHorizon / r;
  let beta = acos(clamp(cosBeta, -1.0, 1.0));
  let zha = PI - beta;
  var vza: f32;
  if (uv.y < 0.5) {
    var coord = 2.0 * uv.y;
    coord = 1.0 - coord;
    coord *= coord;
    coord = 1.0 - coord;
    vza = zha * coord;
  } else {
    var coord = uv.y * 2.0 - 1.0;
    coord *= coord;
    vza = zha + beta * coord;
  }
  let vzc = cos(vza);
  let vzs = sin(vza);
  let cx = uv.x * uv.x;
  let lvc = -(cx * 2.0 - 1.0);
  let lvs = sqrt(max(0.0, 1.0 - lvc * lvc));
  let rd = vec3f(vzs * lvc, vzc, vzs * lvs);
  let smu = F.sunDir.y;
  let sun = vec3f(sqrt(max(0.0, 1.0 - smu * smu)), smu, 0.0);
  let ro = vec3f(0.0, r, 0.0);

  let tTop = raySphere(ro, rd, RT);
  let tGr = raySphere(ro, rd, RG);
  var tMax = tTop.y;
  if (tGr.x > 0.0) { tMax = tGr.x; }
  let cosT = dot(rd, sun);
  let pR = phaseRayleigh(cosT);
  let pM = phaseMie(cosT, 0.84);
  var L = vec3f(0.0);
  var T = vec3f(1.0);
  let STEPS = 48u;
  var tPrev = 0.0;
  for (var i = 0u; i < STEPS; i++) {
    let fa = (f32(i) + 1.0) / f32(STEPS);
    let tn = tMax * fa * fa;
    let dt = tn - tPrev;
    let t = tPrev + dt * 0.3;
    tPrev = tn;
    let p = ro + rd * t;
    let pr = length(p);
    let h = pr - RG;
    let m = medium(h, haze);
    let pmu = dot(p, sun) / pr;
    var sunT = sampleTrans(pr, pmu);
    if (sunBelowHorizon(pr, pmu)) { sunT = vec3f(0.0); }
    let msuv = vec2f(fromUnitToSubUvs(pmu * 0.5 + 0.5, MS_SIZE), fromUnitToSubUvs(clamp(h / (RT - RG), 0.0, 1.0), MS_SIZE));
    let ms = textureSampleLevel(msLUT, sampC, msuv, 0.0).rgb;
    let S = sunT * (m.rayS * pR + vec3f(m.mieS * pM)) + ms * (m.rayS + vec3f(m.mieS));
    let Ts = exp(-m.ext * dt);
    let ext = max(m.ext, vec3f(1e-9));
    L += T * (S - S * Ts) / ext;
    T *= Ts;
  }
  textureStore(dst, id.xy, vec4f(L, 1.0));
}
`;

// Functions for rendering the sky (background, env cube, ocean fog).
// Requires: F (Frame), transLUT, skyLUT, sampC declared by the including module.
export const SKY_RENDER_FUNCS = NOISE_WGSL + /* wgsl */ `
const SKY_W: f32 = ${SKY_W}.0;
const SKY_H: f32 = ${SKY_H}.0;

fn camR() -> f32 { return RG + F.atmo.y; }
// volumetric cloud coverage (world km), shared with the surfaces for cloud shadows
fn covField(xz: vec2f) -> f32 {
  let cs = F.windP[1];
  let t = F.cloudP.w;
  var q = xz * cs.x + vec2f(t * 0.004, t * 0.0012);
  q += vec2f(gnoise(q * 0.31 + vec2f(1.7, 9.2)), gnoise(q * 0.31 + vec2f(8.3, 2.8))) * cs.w;
  var c = gnoise(q * vec2f(1.0, cs.y)) * 0.62 + gnoise(q * 2.07 + vec2f(5.1, 1.9)) * 0.30 + gnoise(q * 4.3 + vec2f(2.2, 7.4)) * 0.14;
  c += gnoise(xz * 0.045 + vec2f(3.1, 1.3)) * 0.45;   // large-scale clustering
  return c + 0.5;
}
// sun visibility under the cumulus deck at a world point (m): drifting cloud shadows
fn cloudShadow(wp: vec3f) -> f32 {
  if (F.vcl.x < 0.5 || F.sunDir.y < 0.02) { return 1.0; }
  let hm = F.vcl.y + 0.25 * (F.vcl.z - F.vcl.y);
  let L = F.sunDir.xyz;
  let pk = wp.xz * 0.001 + L.xz * (hm - wp.y * 0.001) / L.y;
  let e = covField(pk) - (1.0 - F.cloudP.y) - 0.04;
  return 1.0 - 0.88 * smoothstep(-0.08, 0.2, e);
}


fn sampleTrans(r: f32, mu: f32) -> vec3f {
  return textureSampleLevel(transLUT, sampC, transRMuToUV(r, mu), 0.0).rgb;
}

fn sunIlluminance() -> vec3f {
  return sampleTrans(camR(), F.sunDir.y) * F.sunDir.w;
}

fn skyViewUV(dir: vec3f) -> vec2f {
  let r = camR();
  let vHorizon = rhoOf(r);
  let cosBeta = vHorizon / r;
  let beta = acos(clamp(cosBeta, -1.0, 1.0));
  let zha = PI - beta;
  let vzc = clamp(dir.y, -1.0, 1.0);
  var uv: vec2f;
  if (vzc >= -cosBeta) {
    var coord = acos(vzc) / zha;
    coord = 1.0 - coord;
    coord = sqrt(max(coord, 0.0));
    coord = 1.0 - coord;
    uv.y = coord * 0.5;
  } else {
    var coord = (acos(vzc) - zha) / beta;
    coord = sqrt(max(coord, 0.0));
    uv.y = coord * 0.5 + 0.5;
  }
  let dl = length(dir.xz);
  let sl = length(F.sunDir.xz);
  var lvc = 1.0;
  if (dl > 1e-6 && sl > 1e-6) { lvc = clamp(dot(dir.xz, F.sunDir.xz) / (dl * sl), -1.0, 1.0); }
  uv.x = sqrt(max(-lvc * 0.5 + 0.5, 0.0));
  return vec2f(fromUnitToSubUvs(uv.x, SKY_W), fromUnitToSubUvs(uv.y, SKY_H));
}

fn skyAtmo(dir: vec3f) -> vec3f {
  return textureSampleLevel(skyLUT, sampC, skyViewUV(dir), 0.0).rgb * F.sunDir.w;
}
`;

// Clouds + full sky radiance (needs the same bindings as SKY_RENDER_FUNCS).
export const SKY_CLOUD_FUNCS = /* wgsl */ `

// ---- clouds -------------------------------------------------------------
// Two thin, light-aware layers: broken low cumulus with cauliflower edges (2 km) and
// high cirrus wisps (7 km). Each is shaded with self-shadowing towards the sun, bright
// sun-facing rims, silver linings on thin back-lit parts and warm multiple scattering.
const CLOUD_ROT: mat2x2f = mat2x2f(0.8, 0.6, -0.6, 0.8);
// fbm whose octaves fade once smaller than the pixel footprint fp (noise units);
// 'billow' turns the small octaves into bulgy |noise| for cauliflower-like edges
fn cloudFbm(p: vec2f, fp: f32, oct: i32, billow: f32) -> f32 {
  var s = 0.0;
  var a = 0.5;
  var q = p;
  var f = 1.0;
  for (var i = 0; i < oct; i++) {
    // fade octaves well before they reach pixel size (half-res buffer) -> no shimmer in motion
    let w = 1.0 - smoothstep(0.08, 0.28, fp * f);
    var n = gnoise(q);
    if (i >= 2) { n = mix(n, abs(n) * 2.0 - 0.38, billow); }
    s += a * n * w;
    q = CLOUD_ROT * q * 2.03 + vec2f(13.1, 7.7);
    f *= 2.03;
    a *= 0.5;
  }
  return s;
}
// Signed "edge" functions (cloud where > 0) and their density ramps. The edge value is
// what the sky pass differentiates (fwidth) to anti-alias the cloud silhouettes analytically.
fn lowEdge(q: vec2f, fp: f32, oct: i32) -> f32 {
  let t = F.cloudP.w;
  // shape controls (windP[1]): x = cell frequency per km, y = stretch, z = billow, w = warp
  let cs = F.windP[1];
  var p = q * cs.x + vec2f(t * 0.004, t * 0.0012);
  let w = vec2f(gnoise(p * 0.3 + vec2f(1.7, 9.2)), gnoise(p * 0.3 + vec2f(8.3, 2.8)));
  p += w * cs.w;
  // elongated cells (cloud streets) or round cumulus heaps, billowy small scales for ragged edges
  let base = cloudFbm(p * vec2f(1.0, cs.y), fp * 0.65 * cs.x / 0.38, oct, cs.z) * 1.3 + 0.5;
  let large = gnoise(q * 0.05 + vec2f(3.1, 1.3)) * 0.7;
  return base + large - (1.0 - F.cloudP.y);
}
fn lowSoft(fp: f32) -> f32 { return 0.38 + min(fp * 0.65, 1.0) * 0.3; }
fn lowDensity(q: vec2f, fp: f32, oct: i32) -> f32 {
  return clamp(lowEdge(q, fp, oct) / lowSoft(fp), 0.0, 1.0);
}
fn highEdge(q: vec2f, fp: f32, oct: i32) -> f32 {
  let t = F.cloudP.w;
  // altostratus deck: smooth, slightly fibrous
  let p = CLOUD_ROT * (q * vec2f(0.09, 0.20)) + vec2f(t * 0.0015, 0.0);
  let n = cloudFbm(p, fp * 0.2, oct, 0.0) * 1.25 + 0.5;
  let big = gnoise(q * 0.012 + vec2f(7.0, 3.0)) * 0.6;
  return n + big - (1.0 - F.atmo.z);
}
fn highSoft(fp: f32) -> f32 { return 0.85 + min(fp * 0.2, 1.0) * 0.3; }
fn highDensity(q: vec2f, fp: f32, oct: i32) -> f32 {
  return clamp(highEdge(q, fp, oct) / highSoft(fp), 0.0, 1.0);
}

struct CloudHit { t: f32, q: vec2f, mu: f32, up: vec3f };
fn hitLayer(dir: vec3f, hc: f32) -> CloudHit {
  var h: CloudHit;
  let ro = vec3f(0.0, camR(), 0.0);
  h.t = raySphere(ro, dir, RG + hc).y;
  let p = ro + dir * h.t;
  h.up = p / length(p);
  h.q = p.xz + F.camPos.xz * 0.001;
  h.mu = max(dot(h.up, dir), 0.03);
  return h;
}

// d: density at the hit; s1..s3: densities 80 m / 250 m / 600 m towards the sun
fn shadeLayer(dir: vec3f, h: CloudHit, hc: f32, d: f32, s1: f32, s2: f32, s3: f32, sigma: f32, g: f32) -> vec4f {
  let tau = d * sigma / h.mu;
  let alpha = 1.0 - exp(-tau);
  let tauS = (d * 0.5 + s1 * 0.6 + s2 + s3 * 0.7) * sigma * 0.55;
  let Ts = exp(-tauS);
  let sunC = sampleTrans(RG + hc, dot(h.up, F.sunDir.xyz)) * F.sunDir.w;
  let cosT = dot(dir, F.sunDir.xyz);
  let ph = mix(phaseHG(cosT, g), phaseHG(cosT, -0.2), 0.25);
  let fwd = smoothstep(-0.2, 0.7, cosT);
  // single scattering: reflected when front-lit, transmitted through thin parts when back-lit
  let single = sunC * Ts * ph * mix(alpha * 0.55, tau * exp(-tau) * 2.2, fwd) * 3.0;
  // edges where density falls off towards the sun catch direct light
  let rim = clamp((d - s1) * 2.5, 0.0, 1.0);
  // multiple scattering: a low sun lights cloud tops and sun-facing flanks, not the bases we
  // see from below, so diffused sunlight shows mostly when looking towards the sun
  let toward = smoothstep(-0.3, 0.9, cosT);
  let ms = sunC * (0.025 + 0.22 * rim) * mix(1.0, Ts, 0.5) * alpha * (0.25 + 0.75 * toward);
  // bases are lit by the sky from the sides/below (horizon band + sea), cooler than the tops
  let amb = (skyAtmo(normalize(vec3f(dir.x, 0.03, dir.z))) * 0.26 + skyAtmo(vec3f(0.0, 1.0, 0.0)) * 0.42)
            * alpha * (1.0 - 0.35 * d);
  return vec4f(single + ms + amb, alpha);
}

// returns (premultiplied radiance, fraction of the background sky hidden)
// aa: per-layer edge change per pixel (fwidth of the edge function); negative = estimate it
// from the pixel footprint (compute passes, which have no derivatives)
fn cloudLayers(dir: vec3f, pixAng: f32, aa: vec2f, sunT: ptr<function, f32>) -> vec4f {
  *sunT = 1.0;
  if (dir.y <= 0.0) { return vec4f(0.0); }
  let sxz = F.sunDir.xz / max(length(F.sunDir.xz), 1e-4);
  var lo = vec4f(0.0);
  var loVis = 1.0;
  if (F.cloudP.y > 0.001) {
    let hc = F.cloudP.x;
    let h = hitLayer(dir, hc);
    // clear band near the horizon, where the low sun shines under the clouds
    let far = 1.0 - smoothstep(18.0, 36.0, h.t);
    if (far > 0.0) {
      let fp = h.t * pixAng / h.mu;
      let e = lowEdge(h.q, fp, 7);
      let d = clamp(e / lowSoft(fp), 0.0, 1.0) * far;
      if (d > 0.002) {
        let s1 = lowDensity(h.q + sxz * 0.08, fp, 5) * far;
        let s2 = lowDensity(h.q + sxz * 0.25, fp, 4) * far;
        let s3 = lowDensity(h.q + sxz * 0.6, fp, 3) * far;
        lo = shadeLayer(dir, h, hc, d, s1, s2, s3, F.cloudP.z, 0.75);
        // opacity saturates within a sliver of the density ramp, making a hard silhouette:
        // spread it over ~1.5 pixels
        let aw = select(fp * 0.38 * 2.5, aa.x, aa.x >= 0.0);
        lo *= smoothstep(0.0, aw * 1.5 + 1e-6, e);
        loVis = exp(-h.t * 0.02 * (0.6 + 0.4 * F.atmo.x));
      }
    }
  }
  var hi = vec4f(0.0);
  var hiVis = 1.0;
  if (F.atmo.z > 0.001) {
    let hc = 4.5;
    let h = hitLayer(dir, hc);
    let far = 1.0 - smoothstep(30.0, 70.0, h.t);
    if (far > 0.0) {
      let fp = h.t * pixAng / h.mu;
      let e = highEdge(h.q, fp, 6);
      let d = clamp(e / highSoft(fp), 0.0, 1.0) * far;
      if (d > 0.002) {
        let s1 = highDensity(h.q + sxz * 0.15, fp, 4) * far;
        let s2 = highDensity(h.q + sxz * 0.5, fp, 3) * far;
        hi = shadeLayer(dir, h, hc, d, s1, s2, s2, F.atmo.w, 0.80);
        let aw = select(fp * 0.2 * 2.5, aa.y, aa.y >= 0.0);
        hi *= smoothstep(0.0, aw * 1.5 + 1e-6, e);
        hiVis = exp(-h.t * 0.010 * (0.6 + 0.4 * F.atmo.x));
      }
    }
  }
  *sunT = (1.0 - lo.a) * (1.0 - hi.a);
  // low layer in front; aerial perspective fades each layer into the haze without making
  // it transparent to the layer behind
  let col = lo.rgb * loVis + hi.rgb * hiVis * (1.0 - lo.a);
  let hidden = lo.a * loVis + hi.a * hiVis * (1.0 - lo.a);
  return vec4f(col, hidden);
}

fn sunDisk(dir: vec3f) -> vec3f {
  let c = dot(dir, F.sunDir.xyz);
  let ang = sqrt(max(2.0 * (1.0 - c), 0.0));
  let pix = F.screen.w * 2.0 * length(F.camUp.xyz) * 0.75;
  let edge = 1.0 - smoothstep(SUN_ANG_R - pix, SUN_ANG_R + pix, ang);
  if (edge <= 0.0) { return vec3f(0.0); }
  let x = min(ang / SUN_ANG_R, 1.0);
  let mu = sqrt(max(1.0 - x * x, 0.0));
  let limb = vec3f(1.0) - vec3f(0.397, 0.503, 0.652) * (1.0 - mu);
  let rad = F.sunDir.w / (PI * SUN_ANG_R * SUN_ANG_R);
  return rad * limb * edge * sampleTrans(camR(), max(dir.y, -0.01));
}

fn skyRadiance(dirIn: vec3f, withSun: bool, pixAng: f32) -> vec3f {
  var dir = dirIn;
  dir.y = max(dir.y, 0.0005);
  dir = normalize(dir);
  var L = skyAtmo(dir);
  var sunT = 1.0;
  let cl = cloudLayers(dir, pixAng, vec2f(-1.0), &sunT);
  L = L * (1.0 - cl.a) + cl.rgb;
  if (withSun) { L += sunDisk(dir) * sunT; }
  return L;
}
`;

export const ENV_CUBE = FRAME_WGSL + ATMO_CORE_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var transLUT: texture_2d<f32>;
@group(0) @binding(2) var skyLUT: texture_2d<f32>;
@group(0) @binding(3) var sampC: sampler;
@group(0) @binding(4) var dst: texture_storage_2d_array<rgba16float, write>;
` + SKY_RENDER_FUNCS + SKY_CLOUD_FUNCS + /* wgsl */ `
const ENV: f32 = ${ENV_SIZE}.0;
fn faceDir(face: u32, uv: vec2f) -> vec3f {
  let u = uv.x * 2.0 - 1.0;
  let v = uv.y * 2.0 - 1.0;
  switch (face) {
    case 0u: { return vec3f(1.0, -v, -u); }
    case 1u: { return vec3f(-1.0, -v, u); }
    case 2u: { return vec3f(u, 1.0, v); }
    case 3u: { return vec3f(u, -1.0, -v); }
    case 4u: { return vec3f(u, -v, 1.0); }
    default: { return vec3f(-u, -v, -1.0); }
  }
}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (f32(id.x) >= ENV || f32(id.y) >= ENV) { return; }
  // faces are refreshed round-robin: face = (frame + z) % 6
  let face = (u32(F.post.z) + id.z) % 6u;
  let dir = normalize(faceDir(face, (vec2f(id.xy) + 0.5) / ENV));
  var L: vec3f;
  if (dir.y >= 0.0) {
    L = skyRadiance(dir, false, 1.5708 / ENV * 1.5);
  } else {
    // below the horizon: what a reflected ray would see -> far, hazy ocean
    let hz = skyRadiance(normalize(vec3f(dir.x, 0.004, dir.z)), false, 1.5708 / ENV * 1.5);
    let body = F.waterCol.rgb * (sunIlluminance() * max(F.sunDir.y, 0.0) + skyAtmo(vec3f(0.0, 1.0, 0.0)) * 2.0);
    L = mix(hz * 0.75, body, clamp(-dir.y * 6.0, 0.0, 1.0));
  }
  textureStore(dst, id.xy, face, vec4f(L, 1.0));
}
`;

export const CUBE_MIPS = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d_array<f32>;
@group(0) @binding(1) var dst: texture_storage_2d_array<rgba16float, write>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(dst);
  if (id.x >= size.x || id.y >= size.y) { return; }
  let srcSize = vec2i(textureDimensions(src));
  let p = vec2i(id.xy) * 2;
  // 4x4 tent-ish filter for smoother roughness blur
  var acc = vec4f(0.0);
  var wsum = 0.0;
  for (var j = -1; j <= 2; j++) {
    for (var i = -1; i <= 2; i++) {
      let q = clamp(p + vec2i(i, j), vec2i(0), srcSize - 1);
      let w = select(1.0, 3.0, i == 0 || i == 1) * select(1.0, 3.0, j == 0 || j == 1);
      acc += textureLoad(src, q, id.z, 0) * w;
      wsum += w;
    }
  }
  textureStore(dst, id.xy, id.z, acc / wsum);
}
`;

// Cloud transmittance towards the sun (averaged over the solar disc), used to dim
// direct sunlight on the water when the sun is behind clouds.
export const SUN_VIS = FRAME_WGSL + ATMO_CORE_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var transLUT: texture_2d<f32>;
@group(0) @binding(2) var skyLUT: texture_2d<f32>;
@group(0) @binding(3) var sampC: sampler;
@group(0) @binding(4) var<storage, read_write> sunVis: array<f32, 4>;
` + SKY_RENDER_FUNCS + SKY_CLOUD_FUNCS + /* wgsl */ `
var<workgroup> part: array<f32, 8>;
// one ray per thread (7 rays across the disc), then a tiny reduction
@compute @workgroup_size(8)
fn main(@builtin(local_invocation_index) k: u32) {
  let sd = F.sunDir.xyz;
  let tx = normalize(cross(sd, vec3f(0.0, 1.0, 0.0)));
  let ty = cross(tx, sd);
  var t = 1.0;
  if (k < 7u) {
    let a = f32(k) * 0.8975979;
    let o = select(vec2f(cos(a), sin(a)) * 0.65, vec2f(0.0), k == 0u);
    let dir = normalize(sd + (tx * o.x + ty * o.y) * SUN_ANG_R);
    let cl = cloudLayers(dir, 0.0, vec2f(-1.0), &t);
  }
  part[k] = t;
  workgroupBarrier();
  if (k == 0u) {
    var acc = 0.0;
    for (var i = 0u; i < 7u; i++) { acc += part[i]; }
    sunVis[0] = acc / 7.0;
  }
}
`;

// ======================================================================================
// Night sky and storm sky extras (sky background pass only)
// ======================================================================================
// Low-precision ephemeris (Meeus, "Astronomical Algorithms", ch. 21/25/47 truncated; ~0.1 deg for
// the moon, which is far below a pixel of its 0.5 deg disc at our sizes).
const RAD = Math.PI / 180;
const norm3 = (v) => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
const radec = (a, d) => [Math.cos(d) * Math.cos(a), Math.cos(d) * Math.sin(a), Math.sin(d)];
function eclToEq(lam, bet, eps) {
  const x = Math.cos(bet) * Math.cos(lam), y = Math.cos(bet) * Math.sin(lam), z = Math.sin(bet);
  return [x, y * Math.cos(eps) - z * Math.sin(eps), y * Math.sin(eps) + z * Math.cos(eps)];
}
function sunMoonEq(jd) {
  const d = jd - 2451545.0;
  const eps = (23.439 - 4e-7 * d) * RAD;
  const g = (357.528 + 0.9856003 * d) * RAD;
  const L = (280.460 + 0.9856474 * d) * RAD;
  const sun = eclToEq(L + (1.915 * Math.sin(g) + 0.020 * Math.sin(2 * g)) * RAD, 0, eps);
  const Lm = (218.316 + 13.176396 * d) * RAD, Mm = (134.963 + 13.064993 * d) * RAD;
  const Fm = (93.272 + 13.229350 * d) * RAD, D = (297.850 + 12.190749 * d) * RAD;
  const lam = Lm + (6.289 * Math.sin(Mm) + 1.274 * Math.sin(2 * D - Mm) + 0.658 * Math.sin(2 * D)
    + 0.214 * Math.sin(2 * Mm) - 0.186 * Math.sin(g) - 0.114 * Math.sin(2 * Fm)) * RAD;
  const bet = (5.128 * Math.sin(Fm) + 0.281 * Math.sin(Mm + Fm) + 0.278 * Math.sin(Mm - Fm) + 0.173 * Math.sin(2 * D - Fm)) * RAD;
  const dist = 385001 - 20905 * Math.cos(Mm);   // km
  return { sun, moon: eclToEq(lam, bet, eps), dist, d };
}
// equatorial (of date) vector -> local east, up, north
function eqToENU(v, lst, lat) {
  const cl = Math.cos(lst), sl = Math.sin(lst), cp = Math.cos(lat), sp = Math.sin(lat);
  const c = v[0] * cl + v[1] * sl;
  return [-v[0] * sl + v[1] * cl, cp * c + sp * v[2], -sp * c + cp * v[2]];
}
// J2000 -> mean equator of date (IAU 1976 precession)
function precess(v, d) {
  const T = d / 36525, as = RAD / 3600;
  const ze = (2306.2181 * T + 0.30188 * T * T) * as, z = (2306.2181 * T + 1.09468 * T * T) * as, th = (2004.3109 * T - 0.42665 * T * T) * as;
  const a0 = Math.atan2(v[1], v[0]), d0 = Math.asin(Math.max(-1, Math.min(1, v[2])));
  const A = Math.cos(d0) * Math.sin(a0 + ze);
  const B = Math.cos(th) * Math.cos(d0) * Math.cos(a0 + ze) - Math.sin(th) * Math.sin(d0);
  const C = Math.sin(th) * Math.cos(d0) * Math.cos(a0 + ze) + Math.cos(th) * Math.sin(d0);
  return radec(Math.atan2(A, B) + z, Math.asin(Math.max(-1, Math.min(1, C))));
}
function skyAt(ms, latD, lonD) {
  const jd = ms / 86400000 + 2440587.5;
  const e = sunMoonEq(jd);
  const lst = ((280.46061837 + 360.98564736629 * e.d) * RAD) + lonD * RAD, lat = latD * RAD;
  const sun = eqToENU(e.sun, lst, lat);
  let moon = eqToENU(e.moon, lst, lat);
  // topocentric: the moon's parallax lowers it by up to ~1 deg
  const par = Math.asin(6378 / e.dist);
  const alt = Math.asin(moon[1]) - par * Math.sqrt(Math.max(0, 1 - moon[1] * moon[1]));
  const h = Math.hypot(moon[0], moon[2]) || 1;
  moon = [moon[0] / h * Math.cos(alt), Math.sin(alt), moon[2] / h * Math.cos(alt)];
  return { sun, moon, e, lst, lat };
}
// Sky state for a date and place. 'YYYY-MM-DD' (or '' = today): the darkest-sky hour of that night
// with the moon highest; a full ISO time is used as it is.
export function skyEphemeris(dateStr, latD, lonD) {
  let ms;
  if (dateStr && dateStr.length > 10) ms = Date.parse(dateStr);
  else {
    const day = dateStr ? Date.parse(dateStr + 'T12:00:00Z') : Date.now();
    const base = Math.floor(day / 86400000) * 86400000 + 12 * 3600000 - lonD / 15 * 3600000;   // local noon
    let best = -1e9, bestMs = base + 12 * 3600000, minSun = 1e9, minMs = bestMs;
    for (let m = 3 * 60; m <= 21 * 60; m += 10) {
      const t = base + m * 60000, s = skyAt(t, latD, lonD);
      if (s.sun[1] < minSun) { minSun = s.sun[1]; minMs = t; }
      if (s.sun[1] < Math.sin(-12 * RAD) && s.moon[1] > best) { best = s.moon[1]; bestMs = t; }
    }
    ms = best > Math.sin(3 * RAD) ? bestMs : minMs;
  }
  const s = skyAt(ms, latD, lonD);
  // J2000 basis -> ENU (precession + Earth rotation + latitude)
  const cols = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((b) => eqToENU(precess(b, s.e.d), s.lst, s.lat));
  const toENU = (v) => [0, 1, 2].map((r) => cols[0][r] * v[0] + cols[1][r] * v[1] + cols[2][r] * v[2]);
  const cosPsi = s.sun[0] * s.moon[0] + s.sun[1] * s.moon[1] + s.sun[2] * s.moon[2];
  const psi = Math.acos(Math.max(-1, Math.min(1, cosPsi)));
  const phaseAng = Math.atan2(149.6e6 * Math.sin(psi), s.e.dist - 149.6e6 * Math.cos(psi));   // sun-moon-earth angle
  const iD = Math.abs(phaseAng) / RAD;
  return {
    ms, cols, sun: s.sun, moon: s.moon, poleENU: eqToENU([0, 0, 1], s.lst, s.lat),
    ngp: toENU(radec(192.85948 * RAD, 27.12825 * RAD)), gc: toENU(radec(266.40500 * RAD, -28.93617 * RAD)),
    frac: (1 + Math.cos(phaseAng)) / 2,                                  // illuminated fraction
    rel: Math.pow(10, -0.4 * (0.026 * iD + 4e-9 * iD ** 4)),               // brightness / full moon
    angR: Math.asin(1737.4 / s.e.dist),
  };
}
// ENU -> scene (x east, y up, -z north) after turning the sky by dAz (rad, clockwise from north)
export function enuToScene(v, dAz) {
  const c = Math.cos(dAz), s = Math.sin(dAz);
  const e = v[0] * c + v[2] * s, n = v[2] * c - v[0] * s;
  return [e, v[1], -n];
}

// Star buffers from assets/sky/stars.bin: stars (2 vec4 per star: J2000 dir + flux, linear rgb)
// and a cube-face cell index (each star listed in every cell its glow can reach).
export const STAR_G = 20;
export function buildStars(buf) {
  const dv = new DataView(buf), n = Math.floor(buf.byteLength / 6);
  const stars = new Float32Array(Math.max(n, 1) * 8);
  const lists = Array.from({ length: 6 * STAR_G * STAR_G }, () => []);
  const M = 0.012;
  for (let i = 0; i < n; i++) {
    const ra = dv.getUint16(i * 6, true) / 65536 * 2 * Math.PI, dec = dv.getInt16(i * 6 + 2, true) / 32767 * Math.PI / 2;
    const mag = dv.getUint8(i * 6 + 4) / 25 - 2, bv = dv.getInt8(i * 6 + 5) / 50;
    const v = radec(ra, dec);
    // B-V -> temperature (Ballesteros 2012) -> blackbody colour (Helland fit), eye-desaturated
    const T = 4600 * (1 / (0.92 * bv + 1.7) + 1 / (0.92 * bv + 0.62)) / 100;
    const r = T <= 66 ? 255 : 329.7 * Math.pow(T - 60, -0.1332);
    const g = T <= 66 ? 99.47 * Math.log(T) - 161.1 : 288.1 * Math.pow(T - 60, -0.0755);
    const b = T >= 66 ? 255 : T <= 19 ? 0 : 138.5 * Math.log(T - 10) - 305.0;
    let c = [r, g, b].map((x) => Math.pow(Math.min(255, Math.max(0, x)) / 255, 2.2));
    const lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    c = c.map((x) => (x / lum) * 0.65 + 0.35);
    stars.set([v[0], v[1], v[2], Math.pow(10, -0.4 * mag), c[0], c[1], c[2], 0], i * 8);
    for (let f = 0; f < 6; f++) {
      const ax = f >> 1, sg = f & 1 ? -1 : 1, m = v[ax] * sg;
      if (m <= 0.3) continue;
      const u = v[(ax + 1) % 3] / m, w = v[(ax + 2) % 3] / m;
      const i0 = Math.max(0, Math.floor((u - M + 1) / 2 * STAR_G)), i1 = Math.min(STAR_G - 1, Math.floor((u + M + 1) / 2 * STAR_G));
      const j0 = Math.max(0, Math.floor((w - M + 1) / 2 * STAR_G)), j1 = Math.min(STAR_G - 1, Math.floor((w + M + 1) / 2 * STAR_G));
      if (i0 > STAR_G - 1 || j0 > STAR_G - 1 || i1 < 0 || j1 < 0) continue;
      for (let j = j0; j <= j1; j++) for (let k = i0; k <= i1; k++) lists[(f * STAR_G + j) * STAR_G + k].push(i);
    }
  }
  const nc = lists.length, total = lists.reduce((a, l) => a + l.length, 0);
  const cells = new Uint32Array(nc + 1 + Math.max(total, 1));
  let o = nc + 1;
  for (let c = 0; c < nc; c++) { cells[c] = o; for (const i of lists[c]) cells[o++] = i; }
  cells[nc] = o;
  return { stars, cells };
}

// WGSL for the sky background pass (bindings 4-7 of that pass).
export const SKY_NIGHT_WGSL = /* wgsl */ `
struct SkyX {
  r0: vec4f, r1: vec4f, r2: vec4f,  // rows of J2000 -> scene; w: star gain, time, Milky Way gain
  moon: vec4f,     // scene dir, w = radiance of the fully lit disc
  sunT: vec4f,     // true sun dir (scene), w = earthshine
  galX: vec4f,     // galactic centre dir (scene), w = 1 when the moon replaces the sun
  galZ: vec4f,     // north galactic pole (scene), w = airglow
  mNorth: vec4f,   // lunar north on the sky (scene), w = moon angular radius
  fl: array<vec4f, 4>,   // flashes: azimuth, elevation, half-width az, half-width el (rad)
  flI: vec4f,            // flash intensities
  storm: vec4f,          // rain shafts, scud, base mottling, -
};
@group(0) @binding(4) var<uniform> SX: SkyX;
@group(0) @binding(5) var<storage, read> starBuf: array<vec4f>;
@group(0) @binding(6) var<storage, read> starCells: array<u32>;
@group(0) @binding(7) var moonTex: texture_2d<f32>;
const STAR_G: f32 = ${STAR_G}.0;

fn hash11(x: f32) -> f32 { return fract(sin(x * 91.3458) * 47453.5453); }
// catalogue stars: point spread of ~1.4 px, extinction and reddening from the transmittance LUT,
// scintillation growing towards the horizon
fn starField(dir: vec3f, pixAng: f32) -> vec3f {
  let e = SX.r0.xyz * dir.x + SX.r1.xyz * dir.y + SX.r2.xyz * dir.z;
  let a = abs(e);
  var f = 0u; var u = 0.0; var w = 0.0;
  if (a.x >= a.y && a.x >= a.z) { f = select(1u, 0u, e.x > 0.0); u = e.y / a.x; w = e.z / a.x; }
  else if (a.y >= a.z) { f = select(3u, 2u, e.y > 0.0); u = e.z / a.y; w = e.x / a.y; }
  else { f = select(5u, 4u, e.z > 0.0); u = e.x / a.z; w = e.y / a.z; }
  let ci = min(vec2u(clamp((vec2f(u, w) + 1.0) * 0.5 * STAR_G, vec2f(0.0), vec2f(STAR_G - 1.0))), vec2u(u32(STAR_G) - 1u));
  let c = (f * u32(STAR_G) + ci.y) * u32(STAR_G) + ci.x;
  let i0 = starCells[c];
  let i1 = min(starCells[c + 1u], i0 + 32u);
  let sig = max(pixAng * 0.6, 1e-5);
  let k = 0.5 / (sig * sig);
  let norm = 1.0 / (2.0 * PI * sig * sig);
  let air = 1.0 - smoothstep(0.0, 0.5, dir.y);
  var acc = vec3f(0.0);
  for (var i = i0; i < i1; i++) {
    let id = starCells[i];
    let s = starBuf[id * 2u];
    let d2 = 2.0 * max(1.0 - dot(e, s.xyz), 0.0);
    if (d2 < 30.0 * sig * sig) {
      let h = f32(id);
      let tw = 1.0 + (0.12 + 0.55 * air * air) * sin(SX.r1.w * (7.0 + 13.0 * hash11(h)) + 6.283 * hash11(h + 3.1));
      acc += starBuf[id * 2u + 1u].rgb * (s.w * exp(-d2 * k) * tw);
    }
  }
  return acc * norm * SX.r0.w;
}
// Milky Way: an exponential disc in galactic latitude, brighter and thicker towards the centre,
// with clumpy star clouds and dark dust lanes (Great Rift) near the plane
fn milkyWay(dir: vec3f) -> vec3f {
  let gz = SX.galZ.xyz;
  let gx = normalize(SX.galX.xyz - gz * dot(SX.galX.xyz, gz));
  let gy = cross(gz, gx);
  let g = vec3f(dot(dir, gx), dot(dir, gy), dot(dir, gz));
  let b = asin(clamp(g.z, -1.0, 1.0));
  let cl = g.x / max(length(g.xy), 1e-4);          // cos(l)
  let hl = 0.5 + 0.5 * cl;                         // 1 at the centre, 0 at the anticentre
  let wid = 0.07 + 0.09 * hl * hl;
  let bulge = exp(-(b * b + (1.0 - cl) * 2.0) / 0.03) * 1.5;
  let n = vnoise3(g * 9.0) * 0.5 + vnoise3(g * 23.0) * 0.3 + vnoise3(g * 61.0) * 0.2;
  var I = (0.25 + 0.75 * hl * hl) * exp(-abs(b) / wid) * (0.55 + 0.9 * n) + bulge;
  let dn = vnoise3(g * 14.0 + vec3f(3.0)) * 0.6 + vnoise3(g * 37.0) * 0.4;
  let rift = smoothstep(0.35, 0.9, cl + 0.3 * g.y) * exp(-pow((b + 0.02) / 0.05, 2.0));
  I *= 1.0 - 0.85 * smoothstep(0.4, 0.75, dn) * max(rift, exp(-pow(b / 0.025, 2.0)) * 0.5);
  return mix(vec3f(0.80, 0.85, 1.0), vec3f(1.0, 0.92, 0.78), hl) * I * SX.r2.w;
}
// the moon: real albedo map, Lommel-Seeliger shading lit by the true sun, earthshine on the dark side
fn moonDisk(dir: vec3f, pixAng: f32) -> vec3f {
  let md = SX.moon.xyz;
  let R = SX.mNorth.w;
  let c = dot(dir, md);
  let ang = sqrt(max(2.0 * (1.0 - c), 0.0));
  let pix = pixAng * 0.75;
  let edge = 1.0 - smoothstep(R - pix, R + pix, ang);
  if (edge <= 0.0 || c < 0.0) { return vec3f(0.0); }
  let up = normalize(SX.mNorth.xyz - md * dot(SX.mNorth.xyz, md));
  let rt = cross(md, up);
  let o = vec2f(dot(dir, rt), dot(dir, up)) / R;
  let r2 = min(dot(o, o), 0.999);
  let z = sqrt(1.0 - r2);
  let n = rt * o.x + up * o.y - md * z;          // surface normal (towards us = -md)
  let lon = atan2(o.x, z);
  let lat = asin(clamp(o.y, -1.0, 1.0));
  let alb = textureSampleLevel(moonTex, sampC, vec2f(0.5 + lon / (2.0 * PI), 0.5 - lat / PI), 0.0).r;
  let mu0 = max(dot(n, SX.sunT.xyz), 0.0);
  let ls = 2.0 * mu0 / (mu0 + z + 1e-4);
  let shade = ls * smoothstep(0.0, 0.04, mu0) + SX.sunT.w;
  return vec3f(1.0, 0.96, 0.9) * SX.moon.w * alb * 1.9 * shade * edge * sampleTrans(camR(), max(dir.y, -0.01));
}
// soft aureole / corona round the moon: forward scattering in thin cloud and haze
fn moonGlow(dir: vec3f, thin: f32) -> vec3f {
  let ang = acos(clamp(dot(dir, SX.moon.xyz), -1.0, 1.0));
  let R = SX.mNorth.w;
  let I = exp(-ang / (R * 4.0)) * 0.05 + exp(-ang / 0.06) * 0.012;
  return vec3f(0.95, 0.95, 1.0) * SX.moon.w * 0.6 * I * (0.25 + 3.0 * thin);
}
// in-cloud and cloud-to-cloud lightning: broad glows behind / inside the cloud deck
fn flashGlow(dir: vec3f) -> f32 {
  let az = atan2(dir.x, -dir.z);
  let el = asin(clamp(dir.y, -1.0, 1.0));
  var g = 0.0;
  for (var i = 0; i < 4; i++) {
    let p = SX.fl[i];
    if (SX.flI[i] > 0.0) {
      var da = az - p.x;
      da = da - 6.2831853 * round(da / 6.2831853);
      let q = vec2f(da / p.z, (el - p.y) / p.w);
      g += SX.flI[i] * exp(-dot(q, q));
    }
  }
  return g;
}
fn fbm2(p: vec2f, oct: i32) -> f32 {
  var s = 0.0; var a = 0.5; var q = p;
  for (var i = 0; i < oct; i++) { s += a * gnoise(q); q = CLOUD_ROT * q * 2.07 + vec2f(5.3, 1.7); a *= 0.5; }
  return s;
}
// distant rain shafts and curtains hanging from the cloud base towards the horizon
fn rainShafts(dir: vec3f) -> f32 {
  if (SX.storm.x <= 0.0 || dir.y > 0.14 || dir.y < -0.02) { return 0.0; }
  let az = atan2(dir.x, -dir.z);
  let cs = vec2f(cos(az), sin(az));
  let t = F.camPos.w;
  let shaft = fbm2(cs * 3.2 + vec2f(t * 0.004, 0.0), 3);
  let s = smoothstep(-0.02, 0.22, shaft);
  // each shaft at its own distance: top = cloud base seen at that distance
  let dist = 9.0 + 14.0 * (0.5 + 0.5 * gnoise(cs * 1.7 + vec2f(11.0, 4.0)));
  let top = atan2(F.vcl.y, dist);
  let el = max(dir.y, 0.0);
  let v = el / top;
  // slanted fall streaks, wind shear leans the lower part
  let streak = 0.65 + 0.35 * gnoise(vec2f(az * 260.0 + v * 2.5, v * 1.5));
  // virga: some shafts evaporate before reaching the sea
  let virga = smoothstep(0.1, 0.5, gnoise(cs * 2.3 + vec2f(2.0, 7.0)));
  let bottom = mix(-0.2, 0.55, virga);
  let vert = smoothstep(1.05, 0.7, v) * smoothstep(bottom, bottom + 0.35, v);
  return s * vert * streak * SX.storm.x;
}
// low, fast, ragged scud under the deck (fractus), drifting with the wind
fn scud(dir: vec3f) -> f32 {
  if (SX.storm.y <= 0.0 || dir.y < 0.015) { return 0.0; }
  let h = 0.38 - F.atmo.y;
  let t = h / dir.y;
  let wd = F.windP[0].xy;
  let q = dir.xz * t + F.camPos.xz * 0.001 - vec2f(wd.x, wd.y) * F.windP[0].z * 0.0011 * F.camPos.w;
  // stretched along the wind
  let r = vec2f(dot(q, wd), dot(q, vec2f(-wd.y, wd.x))) * vec2f(0.9, 2.2);
  let n = fbm2(r * 1.4, 5);
  let a = smoothstep(0.02, 0.32, n + 0.25 * gnoise(r * 0.25) - 0.05);
  return a * exp(-t / 9.0) * smoothstep(0.015, 0.06, dir.y) * SX.storm.y;
}
`;
