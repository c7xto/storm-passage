// Ocean surface + sky background rendering.
import { FRAME_WGSL, ATMO_CORE_WGSL, ENV_MIPS, ENV_SIZE, N, CASCADES } from './common.js';
import { SKY_RENDER_FUNCS, SKY_CLOUD_FUNCS, SKY_NIGHT_WGSL } from './sky.js';
import { LAND_SIZE } from '../world.js';

const RENDER_BINDINGS = /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var transLUT: texture_2d<f32>;
@group(0) @binding(2) var skyLUT: texture_2d<f32>;
@group(0) @binding(3) var sampC: sampler;
`;

// Full-resolution sky + clouds. Cloud silhouettes are anti-aliased analytically: the
// screen-space derivative of each layer's edge function sets the width of its opacity edge.
export const SKY_BG = FRAME_WGSL + ATMO_CORE_WGSL + RENDER_BINDINGS + SKY_RENDER_FUNCS + SKY_CLOUD_FUNCS + SKY_NIGHT_WGSL + /* wgsl */ `

// ---- volumetric cumulus (ray-marched slab, km units) ----------------------
fn h3(i: vec3i) -> f32 {
  return f32(pcgHash((u32(i.x) * 73856093u) ^ pcgHash((u32(i.y) * 19349663u) ^ pcgHash(u32(i.z) * 83492791u)))) / 4294967296.0;
}
fn vnoise3(p: vec3f) -> f32 {
  let i = vec3i(floor(p));
  let f = p - floor(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = mix(mix(h3(i), h3(i + vec3i(1, 0, 0)), u.x), mix(h3(i + vec3i(0, 1, 0)), h3(i + vec3i(1, 1, 0)), u.x), u.y);
  let b = mix(mix(h3(i + vec3i(0, 0, 1)), h3(i + vec3i(1, 0, 1)), u.x), mix(h3(i + vec3i(0, 1, 1)), h3(i + vec3i(1, 1, 1)), u.x), u.y);
  return mix(a, b, u.z);
}
// dimensionless density 0..1 at p (km, y = altitude)
fn cloudDensity(p: vec3f, cov: f32, detail: bool) -> f32 {
  let hgt = (p.y - F.vcl.y) / (F.vcl.z - F.vcl.y);
  if (hgt < 0.0 || hgt > 1.0) { return 0.0; }
  // flat-ish bases, rounded tops: the threshold rises with height
  var e = cov - (1.0 - F.cloudP.y) - 0.55 * hgt * hgt - 0.30 * (1.0 - smoothstep(0.0, 0.07, hgt));
  if (e < -0.25) { return 0.0; }
  if (detail) {
    let t = F.cloudP.w * 0.006;
    let n = vnoise3(p * 3.2 + vec3f(t, 0.0, 0.0)) * 0.55 + vnoise3(p * 7.9 + vec3f(1.3, 4.1, t)) * 0.3 + vnoise3(p * 21.0 + vec3f(7.7, 2.2, t)) * 0.15;
    e -= (n - 0.35) * F.vcl2.y * (0.6 + 0.8 * hgt);
  }
  return clamp(e * 5.0, 0.0, 1.0);
}
fn lightOD(p: vec3f) -> f32 {
  let L = F.sunDir.xyz;
  var od = 0.0;
  var ds = 0.06;
  var q = p;
  for (var i = 0; i < 5; i++) {
    q += L * ds;
    od += cloudDensity(q, covField(q.xz), i < 3) * ds;
    ds *= 1.8;
  }
  return od * F.vcl.w;
}
// returns (in-scattered radiance, transmittance)
fn volClouds(dir: vec3f, pix: vec2f) -> vec4f {
  if (dir.y < 0.004) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let ro = vec3f(F.camPos.x * 0.001, F.atmo.y, F.camPos.z * 0.001);
  let t0 = (F.vcl.y - ro.y) / dir.y;
  let t1 = min((F.vcl.z - ro.y) / dir.y, 90.0);
  if (t0 > 90.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let steps = i32(F.vcl2.x);
  let len = t1 - t0;
  let dt = len / f32(steps);
  let jit = fract(52.9829189 * fract(dot(pix, vec2f(0.06711056, 0.00583715))) + F.post.z * 0.618034);
  let cosT = dot(dir, F.sunDir.xyz);
  let ph = mix(phaseHG(cosT, 0.75), phaseHG(cosT, -0.25), 0.3);
  let sunC = sampleTrans(RG + F.vcl.y + 0.5, F.sunDir.y) * F.sunDir.w;
  let skyTop = skyAtmo(vec3f(0.0, 1.0, 0.0));
  let skyHor = skyAtmo(normalize(vec3f(dir.x, 0.05, dir.z)));
  var T = 1.0;
  var S = vec3f(0.0);
  var tHit = -1.0;
  for (var i = 0; i < steps; i++) {
    let t = t0 + (f32(i) + jit) * dt;
    let p = ro + dir * t;
    let cov = covField(p.xz);
    if (cov - (1.0 - F.cloudP.y) < -0.3) { continue; }
    let d = cloudDensity(p, cov, true);
    if (d > 0.002) {
      if (tHit < 0.0) { tHit = t; }
      let sig = d * F.vcl.w;
      let od = lightOD(p);
      let hgt = (p.y - F.vcl.y) / (F.vcl.z - F.vcl.y);
      // multiple-scattering approximation: a few attenuated octaves of the sun term
      let beer = exp(-od) + 0.35 * exp(-od * 0.25) * 0.5 + 0.15 * exp(-od * 0.08);
      let powder = 1.0 - exp(-d * 6.0);
      let sun = sunC * beer * mix(ph, 0.25 / PI, 0.15) * mix(0.55, 1.0, powder) * F.vcl2.w;
      let amb = (skyTop * mix(0.35, 1.0, hgt) + skyHor * 0.35) * F.vcl2.z;
      let j = (sun + amb) * sig;
      let tr = exp(-sig * dt);
      S += T * j * (1.0 - tr) / max(sig, 1e-4);
      T *= tr;
      if (T < 0.01) { break; }
    }
  }
  // aerial perspective towards the horizon
  if (tHit > 0.0) {
    let fade = exp(-tHit * 0.028 * (0.6 + 0.4 * F.atmo.x));
    S *= fade;
    T = mix(1.0, T, fade);
  }
  return vec4f(S, T);
}
struct VO { @builtin(position) pos: vec4f, @location(0) ndc: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  var o: VO;
  o.pos = vec4f(p, 0.0, 1.0);
  o.ndc = p;
  return o;
}
@fragment fn fs(in: VO) -> @location(0) vec4f {
  let dir = normalize(F.camFwd.xyz + in.ndc.x * F.camRight.xyz + in.ndc.y * F.camUp.xyz);
  let pixAng = 2.0 * length(F.camUp.xyz) * F.screen.w;
  var d2 = dir;
  d2.y = max(d2.y, 0.0005);
  d2 = normalize(d2);
  // edge functions at this pixel (uniform control flow, so fwidth is valid)
  let hl = hitLayer(d2, F.cloudP.x);
  let el = lowEdge(hl.q, hl.t * pixAng / hl.mu, 7);
  let hh = hitLayer(d2, 4.5);
  let eh = highEdge(hh.q, hh.t * pixAng / hh.mu, 6);
  let aa = vec2f(fwidth(el), fwidth(eh));
  // clouds: in-scattered light S, transmittance of the background Tb and of the sun/moon disc Td
  var S: vec3f; var Tb: f32; var Td: f32;
  if (F.vcl.x > 0.5) {
    let v = volClouds(d2, in.pos.xy);
    S = v.rgb; Tb = v.a; Td = v.a;
  } else {
    var sunT = 1.0;
    let cl = cloudLayers(d2, pixAng, aa, &sunT);
    S = cl.rgb; Tb = 1.0 - cl.a; Td = sunT;
  }
  let cov = 1.0 - Tb;
  // storm deck: mottled, uneven base (darker rolls, lighter thin patches)
  let tb = max(F.vcl.y - F.atmo.y, 0.1) / d2.y;
  let qb = d2.xz * tb + F.camPos.xz * 0.001 + vec2f(F.cloudP.w * 0.004, F.cloudP.w * 0.0012);
  let mott = clamp(0.5 + fbm2(qb * 0.9, 4) * 1.5, 0.0, 1.0);
  let mk = SX.storm.z * cov * exp(-tb / 30.0);
  S *= mix(1.0, 0.5 + 1.0 * mott, mk);
  let moonMode = SX.galX.w > 0.5;
  let disc = select(sunDisk(dir), moonDisk(dir, pixAng), moonMode);
  var nightL = vec3f(0.0);
  if (F.night.x > 0.01 && dir.y > -0.02) {
    let air = 1.0 - smoothstep(0.0, 0.4, dir.y);
    nightL = (starField(dir, pixAng) + milkyWay(dir) * sampleTrans(camR(), max(dir.y, 0.0)) * smoothstep(-0.01, 0.08, dir.y)
             + vec3f(0.62, 0.8, 0.66) * SX.galZ.w * (0.6 + 1.4 * air)) * F.night.x;
  }
  var L = skyAtmo(d2) * Tb + S + nightL * Tb + disc * Td;
  if (moonMode) { L += moonGlow(dir, cov * (1.0 - cov) * 4.0); }
  // rain shafts under the deck towards the horizon
  let up = skyAtmo(vec3f(0.0, 1.0, 0.0));
  let hor = skyAtmo(normalize(vec3f(d2.x, 0.02, d2.z)));
  let rs = rainShafts(dir);
  L = mix(L, mix(hor, up * 0.6, 0.4) * 0.8, rs * 0.75);
  // scud racing under the deck
  let sc = scud(d2);
  L = mix(L, (up * 0.32 + hor * 0.10) * (0.8 + 0.4 * mott), sc);
  // lightning inside the clouds: lights the deck from within (brighter through thinner parts), the rain and the scud
  let G = flashGlow(dir);
  L += vec3f(0.78, 0.82, 1.0) * G * (cov * (0.3 + 1.2 * mott) * (1.0 - 0.5 * sc) + rs * 0.6 + 0.04);
  return vec4f(L, 1.0);
}
`;

export const OCEAN = FRAME_WGSL + ATMO_CORE_WGSL + RENDER_BINDINGS + /* wgsl */ `
@group(0) @binding(4) var dispTex: texture_2d_array<f32>;
@group(0) @binding(5) var derivTex: texture_2d_array<f32>;
@group(0) @binding(6) var momTex: texture_2d_array<f32>;
@group(0) @binding(7) var foamTex: texture_2d<f32>;
@group(0) @binding(8) var envCube: texture_cube<f32>;
@group(0) @binding(9) var sampR: sampler;
@group(0) @binding(10) var foamWorld: texture_2d_array<f32>;
@group(0) @binding(11) var<storage, read> sunVis: array<f32, 4>;
@group(0) @binding(12) var wakeWave: texture_2d<f32>;
@group(0) @binding(13) var wakeTrail: texture_2d<f32>;
@group(0) @binding(14) var landTex: texture_2d<f32>;
` + SKY_RENDER_FUNCS + /* wgsl */ `
// sea-floor / land height (m) at a world position; deep water outside the map
fn landH(xz: vec2f) -> f32 {
  let uv = xz / ${LAND_SIZE}.0 + 0.5;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return -60.0; }
  return textureSampleLevel(landTex, sampC, uv, 0.0).r;
}
const ENV_MAXMIP: f32 = ${ENV_MIPS - 1}.0;
const ENV_TEXELS_PER_RAD: f32 = ${ENV_SIZE}.0 / 1.5708;
const TEX_N: f32 = ${N}.0;

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,     // displaced position relative to the camera
  @location(1) xz: vec2f,      // undisplaced (lagrangian) coordinates
  @location(2) height: f32,
};

@vertex fn vs(@builtin(vertex_index) vi: u32, @location(0) inst: vec4f) -> VSOut {
  let n = u32(F.lodP.y);
  let g = vec2f(f32(vi % (n + 1u)), f32(vi / (n + 1u)));
  let spacing = inst.z / f32(n);
  var xz = inst.xy + g * spacing;
  // CDLOD morph towards the next coarser level
  let R = F.lodP.x * exp2(inst.w);
  let d = distance(vec3f(xz.x, 0.0, xz.y), F.camPos.xyz);
  let mk = clamp((d - 0.8 * R) / (0.2 * R), 0.0, 1.0);
  xz -= fract(g * 0.5) * 2.0 * spacing * mk;
  let eff = spacing * (1.0 + mk);
  var disp = vec3f(0.0);
  for (var c = 0u; c < ${CASCADES}u; c++) {
    let texel = F.cascL[c >> 2u][c & 3u] / TEX_N;
    let lod = log2(max(eff / texel, 1.0)) + 0.5;
    if (lod < 8.0) {
      disp += textureSampleLevel(dispTex, sampR, xz * F.cascInvL[c >> 2u][c & 3u], c, lod).xyz;
    }
  }
  let ww = wakeW(xz);
  if (ww > 0.0) { disp.y += textureSampleLevel(wakeWave, sampR, xz / F.wake.z, 0.0).r * ww * F.wake2.w; }
  // waves shrink over shallow water (and stay out of the land)
  let shoal = clamp((-landH(xz) - 0.5) / 18.0, 0.12, 1.0);
  disp *= vec3f(shoal, shoal, shoal);
  var o: VSOut;
  let world = vec3f(xz.x + disp.x, disp.y, xz.y + disp.z);
  o.rel = world - F.camPos.xyz;
  o.pos = F.viewProj * vec4f(o.rel, 1.0);
  o.xz = xz;
  o.height = disp.y;
  return o;
}

// ship wake window: weight 1 inside, fading to 0 at the window edge
fn wakeW(xz: vec2f) -> f32 {
  let d = abs(xz - F.wake.xy);
  return F.wake.w * (1.0 - smoothstep(0.40 * F.wake.z, 0.48 * F.wake.z, max(d.x, d.y)));
}

fn fresnelWater(c: f32) -> f32 {
  // Schlick with F0 for n = 1.333
  let x = 1.0 - clamp(c, 0.0, 1.0);
  let x2 = x * x;
  return 0.02 + 0.98 * x2 * x2 * x;
}

fn lambdaSmith(w: vec3f, cov: vec3f) -> f32 {
  let xz2 = max(dot(w.xz, w.xz), 1e-8);
  let il = inverseSqrt(xz2);
  let az = w.xz * il;
  let sig2 = az.x * az.x * cov.x + az.y * az.y * cov.y + 2.0 * az.x * az.y * cov.z;
  let cotT = w.y * il;
  let a = max(cotT, 1e-3) / sqrt(2.0 * max(sig2, 1e-7));
  if (a >= 1.6) { return 0.0; }
  return (1.0 - 1.259 * a + 0.396 * a * a) / (3.535 * a + 2.181 * a * a);
}

// [swarm:ocean] rain on the sea: each drop opens a capillary ring that runs out and dies in
// ~0.6 s, with a crown splash at the moment of impact. Two jittered drop grids near the camera.
// Returns slope (xy) and splash whiteness (z).
fn rainRings(xz: vec2f, t: f32) -> vec3f {
  var o = vec3f(0.0);
  for (var l = 0u; l < 2u; l++) {
    let cs = select(0.5, 0.33, l == 1u);
    let p = xz / cs + vec2f(f32(l) * 0.37, f32(l) * 0.71);
    let ip = vec2i(floor(p));
    var h = (u32(ip.x) * 1664525u) ^ (u32(ip.y) * 2246822519u) ^ (l * 3266489917u);
    h = (h ^ (h >> 15u)) * 2654435761u; h = h ^ (h >> 13u);
    let ph = f32(h & 1023u) / 1024.0;
    let q = fract(p) - 0.5 - (vec2f(f32((h >> 10u) & 255u), f32((h >> 18u) & 255u)) / 255.0 - 0.5) * 0.3;
    let age = fract(t * (1.5 + 0.4 * f32(l)) + ph);
    let d = length(q);
    let x = (d - age * 0.4) / 0.05;
    let a = (1.0 - age) * (1.0 - age) * 0.004;              // ring height (m)
    o += vec3f(q / max(d, 1e-4) * (-2.0 * x * exp(-x * x)) * a / (0.05 * cs), 0.0);
    o.z = max(o.z, (1.0 - smoothstep(0.0, 0.1, age)) * (1.0 - smoothstep(0.03, 0.09, d)));
  }
  return o;
}

fn foamPattern(xz: vec2f, t: f32) -> f32 {
  let a = textureSample(foamTex, sampR, xz * 0.23 + vec2f(0.013, 0.0) * t).r;
  let b = textureSample(foamTex, sampR, xz * 0.71 + vec2f(0.37, 0.71)).g;
  return a * 0.78 + b * 0.22;
}

// ship shadow: how far the ray towards the sun runs through the hull or the bridge block (soft edge)
fn slab(o: vec3f, d: vec3f, lo: vec3f, hi: vec3f) -> f32 {
  let inv = 1.0 / select(d, vec3f(1e-6), abs(d) < vec3f(1e-6));
  let t0 = (lo - o) * inv; let t1 = (hi - o) * inv;
  let tn = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), 0.0));
  let tf = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  return max(tf - tn, 0.0);
}
fn shipShade(xz: vec2f) -> vec4f {
  let hl = F.shipP2.x; let hb = F.shipP2.y;
  if (hl <= 0.0) { return vec4f(1.0, 9.0, 0.0, 0.0); }
  let f = F.shipP.zw; let pp = vec2f(-f.y, f.x);
  let d = xz - F.shipP.xy;
  let o = vec3f(dot(d, f), 0.0, dot(d, pp));
  let L = F.sunDir.xyz;
  let ld = vec3f(dot(L.xz, f), L.y, dot(L.xz, pp));
  var thick = 0.0;
  if (L.y > 0.02 && length(d) < hl * 6.0) {
    thick = slab(o, ld, vec3f(-hl, 0.0, -hb * 0.95), vec3f(hl * 0.92, 4.5, hb * 0.95))
          + slab(o, ld, vec3f(hl * 0.2, 4.5, -hb * 0.85), vec3f(hl * 0.72, 15.0, hb * 0.85));
  }
  // distance outside the waterplane (full beam aft, narrowing to the stem over the forward third);
  // the white water along the hull is built from it in fs, in ship coordinates
  let fu = clamp((o.x - hl * 0.3) / (hl * 0.62), 0.0, 1.0);
  let halfB = hb * 0.9 * sqrt(max(1.0 - fu * fu, 0.0));
  let out = max(abs(o.z) - halfB, max(o.x - hl * 0.92, -o.x - hl * 0.97));
  return vec4f(1.0 - 0.92 * smoothstep(0.0, 2.5, thick), out, o.x, o.z);
}
@fragment fn fs(in: VSOut) -> @location(0) vec4f {
  let xz = in.xz;
  var s = vec2f(0.0);
  var jxx = 0.0;
  var jzz = 0.0;
  var jxz = 0.0;
  var cov = vec3f(0.0);
  // wind gusts ("cat's paws"): patches where the short ripples are stronger or calmer
  let gustN = textureSample(foamTex, sampR, xz * 0.011 + F.windP[0].xy * (F.camPos.w * 0.0004)).b;
  let gust = mix(0.35, 1.2, smoothstep(0.3, 0.72, gustN));
  // ship wake: Kelvin wave slopes + turbulent trail (aerated, ripple-smoothed water)
  let ww = wakeW(xz);
  let wv = textureSample(wakeWave, sampR, xz / F.wake.z) * ww;
  let wt = textureSample(wakeTrail, sampR, xz / F.wake.z) * ww;
  // ragged trail edges: low-frequency noise eats into the band
  let edgeN = textureSample(foamTex, sampR, xz * 0.012 + vec2f(0.53, 0.29)).r;
  let trail = smoothstep(0.0, 1.0, clamp(wt.r * F.wake2.x * 1.8, 0.0, 1.0) * (0.55 + 0.9 * edgeN));
  let slick = smoothstep(0.02, 0.35, trail) * F.wake2.y * (0.25 + 0.6 * exp(-wt.b / 60.0));
  for (var c = 0u; c < ${CASCADES}u; c++) {
    let uv = xz * F.cascInvL[c >> 2u][c & 3u];
    var gk = mix(1.0, gust, select(0.0, select(0.5, 1.0, c >= 4u), c >= 3u));
    // turbulence behind a ship flattens the short wind ripples: a smoother, darker lane
    gk *= 1.0 - slick * select(0.0, select(0.45, 0.8, c >= 4u), c >= 3u);
    let dv = textureSample(derivTex, sampR, uv, c) * gk;
    let mv = textureSample(momTex, sampR, uv, c) * (gk * gk);
    let av = textureSample(dispTex, sampR, uv, c) * gk;
    s += dv.xy;
    jxx += dv.z;
    jzz += dv.w;
    jxz += av.w;
    cov += vec3f(max(mv.x - dv.x * dv.x, 0.0), max(mv.y - dv.y * dv.y, 0.0), mv.z - dv.x * dv.y);
  }
  let dist = length(in.rel);
  let V = -in.rel / dist;
  let Ld = F.sunDir.xyz;

  // slope statistics (LEAN): add unresolved capillary roughness + sun disk size
  // unresolved roughness; grows with distance to reach Cox-Munk-like totals in the far sheen
  let unres = (F.waterCol.w + 0.0035 * smoothstep(30.0, 500.0, dist)) * (1.0 - 0.6 * slick);
  s += wv.yz * F.wake2.w;
  // [swarm:ocean] rain: rings near the camera; further out they blur into a fine matte roughness
  var rainSplash = 0.0;
  if (F.storm.y > 0.01) {
    let rk = F.storm.y * (1.0 - smoothstep(20.0, 70.0, dist));
    if (rk > 0.0) {
      let rr = rainRings(xz, F.storm.w);
      s += rr.xy * rk;
      rainSplash = rr.z * rk;
    }
    cov.x += F.storm.y * 0.0025;
    cov.y += F.storm.y * 0.0025;
  }
  cov.x += unres;
  cov.y += unres;
  let jx = max(1.0 + jxx, 0.15);
  let jz = max(1.0 + jzz, 0.15);
  let sl = vec2f(s.x / jx, s.y / jz);
  let nrm = normalize(vec3f(-sl.x, 1.0, -sl.y));
  // specular anti-aliasing: slope variation across the pixel widens the lobe
  let dsx = dpdx(sl);
  let dsy = dpdy(sl);
  let aa = vec3f(dsx.x * dsx.x + dsy.x * dsy.x, dsx.y * dsx.y + dsy.y * dsy.y, dsx.x * dsx.y + dsy.x * dsy.y) * 0.5;
  cov += aa * min(1.0, 0.03 / max(max(aa.x, aa.y), 1e-8));
  let J = (1.0 + jxx) * (1.0 + jzz) - jxz * jxz;

  let shp = shipShade(xz);
  let sunE = sunIlluminance() * select(sunVis[0], cloudShadow(vec3f(xz.x, 0.0, xz.y)), F.vcl.x > 0.5) * shp.x * smoothstep(-0.012, 0.006, F.sunDir.y);
  let skyUp = textureSampleLevel(envCube, sampC, vec3f(0.0, 1.0, 0.0), ENV_MAXMIP).rgb;
  // average radiance of the whole upper hemisphere (incl. the bright horizon band)
  let skyHemi = skyUp * 0.4 + 0.15 * (
      textureSampleLevel(envCube, sampC, vec3f(0.94, 0.34, 0.0), ENV_MAXMIP - 1.0).rgb +
      textureSampleLevel(envCube, sampC, vec3f(-0.94, 0.34, 0.0), ENV_MAXMIP - 1.0).rgb +
      textureSampleLevel(envCube, sampC, vec3f(0.0, 0.34, 0.94), ENV_MAXMIP - 1.0).rgb +
      textureSampleLevel(envCube, sampC, vec3f(0.0, 0.34, -0.94), ENV_MAXMIP - 1.0).rgb);
  let skyN = textureSampleLevel(envCube, sampC, nrm, ENV_MAXMIP - 1.0).rgb;

  // ---- sun glitter: anisotropic Gaussian slope distribution ----
  let Hv = normalize(V + Ld);
  let hs = -Hv.xz / max(Hv.y, 1e-3);
  let dsl = hs - sl;
  let det = max(cov.x * cov.y - cov.z * cov.z, 1e-10);
  let e = (dsl.x * dsl.x * cov.y + dsl.y * dsl.y * cov.x - 2.0 * dsl.x * dsl.y * cov.z) / det;
  let pdf = exp(-0.5 * e) / (2.0 * PI * sqrt(det));
  let hy2 = Hv.y * Hv.y;
  let Dm = pdf / max(hy2 * hy2, 1e-6);
  let G = 1.0 / (1.0 + lambdaSmith(V, cov) + lambdaSmith(Ld, cov));
  let Fh = fresnelWater(dot(V, Hv));
  let spec = sunE * (Fh * Dm * G / (4.0 * max(V.y, 0.02))) * step(0.0, Ld.y);

  // ---- sky reflection ----
  // At grazing angles the *visible* facets are biased towards the viewer (projected-area
  // weighting + masking), so the effective reflector tilts up and sees higher, greyer sky.
  let sig = sqrt(max(cov.x + cov.y, 1e-6) * 0.5);
  let vh = normalize(vec3f(V.x, 0.0, V.z) + vec3f(1e-5, 0.0, 0.0));
  let sigV = sqrt(max(vh.x * vh.x * cov.x + vh.z * vh.z * cov.y + 2.0 * vh.x * vh.z * cov.z, 1e-6));
  let aV = max(V.y, 1e-3) / max(sqrt(1.0 - V.y * V.y), 1e-3) / (1.4142 * sigV);
  let tilt = 0.32 * sigV * (1.0 - smoothstep(0.0, 2.5, aV));
  let nV = normalize(nrm + vh * tilt);
  var R = reflect(-V, nV);
  R.y = abs(R.y) * 0.4 + max(R.y, 0.0) * 0.6;
  R = normalize(R);
  let envLod = clamp(log2(max(2.0 * sig * ENV_TEXELS_PER_RAD, 1.0)), 0.0, ENV_MAXMIP);
  let refl = textureSampleLevel(envCube, sampC, R, envLod).rgb;
  let NdV = max(dot(nV, V), 0.0);
  // Fresnel from a partially smoothed normal: the long-wave facet plus the grazing-angle
  // statistics of everything finer (visible facets at grazing incidence stay highly reflective)
  let nF = normalize(mix(nrm, vec3f(0.0, 1.0, 0.0), 0.45));
  let Fr = fresnelWater(max(dot(nF, V), 0.0));

  // ---- water body: upwelling scatter + backlit subsurface glow ----
  let ambient = skyUp * 1.3 + skyN * 0.5;
  let NdL = max(dot(nrm, Ld), 0.0);
  // upwelling light is diffuse: light it with smooth terms only (no per-pixel normal noise)
  var body = F.waterCol.rgb * (skyHemi * 1.6 + sunE * max(Ld.y, 0.0) * 0.8);
  // light transmitted through the thin upper part of backlit crests
  let crest = clamp((in.height - 0.05) / 0.9, 0.0, 1.0);
  let toSun = max(dot(Ld, -V), 0.0);
  let thin = pow(clamp(0.5 - 0.5 * dot(Ld, nrm), 0.0, 1.0), 3.0);
  let k1 = F.sssCol.w * crest * crest * pow(toSun, 4.0) * thin * exp(-dist / 600.0);
  body += F.sssCol.rgb * sunE * k1;
  // [swarm:ocean] thin crest faces turned to the viewer also pass the diffuse light of the bright sky
  // behind them: a turquoise glow in sun, grey-green under storm cloud
  let faceV = dot(nrm.xz, normalize(V.xz + vec2f(1e-5, 0.0)));
  body += F.sssCol.rgb * skyHemi * (crest * crest * smoothstep(0.04, 0.35, faceV) * 1.6 * exp(-dist / 500.0));

  // ---- foam ----
  // persistent foam from the world-space clipmaps (near: fine, far: coarse), plus
  // instantaneous crest foam from the per-pixel Jacobian for anything beyond them
  let dc = abs(xz - F.camPos.xz);
  let cheb = max(dc.x, dc.y);
  let w0 = 1.0 - smoothstep(0.30 * F.lodP.z, 0.45 * F.lodP.z, cheb);
  let w1 = 1.0 - smoothstep(0.30 * F.lodP.w, 0.45 * F.lodP.w, cheb);
  let fw0 = textureSample(foamWorld, sampR, xz / F.lodP.z, 0u);
  let fw1 = textureSample(foamWorld, sampR, xz / F.lodP.w, 1u);
  let fwl = mix(fw1, fw0, w0) * w1;
  let fresh = clamp((F.foamP.x - J) * F.foamP.y, 0.0, 1.0);
  var cover = clamp((max(fwl.r, fresh * (1.0 - w1 * 0.7)) + fwl.g * 0.6) * F.foamP.z, 0.0, 1.5);
  // wake foam: dense white water near the ship, breaking into patches and streaks along the trail
  // churned white water right behind the ship breaks up into patches; the older trail keeps only
  // sparse foam streaks and patches, its ragged edges eaten by the surrounding sea
  let n1 = textureSample(foamTex, sampR, xz * 0.031 + vec2f(0.31, 0.17)).r;
  let n2 = textureSample(foamTex, sampR, xz * 0.083 + vec2f(0.77, 0.41)).g;
  let rag = n1 * 0.65 + n2 * 0.35;
  let wFresh = smoothstep(0.3, 0.95, clamp(wt.g * F.wake2.x * 1.8, 0.0, 1.0) * (0.4 + 1.1 * rag));
  let young = exp(-wt.b / 22.0);
  let trailFoam = smoothstep(0.7, 1.0, trail * (0.25 + 1.0 * rag)) * (0.05 + 0.32 * young);
  // fresh churn is never a solid sheet: finer noise opens dark gaps of green water in it
  let n3 = textureSample(foamTex, sampR, xz * 0.19 + vec2f(0.13, 0.61)).b;
  let churn = smoothstep(0.3, 0.7, n3 * 0.65 + rag * 0.5);
  cover = max(cover, wFresh * (0.35 + 0.85 * churn) + trailFoam);
  // broken white water along the hull: the bow wave piles it up at the stem, the flow drags it
  // aft into streaks that thin and break up; little of it when the ship is stopped
  {
    let hl = F.shipP2.x; let spd = F.shipP2.w;
    let fk = clamp((shp.z + hl) / (2.0 * hl), 0.0, 1.0);                 // 0 stern .. 1 bow
    let wid = mix(0.7, 2.4, fk * fk) * (0.35 + 0.65 * min(spd / 6.0, 1.0)) + 0.4;
    let near = (1.0 - smoothstep(0.0, wid, shp.y)) * step(-0.3, shp.y);
    let flow = vec2f((shp.z + F.camPos.w * spd * 0.9) * 0.045, shp.w * 0.32);
    let st = textureSample(foamTex, sampR, flow).r * 0.6 + textureSample(foamTex, sampR, flow * vec2f(2.7, 2.3) + vec2f(0.4, 0.1)).g * 0.4;
    let brk = smoothstep(0.5, 0.78, st * 0.8 + rag * 0.35 + 0.15 * fk - 0.3 * shp.y / wid);
    cover = max(cover, near * brk * mix(0.45, 0.95, fk) * (0.45 + 0.55 * min(spd / 4.0, 1.0)));
  }
  // [swarm:ocean] whitecaps start as dense bubbly white water, then age into thinning lace that the
  // wind drags out into long streaks (Beaufort 8: streaks along the wind; 10+: the sea turns white)
  let wd = F.windP[0].xy;
  let U10 = F.windP[0].z;
  let ws = vec2f(dot(xz, wd), dot(xz, vec2f(-wd.y, wd.x)));          // along-wind, cross-wind (m)
  let freshK = clamp(fwl.g * 1.6 + fresh * 0.8, 0.0, 1.0);
  // two lace layers at unrelated scales and orientations, so the texture never tiles visibly
  let r1 = vec2f(xz.x * 0.8 - xz.y * 0.6, xz.x * 0.6 + xz.y * 0.8);
  let laceA = textureSample(foamTex, sampR, r1 * 0.19 + vec2f(0.013, 0.0) * F.camPos.w).r;
  let laceB = textureSample(foamTex, sampR, ws * vec2f(0.27, 0.53) + vec2f(0.37, 0.71)).g;
  let lace = laceA * 0.62 + laceB * 0.38;
  // long thin wind streaks (two octaves, ~40 m and ~15 m long, about a metre apart)
  let stA = textureSample(foamTex, sampR, ws * vec2f(0.005, 0.021)).a;
  let stB = textureSample(foamTex, sampR, ws * vec2f(0.014, 0.06) + vec2f(0.5, 0.2)).a;
  // streak fields: long patches downwind of groups of breakers, open water between them
  let fieldN = textureSample(foamTex, sampR, ws * vec2f(0.0025, 0.009) + vec2f(0.21, 0.83)).b;
  let streakN = stA * 0.6 + stB * 0.4;
  let windK = smoothstep(14.0, 24.0, U10);
  let lanes = smoothstep(0.5, 0.78, streakN);
  // aged foam: sparse lacy patches in moderate wind, stretched into lanes in a gale
  cover *= mix(mix(smoothstep(0.3, 0.75, streakN) * 1.3, 0.55 + lanes * 1.5, windK), 1.0, freshK);
  let pat = foamPattern(xz, F.camPos.w);
  // soft coverage threshold on the lace: fresh foam has a short soft rim, aged foam is a translucent
  // lace whose holes open as it thins (no hard paper edges)
  let cv = clamp(cover, 0.0, 1.2);
  let soft = mix(0.2, 0.07, freshK) + fwidth(lace) + 0.02;
  let fm = smoothstep(1.0 - cv - soft, 1.0 - cv + soft, lace);
  var foamMask = fm * mix(0.62, 0.92, freshK) * smoothstep(0.0, 0.35, cv);
  // freshly broken crests: a bright bubbly core, still textured, never a flat sheet
  let bubC = textureSample(foamTex, sampR, r1 * 0.67 + vec2f(0.21, 0.53)).g;
  foamMask = max(foamMask, smoothstep(0.3, 0.95, fwl.g) * (0.62 + 0.33 * bubC) * smoothstep(0.1, 0.45, lace + 0.25 * fwl.g));
  foamMask = max(foamMask, rainSplash * 0.8);
  // free-standing streaks over the whole sea once the wind tears foam off the crests: marbled
  // lines (lace inside), denser in the gusts; a faint marbling of old foam between them
  let field = smoothstep(0.38, 0.68, fieldN + 0.25 * windK);
  let lineM = smoothstep(0.5, 0.74, streakN) * (0.35 + 0.65 * smoothstep(0.25, 0.7, lace));
  let marble = smoothstep(0.55, 0.8, laceA) * smoothstep(0.4, 0.62, stB) * 0.3;
  foamMask = max(foamMask, windK * windK * field * (lineM * 0.8 + marble) * (0.5 + 0.5 * smoothstep(0.25, 0.75, gustN)) * F.foamP.z);
  // submerged bubbles brighten and tint the water just beneath foam
  body += F.sssCol.rgb * (sunE * 0.05 + ambient * 0.35) * clamp(cover, 0.0, 1.0);
  body += vec3f(0.10, 0.32, 0.30) * skyUp * fwl.g * 0.35;
  // aerated wake water: bubble clouds under the surface glow pale turquoise, strongest when young
  let aer = smoothstep(0.2, 1.0, trail * (0.35 + 0.9 * rag)) * F.wake2.z * (0.06 + 0.94 * exp(-wt.b / 14.0));
  body = mix(body, vec3f(0.075, 0.25, 0.24) * (skyHemi * 1.2 + sunE * max(Ld.y, 0.0) * 0.45), clamp(aer * 0.6, 0.0, 0.6));
  // [swarm:ocean] propeller wash right aft of the transom: a widening lane of bubble-filled water
  // glowing pale turquoise, strongest at speed, fading over ~4 ship lengths of the trail
  {
    let hl = F.shipP2.x; let hb = F.shipP2.y;
    let back = -shp.z - hl;
    let pw = smoothstep(-2.0, 3.0, back) * exp(-max(back, 0.0) / (hl * 2.5))
           * (1.0 - smoothstep(hb * (0.45 + 0.05 * back), hb * (0.8 + 0.08 * back), abs(shp.w)))
           * smoothstep(0.5, 4.0, F.shipP2.w) * step(0.01, hl) * (0.6 + 0.4 * rag);
    body = mix(body, vec3f(0.09, 0.33, 0.30) * (skyHemi * 1.3 + sunE * max(Ld.y, 0.0) * 0.5), clamp(pw, 0.0, 1.0) * 0.75);
  }
  // shallow water near the islands: sandy turquoise, and surf where the waves run up the shore
  let depth = -landH(xz);
  let sn = textureSample(foamTex, sampR, xz * 0.045 + vec2f(0.13, 0.71)).r;
  if (depth < 30.0) {
    let sh = 1.0 - smoothstep(1.0, 22.0, depth);
    body = mix(body, vec3f(0.06, 0.20, 0.17) * (skyHemi * 1.4 + sunE * max(Ld.y, 0.0) * 0.7), sh * 0.75);
    let band = 0.5 + 0.5 * sin(depth * 1.6 - F.storm.w * 1.3 + sn * 4.0);
    let surf = (1.0 - smoothstep(0.4, 4.5, depth + sn * 2.0)) * (0.55 + 0.45 * band) + (1.0 - smoothstep(0.0, 1.2, depth)) * 0.6;
    foamMask = max(foamMask, clamp(surf * smoothstep(0.2, 0.7, pat + sn * 0.4), 0.0, 1.0));
  }
  // bubbly brightness variation inside the foam
  let bub = textureSample(foamTex, sampR, xz * 1.9 + vec2f(0.21, 0.53)).g;
  let foamAlb = vec3f(0.82, 0.87, 0.92) * (0.78 + 0.3 * bub);
  // diffuse: albedo * (sky irradiance / pi + sun * cos / pi); sky dominates at sunset
  // foam scatters light from the whole hemisphere (incl. the cool zenith): use a less saturated ambient
  let foamAmb = skyHemi * 1.0 + skyN * 0.3;
  let foamAmbN = mix(foamAmb, vec3f(dot(foamAmb, vec3f(0.2126, 0.7152, 0.0722))), 0.85);
  // grazing sun is largely self-shadowed by the foam's lumpy micro-structure
  let foamLit = foamAlb * (sunE * max(dot(nrm, Ld), 0.0) * 0.318 * 0.5 + foamAmbN * 1.55);

  if (F.post.w > 0.5) {
    // debug: r = foam cover, g = clamp(J), b = world foam level-0 weight
    if (F.post.w < 1.5) { return vec4f(cover, clamp(J * 0.5, 0.0, 1.0), w0 * 0.3, 1.0) * 0.2; }
    if (F.post.w > 2.5 && F.post.w < 3.5) { return vec4f(refl, 1.0); }
    if (F.post.w > 3.5 && F.post.w < 4.5) { return vec4f(vec3f(Fr), 1.0) * 0.5; }
    if (F.post.w > 4.5 && F.post.w < 5.5) { return vec4f(body * (1.0 - Fr), 1.0); }
    if (F.post.w > 5.5 && F.post.w < 6.5) { return vec4f(foamLit, 1.0); }
    if (F.post.w > 6.5 && F.post.w < 7.5) { return vec4f(skyUp, 1.0); }
    if (F.post.w > 7.5 && F.post.w < 8.5) { return vec4f(length(wv.yz) * 2.0, 0.5 + wv.r * 0.5, 0.5 - wv.r * 0.5, 1.0) * 0.3; }
    return vec4f(fwl.r, fwl.g, fresh, 1.0) * 0.2;
  }
  var col = body * (1.0 - Fr) + refl * Fr + spec;
  // lightning: the bolt (a near-vertical line) mirrored in the wave facets
  if (F.bolt.w > 0.0) {
    let bp = F.bolt.xy - in.rel.xz;
    let hd = length(bp);
    let rh = normalize(R.xz + vec2f(1e-5, 0.0));
    let side = abs(rh.x * bp.y - rh.y * bp.x);              // miss distance of the reflected ray (m)
    let ahead = step(0.0, dot(rh, bp));
    let w = 0.5 + hd * (0.010 + 0.22 * sig);
    let glint = exp(-side * side / (w * w)) * ahead * smoothstep(0.0, 0.05, R.y);
    col += vec3f(0.75, 0.82, 1.0) * F.bolt.w * glint * (Fr * 6.0 + 0.04) * 70.0 / (1.0 + hd * 0.004);
    // wide blue-white sheen of the flash on the whole sea
    col += refl * Fr * F.bolt.w * 0.6;
  }
  col = mix(col, foamLit, foamMask * 0.95);
  // [swarm:ocean] storm force: spume torn off the breaking crests hangs as a thin white veil just
  // downwind of them (blurred, upwind-shifted freshness of the coarse foam clipmap)
  let spK = smoothstep(19.0, 28.0, U10);
  if (spK > 0.0) {
    let up = (xz - wd * 4.0) / F.lodP.w;
    let spm = max(textureSampleLevel(foamWorld, sampR, up, 1u, 2.0).g * w1, fresh * (1.0 - w1)) * 1.2
            + textureSampleLevel(foamWorld, sampR, up, 1u, 4.0).g * w1 * 0.6;
    col = mix(col, foamLit * 0.85, clamp(spm, 0.0, 1.0) * spK * 0.22);
  }

  // ---- aerial perspective ----
  // aerial perspective: atmosphere extinction plus a marine haze floor
  let T = exp(-max(F.fogExt.rgb, vec3f(F.fogExt.w)) * dist);
  let hz = normalize(vec3f(-V.x, 0.002, -V.z));
  let fogCol = skyAtmo(hz);
  col = col * T + fogCol * (1.0 - T);
  return vec4f(col, 1.0);
}
`;

// Samples the displaced surface height under the camera (inverting the horizontal
// displacement with a few fixed-point iterations).
export const HEIGHT_PROBE = FRAME_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var dispTex: texture_2d_array<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<storage, read_write> outH: array<f32, 4>;
fn dispAt(xz: vec2f) -> vec3f {
  var d = vec3f(0.0);
  for (var c = 0u; c < ${CASCADES}u; c++) {
    d += textureSampleLevel(dispTex, samp, xz * F.cascInvL[c >> 2u][c & 3u], c, 0.0).xyz;
  }
  return d;
}
@compute @workgroup_size(1)
fn main() {
  let goal = F.camPos.xz;
  var x0 = goal;
  for (var i = 0; i < 4; i++) {
    let d = dispAt(x0);
    x0 = goal - d.xz;
  }
  outH[0] = dispAt(x0).y;
}
`;

// Water height at up to 16 hull points (for buoyancy). pts[i] = (x0, z0, x1, z1) world metres.
export const SHIP_PROBE = FRAME_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var dispTex: texture_2d_array<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> pts: array<vec4f, 8>;
@group(0) @binding(4) var<storage, read_write> outH: array<f32, 16>;
fn dispAt(xz: vec2f) -> vec3f {
  var d = vec3f(0.0);
  for (var c = 0u; c < ${CASCADES}u; c++) {
    d += textureSampleLevel(dispTex, samp, xz * F.cascInvL[c >> 2u][c & 3u], c, 0.0).xyz;
  }
  return d;
}
@compute @workgroup_size(16)
fn main(@builtin(local_invocation_index) i: u32) {
  let v = pts[i >> 1u];
  let goal = select(v.xy, v.zw, (i & 1u) == 1u);
  var x0 = goal;
  for (var k = 0; k < 4; k++) { x0 = goal - dispAt(x0).xz; }
  outH[i] = dispAt(x0).y;
}
`;
