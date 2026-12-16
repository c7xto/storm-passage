// Shaders for js/traffic.js: distant ships (lit, fogged like the ocean) and their sprites
// (nav lights, funnel smoke, wakes). Same bindings 0-5 as the mesh shader, so the group-0
// resources of the main pass can be reused.
import { FRAME_WGSL, ATMO_CORE_WGSL, ENV_MIPS } from './common.js';
import { SKY_RENDER_FUNCS } from './sky.js';

const HEAD = FRAME_WGSL + ATMO_CORE_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var transLUT: texture_2d<f32>;
@group(0) @binding(2) var skyLUT: texture_2d<f32>;
@group(0) @binding(3) var sampC: sampler;
@group(0) @binding(4) var envCube: texture_cube<f32>;
@group(0) @binding(5) var<storage, read> sunVis: array<f32, 4>;
` + SKY_RENDER_FUNCS + /* wgsl */ `
const ENV_MAXMIP: f32 = ${ENV_MIPS - 1}.0;
fn h21(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453); }
fn vn(p: vec2f) -> f32 {
  let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(h21(i), h21(i + vec2f(1.0, 0.0)), u.x), mix(h21(i + vec2f(0.0, 1.0)), h21(i + vec2f(1.0, 1.0)), u.x), u.y);
}
// sunlight reaching a world point (cloud shadows included), 0 below the horizon
fn sunAt(wp: vec3f) -> vec3f {
  return smoothstep(-0.012, 0.006, F.sunDir.y) * sunIlluminance() * select(sunVis[0], cloudShadow(wp), F.vcl.x > 0.5);
}
// the ocean's own aerial perspective + sea mist, so ships sit in the same air as the water
fn aerial(col: vec3f, rel: vec3f, wy: f32, mist: f32) -> vec3f {
  let dist = length(rel);
  let T = exp(-max(F.fogExt.rgb, vec3f(F.fogExt.w)) * dist);
  let fogCol = skyAtmo(normalize(vec3f(rel.x, 0.002, rel.z)));
  var c = col * T + fogCol * (1.0 - T);
  let m = (1.0 - exp(-max(dist - 700.0, 0.0) * mist * 0.001)) * exp(-max(wy, 0.0) / 140.0);
  return mix(c, fogCol * 1.05, clamp(m, 0.0, 0.96));
}
`;

// ---------------------------------------------------------------- hulls
export const TRAFFIC_MESH = HEAD + /* wgsl */ `
struct VU { m0: vec4f, m1: vec4f, m2: vec4f, pos: vec4f, p: vec4f };  // p: seed, mist, night, -
@group(0) @binding(6) var<uniform> Vv: VU;
struct VO {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f, @location(1) n: vec3f, @location(2) col: vec3f,
  @location(3) lp: vec3f, @location(4) ln: vec3f, @location(5) @interpolate(flat) mat: f32,
};
@vertex fn vs(@location(0) p: vec3f, @location(1) n: vec3f, @location(2) c: vec3f, @location(3) m: f32) -> VO {
  var o: VO;
  let wp = Vv.pos.xyz + Vv.m0.xyz * p.x + Vv.m1.xyz * p.y + Vv.m2.xyz * p.z;
  o.rel = wp - F.camPos.xyz;
  o.pos = F.viewProj * vec4f(o.rel, 1.0);
  o.n = normalize(Vv.m0.xyz * n.x + Vv.m1.xyz * n.y + Vv.m2.xyz * n.z);
  o.col = c; o.lp = p; o.ln = n; o.mat = m;
  return o;
}
fn containerCol(k: f32) -> vec3f {
  var pal = array<vec3f, 10>(
    vec3f(0.20, 0.025, 0.02), vec3f(0.02, 0.07, 0.28), vec3f(0.17, 0.18, 0.19), vec3f(0.03, 0.17, 0.06), vec3f(0.55, 0.14, 0.02),
    vec3f(0.52, 0.53, 0.52), vec3f(0.12, 0.05, 0.02), vec3f(0.02, 0.18, 0.20), vec3f(0.52, 0.36, 0.03), vec3f(0.012, 0.025, 0.10));
  return pal[min(u32(k * 10.0), 9u)];
}
@fragment fn fs(in: VO) -> @location(0) vec4f {
  let fwAll = fwidth(in.lp);
  let dist = length(in.rel);
  let V = -in.rel / dist;
  var N = normalize(in.n);
  let wp = in.rel + F.camPos.xyz;
  var albedo = in.col;
  var rough = 0.55;
  var glass = 0.0;
  var emis = vec3f(0.0);
  let seed = Vv.p.x;
  let lp = in.lp;
  let m = in.mat;
  let nm = abs(in.ln);
  if (m > 0.5 && m < 1.5) {
    // containers: one colour per 20 ft / 40 ft box, tiers of 2.59 m; far away the pattern melts to its average
    let tier = floor((lp.y - in.col.x) / 2.59 - 0.001);
    let pair = h21(vec2f(floor(lp.x / 12.2), floor(lp.z / 2.44) + seed)) < 0.6;
    let cx = select(floor(lp.x / 6.1), floor(lp.x / 12.2) * 2.0, pair);
    let k = h21(vec2f(cx * 7.13 + tier * 3.7 + seed * 11.0, floor(lp.z / 2.44) * 5.31 + tier * 1.3));
    let kk = pow(k, 1.35);
    var cc = containerCol(kk);
    let fw = max(fwAll.x, fwAll.z) / 2.44 + fwAll.y / 2.59;
    cc = mix(cc, vec3f(0.17, 0.12, 0.10), smoothstep(0.35, 1.1, fw));
    let edge = min(fract(lp.y / 2.59), 1.0 - fract(lp.y / 2.59));
    albedo = cc * (0.82 + 0.18 * smoothstep(0.0, 0.04, edge)) * (0.9 + 0.2 * h21(vec2f(cx, tier + seed)));
    rough = 0.6;
  } else if (m > 1.5 && m < 2.5) {
    // white superstructure with window rows (3 m decks)
    let u = select(lp.x, lp.z, nm.x > nm.z);
    let win = step(0.35, fract(lp.y / 3.0)) * step(fract(u / 2.4), 0.62) * step(nm.y, 0.5);
    let lit = step(0.55, h21(vec2f(floor(u / 2.4), floor(lp.y / 3.0) + seed * 3.0)));
    albedo = mix(albedo, vec3f(0.012, 0.018, 0.025), win);
    glass = win;
    emis = vec3f(1.0, 0.68, 0.36) * win * lit * 0.9;
  } else if (m > 6.5 && m < 7.5) {
    // bridge: a continuous glass band
    let band = step(0.18, fract(lp.y / 3.4)) * step(fract(lp.y / 3.4), 0.72) * step(nm.y, 0.5);
    albedo = mix(albedo, vec3f(0.01, 0.016, 0.022), band);
    glass = band;
    emis = vec3f(0.5, 0.6, 0.7) * band * 0.12 + vec3f(1.0, 0.7, 0.4) * band * step(0.4, h21(vec2f(floor(lp.x / 2.4 + lp.z / 2.4), seed))) * 0.7;
  } else if (m > 2.5 && m < 3.5) {
    // steel deck: weathered, a little lighter where the paint is worn
    albedo *= 0.8 + 0.4 * vn(vec2f(lp.x, lp.z) * 0.35 + seed);
    rough = 0.8;
  } else if (m < 0.5) {
    // hull paint: anti-fouling red under a boot-top, a soft grime line and rust-streaked topsides
    let under = 1.0 - smoothstep(-0.05, 0.25, lp.y);
    albedo = mix(albedo * (0.85 + 0.3 * vn(vec2f(lp.x * 0.05, lp.y * 0.6))), vec3f(0.17, 0.028, 0.02), under);
    rough = 0.45;
  } else if (m > 3.5 && m < 4.5) {
    // sail cloth: two-sided, lit through
    if (dot(N, V) < 0.0) { N = -N; }
    rough = 0.9;
  } else if (m > 4.5 && m < 5.5) {
    rough = 0.4;   // dark thin gear: masts, rails, gantries
  }
  // lights shining at night from windows
  emis *= Vv.p.z;
  let L = F.sunDir.xyz;
  let sunE = sunAt(wp);
  var NdL = dot(N, L);
  var dif = max(NdL, 0.0);
  if (m > 3.5 && m < 4.5) { dif = abs(NdL) * 0.75 + max(-NdL, 0.0) * 0.25; }
  let H = normalize(V + L);
  let NdV = max(dot(N, V), 1e-3);
  let Fs = 0.04 + 0.96 * pow(1.0 - max(dot(V, H), 0.0), 5.0);
  let a = rough * rough; let a2 = a * a;
  let NdH = max(dot(N, H), 0.0);
  let dd = NdH * NdH * (a2 - 1.0) + 1.0;
  let spec = a2 / (3.14159 * dd * dd) * Fs * 0.25 / max(dif * 0.5 + 0.5, 0.1);
  var direct = (albedo * (1.0 - Fs) / PI + spec) * dif * sunE;
  let ao = mix(0.5, 1.0, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  let irr = textureSampleLevel(envCube, sampC, N, ENV_MAXMIP).rgb;
  let ambD = albedo * irr * ao * 1.1;
  var col = direct + ambD + emis;
  // glass reflects the sky
  if (glass > 0.0) {
    var R = reflect(-V, N); R.y = max(R.y, 0.02);
    let fr = 0.04 + 0.96 * pow(1.0 - NdV, 5.0);
    col += textureSampleLevel(envCube, sampC, normalize(R), 2.0).rgb * fr * glass * 1.3;
  }
  col = aerial(col, in.rel, wp.y, Vv.p.y);
  return vec4f(col, 1.0);
}
`;

// ---------------------------------------------------------------- sprites
// instance: a = xyz world, w size (m) | b = rgb, w alpha | c = kind, yaw, half width, seed | d = alpha at end, ...
// kind 0 = point light (additive, pixel sized), 1 = smoke puff (camera facing), 2 = flat foam quad on the sea
export const TRAFFIC_SPRITE = HEAD + /* wgsl */ `
struct SO {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f, @location(1) col: vec3f, @location(2) @interpolate(flat) k: vec4f, @location(3) wp: vec3f,
};
@vertex fn vs(@builtin(vertex_index) vi: u32, @location(0) a: vec4f, @location(1) b: vec4f, @location(2) c: vec4f, @location(3) d: vec4f) -> SO {
  var cs = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  let k = cs[vi];
  var o: SO;
  let rel0 = a.xyz - F.camPos.xyz;
  let dz0 = max(dot(rel0, F.camFwd.xyz), 1.0);
  let right = normalize(F.camRight.xyz);
  let up = normalize(F.camUp.xyz);
  var wp = a.xyz;
  let kind = c.x;
  var col = b.rgb;
  var uv = k;
  if (kind < 0.5) {
    let wpp = dz0 * 2.0 * length(F.camUp.xyz) / F.screen.y;      // metres per pixel here
    let halfPx = 16.0;
    wp += (right * k.x + up * k.y) * halfPx * wpp;
    uv = k * halfPx;
    col = col * exp(-max(F.fogExt.rgb, vec3f(F.fogExt.w)) * length(rel0));
  } else if (kind < 1.5) {
    wp += (right * k.x + up * k.y) * a.w;
    let sunE = sunAt(a.xyz);
    let irr = textureSampleLevel(envCube, sampC, vec3f(0.0, 1.0, 0.0), ENV_MAXMIP).rgb;
    col = b.rgb * (sunE * 0.2 + irr * 1.1);
    col = aerial(col, rel0, a.y, d.z);
  } else {
    let fwd = vec3f(cos(c.y), 0.0, -sin(c.y));
    let sd = vec3f(sin(c.y), 0.0, cos(c.y));
    wp += fwd * k.x * a.w + sd * k.y * c.z;
    uv = vec2f(k.x * 0.5 + 0.5, k.y);
    let sunE = sunAt(wp);
    let irr = textureSampleLevel(envCube, sampC, vec3f(0.0, 1.0, 0.0), ENV_MAXMIP).rgb;
    col = b.rgb * (sunE * max(F.sunDir.y, 0.0) / PI + irr * 0.9);
    col = aerial(col, wp - F.camPos.xyz, 0.0, d.z);
  }
  let rel = wp - F.camPos.xyz;
  o.pos = F.viewProj * vec4f(rel, 1.0);
  o.uv = uv; o.col = col; o.k = vec4f(kind, b.w, d.x, c.w); o.wp = wp;
  return o;
}
@fragment fn fs(in: SO) -> @location(0) vec4f {
  let kind = in.k.x;
  if (kind < 0.5) {
    let r2 = dot(in.uv, in.uv);
    let core = exp(-r2 / 1.7);
    let halo = 0.05 * exp(-sqrt(r2) / 4.5);
    return vec4f(in.col * (core + halo), 0.0);
  }
  if (kind < 1.5) {
    let r2 = dot(in.uv, in.uv);
    let n = 0.7 + 0.6 * vn(in.uv * 2.5 + in.k.w * 13.0);
    let al = in.k.y * exp(-r2 * 2.6) * n * (1.0 - smoothstep(0.7, 1.0, sqrt(r2)));
    return vec4f(in.col * al, al);
  }
  let u = in.uv.x; let v = in.uv.y;
  var al = mix(in.k.y, in.k.z, u) * (1.0 - smoothstep(0.25, 1.0, abs(v)));
  if (kind > 2.5) { al *= smoothstep(0.0, 0.22, u) * smoothstep(1.0, 0.78, u); }
  let n = vn(in.wp.xz * vec2f(0.05, 0.05) + in.k.w) * 0.6 + vn(in.wp.xz * 0.31 + in.k.w * 3.0) * 0.4;
  al *= smoothstep(0.18, 0.7, n + 0.35 * (1.0 - abs(v)));
  return vec4f(in.col * al, al);
}
`;
