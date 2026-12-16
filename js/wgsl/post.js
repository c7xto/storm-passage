// Bloom (dual-filter chain) and final composite with AgX tonemapping.
const FS_TRI = /* wgsl */ `
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VO;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}
`;

export const BLOOM_DOWN = FS_TRI + /* wgsl */ `
struct P { texel: vec4f };   // xy = 1/src size, z = first pass (karis + threshold)
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> U: P;
fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn tap(uv: vec2f) -> vec3f { return textureSampleLevel(src, samp, uv, 0.0).rgb; }
fn karis(c: vec3f) -> f32 { return 1.0 / (1.0 + luma(c) * 0.25); }
@fragment fn fs(in: VO) -> @location(0) vec4f {
  let t = U.texel.xy;
  let uv = in.uv;
  let a = tap(uv + t * vec2f(-2.0, -2.0));
  let b = tap(uv + t * vec2f(0.0, -2.0));
  let c = tap(uv + t * vec2f(2.0, -2.0));
  let d = tap(uv + t * vec2f(-2.0, 0.0));
  let e = tap(uv);
  let f = tap(uv + t * vec2f(2.0, 0.0));
  let g = tap(uv + t * vec2f(-2.0, 2.0));
  let h = tap(uv + t * vec2f(0.0, 2.0));
  let i = tap(uv + t * vec2f(2.0, 2.0));
  let j = tap(uv + t * vec2f(-1.0, -1.0));
  let k = tap(uv + t * vec2f(1.0, -1.0));
  let l = tap(uv + t * vec2f(-1.0, 1.0));
  let m = tap(uv + t * vec2f(1.0, 1.0));
  var o: vec3f;
  if (U.texel.z > 0.5) {
    // Karis average on the first downsample to tame fireflies from sun glints
    let g0 = (a + b + d + e) * 0.25;
    let g1 = (b + c + e + f) * 0.25;
    let g2 = (d + e + g + h) * 0.25;
    let g3 = (e + f + h + i) * 0.25;
    let g4 = (j + k + l + m) * 0.25;
    let w0 = karis(g0) * 0.125; let w1 = karis(g1) * 0.125; let w2 = karis(g2) * 0.125;
    let w3 = karis(g3) * 0.125; let w4 = karis(g4) * 0.5;
    o = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / (w0 + w1 + w2 + w3 + w4);
  } else {
    o = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
  }
  return vec4f(min(o, vec3f(6.0e4)), 1.0);
}
`;

export const BLOOM_UP = FS_TRI + /* wgsl */ `
struct P { texel: vec4f };   // xy = 1/src size, z = radius, w = weight
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> U: P;
fn tap(uv: vec2f) -> vec3f { return textureSampleLevel(src, samp, uv, 0.0).rgb; }
@fragment fn fs(in: VO) -> @location(0) vec4f {
  let t = U.texel.xy * U.texel.z;
  let uv = in.uv;
  var o = tap(uv) * 4.0;
  o += (tap(uv + vec2f(-t.x, 0.0)) + tap(uv + vec2f(t.x, 0.0)) + tap(uv + vec2f(0.0, -t.y)) + tap(uv + vec2f(0.0, t.y))) * 2.0;
  o += tap(uv + vec2f(-t.x, -t.y)) + tap(uv + vec2f(t.x, -t.y)) + tap(uv + vec2f(-t.x, t.y)) + tap(uv + vec2f(t.x, t.y));
  return vec4f(o * (U.texel.w / 16.0), 1.0);
}
`;

export const COMPOSITE = FS_TRI + /* wgsl */ `
// p: nominal exposure, bloom, frame, vignette; q: saturation, contrast, warmth, rain; r: grain, flash, lift, time
// s: lens wetness, chromatic aberration, flare, -
struct P { p: vec4f, q: vec4f, r: vec4f, s: vec4f };
struct ES { adapted: f32, goal: f32, exposure: f32, frame: f32 };
@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var bloom: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> U: P;
@group(0) @binding(4) var<storage, read> E: ES;

fn agxContrast(x: vec3f) -> vec3f {
  let x2 = x * x;
  let x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}
fn agx(v: vec3f) -> vec3f {
  let m = mat3x3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                  0.0784335999999992, 0.878468636469772, 0.0784336,
                  0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  let minEv = -12.47393;
  let maxEv = 4.026069;
  var x = m * max(v, vec3f(1e-10));
  x = clamp(log2(x), vec3f(minEv), vec3f(maxEv));
  x = (x - minEv) / (maxEv - minEv);
  return agxContrast(x);
}
fn agxEotf(v: vec3f) -> vec3f {
  let mi = mat3x3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                   -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                   -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
  return mi * v;
}
fn agxLook(v: vec3f, sat: f32, power: f32) -> vec3f {
  let l = dot(v, vec3f(0.2126, 0.7152, 0.0722));
  let p = pow(max(v, vec3f(0.0)), vec3f(power));
  return l + sat * (p - l);
}
fn h11(x: f32) -> f32 { return fract(sin(x * 12.9898) * 43758.5453); }
// one layer of falling rain streaks in screen space (y down); sc = columns per screen height
fn rainLayer(p: vec2f, t: f32, sc: f32, sp: f32, len: f32) -> f32 {
  var q = vec2f(p.x + p.y * 0.16, p.y) * vec2f(sc, sc * 0.09);
  let col = floor(q.x);
  q.y -= t * sp + h11(col) * 13.0;
  let cy = floor(q.y);
  let h = h11(col * 3.7 + cy * 57.3);
  let fx = fract(q.x) - 0.5 + (h - 0.5) * 0.7;
  let fy = fract(q.y);
  let w = 1.0 - smoothstep(0.02, 0.09, abs(fx));
  let l = smoothstep(0.0, 0.06, fy) * (1.0 - smoothstep(len * 0.5, len, fy));
  return w * l * step(0.6, h) * (0.3 + 0.7 * fract(h * 7.31));
}
fn ign(p: vec2f) -> f32 { return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715)))); }
fn h21(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453); }

// Water drops on the lens: one drop per grid cell, born, sliding down with a thin trail, then drying.
// Returns (refraction normal xy, drop mask). p = aspect-corrected uv * cells, y down; wet = coverage 0..1.
fn dropLayer(p: vec2f, t: f32, seed: f32, wet: f32) -> vec3f {
  let id = floor(p);
  let h = h21(id + seed);
  let h2 = h21(id * 1.71 + seed + 9.1);
  let h3 = h21(id * 2.37 + seed + 4.7);
  if (h > 0.15 + 0.75 * wet) { return vec3f(0.0); }
  let f = p - id - 0.5;
  let life = fract(t * (0.05 + 0.09 * h2) + h3);           // one life: appear, sit, slide, dry
  let r = (0.09 + 0.13 * h2) * smoothstep(0.0, 0.08, life) * (1.0 - smoothstep(0.78, 1.0, life));
  let slide = smoothstep(0.35, 0.95, life);                 // bigger drops let go and run down
  let cx = (h3 - 0.5) * 0.5;
  let cy0 = (h - 0.5) * 0.4 - 0.1;
  let cy = cy0 + slide * 0.55 * step(0.14, r);
  let q = (f - vec2f(cx, cy)) * vec2f(1.0, 0.85);
  let d = length(q);
  let m = smoothstep(r, r * 0.8, d);
  // trail left above the drop while it runs: a thin, faint streak with a small refraction
  let tr = smoothstep(0.035, 0.0, abs(f.x - cx)) * step(cy0, f.y) * step(f.y, cy - r * 0.5) * slide * step(0.14, r) * (1.0 - smoothstep(0.9, 1.0, life));
  var n = q / max(r, 1e-3) * m;
  n += vec2f((f.x - cx) * 30.0, 0.0) * tr * 0.3;
  return vec3f(n, max(m, tr * 0.5));
}

@fragment fn fs(in: VO) -> @location(0) vec4f {
  let dims = vec2f(textureDimensions(hdr));
  let asp = dims.x / dims.y;
  let ex = E.exposure;
  let t = U.r.w;
  var uv = in.uv;
  var dropM = 0.0;
  if (U.s.x > 0.001) {
    let sp = vec2f(in.uv.x * asp, in.uv.y);
    let d1 = dropLayer(sp * 7.0, t, 1.0, U.s.x);
    let d2 = dropLayer(sp * 13.0 + 3.3, t * 1.3, 7.0, U.s.x * 0.8);
    // drops are far out of focus: the image inside is inverted, shrunk and soft
    uv = in.uv - (d1.xy * 0.05 + d2.xy * 0.028) * vec2f(1.0 / asp, 1.0);
    dropM = max(d1.z, d2.z);
  }
  // lateral chromatic aberration: red and blue scaled slightly apart, growing with the radius
  let rc = (uv - 0.5) * vec2f(asp, 1.0);
  let cao = rc * dot(rc, rc) * U.s.y * vec2f(1.0 / asp, 1.0);
  var c = vec3f(textureSampleLevel(hdr, samp, uv + cao, 0.0).r,
                textureSampleLevel(hdr, samp, uv, 0.0).g,
                textureSampleLevel(hdr, samp, uv - cao, 0.0).b);
  // the up-chain accumulates 8 blur levels
  let b = textureSampleLevel(bloom, samp, uv, 0.0).rgb * (1.0 / 8.0);
  if (dropM > 0.0) {
    c = mix(c, b, 0.55 * dropM);
    // bright rim: the drop edge catches the sky
    c *= 1.0 + 0.25 * dropM * smoothstep(0.5, 1.0, dropM) * (1.0 - smoothstep(0.9, 1.0, dropM));
  }
  c = mix(c, b, U.p.y);
  // restrained lens flare: three ghosts of anything far brighter than the sun-free scene (the sun disk)
  if (U.s.z > 0.001) {
    let cu = in.uv - 0.5;
    var g = vec3f(0.0);
    let g0 = textureSampleLevel(bloom, samp, 0.5 - cu * 0.42, 0.0).rgb * (ex / 8.0);
    let g1 = textureSampleLevel(bloom, samp, 0.5 - cu * 0.9, 0.0).rgb * (ex / 8.0);
    let g2 = textureSampleLevel(bloom, samp, 0.5 + cu * 1.6, 0.0).rgb * (ex / 8.0);
    g += max(g0 - 3.0, vec3f(0.0)) * vec3f(0.5, 0.75, 1.0) * 0.03;
    g += max(g1 - 3.0, vec3f(0.0)) * vec3f(1.0, 0.7, 0.45) * 0.02;
    g += max(g2 - 3.0, vec3f(0.0)) * vec3f(0.7, 1.0, 0.7) * 0.012;
    c += g * U.s.z / max(ex, 1e-3);
  }
  c *= ex * (1.0 + 0.5 * U.r.y);
  c += vec3f(0.75, 0.82, 1.0) * U.r.y * 0.08;
  // rain: three depths of streaks, lit by the blurred scene around them
  if (U.q.w > 0.001) {
    let sp = in.pos.xy / dims.y;
    let r = rainLayer(sp, t, 55.0, 7.0, 0.45) * 0.5 + rainLayer(sp + 0.31, t, 120.0, 11.0, 0.4) * 0.3 + rainLayer(sp + 0.67, t, 240.0, 16.0, 0.35) * 0.18;
    let amb = dot(b, vec3f(0.2126, 0.7152, 0.0722)) * ex;
    c += vec3f(0.85, 0.9, 1.0) * r * U.q.w * (0.03 + 0.3 * amb) / max(ex, 0.05);
  }
  // subtle vignette
  let d = (in.uv - 0.5) * vec2f(asp, 1.0);
  c *= 1.0 - U.p.w * dot(d, d);
  c *= vec3f(1.0 + U.q.z, 1.0, 1.0 - U.q.z);
  // scotopic shift (Purkinje): once the eye has opened up well past the daylight exposure, colour drains and cools
  let gainEV = log2(max(ex, 1e-4) / max(U.p.x, 1e-4));
  let purk = smoothstep(0.8, 2.6, gainEV);
  c *= vec3f(1.0 - 0.35 * purk, 1.0, 1.0 + 0.35 * purk);
  // film/sensor-like highlight desaturation: very bright glints and the sun go towards white
  let lum = dot(c, vec3f(0.2126, 0.7152, 0.0722));
  c = mix(c, vec3f(lum), smoothstep(0.7, 6.0, lum) * 0.55);
  var o = agx(c);
  o = agxLook(o, U.q.x * (1.0 - 0.5 * purk), U.q.y);
  o = agxEotf(o);
  // triangular dither against banding in the sky gradients
  let n = ign(in.pos.xy + U.p.z * 5.588238) + ign(in.pos.xy * 1.37 + 17.0 + U.p.z * 3.1) - 1.0;
  o += n / 255.0;
  // sensor grain (luma, stronger in the mid-tones), rising with the gain the camera had to add; slight black lift
  let gl = dot(o, vec3f(0.2126, 0.7152, 0.0722));
  let g1 = ign(in.pos.xy * 0.731 + U.p.z * 11.37) + ign(in.pos.xy * 1.913 + 41.0 + U.p.z * 7.1) - 1.0;
  o += g1 * U.r.x * (1.0 + 0.45 * max(gainEV, 0.0)) * (0.35 + 0.65 * 4.0 * gl * (1.0 - gl));
  o = o * (1.0 - U.r.z) + U.r.z;
  return vec4f(clamp(o, vec3f(0.0), vec3f(1.0)), 1.0);
}
`;
