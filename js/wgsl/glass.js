// [swarm:bridge] Wheelhouse view: windscreen glass (rain beads, sliding drops, rivulets, spray sheets, salt haze,
// night condensation), pantograph wipers, a Kent clear-view screen, window frames, console with radar / ECDIS
// glow and their reflection in the glass. One full-screen pass blended over the resolved HDR scene, plus a
// half-res blur chain of the scene for refraction. Geometry is ray-traced analytically in ship-local metres
// (x forward, y up, eye at the origin), so it rolls and pitches with the hull while the camera stays level.

const VS = /* wgsl */ `
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VO; o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0); o.uv = vec2f(p.x, 1.0 - p.y); return o;
}
`;

// 2x box downsample (one bilinear tap at the destination texel centre)
export const GLASS_DOWN = VS + /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@fragment fn fs(in: VO) -> @location(0) vec4f {
  return vec4f(min(textureSampleLevel(src, samp, in.uv, 0.0).rgb, vec3f(64.0)), 1.0);
}
`;

export const GLASS = VS + /* wgsl */ `
struct G { a: array<vec4f, 8> };
@group(0) @binding(0) var scn: texture_2d<f32>;   // half-res blurred scene, 4 mips
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> U: G;

// wheelhouse layout (metres, eye at origin)
const YS: f32 = -1.0;      // window sill
const YT: f32 = 0.62;       // window head
const X0: f32 = 1.55;       // window plane at the sill
const TS: f32 = 0.27;       // tan(15 deg): windows lean out at the top
const CW: f32 = 0.6;       // half width of the centre pane
const PW: f32 = 1.3;       // other panes
const MW: f32 = 0.04;      // half width of a mullion
const ZW: f32 = 4.5;        // front windows end here
const ZS: f32 = 4.7;        // side bulkheads
const CEIL: f32 = 0.86;
const FLOOR: f32 = -1.72;
const PA: vec2f = vec2f(0.55, -1.12);   // console panel front edge (x, y)
const PB: vec2f = vec2f(1.12, -0.97);   // console panel back edge
const CZ: f32 = 2.3;                     // console half width
const KR: f32 = 0.17;                    // clear-view screen radius
const KC: vec2f = vec2f(0.25, 0.95);      // its centre on the centre pane (z, s)

fn h21(p: vec2f) -> f32 { var q = fract(vec3f(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
fn h24(p: vec2f) -> vec4f {
  var q = fract(vec4f(p.xyxy) * vec4f(0.1031, 0.1030, 0.0973, 0.1099));
  q += dot(q, q.wzxy + 33.33); return fract((q.xxyz + q.yzzw) * q.zywx);
}
fn vn(p: vec2f) -> f32 {
  let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(h21(i), h21(i + vec2f(1.0, 0.0)), u.x), mix(h21(i + vec2f(0.0, 1.0)), h21(i + vec2f(1.0, 1.0)), u.x), u.y);
}
fn fbm(p: vec2f) -> f32 { return 0.5 * vn(p) + 0.3 * vn(p * 2.03 + 1.7) + 0.2 * vn(p * 4.01 + 3.1); }
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

// static beads, one per cell: xy = lens normal * mask, z = mask
fn beads(p: vec2f, cs: f32, dens: f32, since: f32, fill: f32, seed: f32) -> vec3f {
  let q = p / cs; let c = floor(q); let f = fract(q) - 0.5;
  let h = h24(c + seed);
  let r = mix(0.13, 0.34, h.z * h.z);
  let d = (f - (h.xy - 0.5) * 0.45) / r;
  let l = length(d * vec2f(1.0, 0.88));
  let alive = step(h.w, dens) * step(fract(h.w * 7.31 + h.z) * fill, since);
  let m = smoothstep(1.0, 0.55, l) * alive;
  return vec3f(d * m, m);
}

// sliding drops with a trail of droplets and a thin rivulet; xy normal, z mask, w trail (clears fog)
fn slide(p: vec2f, t: f32, cw: f32, per: f32, spd: f32, dens: f32, since: f32, fill: f32, seed: f32) -> vec4f {
  let col = floor(p.x / cw);
  let hc = h24(vec2f(col, seed));
  let on = step(hc.x, dens) * step(hc.y * fill, since);
  let w = 1.3 + hc.z * 2.2;
  let tt = t + 0.6 * sin(t * w + hc.w * 6.283) / w;                    // stick and slip, never upwards
  let v = spd * (0.45 + hc.y);
  let yq = (p.y + tt * v) / per + hc.w * 10.0;
  let row = floor(yq); let fy = fract(yq);
  let hr = h21(vec2f(col, row) + seed);
  let wx = (col + 0.5) * cw + cw * (0.22 * sin(p.y * 7.0 + hc.z * 6.283) + 0.08 * sin(p.y * 23.0 + hr * 6.283));
  let r = cw * (0.15 + 0.1 * hr);
  let dy = (fy - 0.3) * per;
  let dd = vec2f((p.x - wx) / r, dy / (r * select(1.0, 1.6, dy > 0.0)));
  let alive = on * step(hr, 0.8);
  let mD = smoothstep(1.0, 0.6, length(dd)) * alive;
  let tr = clamp(dy / (0.62 * per), 0.0, 1.0);
  let trail = step(0.0, dy) * (1.0 - tr) * alive;
  let ts = 0.012; let ty = dy / ts; let tf = fract(ty) - 0.5;
  let th = h21(vec2f(col * 3.1 + seed, floor(ty) + row * 17.0));
  let tr2 = r * (0.42 - 0.25 * tr) * (0.6 + 0.6 * th);
  let td = vec2f(p.x - wx + (th - 0.5) * r * 0.6, tf * ts) / tr2;
  let mT = smoothstep(1.0, 0.5, length(td)) * trail * step(th, 0.65);
  let rx = (p.x - wx) / (r * 0.3);
  let mR = exp(-rx * rx) * trail * 0.35;
  let n = dd * mD + td * mT + vec2f(rx * mR * 0.8, 0.0);
  return vec4f(n, max(mD, max(mT, mR)), trail * smoothstep(1.8, 0.0, abs(rx) * 0.5));
}

// screens on the console panel; pc = metres on the panel (z, along-panel), returns emitted radiance (unit scale)
fn screens(pc: vec2f, t: f32, storm: f32, night: f32) -> vec3f {
  var e = vec3f(0.0);
  let q = pc.y;                                        // 0 front .. 0.58 back
  let inQ = step(0.07, q) * step(q, 0.5);
  // radar (port of centre)
  let rc = vec2f(-0.75, 0.285);
  let rp = pc - rc;
  if (abs(rp.x) < 0.3 && inQ > 0.5) {
    var c = vec3f(0.006, 0.012, 0.03);
    let R = 0.19; let d = length(rp); let a = atan2(rp.x, rp.y);
    let sw = fract(t / 2.6) * 6.283 - 3.1416;
    var lag = sw - a; lag = lag - 6.283 * floor(lag / 6.283);
    let glow = exp(-lag * 1.6);
    if (d < R) {
      let ring = smoothstep(0.004, 0.0, abs(fract(d / R * 4.0 + 0.5) - 0.5) * R / 4.0 * 2.0);
      c += vec3f(0.05, 0.22, 0.12) * ring * 0.5;
      let clutter = smoothstep(0.55 - 0.25 * storm, 1.0, fbm(rp * 90.0 + t * 0.3)) * smoothstep(R * (0.25 + 0.35 * storm), 0.0, d);
      let land = smoothstep(0.7, 0.74, fbm(rp * 9.0 + vec2f(3.0, 1.0))) * step(0.55 * R, d) * 0.6;
      let tgt = smoothstep(0.012, 0.004, length(rp - vec2f(0.06, 0.1))) + smoothstep(0.01, 0.003, length(rp - vec2f(-0.11, 0.05)));
      c += vec3f(1.0, 0.62, 0.12) * (clutter * 0.9 + land + tgt) * (0.3 + 0.7 * glow);
      c += vec3f(0.1, 0.6, 0.3) * glow * 0.12;
      c += vec3f(0.7, 0.8, 0.8) * smoothstep(0.003, 0.0, abs(rp.x)) * step(0.0, rp.y) * 0.25;   // heading line
    }
    c += vec3f(0.2, 0.5, 0.3) * step(0.21, abs(rp.y)) * 0.15 * step(abs(rp.x), 0.26);            // menu bars
    e = c;
  }
  // ECDIS (starboard of centre)
  let ec = vec2f(0.75, 0.285);
  let ep = pc - ec;
  if (abs(ep.x) < 0.3 && inQ > 0.5) {
    let deep = fbm(ep * 2.5 + vec2f(5.0, 2.0));
    var c = mix(vec3f(0.01, 0.025, 0.07), vec3f(0.02, 0.06, 0.12), smoothstep(0.35, 0.6, deep));
    let land = smoothstep(0.66, 0.68, deep);
    c = mix(c, vec3f(0.09, 0.07, 0.03), land);
    c += vec3f(0.03, 0.15, 0.16) * smoothstep(0.006, 0.0, abs(fract(deep * 4.0) - 0.5) * 0.02) * 0.5 * (1.0 - land);
    let rl = abs(ep.x * 0.8 - ep.y * 0.6 + 0.01);
    c += vec3f(0.5, 0.08, 0.05) * smoothstep(0.003, 0.001, rl) * step(0.5, fract(ep.x * 40.0));
    let os = ep - vec2f(0.0, -0.02);
    c += vec3f(1.0, 0.45, 0.08) * smoothstep(0.012, 0.007, max(abs(os.x) * 1.8 + os.y * 0.6, -os.y)) * 1.5;
    c = select(c, vec3f(0.05, 0.06, 0.07), abs(ep.y) > 0.19);
    e = c;
  }
  // conning display: amber read-outs
  let cp = pc - vec2f(0.0, 0.285);
  if (abs(cp.x) < 0.24 && inQ > 0.5) {
    var c = vec3f(0.008, 0.008, 0.012);
    let cell = floor(cp * vec2f(28.0, 18.0));
    let fr = fract(cp * vec2f(28.0, 18.0));
    let lit = step(0.45, h21(cell + floor(t * 0.5) * step(0.8, h21(cell * 1.7)))) * step(0.15, fr.x) * step(fr.x, 0.85) * step(0.25, fr.y) * step(fr.y, 0.75);
    c += vec3f(1.0, 0.55, 0.1) * lit * step(abs(cp.y), 0.16) * 0.5;
    c += vec3f(0.1, 0.8, 0.3) * smoothstep(0.004, 0.0, abs(cp.y + 0.18)) * step(abs(cp.x), 0.2 * fract(t * 0.05) + 0.02) * 0.6;
    e = c;
  }
  // indicator LEDs along the front edge
  let lp = vec2f(fract(pc.x * 6.0) - 0.5, (q - 0.035) * 6.0);
  let ld = smoothstep(0.06, 0.02, length(lp)) * step(abs(pc.x), 2.0);
  let lh = h21(vec2f(floor(pc.x * 6.0), 3.0));
  e += select(vec3f(0.1, 1.0, 0.2), vec3f(1.0, 0.12, 0.05), lh > 0.7) * ld * 0.8 * step(0.25, lh);
  return e;
}

struct Hit { t: f32, kind: i32 };   // 0 none, 1 window, 2 side window, 3 ceiling, 4 panel, 5 dash, 6 console front, 7 floor, 8 back wall

fn trace(o: vec3f, d: vec3f, front: bool) -> Hit {
  var h = Hit(1e9, 0);
  // front windows
  let den = d.x - d.y * TS;
  if (front && den > 1e-4) {
    let t = (X0 - YS * TS - (o.x - o.y * TS)) / den;
    let p = o + d * t;
    if (t > 0.0 && abs(p.z) < ZS && p.y > YS - 0.03) { h = Hit(t, 1); }
  }
  // side bulkheads
  if (front && abs(d.z) > 1e-4) {
    let t = (sign(d.z) * ZS - o.z) / d.z;
    if (t > 0.0 && t < h.t) { h = Hit(t, 2); }
  }
  if (d.y > 1e-4) { let t = (CEIL - o.y) / d.y; if (t > 0.0 && t < h.t) { h = Hit(t, 3); } }
  if (d.y < -1e-4) {
    let t = (FLOOR - o.y) / d.y; if (t > 0.0 && t < h.t) { h = Hit(t, 7); }
    let td = (PB.y - o.y) / d.y; let pd = o + d * td;
    if (td > 0.0 && td < h.t && pd.x > PB.x && abs(pd.z) < CZ) { h = Hit(td, 5); }
  }
  // tilted console panel
  let tv = normalize(PB - PA);
  let nv = vec2f(-tv.y, tv.x);
  let dn = d.x * nv.x + d.y * nv.y;
  if (dn < -1e-4) {
    let t = ((PA.x - o.x) * nv.x + (PA.y - o.y) * nv.y) / dn;
    let p = o + d * t;
    let s = (p.x - PA.x) * tv.x + (p.y - PA.y) * tv.y;
    if (t > 0.0 && t < h.t && s >= 0.0 && s <= length(PB - PA) && abs(p.z) < CZ) { h = Hit(t, 4); }
  }
  if (d.x > 1e-4) {
    let t = (PA.x - o.x) / d.x; let p = o + d * t;
    if (t > 0.0 && t < h.t && p.y < PA.y && abs(p.z) < CZ) { h = Hit(t, 6); }
  }
  if (d.x < -1e-4) { let t = (-3.2 - o.x) / d.x; if (t > 0.0 && t < h.t) { h = Hit(t, 8); } }
  return h;
}

// pane layout along a window wall: returns (pane centre, half width, distance to the nearest mullion edge, pane index)
fn pane(z: f32) -> vec4f {
  let az = abs(z);
  if (az < CW) { return vec4f(0.0, CW, CW - az, 0.0); }
  let k = ceil((az - CW) / PW);
  let c = sign(z) * (CW + (k - 0.5) * PW);
  return vec4f(c, PW * 0.5, PW * 0.5 - abs(z - c), k * sign(z));
}

@fragment fn fs(in: VO) -> @location(0) vec4f {
  let time = U.a[0].w; let wet = U.a[1].w; let storm = U.a[2].w;
  let night = U.a[3].x; let flash = U.a[3].y; let kent = U.a[3].z; let wt = U.a[3].w;
  let sheetAge = U.a[4].x; let sheetAmp = U.a[4].y; let pixAng = U.a[4].z; let offFor = U.a[4].w;
  let sunL = U.a[5].xyz; let sunI = U.a[5].w;
  let speed = U.a[6].x; let boost = U.a[6].y; let scrB = U.a[6].z;
  let ndc = vec2f(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
  let d = normalize(U.a[2].xyz + ndc.x * U.a[0].xyz + ndc.y * U.a[1].xyz);

  // exterior light: a few taps of the blurred scene (same for every pixel)
  let ext = (textureSampleLevel(scn, samp, vec2f(0.25, 0.3), 3.0).rgb + textureSampleLevel(scn, samp, vec2f(0.5, 0.25), 3.0).rgb
    + textureSampleLevel(scn, samp, vec2f(0.75, 0.3), 3.0).rgb + textureSampleLevel(scn, samp, vec2f(0.5, 0.55), 3.0).rgb) * 0.25
    * (1.0 + flash * 3.0);
  let extL = lum(ext);
  let glowCol = vec3f(0.35, 0.75, 0.45) * 0.6 + vec3f(1.0, 0.6, 0.15) * 0.4;   // console glow tint
  let scr = scrB;

  let h = trace(vec3f(0.0), d, true);
  let p = d * h.t;
  let pw = h.t * pixAng;                                        // pixel footprint (m) at the hit

  // ---------------- glass (front or side windows) ----------------
  var gp = vec2f(0.0);          // glass coordinates: across, up the pane (m)
  var isGlass = false;
  var pn = vec4f(0.0);
  var gH = YT - YS;
  if (h.kind == 1) {
    gp = vec2f(p.z, (p.y - YS) * 1.035);
    isGlass = abs(p.z) < ZW && p.y > YS && p.y < YT;
    pn = pane(p.z);
  } else if (h.kind == 2) {
    gp = vec2f(-p.x * sign(p.z), (p.y - YS));
    isGlass = p.x > -2.6 && p.x < 0.95 && p.y > YS && p.y < YT;
    pn = pane(p.x + 0.85);
    pn.w += 20.0 * sign(p.z);
  }
  let pe = pw * 1.5 + 0.002;
  if (isGlass) {
    // mullions and frame gasket
    let edge = min(min(pn.z - MW, gp.y), gH * 1.035 - gp.y);
    if (edge < 0.0) { isGlass = false; }
    // wipers on every pane but the centre one (it has the clear-view screen)
    var since = 1e4;
    let wiper = abs(pn.w) > 0.5 && abs(pn.w) < 19.5;
    var blade = 0.0;
    var nAdd = vec2f(0.0);
    if (wiper && isGlass) {
      let T = 1.9;
      let ph = fract(wt / T + pn.w * 0.07);
      let amp = pn.y - 0.12;
      let s = clamp((gp.x - pn.x) / amp, -1.0, 1.0);
      let bx = pn.x - amp * cos(ph * 6.2832);
      let f1 = acos(-s) / 6.2832;
      let l1 = fract(ph - f1); let l2 = fract(ph - (1.0 - f1));
      since = min(l1, l2) * T + offFor;
      if (abs(gp.x - pn.x) > amp + 0.02) { since = 1e4; }
      let gy = gp.y; let top = gH * 1.035 - 0.07;
      blade = smoothstep(0.008 + pe, 0.008, abs(gp.x - bx)) * step(0.06, gy) * step(gy, top);
      // pantograph arm from below the sill to the blade middle
      let a0 = vec2f(pn.x - amp * 0.25 * cos(ph * 6.2832), -0.1);
      let a1 = vec2f(bx, top * 0.5);
      let ab = a1 - a0; let ap = gp - a0;
      let ad = length(ap - ab * clamp(dot(ap, ab) / dot(ab, ab), 0.0, 1.0));
      blade = max(blade, smoothstep(0.005 + pe, 0.005, ad));
      // water bead pushed ahead of the blade
      let dir = sign(sin(ph * 6.2832));
      let bd = (gp.x - bx - dir * 0.02) / 0.007;
      nAdd = vec2f(-bd * exp(-bd * bd) * 0.8 * wet, 0.0);
    }
    // clear-view screen on the centre pane
    let kd = length(gp - KC);
    let inK = abs(pn.w) < 0.5 && kd < KR;
    if (inK) { since = mix(offFor + 1e3 * (1.0 - kent), 0.0, kent); }
    // spray sheet and rain on the glass
    let fill = mix(7.0, 1.2, wet);
    let dens = clamp(wet * 1.1 + boost, 0.0, 1.0);
    var n = nAdd;
    var m = 0.0;
    var trail = 0.0;
    if (dens > 0.01) {
      let gpw = gp + vec2f(pn.w * 3.7, 0.0);
      let b1 = beads(gpw, 0.016, dens * 0.9, since, fill, 1.0);
      let b2 = beads(gpw, 0.042, dens * 0.5, since, fill * 1.5, 7.0);
      let s1 = slide(gpw, time, 0.07, 0.7, 0.07 + 0.08 * wet, dens * 0.8, since, fill * 2.0, 3.0);
      let s2 = slide(gpw + vec2f(0.031, 0.3), time * 1.07, 0.11, 1.0, 0.05 + 0.1 * wet, dens * 0.5, since, fill * 3.0, 11.0);
      n += b1.xy * 0.7 + b2.xy + s1.xy + s2.xy;
      m = max(max(b1.z, b2.z), max(s1.z, s2.z));
      trail = max(s1.w, s2.w);
    }
    var film = 0.0;
    var foam = 0.0;
    if (sheetAmp > 0.001) {
      let tA = sheetAge;
      let env = sheetAmp * smoothstep(0.0, 0.05, tA) * exp(-tA / 1.6) * step(tA, since);
      let fp = vec2f(gp.x * 6.0 + pn.w * 2.0, gp.y * 0.7 + tA * (0.4 + 0.8 * tA));
      let thr = mix(0.12, 0.7, smoothstep(0.0, 3.0, tA));
      let e = 0.012;
      let f0 = fbm(fp * 2.0); let fx = fbm((fp + vec2f(e, 0.0)) * 2.0); let fy = fbm((fp + vec2f(0.0, e)) * 2.0);
      film = smoothstep(thr, thr + 0.2, f0) * env;
      n += vec2f(fx - f0, fy - f0) / e * 0.07 * film;
      m = max(m, film);
      foam = film * exp(-tA / 0.5) * smoothstep(0.3, 0.7, f0);
    }
    if (inK && kent > 0.5) {                                   // thin spinning film inside the screen
      let ang = atan2(gp.y - KC.y, gp.x - KC.x);
      let rr = (fract(kd * 70.0 + time * 0.0) - 0.5) * wet * 0.3 * vn(vec2f(kd * 40.0, ang * 3.0 + time * 40.0));
      n += normalize(gp - KC + 1e-5) * rr;
      m = max(m, abs(rr) * 0.6);
    }

    // salt haze, heavier low on the pane and outside the wiped arc; night condensation creeping from the edges
    let salt = (0.03 + 0.12 * storm + 0.04 * wet) * (0.7 + 0.6 * fbm(gp * 9.0)) * (1.0 + 0.8 * smoothstep(0.35, 0.0, gp.y))
      * select(1.0, 0.55, since < 100.0) * select(1.0, 0.15, inK && kent > 0.5);
    let fogN = night * (0.75 + 0.25 * wet) * smoothstep(0.2, 0.0, edge + 0.05 * (fbm(gp * 6.0) - 0.5)) * (1.0 - trail) * select(1.0, 0.0, since < 50.0);
    let haze = clamp(salt + fogN * 0.85, 0.0, 0.95);

    // refracted, defocused view through the water
    let off = vec2f(-n.x, n.y) * 0.07;
    let base = textureSampleLevel(scn, samp, in.uv, 2.0).rgb;
    var D = textureSampleLevel(scn, samp, in.uv + off, 1.0).rgb;
    let nl = clamp(length(n) / max(m, 1e-3), 0.0, 1.0);
    D *= mix(1.0, 0.7, smoothstep(0.7, 1.0, nl));                              // dark rims
    let n3 = normalize(vec3f(n, max(m, 0.2)));
    D += ext * 1.2 * pow(max(dot(n3, normalize(vec3f(0.15, 0.85, 0.5))), 0.0), 24.0) * m;   // sky highlight
    D = mix(D, ext * 1.3 + lum(ext) * 0.3, foam * 0.7);                              // aerated spray
    let V = mix(base * 0.85 + ext * 0.25, base * 0.6 + glowCol * scr * 0.25 * (1.0 - smoothstep(-0.3, 0.6, gp.y)), fogN / max(haze, 1e-3) * step(0.001, haze));
    // sun glare in the salt film
    let sg = sunI * pow(max(dot(d, sunL), 0.0), 6.0) * (salt * 4.0 + m * 0.5);
    var S = V * haze;
    var A = haze;
    S = D * m + (1.0 - m) * S; A = 1.0 - (1.0 - m) * (1.0 - A);
    S += ext * sg * 2.0;
    // instruments reflected in the glass (both faces, Fresnel)
    let wn = normalize(vec3f(select(1.0, 0.0, h.kind == 2), select(-TS, 0.0, h.kind == 2), select(0.0, sign(p.z), h.kind == 2)));
    let r = reflect(d, wn);
    let rh = trace(p, r, false);
    let cosi = max(dot(-d, wn), 0.0);
    let F = 0.08 + 0.9 * pow(1.0 - cosi, 5.0);
    var refl = vec3f(0.0);
    if (rh.kind == 4) {
      let q = p + r * rh.t;
      let s = (q.x - PA.x) * normalize(PB - PA).x + (q.y - PA.y) * normalize(PB - PA).y;
      refl = screens(vec2f(q.z, s), time, storm, night) * scr;
    } else if (rh.kind == 5 || rh.kind == 3) {
      refl = ext * 0.015;
    }
    S += refl * F * (1.0 - m * 0.5);
    // Kent screen rim and hub, wiper blades
    let rim = smoothstep(pe, 0.0, abs(kd - KR) - 0.007) * select(0.0, 1.0, abs(pn.w) < 0.5);
    let hub = smoothstep(0.028 + pe, 0.028, kd) * select(0.0, 1.0, abs(pn.w) < 0.5);
    let opq = max(max(rim, hub), blade);
    if (opq > 0.0) {
      let shade = ext * 0.05 + glowCol * scr * 0.02 + ext * 0.4 * smoothstep(0.02, 0.0, abs(kd - 0.02)) * hub;
      S = mix(S, shade * 0.6, opq); A = mix(A, 1.0, opq);
    }
    if (isGlass) {
      let aa = smoothstep(0.0, pe, edge);                     // soft mullion edge
      let fr = vec3f(0.02) * ext + glowCol * scr * 0.01 * smoothstep(0.4, -0.2, gp.y);
      return vec4f(mix(fr, S, aa), mix(1.0, A, aa));
    }
  }

  // ---------------- opaque interior ----------------
  var nrm = vec3f(-1.0, 0.0, 0.0);
  var alb = 0.04;
  var emit = vec3f(0.0);
  switch h.kind {
    case 1: {      // mullions, sill, head of the windows
      let pnn = pane(p.z);
      let side = smoothstep(MW, MW * 0.3, pnn.z) * step(YS, p.y) * step(p.y, YT);
      nrm = normalize(vec3f(-1.0, 0.0, sign(p.z - pnn.x) * side * 2.0));
      alb = select(0.05, 0.25, p.y > YT);
    }
    case 2: { nrm = vec3f(0.0, 0.0, -sign(p.z)); alb = 0.2; }
    case 3: {
      nrm = vec3f(0.0, -1.0, 0.0); alb = 0.45;
      let pnl = step(0.48, abs(fract(p.x * 0.8) - 0.5)) + step(0.48, abs(fract(p.z * 0.8) - 0.5));
      alb *= 1.0 - 0.3 * clamp(pnl, 0.0, 1.0);
    }
    case 4: {
      let tv = normalize(PB - PA);
      nrm = vec3f(-tv.y, tv.x, 0.0); alb = 0.03;
      let s = (p.x - PA.x) * tv.x + (p.y - PA.y) * tv.y;
      emit = screens(vec2f(p.z, s), time, storm, night) * scr;
    }
    case 5: { nrm = vec3f(0.0, 1.0, 0.0); alb = 0.025; }
    case 6: { nrm = vec3f(-1.0, 0.0, 0.0); alb = 0.05; }
    case 7: { nrm = vec3f(0.0, 1.0, 0.0); alb = 0.06; }
    default: { nrm = vec3f(1.0, 0.0, 0.0); alb = 0.12; }
  }
  let vf = 0.03 + 0.3 * max(nrm.x, 0.0) + 0.2 * max(nrm.y, 0.0) + 0.1 * max(-nrm.y, 0.0) + 0.12 * abs(nrm.z);
  var col = alb * ext * vf * 2.0;
  // sun through the windows on surfaces facing up (no shadows; soft)
  col += alb * ext * 0.6 * max(dot(nrm, sunL), 0.0) * max(sunL.x, 0.0) * sunI * smoothstep(0.0, 0.1, sunL.y);
  // instrument glow on nearby surfaces, dim red night lighting
  let near = exp(-max(length(p.xy - vec2f(0.7, -0.85)) - 0.1, 0.0) * 2.5) * smoothstep(CZ + 0.5, CZ - 0.5, abs(p.z));
  col += alb * glowCol * scr * near * 0.25;
  col += alb * vec3f(0.5, 0.03, 0.02) * 0.002 * night;
  return vec4f(col + emit, 1.0);
}
`;
