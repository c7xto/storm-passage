// Light beams of our own ship: deck floodlights and an optional searchlight, seen as scattering in
// rain, spray and fog (analytic cone, 6 samples per covered pixel), plus a pool of light on the sea.
// The cone is a mesh (24 sides, drawn without culling); the fragment solves ray / cone, clips at the sea
// and integrates the scattering with a forward-peaked phase function. Cost: ~216 vertices per beam,
// fragments only where a cone covers the screen. Each beam is 4 vec4 (apex+length, dir+cosA, colour+power, tanA+kind).
import { FRAME_WGSL } from './wgsl/common.js';

export const MAX_BEAMS = 8;
const SEG = 24;
const WGSL = FRAME_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
struct Beam { apex: vec4f, dir: vec4f, col: vec4f, p: vec4f };
struct Beams { n: vec4f, b: array<Beam, ${MAX_BEAMS}> };
@group(0) @binding(1) var<uniform> BM: Beams;
struct VO {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) @interpolate(flat) bi: u32,
  @location(2) uv: vec2f,
  @location(3) @interpolate(flat) kind: f32,
};
fn hg(c: f32, g: f32) -> f32 { return (1.0 - g * g) / (4.0 * 3.14159265 * pow(1.0 + g * g - 2.0 * g * c, 1.5)); }
fn h1(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453); }
fn vn(p: vec2f) -> f32 {
  let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(h1(i), h1(i + vec2f(1.0, 0.0)), u.x), mix(h1(i + vec2f(0.0, 1.0)), h1(i + vec2f(1.0, 1.0)), u.x), u.y);
}
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  var o: VO;
  let B = BM.b[ii];
  let d = B.dir.xyz;
  var up = vec3f(0.0, 1.0, 0.0);
  if (abs(d.y) > 0.98) { up = vec3f(1.0, 0.0, 0.0); }
  let u = normalize(cross(d, up)); let v = cross(d, u);
  let L = B.apex.w; let R = L * B.p.x * 1.03;
  let hh = B.apex.y - B.p.z;
  var pw: vec3f;
  var kind = 0.0;
  if (vi < ${SEG * 6}u) {
    let k = vi / 6u; let s = vi % 6u;
    let a0 = f32(k) * 6.2831853 / ${SEG}.0; let a1 = f32(k + 1u) * 6.2831853 / ${SEG}.0;
    let r0 = (u * cos(a0) + v * sin(a0)) * R; let r1 = (u * cos(a1) + v * sin(a1)) * R;
    let ctr = B.apex.xyz + d * L;
    if (s == 0u) { pw = B.apex.xyz; } else if (s == 1u) { pw = ctr + r0; } else if (s == 2u) { pw = ctr + r1; }
    else if (s == 3u) { pw = ctr; } else if (s == 4u) { pw = ctr + r1; } else { pw = ctr + r0; }
  } else {
    // pool of light on the sea: the cone's footprint, drawn just above the mean surface
    kind = 1.0;
    let k = (vi - ${SEG * 6}u) / 3u; let s = (vi - ${SEG * 6}u) % 3u;
    let dh = normalize(vec3f(d.x, 0.0, d.z) + vec3f(1e-4, 0.0, 0.0));
    let sd = vec3f(-dh.z, 0.0, dh.x);
    let hit = B.apex.xyz + d * (hh / max(-d.y, 0.05));
    let el = clamp(-d.y, 0.25, 1.0);
    let rr = hh / max(-d.y, 0.05) * B.p.x * 1.4;
    let a0 = f32(k) * 6.2831853 / ${SEG}.0; let a1 = f32(k + 1u) * 6.2831853 / ${SEG}.0;
    let q0 = hit + (dh * cos(a0) * rr / el + sd * sin(a0) * rr); let q1 = hit + (dh * cos(a1) * rr / el + sd * sin(a1) * rr);
    if (s == 0u) { pw = hit; } else if (s == 1u) { pw = q0; } else { pw = q1; }
    pw.y = B.p.z + 0.18;
    o.uv = select(select(vec2f(cos(a1), sin(a1)), vec2f(cos(a0), sin(a0)), s == 1u), vec2f(0.0), s == 0u);
  }
  o.rel = pw - F.camPos.xyz;
  o.pos = F.viewProj * vec4f(o.rel, 1.0);
  o.bi = ii; o.kind = kind;
  return o;
}
@fragment fn fs(in: VO) -> @location(0) vec4f {
  let B = BM.b[in.bi];
  let I = B.col.w;
  if (I < 0.001) { discard; }
  let rain = F.storm.y; let storm = F.storm.x;
  let ext = max(max(F.fogExt.r, F.fogExt.g), max(F.fogExt.b, F.fogExt.w));
  // scattering coefficient per metre: haze + fog + rain + blown spray
  let dens = 5.0e-4 + ext * 1.3 + rain * 0.0075 + storm * 0.0022;
  let rd = normalize(in.rel);
  let d = B.dir.xyz;
  let t = F.camPos.w;
  if (in.kind > 0.5) {
    // the pool on the water: soft footprint, broken by wind ripples (glitter), brighter in rain and spray
    let q = 1.0 - dot(in.uv, in.uv);
    if (q <= 0.0) { discard; }
    let wp = F.camPos.xz + in.rel.xz;
    let rip = vn(wp * 1.7 + vec2f(t * 0.9, -t * 0.6)) * 0.6 + vn(wp * 4.3 - vec2f(t * 1.7, t * 0.4)) * 0.4;
    let wind = F.windP[0].z;
    let br = mix(select(0.75, 1.0, B.p.w > 0.5), 0.25 + 1.5 * smoothstep(0.35, 0.8, rip), select(clamp(wind / 14.0, 0.0, 1.0), 0.0, B.p.w > 0.5));
    let dist = max(length(in.rel), 1.0);
    let g = q * q * (0.10 + 0.9 * q) * br * (1.0 + 2.0 * rain * select(1.0, 0.0, B.p.w > 0.5));   // rain glitter: sea only
    return vec4f(B.col.rgb * g * I * select(0.9, 0.07, B.p.w > 0.5), 0.0);
  }
  // ray / cone: (X.d)^2 = c^2 |X|^2 with X = t*rd - apex (camera-relative coordinates)
  let A = B.apex.xyz - F.camPos.xyz;
  let c2 = B.dir.w * B.dir.w;
  let co = -A;
  let rdd = dot(rd, d); let cod = dot(co, d);
  let qa = rdd * rdd - c2;
  let qb = 2.0 * (rdd * cod - dot(rd, co) * c2);
  let qc = cod * cod - dot(co, co) * c2;
  var t0 = 0.0; var t1 = 1.0e4;
  let sa = rdd;
  let disc = qb * qb - 4.0 * qa * qc;
  if (abs(qa) > 1e-7) {
    if (disc > 0.0) {
      let sq = sqrt(disc);
      var ta = (-qb - sq) / (2.0 * qa); var tb = (-qb + sq) / (2.0 * qa);
      if (ta > tb) { let tmp = ta; ta = tb; tb = tmp; }
      if (qa < 0.0) { t0 = ta; t1 = tb; }
      else if (sa > 0.0) { t0 = tb; } else { t1 = ta; }
    } else if (qa < 0.0) { discard; }
  }
  t0 = max(t0, 0.0);
  // axial clip: in front of the lamp (s > 0) and before the end of the beam (s < L)
  let s0 = cod;
  if (abs(sa) > 1e-5) {
    let tA = (0.0 - s0) / sa; let tL = (B.apex.w - s0) / sa;
    t0 = max(t0, min(tA, tL)); t1 = min(t1, max(tA, tL));
  } else if (s0 < 0.0 || s0 > B.apex.w) { discard; }
  // clip at the floor plane (the sea, or the deck for the floodlights)
  let fy = F.camPos.y - B.p.z;
  if (rd.y < -1e-4) { t1 = min(t1, -fy / rd.y); }
  else if (rd.y > 1e-4) { t0 = max(t0, -fy / rd.y); }
  else if (fy < 0.0) { discard; }
  t1 = min(t1, t0 + B.apex.w * 1.6);
  if (t1 <= t0) { discard; }
  const N = 6;
  let dt = (t1 - t0) / f32(N);
  let jit = fract(dot(in.pos.xy, vec2f(0.06711056, 0.00583715)) * 52.9829189);
  let tanA = B.p.x;
  let wdir = F.windP[0].xy;
  var acc = 0.0;
  for (var i = 0; i < N; i++) {
    let tt = t0 + (f32(i) + jit) * dt;
    let X = rd * tt - A;
    let s = max(dot(X, d), 0.05);
    let perp = length(X - d * s);
    let qq = perp / (s * tanA);
    let prof = pow(clamp(1.0 - qq * qq, 0.0, 1.0), 1.2 + B.p.y * 2.0);
    let att = 1.0 / (1.0 + s * s * 0.0035);
    // gusting, uneven air: slow noise drifting with the wind
    let wpos = (X + F.camPos.xyz);
    let n = 0.55 + 0.9 * vn(wpos.xz * 0.09 + wpos.y * 0.13 + vec2f(t * 0.7) * wdir * 1.5);
    acc += prof * att * n * dt;
  }
  let cth = clamp(-rdd, -1.0, 1.0);
  let ph = 0.55 * hg(cth, 0.62) + 0.45 * hg(cth, -0.15);
  let S = dens * acc * ph;
  return vec4f(B.col.rgb * S * I * 45.0, 0.0);
}
`;

export async function makeBeams({ device, frameUBO, HDR, MSAA }) {
  const mod = device.createShaderModule({ code: WGSL, label: 'beams' });
  const info = await mod.getCompilationInfo();
  for (const m of info.messages) if (m.type === 'error') console.error('beams WGSL', m.lineNum, m.message);
  const pipe = await device.createRenderPipelineAsync({
    label: 'beams', layout: 'auto',
    vertex: { module: mod, entryPoint: 'vs' },
    fragment: { module: mod, entryPoint: 'fs', targets: [{ format: HDR, blend: {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } } }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater' },
    multisample: { count: MSAA },
  });
  const data = new Float32Array(4 + MAX_BEAMS * 16);
  const buf = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: 'beams' });
  const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: frameUBO } }, { binding: 1, resource: { buffer: buf } }] });
  let n = 0;
  return {
    // list of { p: [x,y,z] world, d: [x,y,z] unit, half: radians, len: m, col: [r,g,b], power, soft }
    set(list) {
      n = Math.min(list.length, MAX_BEAMS);
      data[0] = n;
      for (let i = 0; i < n; i++) {
        const b = list[i], o = 4 + i * 16;
        data[o] = b.p[0]; data[o + 1] = b.p[1]; data[o + 2] = b.p[2]; data[o + 3] = b.len;
        data[o + 4] = b.d[0]; data[o + 5] = b.d[1]; data[o + 6] = b.d[2]; data[o + 7] = Math.cos(b.half);
        data[o + 8] = b.col[0]; data[o + 9] = b.col[1]; data[o + 10] = b.col[2]; data[o + 11] = b.power;
        data[o + 12] = Math.tan(b.half); data[o + 13] = b.soft || 0; data[o + 14] = b.floor || 0; data[o + 15] = b.deck ? 1 : 0;
      }
      if (n) device.queue.writeBuffer(buf, 0, data, 0, 4 + n * 16);
    },
    count: () => n,
    draw(rp) {
      if (!n) return;
      rp.setPipeline(pipe);
      rp.setBindGroup(0, bg);
      rp.draw(SEG * 9, n);
    },
  };
}
