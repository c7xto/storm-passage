// [swarm:coast] The lighthouse at the end of the passage: tower geometry (merged into the islet mesh by
// world.js, vertex uv.x = 1 structure, 2 = lit lantern glass) and the rotating beam (additive ribbons + lens flash).
import { FRAME_WGSL } from './wgsl/common.js';

export const LIGHT = { x: 350, z: -3300, tower: 22, lampH: 23.7, period: 9.0 };   // period of one full turn (s)

const W = [0.50, 0.50, 0.48], RED = [0.26, 0.028, 0.02], BLK = [0.03, 0.03, 0.032], GLASS = [0.6, 0.5, 0.3], ROOF = [0.05, 0.045, 0.05];
const HOUSE = [0.46, 0.45, 0.42];

// Builds the tower + keeper's house on ground height `gy` at (LIGHT.x, LIGHT.z). Returns plain arrays (13 floats / vertex).
export function lighthouseGeom(groundAt) {
  const V = [], I = [];
  const base = groundAt(LIGHT.x, LIGHT.z) - 2.0;
  const quad = (a, b, c, d, n, col, flag) => {
    const k = V.length / 13;
    for (const p of [a, b, c, d]) V.push(p[0], p[1], p[2], n[0], n[1], n[2], col[0], col[1], col[2], 0.7, 0, flag, 0);
    I.push(k, k + 1, k + 2, k, k + 2, k + 3);
  };
  const SEG = 20;
  // one lathe band between ring (r0, y0) and ring (r1, y1) about the tower axis
  const band = (r0, y0, r1, y1, col, flag = 0) => {
    const dy = y1 - y0, dr = r0 - r1, l = Math.hypot(dy, dr) || 1;
    for (let s = 0; s < SEG; s++) {
      const a0 = (s / SEG) * 2 * Math.PI, a1 = ((s + 1) / SEG) * 2 * Math.PI;
      const am = (a0 + a1) / 2, nrm = [Math.cos(am) * dy / l, dr / l, Math.sin(am) * dy / l];
      const p = (r, y, a) => [LIGHT.x + Math.cos(a) * r, base + y, LIGHT.z + Math.sin(a) * r];
      quad(p(r0, y0, a0), p(r0, y0, a1), p(r1, y1, a1), p(r1, y1, a0), nrm, col, flag);
    }
  };
  const T = LIGHT.tower, rad = (y) => 3.6 - 1.2 * (y / T);
  band(rad(0), 0, rad(9), 9, W); band(rad(9), 9, rad(13), 13, RED); band(rad(13), 13, rad(T), T, W);
  band(rad(T), T, 3.5, T + 0.25, W);          // gallery slab
  band(3.5, T + 0.25, 3.5, T + 1.3, BLK);     // parapet
  band(1.7, T + 0.3, 1.7, T + 3.4, GLASS, 2); // lantern glass
  band(1.9, T + 3.4, 2.0, T + 3.7, BLK);      // eave
  band(2.0, T + 3.7, 0.15, T + 5.4, ROOF);    // cap
  // keeper's house: a white box with a dark gabled roof, beside the tower
  const hx = LIGHT.x + 11, hz = LIGHT.z + 3, hy = groundAt(hx, hz) - 1.0, hw = 5, hd = 2.6, hh = 3.6, rh = 1.9;
  const P = (x, y, z) => [hx + x, hy + y, hz + z];
  const wall = (a, b, c, d, n) => quad(P(...a), P(...b), P(...c), P(...d), n, HOUSE, 0);
  wall([-hw, 0, hd], [hw, 0, hd], [hw, hh, hd], [-hw, hh, hd], [0, 0, 1]);
  wall([hw, 0, -hd], [-hw, 0, -hd], [-hw, hh, -hd], [hw, hh, -hd], [0, 0, -1]);
  wall([hw, 0, hd], [hw, 0, -hd], [hw, hh, -hd], [hw, hh, hd], [1, 0, 0]);
  wall([-hw, 0, -hd], [-hw, 0, hd], [-hw, hh, hd], [-hw, hh, -hd], [-1, 0, 0]);
  const ro = (a, b, c, d, n) => quad(P(...a), P(...b), P(...c), P(...d), n, ROOF, 0);
  ro([-hw - 0.4, hh, hd + 0.4], [hw + 0.4, hh, hd + 0.4], [hw + 0.4, hh + rh, 0], [-hw - 0.4, hh + rh, 0], [0, 0.8, 0.6]);
  ro([hw + 0.4, hh, -hd - 0.4], [-hw - 0.4, hh, -hd - 0.4], [-hw - 0.4, hh + rh, 0], [hw + 0.4, hh + rh, 0], [0, 0.8, -0.6]);
  const g1 = [P(hw, hh, hd), P(hw, hh, -hd), P(hw, hh + rh, 0)];   // gable ends
  quad(g1[0], g1[1], g1[2], g1[2], [1, 0, 0], HOUSE, 0);
  const g2 = [P(-hw, hh, -hd), P(-hw, hh, hd), P(-hw, hh + rh, 0)];
  quad(g2[0], g2[1], g2[2], g2[2], [-1, 0, 0], HOUSE, 0);
  return { V, I, base, lampY: base + LIGHT.lampH };
}

// ---- beam renderer: two opposite beams as camera-facing ribbons, plus the lens flash when a beam points at us ----
const BEAM_WGSL = FRAME_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<uniform> L: vec4f;       // lamp world x, y, z, period (s)
struct BO { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) q: vec3f, @location(2) d: vec3f };
const LEN: f32 = 9000.0;
const SPREAD: f32 = 0.02;   // beam half-width growth (m per m)
fn lampOn() -> f32 {
  return max(smoothstep(0.0, 0.5, F.night.x), 0.55 * F.storm.x);
}
fn sigma() -> f32 { return max(F.fogExt.w, 6e-5) + 5e-4 * F.storm.y; }
fn beamDir(k: u32) -> vec3f {
  let a = F.camPos.w * 6.2831853 / L.w + f32(k) * 3.14159265;
  return normalize(vec3f(cos(a), 0.004, sin(a)));
}
@vertex fn vsBeam(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> BO {
  var o: BO;
  var c = array<vec2f, 6>(vec2f(0.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(0.0, -1.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
  let k = c[vi];
  let lamp = L.xyz - F.camPos.xyz;
  if (ii < 2u) {
    let d = beamDir(ii);
    let s = k.x * LEN;
    let ctr = lamp + d * s;
    let side = normalize(cross(d, -ctr) + vec3f(0.0, 1e-3, 0.0));
    let w = 2.0 + s * SPREAD;
    let p = ctr + side * k.y * w;
    o.pos = F.viewProj * vec4f(p, 1.0);
    o.rel = p; o.q = vec3f(k.y * w, s, 0.0); o.d = d;   // lateral offset in metres: affine in the ribbon plane, so it interpolates exactly
  } else {
    let dist = length(lamp);
    let right = normalize(cross(vec3f(0.0, 1.0, 0.0), lamp));
    let up = normalize(cross(lamp, right));
    let sz = dist * 0.035 + 2.0;
    let p = lamp + (right * k.y + up * (k.x * 2.0 - 1.0)) * sz;
    o.pos = F.viewProj * vec4f(p, 1.0);
    o.rel = p; o.q = vec3f(k.y, k.x * 2.0 - 1.0, 1.0); o.d = vec3f(0.0);
  }
  return o;
}
@fragment fn fsBeam(in: BO) -> @location(0) vec4f {
  let on = lampOn();
  if (on < 0.01) { discard; }
  let sg = sigma();
  let lamp = L.xyz - F.camPos.xyz;
  let toCamL = normalize(-lamp);
  if (in.q.z > 0.5) {
    // lens flash: each beam, when it points at the viewer, lights up the lantern; a steady small lamp glow
    let r2 = dot(in.q.xy, in.q.xy);
    var fl = 0.0;
    for (var k = 0u; k < 2u; k++) { fl += pow(max(dot(beamDir(k), toCamL), 0.0), 60.0); }
    let T = exp(-sg * length(lamp));
    let core = exp(-r2 * 90.0) * 6.0 + exp(-r2 * 9.0) * (0.25 + 8.0 * fl);
    return vec4f(vec3f(1.0, 0.82, 0.5) * core * T * on * 4.0, 0.0);
  }
  let g = max(dot(in.d, normalize(-in.rel)), 0.0);
  let phase = 0.12 + 1.4 * pow(g, 6.0);
  let s = in.q.y;
  let qx = in.q.x / (2.0 + s * SPREAD);   // across the beam, -1..1 (k.y itself skews on the trapezoid's two triangles)
  let prof = exp(-qx * qx * 3.2) * (1.0 - smoothstep(0.55, 1.0, abs(qx)));
  let T = exp(-sg * (s + length(in.rel)));
  let near = (1.0 - exp(-s * 0.05)) * smoothstep(30.0, 500.0, length(in.rel));                     // nothing inside the lantern itself
  let soft = smoothstep(0.0, L.y, in.rel.y + F.camPos.y) * (1.0 - smoothstep(0.5 * LEN, LEN, s));   // no hard cut at the sea or at the ribbon's end
  let L0 = 2.5e3 * (sg - 3e-5) * phase * prof * T * near * on * soft;
  return vec4f(vec3f(1.0, 0.86, 0.58) * L0, 0.0);
}
`;

export async function makeLighthouse(device, { frameUBO, hdr, msaa, lamp }) {
  const mod = device.createShaderModule({ code: BEAM_WGSL, label: 'lighthouse' });
  const pipe = await device.createRenderPipelineAsync({
    label: 'lighthouse', layout: 'auto',
    vertex: { module: mod, entryPoint: 'vsBeam' },
    fragment: { module: mod, entryPoint: 'fsBeam', targets: [{ format: hdr, blend: {
      color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'one', dstFactor: 'one' } } }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater' },
    multisample: { count: msaa },
  });
  const ubo = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: 'lighthouse ubo' });
  device.queue.writeBuffer(ubo, 0, new Float32Array([lamp[0], lamp[1], lamp[2], LIGHT.period]));
  const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: frameUBO } }, { binding: 1, resource: { buffer: ubo } }] });
  return { draw(rp) { rp.setPipeline(pipe); rp.setBindGroup(0, bg); rp.draw(6, 3); } };
}
