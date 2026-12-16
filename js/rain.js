// [swarm:rain] World-space rain: GPU-instanced motion-blurred streaks around the camera (depth tested, lit by
// the sky, lightning and the ship's lamps, wind slanted, gust sheets) and splashes on the deck.
// Everything is shaded in the vertex shader (one lookup per streak); the fragment shader only shapes alpha.
import { FRAME_WGSL, ATMO_CORE_WGSL, ENV_MIPS } from './wgsl/common.js';
import { SKY_RENDER_FUNCS } from './wgsl/sky.js';

const NS = 20000;    // streak instances (a near box and a far box, interleaved)
const NSP = 5000;    // deck splash instances

export const RAIN_WGSL = FRAME_WGSL + ATMO_CORE_WGSL + /* wgsl */ `
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var transLUT: texture_2d<f32>;
@group(0) @binding(2) var skyLUT: texture_2d<f32>;
@group(0) @binding(3) var sampC: sampler;
@group(0) @binding(4) var envCube: texture_cube<f32>;
@group(0) @binding(5) var<storage, read> sunVis: array<f32, 4>;
struct RU {
  a: vec4f,      // rain 0..1, lightning flash, night 0..1, storm 0..1
  b: vec4f,      // ship origin camera relative xyz, shelter radius (m) around the camera
  rot: mat4x4f,  // ship rotation (model -> world)
  deck: vec4f,   // deck height, x0, x1, half beam (model units)
  gain: vec4f,   // streak gain, splash gain, streak length (s), -
  lamp: array<vec4f, 5>,  // camera relative xyz, intensity
};
@group(0) @binding(6) var<uniform> R: RU;
` + SKY_RENDER_FUNCS + /* wgsl */ `
const ENV_MAXMIP: f32 = ${ENV_MIPS - 1}.0;
fn hash(n: u32) -> u32 { var x = n * 747796405u + 2891336453u; x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u; return (x >> 22u) ^ x; }
fn h1(n: u32) -> f32 { return f32(hash(n)) / 4294967295.0; }

// brightness of a drop at camera-relative position rel: refracted sky, the sun, lightning and the ship's lamps
fn rainLight(rel: vec3f, dist: f32, bgMip: f32) -> vec3f {
  let dir = rel / dist;
  let L = F.sunDir.xyz;
  let sunE = smoothstep(-0.012, 0.006, F.sunDir.y) * sunIlluminance() * sunVis[0];
  let amb0 = textureSampleLevel(envCube, sampC, vec3f(0.0, 1.0, 0.0), ENV_MAXMIP).rgb;
  let bg = textureSampleLevel(envCube, sampC, dir, bgMip).rgb;
  var col = bg * 0.85 + amb0 * 0.9 + vec3f(1.0, 0.97, 0.92) * sunE * (0.04 + 0.9 * pow(max(dot(L, dir), 0.0), 6.0)) / PI;
  var lc = array<vec3f, 5>(vec3f(1.0, 0.93, 0.8), vec3f(1.0, 0.1, 0.06), vec3f(0.1, 1.0, 0.4), vec3f(0.85, 0.9, 1.0), vec3f(0.85, 0.9, 1.0));
  for (var k = 0; k < 5; k++) {
    let dl = R.lamp[k].xyz - rel;
    col += lc[k] * R.lamp[k].w * 6.0 / (1.0 + dot(dl, dl) / 20.0);   // 6 (was 10): lamp-lit rain was ~8x the background
  }
  col += vec3f(0.8, 0.88, 1.0) * R.a.y * 2.5;
  let T = exp(-max(F.fogExt.rgb, vec3f(F.fogExt.w)) * dist);
  return col * T + skyAtmo(normalize(vec3f(dir.x, 0.002, dir.z))) * (1.0 - T) * 0.6;
}

struct RO {
  @builtin(position) pos: vec4f,
  @location(0) col: vec4f,
  @location(1) uv: vec2f,
  @location(2) kind: f32,
};
fn gone() -> RO { var o: RO; o.pos = vec4f(0.0, 0.0, -1.0, 1.0); o.col = vec4f(0.0); o.uv = vec2f(0.0); o.kind = 0.0; return o; }

@vertex fn vsRain(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> RO {
  let dens = R.a.x;
  let rnd = h1(ii * 4u + 3u);
  let near = (ii & 1u) == 0u;
  let t = F.camPos.w;
  let wd = F.windP[0].xy;
  let ws = F.windP[0].z;
  let vel = vec3f(wd.x, 0.0, wd.y) * min(ws * 0.4, 12.0) + vec3f(0.0, -8.0 - 2.0 * rnd, 0.0);
  let B = select(vec3f(90.0, 54.0, 90.0), vec3f(26.0, 16.0, 26.0), near);
  let u = vec3f(h1(ii * 4u), h1(ii * 4u + 1u), h1(ii * 4u + 2u));
  let cp = F.camPos.xyz;
  var rel = u * B - vel * t - cp + 0.5 * B;
  rel = rel - floor(rel / B) * B - 0.5 * B;
  // gust sheets: bands of heavier rain sweeping along the wind
  let pw = rel.xz + cp.xz;
  let q = vec2f(dot(pw, wd) * 0.02 - t * 0.12 * (0.5 + ws * 0.05), dot(pw, vec2f(-wd.y, wd.x)) * 0.035);
  let sheet = mix(1.0, clamp(1.0 + 1.7 * gnoise(q), 0.1, 2.0), 0.35 + 0.65 * R.a.w);
  if (rnd > dens * sheet * 0.9) { return gone(); }
  let ex = abs(rel) / (0.5 * B);
  let edge = (1.0 - smoothstep(0.7, 1.0, ex.x)) * (1.0 - smoothstep(0.7, 1.0, ex.z)) * (1.0 - smoothstep(0.75, 1.0, ex.y));
  let dist = length(rel);
  let c0 = F.viewProj * vec4f(rel, 1.0);
  let tail = rel - vel * R.gain.z * (0.8 + 0.4 * rnd);
  let c1 = F.viewProj * vec4f(tail, 1.0);
  if (c0.w < 0.3 || c1.w < 0.3) { return gone(); }
  let S = F.screen.xy;
  let n0 = c0.xy / c0.w;
  let n1 = c1.xy / c1.w;
  var d = (n1 - n0) * 0.5 * S;
  var len = length(d);
  var dir2 = select(vec2f(0.0, -1.0), d / max(len, 1e-4), len > 1e-3);
  if (len < 2.0) { d = dir2 * 2.0; len = 2.0; }
  let pixW = dist * 2.0 * length(F.camUp.xyz) / S.y;
  let dropW = 0.0032 * (0.7 + 0.7 * rnd);
  let wpx = dropW / pixW;
  let hw = max(wpx * 0.5, 0.8);
  var cv = array<vec2f, 6>(vec2f(0.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(0.0, -1.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
  let k = cv[vi];
  let perp = vec2f(-dir2.y, dir2.x);
  let px = (d * k.x + dir2 * (k.x * 2.0 - 1.0) + perp * hw * k.y) * 2.0 / S;
  let nO = n0 + px;
  var o: RO;
  o.pos = vec4f(nO * c0.w, c0.z, c0.w);
  var a = max(clamp(wpx / (2.0 * hw), 0.0, 1.0), 0.45) * edge * smoothstep(0.4, 1.8, dist) * R.gain.x * (0.6 + 0.8 * fract(rnd * 91.7));
  if (R.b.w > 0.0) { a *= smoothstep(R.b.w * 0.7, R.b.w * 1.4, dist); }
  o.col = vec4f(rainLight(rel, dist, 4.0) * a, a);
  o.uv = vec2f(k.x, k.y);
  o.kind = 0.0;
  return o;
}
@fragment fn fsRain(in: RO) -> @location(0) vec4f {
  let s = smoothstep(0.0, 0.12, in.uv.x) * (1.0 - in.uv.x * 0.85) * (1.0 - smoothstep(0.25, 1.0, abs(in.uv.y)));
  return in.col * s;
}

// splashes on the deck: a flat expanding ring plus a short jet, each living ~0.2 s at a fresh random spot
@vertex fn vsSplash(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> RO {
  let dens = R.a.x;
  if (R.deck.w <= 0.0 || dens < 0.02) { return gone(); }
  let t = F.camPos.w;
  let ph = t * 5.0 + h1(ii * 8u);
  let age = fract(ph);
  let cyc = u32(max(ph, 0.0));
  let sd = ii * 977u + cyc * 131u;
  if (h1(sd + 5u) > dens * 0.9) { return gone(); }
  let lx = mix(R.deck.y, R.deck.z, h1(sd + 1u));
  let lz = (h1(sd + 2u) * 2.0 - 1.0) * R.deck.w;
  let wp = (R.rot * vec4f(lx, R.deck.x, lz, 0.0)).xyz + R.b.xyz;
  let dist = length(wp);
  let c0 = F.viewProj * vec4f(wp, 1.0);
  if (c0.w < 0.5 || dist > 400.0) { return gone(); }
  let pixW = dist * 2.0 * length(F.camUp.xyz) / F.screen.y;
  let sz0 = (0.018 + 0.04 * age) * (0.7 + 0.8 * h1(sd + 3u));   // a drop's crown and ring are centimetres across
  let sz = max(sz0, 1.6 * pixW);
  let cov = (sz0 / sz) * (sz0 / sz) * (1.0 - smoothstep(40.0, 120.0, dist));   // a splash grown to the pixel floor keeps its real light, so far decks do not turn to white gravel
  let ring = vi < 6u;
  var cv = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  let k = cv[vi % 6u];
  var rel = wp;
  let up = normalize((R.rot * vec4f(0.0, 1.0, 0.0, 0.0)).xyz);
  if (ring) {
    rel += vec3f(k.x, 0.0, k.y) * sz * 1.3 + up * 0.01;
  } else {
    let r = normalize(cross(up, wp));
    rel += r * k.x * sz * 0.35 + up * (k.y * 0.5 + 0.5) * sz * 1.7 * sin(3.14159 * min(age * 1.6, 1.0));
  }
  var o: RO;
  o.pos = F.viewProj * vec4f(rel, 1.0);
  let a = (1.0 - age) * (1.0 - age) * R.gain.y * dens * select(0.4, 0.7, ring) * cov;
  o.col = vec4f(rainLight(wp, dist, 3.0) * a * 1.4, a);
  o.uv = k;
  o.kind = select(2.0, 1.0, ring) + age * 0.0;
  return o;
}
@fragment fn fsSplash(in: RO) -> @location(0) vec4f {
  var s = 0.0;
  if (in.kind < 1.5) {
    let r = length(in.uv);
    s = exp(-pow((r - 0.62) * 5.0, 2.0)) + 0.5 * exp(-r * r * 30.0);
  } else {
    s = (1.0 - abs(in.uv.x)) * smoothstep(0.0, 0.2, in.uv.y + 1.0) * (1.0 - 0.6 * (in.uv.y * 0.5 + 0.5));
  }
  return in.col * s;
}
`;

export function createRain(device, o) {
  const { MSAA, HDR, frameUBO, transView, skyView, sampClamp, envCubeView, sunVisBuf, shader, qs } = o;
  const rain = { active: qs.get('oldrain') !== '1', gain: 1.1, splash: 1.0, len: 0.045, deck: { y: 3.3, x0: -20, x1: 5, hz: 4 }, ready: false };
  const ubo = device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: 'rain ubo' });
  const u = new Float32Array(64);
  let pipeS, pipeP, bgS, deckInit = false;
  rain.init = async () => {
    const mod = await shader(RAIN_WGSL, 'rain');
    const mk = (vs, fs, label) => device.createRenderPipelineAsync({
      label, layout: 'auto', vertex: { module: mod, entryPoint: vs }, fragment: { module: mod, entryPoint: fs, targets: [{ format: HDR, blend: {
        color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } } }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater' },
      multisample: { count: MSAA },
    });
    pipeS = await mk('vsRain', 'fsRain', 'rain streaks');
    pipeP = await mk('vsSplash', 'fsSplash', 'rain splashes');
    bgS = [pipeS, pipeP].map((p) => device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: frameUBO } }, { binding: 1, resource: transView }, { binding: 2, resource: skyView },
      { binding: 3, resource: sampClamp }, { binding: 4, resource: envCubeView }, { binding: 5, resource: { buffer: sunVisBuf } },
      { binding: 6, resource: { buffer: ubo } }] }));
    rain.ready = true;
  };
  // info: { rain, flash, nk, storm, cam, S (x, z, heave), R (ship rotation, 16), bounds, I (lamp intensity) }
  rain.update = (i) => {
    if (!rain.ready || !rain.active) return;
    const b = i.bounds, R = i.R;
    u[0] = i.rain || 0; u[1] = i.flash || 0; u[2] = i.nk || 0; u[3] = i.storm || 0;
    u.fill(0, 4, 8);
    u.fill(0, 32, 52);
    if (b) {
      if (!deckInit) { deckInit = true; rain.deck.x0 = b.min[0] * 0.85; rain.deck.x1 = b.max[0] * 0.1; rain.deck.hz = b.max[2] * 0.7; }
      const S = i.S, cam = i.cam;
      const wp = (x, y, z) => [R[0] * x + R[4] * y + R[8] * z + S.x - cam.x, R[1] * x + R[5] * y + R[9] * z + S.heave - cam.y, R[2] * x + R[6] * y + R[10] * z + S.z - cam.z];
      const o0 = wp(0, 0, 0);
      u[4] = o0[0]; u[5] = o0[1]; u[6] = o0[2];
      // is the camera inside the hull's bounding box (bridge view)? then keep the drops off the lens and out of the cabin
      const lx = -o0[0] * R[0] - o0[1] * R[1] - o0[2] * R[2], ly = -o0[0] * R[4] - o0[1] * R[5] - o0[2] * R[6], lz = -o0[0] * R[8] - o0[1] * R[9] - o0[2] * R[10];
      const inside = lx > b.min[0] && lx < b.max[0] && ly > b.min[1] && ly < b.max[1] + 3 && Math.abs(lz) < b.max[2];
      u[7] = inside ? 5 : 0;
      u.set(R, 8);
      const d = rain.deck;
      u[24] = d.y; u[25] = d.x0; u[26] = d.x1; u[27] = rain.splash > 0 ? d.hz : 0;
      const hgt = b.max[1] - b.min[1], I = i.I;
      const L = [[b.max[0] * 0.62, b.min[1] + hgt * 0.97, 0, 1], [b.max[0] * 0.72, b.min[1] + hgt * 0.55, -b.max[2] * 0.95, 0.6],
        [b.max[0] * 0.72, b.min[1] + hgt * 0.55, b.max[2] * 0.95, 0.6], [b.min[0] * 0.98, b.min[1] + hgt * 0.32, 0, 0.8], [b.max[0] * 0.15, b.min[1] + hgt * 0.62, 0, 1]];
      for (let k = 0; k < 5; k++) { const p = wp(L[k][0], L[k][1], L[k][2]); u[32 + k * 4] = p[0]; u[33 + k * 4] = p[1]; u[34 + k * 4] = p[2]; u[35 + k * 4] = I * L[k][3]; }
    }
    u[28] = rain.gain; u[29] = rain.splash; u[30] = rain.len;
    device.queue.writeBuffer(ubo, 0, u);
  };
  rain.draw = (rp) => {
    if (!rain.ready || !rain.active || u[0] < 0.02) return;
    rp.setPipeline(pipeS); rp.setBindGroup(0, bgS[0]); rp.draw(6, NS);
    if (u[27] > 0) { rp.setPipeline(pipeP); rp.setBindGroup(0, bgS[1]); rp.draw(12, NSP); }
  };
  return rain;
}
