// [swarm:bridge] Wheelhouse windscreen pass for the bridge camera (see js/wgsl/glass.js).
// encode() runs after the main scene pass: it blurs the resolved HDR scene into a half-res mip chain, then draws
// glass, water, wipers, frames and console over hdrTex. Costs nothing in the other camera modes.
import { GLASS, GLASS_DOWN } from './wgsl/glass.js';

const MIPS = 4;

export async function makeGlass(device, HDR) {
  const TU = GPUTextureUsage;
  const mod = (code, label) => device.createShaderModule({ code, label });
  const downPipe = await device.createRenderPipelineAsync({
    label: 'glass down', layout: 'auto',
    vertex: { module: mod(GLASS_DOWN, 'glass down'), entryPoint: 'vs' },
    fragment: { module: mod(GLASS_DOWN, 'glass down'), entryPoint: 'fs', targets: [{ format: HDR }] },
  });
  const gm = mod(GLASS, 'glass');
  const glassPipe = await device.createRenderPipelineAsync({
    label: 'glass', layout: 'auto',
    vertex: { module: gm, entryPoint: 'vs' },
    fragment: { module: gm, entryPoint: 'fs', targets: [{ format: HDR, blend: {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' } } }] },
  });
  const samp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
    addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
  const ubo = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: 'glass ubo' });
  const u = new Float32Array(32);

  let src = null, blur = null, downBGs = [], downPasses = [], glassBG = null, glassPass = null;
  function rebuild(hdrTex, W, H) {
    src = hdrTex;
    blur && blur.destroy();
    blur = device.createTexture({ size: [Math.max(1, W >> 1), Math.max(1, H >> 1)], format: HDR, mipLevelCount: MIPS,
      usage: TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING, label: 'glass blur' });
    const mv = [];
    for (let m = 0; m < MIPS; m++) mv.push(blur.createView({ baseMipLevel: m, mipLevelCount: 1 }));
    downBGs = []; downPasses = [];
    for (let m = 0; m < MIPS; m++) {
      downBGs.push(device.createBindGroup({ layout: downPipe.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: m === 0 ? hdrTex.createView() : mv[m - 1] }, { binding: 1, resource: samp }] }));
      downPasses.push({ colorAttachments: [{ view: mv[m], loadOp: 'clear', clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: 'store' }] });
    }
    glassBG = device.createBindGroup({ layout: glassPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: blur.createView() }, { binding: 1, resource: samp }, { binding: 2, resource: { buffer: ubo } }] });
    glassPass = { colorAttachments: [{ view: hdrTex.createView(), loadOp: 'load', storeOp: 'store' }] };
  }

  // state: own clock, wipers, spray sheets
  const st = { active: false, wipers: true, phase: 0, kent: 1, sheetAmp: 0, sheetAge: 99, time: 0, wt: 0, offFor: 0, seed: 12345 };
  const rnd = () => { st.seed = (st.seed * 1664525 + 1013904223) >>> 0; return st.seed / 4294967296; };
  st.slam = (a = 1) => { st.sheetAmp = Math.min(1, a); st.sheetAge = 0; };
  addEventListener('keydown', (e) => {
    if (e.target && e.target.tagName === 'INPUT') return;
    if (e.code === 'KeyV' && !e.repeat) st.wipers = !st.wipers;   // V: W is the throttle key
  });
  window.GLASS = st;
  const PERIOD = 1.9;

  // s: { f: frame uniforms (Float32Array), R: ship rotation (mat4, column-major), S: ship state, P: params,
  //      dt, flash, night, hl: half ship length }
  function encode(enc, hdrTex, W, H, s) {
    if (hdrTex !== src) rebuild(hdrTex, W, H);
    const dt = s.dt, P = s.P, S = s.S, f = s.f, R = s.R;
    st.time += dt;
    // wipers run while on; when switched off they finish the stroke and park
    if (st.wipers) { st.wt += dt; st.offFor = 0; }
    else if (st.wt % PERIOD > 0.02 && st.wt % PERIOD < PERIOD - 0.02) st.wt += dt;
    else st.offFor += dt;
    st.phase = (st.wt / PERIOD) % 1;
    st.kent += ((st.wipers ? 1 : 0) - st.kent) * Math.min(1, dt / 1.5);
    // sea state and bow plunge (same measure as the bow spray in spray.js)
    const U = P.windSpeed || 0;
    const seaK = Math.min(1, Math.max(0, (U - 14) / 10));
    const wet = Math.min(1, Math.max(P.rain || 0, (U - 11) / 18));
    const bowV = S.vh + S.vp * s.hl * 0.85;
    const plunge = Math.max(0, -bowV - 0.6) * Math.min(1, Math.abs(P.shipSpeed) / 3 + 0.3);
    st.sheetAge += dt;
    const amp = Math.min(1, Math.max(0, plunge - 0.15) * 1.2) * seaK;
    // prefer the motion stream's slam event when it exists (SIM.ship().slamT / slamI), else the bow plunge here
    const sh = window.SIM && typeof SIM.ship === 'function' ? SIM.ship() : null;
    if (sh && sh.slamT !== undefined) {
      if (sh.slamT !== st.lastSlamT) { if (st.lastSlamT !== undefined && st.sheetAge > 1.0) st.slam(Math.min(1, (sh.slamI || 0.5) * (0.4 + 0.6 * seaK))); st.lastSlamT = sh.slamT; }
    } else if (amp > 0.12 && st.sheetAge > 1.6) st.slam(amp);
    if (seaK > 0.3 && st.sheetAge > 3 && rnd() < dt * 0.06 * seaK) st.slam(0.25 + 0.3 * rnd());   // wind-blown spray
    if (st.sheetAge > 12) st.sheetAmp = 0;
    // camera basis (world) -> ship-local: local = R^T * world
    const loc = (o, i) => {
      const x = f[o], y = f[o + 1], z = f[o + 2];
      u[i] = R[0] * x + R[1] * y + R[2] * z; u[i + 1] = R[4] * x + R[5] * y + R[6] * z; u[i + 2] = R[8] * x + R[9] * y + R[10] * z;
    };
    loc(20, 0); loc(24, 4); loc(28, 8); loc(32, 20);
    const tanY = Math.hypot(f[24], f[25], f[26]);
    u[3] = st.time; u[7] = wet; u[11] = P.storm || 0;
    u[12] = s.night; u[13] = s.flash || 0; u[14] = st.kent; u[15] = st.wt;
    u[16] = st.sheetAge; u[17] = st.sheetAmp; u[18] = 2 * tanY / H; u[19] = st.offFor;
    u[23] = Math.min(1, Math.max(0, f[35] || 0)) * (1 - s.night);
    u[24] = Math.abs(P.shipSpeed); u[25] = st.sheetAmp * Math.exp(-st.sheetAge / 5) * 0.6;
    u[26] = 0.03 + 0.12 * s.night; u[27] = W / H;
    device.queue.writeBuffer(ubo, 0, u);
    for (let m = 0; m < MIPS; m++) {
      const p = enc.beginRenderPass(downPasses[m]);
      p.setPipeline(downPipe); p.setBindGroup(0, downBGs[m]); p.draw(3); p.end();
    }
    const p = enc.beginRenderPass(glassPass);
    p.setPipeline(glassPipe); p.setBindGroup(0, glassBG); p.draw(3); p.end();
  }
  return { encode, state: st };
}
