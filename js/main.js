// WebGPU ocean — custom renderer.
// FFT ocean (5 cascades) + CDLOD surface mesh + physically based sky + HDR post.
// All per-frame data lives in preallocated typed arrays / descriptors (no per-frame garbage
// apart from the unavoidable swap-chain view and command buffer objects).
import { N, CASCADES, SKY_W, SKY_H, ENV_SIZE, ENV_MIPS, FRAME_WGSL as FRAME_WGSL_LOCAL } from './wgsl/common.js';
import { SIM_INIT, SIM_EVOLVE, FFT_ROWS, FFT_COLS, SIM_MIPS, FOAM_TEX, RGBA8_MIPS, FOAM_UPDATE, ARRAY16_MIPS, FOAM_RES } from './wgsl/sim.js';
import { TRANS_LUT, MS_LUT, SKYVIEW_LUT, ENV_CUBE, CUBE_MIPS, SUN_VIS } from './wgsl/sky.js';
import { OCEAN, SKY_BG, HEIGHT_PROBE, SHIP_PROBE } from './wgsl/ocean.js';
import { makeSpray } from './spray.js';
import { MESH_WGSL, STRIDE, placeholderShip, flattenThree, normalizeShip } from './mesh.js';
import { ISLANDS, islandMesh, landHeight, landHeightMap, LAND_RES } from './world.js';
import { makeLife, MODELS, PROBE_N } from './life.js';
import { RIGS } from './rigs.js';
import { WAKE_SIZE, WAKEH_RES, TRAIL_RES, WAKE_SRC, WAKE_WAVES, WAKE_TRAIL, makeWakeSources } from './wake.js';
import { BLOOM_DOWN, BLOOM_UP, COMPOSITE } from './wgsl/post.js';

const qs = new URLSearchParams(location.search);
const DBG = Number(qs.get('dbg')) || 0;
const D2R = Math.PI / 180;
const GU = GPUBufferUsage;
const TU = GPUTextureUsage;

// ----------------------------------------------------------------------------------------
// Tunable parameters (UI panel edits these)
// ----------------------------------------------------------------------------------------
export const P = {
  windSpeed: 7.0,      // m/s at 10 m
  windDir: 118,        // deg, direction waves travel (90 = towards +Z, i.e. towards the viewer)
  fetchKm: 90,
  swellHs: 1.8,        // m significant height
  swellDir: 94,
  swellLength: 120,    // m peak wavelength
  swellSpread: 48,     // cos^2s exponent
  choppy: 1.25,
  turbidity: 1.6,     // water body brightness (coastal sediment / plankton)
  foam: 1.0,
  sunElev: 2.6,        // deg
  sunAzim: 4,          // deg (0 = straight ahead of the start view)
  exposure: 1.35,
  haze: 3.0,
  clouds: 0.40,
  veil: 0.36,
  bloom: 0.10,
  cloudScale: 0.38,    // low cloud cells per km
  cloudStretch: 1.7,
  cloudBillow: 0.35,
  cloudWarp: 1.4,
  cloudAlt: 1.5,       // km
  shipSpeed: 3.0,      // m/s
  shipHeading: 200,    // deg (0 = towards +X, larger = turning to port)
  heel: 0,             // deg of roll added in turns (set by the helm)
  mist: 2.0,           // low sea mist density
  wake: 0.55,
  wakeWaves: 1.0,     // Kelvin wave height gain
  wakeSlick: 1.0,     // smoothing of ripples inside the trail
  wakeAer: 1.0,       // turquoise aerated water in the trail
  wakeDecay: 0.010,   // trail fade 1/s
  wakeFreshDecay: 0.30,
  recolor: 1, deckY: 3.3, bootH: -0.6,
  sat: 1.05, contrast: 1.06, warmth: -0.19, grain: 0.035, lift: 0.0, vignette: 0.10,
  strikeT: -1,         // rig time of a lightning strike (s); < 0 = none
  boltGain: 900, boltWidth: 0.6, flashGain: 0.7, burst: 0.02,
  vol: 1,              // volumetric clouds in the sky background
  volBase: 0.9, volTop: 2.4, volExt: 30, volSteps: 64, volErode: 0.45, volAmb: 1.0, volSun: 1.0,
};
const CASC_L = [1103.0, 211.3, 39.7, 7.43, 1.393, 0.2617];

function fail(msg, poster = false) {
  const el = document.getElementById('err');
  el.style.display = 'block';
  if (poster) {
    // no WebGPU: show a still of the simulator with the reason, not bare error text
    el.className = 'poster';
    el.innerHTML = '<div class="card"><b>Storm Passage</b></div>';
    el.querySelector('.card').append(msg);
    const ld = document.getElementById('loading'); if (ld) ld.remove();
  } else el.textContent = msg;
  log('FATAL ' + msg);
  throw new Error(msg);
}
function log(msg) {
  console.log(msg);
  if (/^(localhost|127\.0\.0\.1)$/.test(location.hostname)) try { fetch('/__log', { method: 'POST', body: String(msg) }).catch(() => {}); } catch (e) { /* offline */ }
}

// ----------------------------------------------------------------------------------------
// Small math helpers writing into preallocated arrays
// ----------------------------------------------------------------------------------------
function mat4Mul(out, a, b) {
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4], b1 = b[c * 4 + 1], b2 = b[c * 4 + 2], b3 = b[c * 4 + 3];
    out[c * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
}

function mat4Id(o) { o.fill(0); o[0] = o[5] = o[10] = o[15] = 1; return o; }
// rotation R = Ry(yaw) * Rz(pitch) * Rx(roll), column-major
function mat4Rot(o, yaw, pitch, roll) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch), cr = Math.cos(roll), sr = Math.sin(roll);
  const Ry = [cy, 0, -sy, 0, 0, 1, 0, 0, sy, 0, cy, 0, 0, 0, 0, 1];
  const Rz = [cp, sp, 0, 0, -sp, cp, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  const Rx = [1, 0, 0, 0, 0, cr, sr, 0, 0, -sr, cr, 0, 0, 0, 0, 1];
  const t = new Float32Array(16);
  mat4Mul(t, Ry, Rz); mat4Mul(o, t, Rx);
  return o;
}
// light view-projection (WebGPU depth 0..1) looking along -L at the origin, half-size r
function mat4Light(o, L, r) {
  const fx = -L[0], fy = -L[1], fz = -L[2];
  let ux = 0, uy = 1, uz = 0;
  if (Math.abs(fy) > 0.99) { ux = 1; uy = 0; }
  let rx = fy * uz - fz * uy, ry = fz * ux - fx * uz, rz = fx * uy - fy * ux;
  const rl = Math.hypot(rx, ry, rz); rx /= rl; ry /= rl; rz /= rl;
  ux = ry * fz - rz * fy; uy = rz * fx - rx * fz; uz = rx * fy - ry * fx;
  const ex = L[0] * 2 * r, ey = L[1] * 2 * r, ez = L[2] * 2 * r;
  // rows: x = right/r, y = up/r, z = (dist along f from eye)/(4r)
  const s = 1 / r, zs = 1 / (4 * r);
  o.fill(0);
  o[0] = rx * s; o[4] = ry * s; o[8] = rz * s; o[12] = -(rx * ex + ry * ey + rz * ez) * s;
  o[1] = ux * s; o[5] = uy * s; o[9] = uz * s; o[13] = -(ux * ex + uy * ey + uz * ez) * s;
  o[2] = fx * zs; o[6] = fy * zs; o[10] = fz * zs; o[14] = -(fx * ex + fy * ey + fz * ez) * zs;
  o[15] = 1;
  return o;
}

async function main() {
  if (!navigator.gpu) fail('WebGPU is not available in this browser.\n\nOpen this page in Chrome or Edge on a computer, Chrome on Android, or Safari on iOS 26 or later. In-app browsers (Instagram, TikTok) may not support it: use "Open in browser".', true);
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) fail('This device has no WebGPU graphics adapter, so the live ocean cannot run here. Try Chrome or Edge on a computer, Chrome on Android, or Safari on iOS 26 or later.', true);
  const hasTS = adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice({
    requiredFeatures: hasTS ? ['timestamp-query'] : [],
  });
  device.lost.then((i) => log('device lost: ' + i.message));
  device.onuncapturederror = (e) => log('GPU error: ' + e.error.message);

  const canvas = document.getElementById('c');
  const ctx = canvas.getContext('webgpu');
  const swapFormat = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format: swapFormat, alphaMode: 'opaque', usage: TU.RENDER_ATTACHMENT | TU.COPY_SRC });

  async function shader(code, label) {
    const m = device.createShaderModule({ code, label });
    const info = await m.getCompilationInfo();
    let bad = false;
    for (const msg of info.messages) {
      if (msg.type === 'error') bad = true;
      if (msg.type !== 'info') {
        const line = code.split('\n')[msg.lineNum - 1];
        log(`[${label}] ${msg.type} ${msg.lineNum}:${msg.linePos} ${msg.message}\n    ${line}`);
      }
    }
    if (bad) fail('Shader compile error in ' + label + ' (see console)');
    return m;
  }
  async function computePipe(code, label) {
    const module = await shader(code, label);
    return device.createComputePipelineAsync({ label, layout: 'auto', compute: { module, entryPoint: 'main' } });
  }

  // --------------------------------------------------------------------------------------
  // Simulation resources
  // --------------------------------------------------------------------------------------
  const C = CASCADES;
  const SIM_MIP_COUNT = Math.log2(N) + 1;
  const specBytes = N * N * C * 16;
  const mkBuf = (size, usage, label) => device.createBuffer({ size, usage, label });
  const simUBO = mkBuf(224, GU.UNIFORM | GU.COPY_DST, 'sim ubo');
  const h0Buf = mkBuf(specBytes, GU.STORAGE, 'h0');
  const specA = mkBuf(specBytes, GU.STORAGE, 'specA');
  const specB = mkBuf(specBytes, GU.STORAGE, 'specB');
  const tmpA = mkBuf(specBytes, GU.STORAGE, 'tmpA');
  const tmpB = mkBuf(specBytes, GU.STORAGE, 'tmpB');

  const mkSimTex = (label) => device.createTexture({
    label, size: [N, N, C], format: 'rgba16float', mipLevelCount: SIM_MIP_COUNT,
    usage: TU.TEXTURE_BINDING | TU.STORAGE_BINDING,
  });
  const dispTex = mkSimTex('disp');
  const derivTex = mkSimTex('deriv');
  const momTex = mkSimTex('moments');
  const lvl = (t, m, dim = '2d-array') => t.createView({ dimension: dim, baseMipLevel: m, mipLevelCount: 1 });
  const fullArr = (t) => t.createView({ dimension: '2d-array' });

  const [initPipe, evolvePipe, rowsPipe, colsPipe, simMipPipe, foamGenPipe, rgba8MipPipe,
    transPipe, msPipe, skyViewPipe, envPipe, cubeMipPipe, foamUpdPipe, arr16MipPipe, sunVisPipe] = await Promise.all([
    computePipe(SIM_INIT, 'sim init'),
    computePipe(SIM_EVOLVE, 'sim evolve'),
    computePipe(FFT_ROWS, 'fft rows'),
    computePipe(FFT_COLS, 'fft cols'),
    computePipe(SIM_MIPS, 'sim mips'),
    computePipe(FOAM_TEX, 'foam tex'),
    computePipe(RGBA8_MIPS, 'rgba8 mips'),
    computePipe(TRANS_LUT, 'transmittance'),
    computePipe(MS_LUT, 'multiscatter'),
    computePipe(SKYVIEW_LUT, 'skyview'),
    computePipe(ENV_CUBE, 'env cube'),
    computePipe(CUBE_MIPS, 'cube mips'),
    computePipe(FOAM_UPDATE, 'foam update'),
    computePipe(ARRAY16_MIPS, 'array16 mips'),
    computePipe(SUN_VIS, 'sun visibility'),
  ]);

  const bg = (pipe, entries, label) => device.createBindGroup({
    label, layout: pipe.getBindGroupLayout(0),
    entries: entries.map((r, i) => ({ binding: i, resource: r })),
  });
  const bgInit = bg(initPipe, [{ buffer: simUBO }, { buffer: h0Buf }], 'init');
  const bgEvolve = bg(evolvePipe, [{ buffer: simUBO }, { buffer: h0Buf }, { buffer: specA }, { buffer: specB }], 'evolve');
  const bgRows = bg(rowsPipe, [{ buffer: specA }, { buffer: specB }, { buffer: tmpA }, { buffer: tmpB }], 'rows');
  const bgCols = bg(colsPipe, [{ buffer: tmpA }, { buffer: tmpB },
    lvl(dispTex, 0), lvl(derivTex, 0), lvl(momTex, 0)], 'cols');
  const bgSimMips = [];
  for (let m = 1; m < SIM_MIP_COUNT; m++) {
    bgSimMips.push(bg(simMipPipe, [lvl(dispTex, m - 1), lvl(derivTex, m - 1), lvl(momTex, m - 1),
      lvl(dispTex, m), lvl(derivTex, m), lvl(momTex, m)], 'simmip' + m));
  }

  // Foam micro-structure texture (generated once)
  const FOAM_SIZE = 512, FOAM_MIPS = 10;
  const foamTex = device.createTexture({
    label: 'foam detail', size: [FOAM_SIZE, FOAM_SIZE], format: 'rgba8unorm', mipLevelCount: FOAM_MIPS,
    usage: TU.TEXTURE_BINDING | TU.STORAGE_BINDING,
  });
  {
    const enc = device.createCommandEncoder();
    const cp = enc.beginComputePass();
    cp.setPipeline(foamGenPipe);
    cp.setBindGroup(0, bg(foamGenPipe, [lvl(foamTex, 0, '2d')]));
    cp.dispatchWorkgroups(FOAM_SIZE / 8, FOAM_SIZE / 8);
    cp.setPipeline(rgba8MipPipe);
    for (let m = 1; m < FOAM_MIPS; m++) {
      const s = FOAM_SIZE >> m;
      cp.setBindGroup(0, bg(rgba8MipPipe, [lvl(foamTex, m - 1, '2d'), lvl(foamTex, m, '2d')]));
      cp.dispatchWorkgroups(Math.ceil(s / 8), Math.ceil(s / 8));
    }
    cp.end();
    device.queue.submit([enc.finish()]);
  }

  // World-space foam clipmaps (ping-pong)
  const FOAM_LEVEL_SIZE = [128.0, 1024.0];
  const FOAMW_MIPS = Math.log2(FOAM_RES) + 1;
  const foamW = [0, 1].map((i) => device.createTexture({
    label: 'foam world ' + i, size: [FOAM_RES, FOAM_RES, 2], format: 'rgba16float', mipLevelCount: FOAMW_MIPS,
    usage: TU.TEXTURE_BINDING | TU.STORAGE_BINDING,
  }));
  const foamUBO = mkBuf(176, GU.UNIFORM | GU.COPY_DST, 'foam ubo');
  const foamUArr = new ArrayBuffer(176);
  const foamUI = new Int32Array(foamUArr);
  const foamUF = new Float32Array(foamUArr);
  const foamSnap = new Int32Array(4);  // previous camera texel per level
  let foamFirst = true;
  let foamCur = 0;
  const samplerSim = device.createSampler({
    magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat',
  });
  const bgFoamUpd = [0, 1].map((i) => bg(foamUpdPipe, [{ buffer: foamUBO }, lvl(foamW[1 - i], 0), lvl(foamW[i], 0),
    fullArr(dispTex), fullArr(derivTex), samplerSim, samplerSim], 'foamupd' + i));
  // ship wake: Kelvin wave grid (recomputed each frame) + persistent trail (ping-pong)
  const [wakeWavePipe, wakeTrailPipe] = await Promise.all([computePipe(WAKE_WAVES, 'wake waves'), computePipe(WAKE_TRAIL, 'wake trail')]);
  const wakeUBO = mkBuf(112, GU.UNIFORM | GU.COPY_DST, 'wake ubo');
  const wakeUArr = new ArrayBuffer(112), wakeUF = new Float32Array(wakeUArr), wakeUI = new Int32Array(wakeUArr);
  const wakeSrcBuf = mkBuf(WAKE_SRC * 16, GU.STORAGE | GU.COPY_DST, 'wake sources');
  const wakeSrc = makeWakeSources();
  const wakeH = device.createTexture({ label: 'wake waves', size: [WAKEH_RES, WAKEH_RES], format: 'rgba16float',
    usage: TU.TEXTURE_BINDING | TU.STORAGE_BINDING });
  const wakeT = [0, 1].map((i) => device.createTexture({ label: 'wake trail ' + i, size: [TRAIL_RES, TRAIL_RES],
    format: 'rgba16float', usage: TU.TEXTURE_BINDING | TU.STORAGE_BINDING }));
  const bgWakeWave = bg(wakeWavePipe, [{ buffer: wakeUBO }, { buffer: wakeSrcBuf }, wakeH.createView()], 'wake waves');
  const bgWakeTrail = [0, 1].map((i) => bg(wakeTrailPipe, [{ buffer: wakeUBO }, wakeT[1 - i].createView(), wakeT[i].createView(),
    wakeH.createView()], 'wake trail ' + i));
  let wakeSnapT = null, wakeCx = 0, wakeCz = 0;
  const bgFoamMips = [0, 1].map((i) => {
    const out = [];
    for (let m = 1; m < FOAMW_MIPS; m++) out.push(bg(arr16MipPipe, [lvl(foamW[i], m - 1), lvl(foamW[i], m)]));
    return out;
  });

  // --------------------------------------------------------------------------------------
  // Atmosphere resources
  // --------------------------------------------------------------------------------------
  const atmoUBO = mkBuf(16, GU.UNIFORM | GU.COPY_DST, 'atmo ubo');
  const mkLut = (w, h, label) => device.createTexture({
    label, size: [w, h], format: 'rgba16float', usage: TU.TEXTURE_BINDING | TU.STORAGE_BINDING,
  });
  const transLUT = mkLut(256, 64, 'transmittance');
  const msLUT = mkLut(32, 32, 'multiscatter');
  const skyLUT = mkLut(SKY_W, SKY_H, 'skyview');
  const envTex = device.createTexture({
    label: 'env cube', size: [ENV_SIZE, ENV_SIZE, 6], format: 'rgba16float', mipLevelCount: ENV_MIPS,
    usage: TU.TEXTURE_BINDING | TU.STORAGE_BINDING,
  });
  const envCubeView = envTex.createView({ dimension: 'cube' });
  const sampClamp = device.createSampler({
    magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
    addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge',
  });
  const sampRepeat = device.createSampler({
    magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
    addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 16,
  });
  const frameUBO = mkBuf(576, GU.UNIFORM | GU.COPY_DST, 'frame ubo');
  const sunVisBuf = mkBuf(16, GU.STORAGE, 'sun visibility');
  const transView = transLUT.createView();
  const msView = msLUT.createView();
  const skyView = skyLUT.createView();

  const bgTrans = bg(transPipe, [{ buffer: atmoUBO }, transView], 'trans');
  const bgMS = bg(msPipe, [{ buffer: atmoUBO }, transView, sampClamp, msView], 'ms');
  const bgSkyView = bg(skyViewPipe, [{ buffer: frameUBO }, transView, msView, sampClamp, skyView], 'skyview');
  const bgEnv = bg(envPipe, [{ buffer: frameUBO }, transView, skyView, sampClamp, lvl(envTex, 0)], 'env');
  const bgSunVis = bg(sunVisPipe, [{ buffer: frameUBO }, transView, skyView, sampClamp, { buffer: sunVisBuf }], 'sunvis');
  const bgCubeMips = [];
  for (let m = 1; m < ENV_MIPS; m++) bgCubeMips.push(bg(cubeMipPipe, [lvl(envTex, m - 1), lvl(envTex, m)], 'cubemip' + m));

  // --------------------------------------------------------------------------------------
  // Render pipelines
  // --------------------------------------------------------------------------------------
  const MSAA = 4;
  const HDR = 'rgba16float';
  const [oceanMod, skyMod, downMod, upMod, compMod] = await Promise.all([
    shader(OCEAN, 'ocean'), shader(SKY_BG, 'sky'), shader(BLOOM_DOWN, 'bloom down'),
    shader(BLOOM_UP, 'bloom up'), shader(COMPOSITE, 'composite'),
  ]);
  const oceanPipe = await device.createRenderPipelineAsync({
    label: 'ocean', layout: 'auto',
    vertex: {
      module: oceanMod, entryPoint: 'vs',
      buffers: [{ arrayStride: 16, stepMode: 'instance', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }],
    },
    fragment: { module: oceanMod, entryPoint: 'fs', targets: [{ format: HDR }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    multisample: { count: MSAA },
  });
  const skyPipe = await device.createRenderPipelineAsync({
    label: 'sky', layout: 'auto',
    vertex: { module: skyMod, entryPoint: 'vs' },
    fragment: { module: skyMod, entryPoint: 'fs', targets: [{ format: HDR }] },
    primitive: { topology: 'triangle-list' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'equal' },
    multisample: { count: MSAA },
  });
  const downPipe = await device.createRenderPipelineAsync({
    label: 'bloom down', layout: 'auto',
    vertex: { module: downMod, entryPoint: 'vs' },
    fragment: { module: downMod, entryPoint: 'fs', targets: [{ format: HDR }] },
  });
  const upPipe = await device.createRenderPipelineAsync({
    label: 'bloom up', layout: 'auto',
    vertex: { module: upMod, entryPoint: 'vs' },
    fragment: {
      module: upMod, entryPoint: 'fs',
      targets: [{ format: HDR, blend: { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } } }],
    },
  });
  const compPipe = await device.createRenderPipelineAsync({
    label: 'composite', layout: 'auto',
    vertex: { module: compMod, entryPoint: 'vs' },
    fragment: { module: compMod, entryPoint: 'fs', targets: [{ format: swapFormat }] },
  });

  // land height map: the ocean reads it for shallow water, surf and calmer waves near shore
  const landTex = device.createTexture({ size: [LAND_RES, LAND_RES], format: 'r16float', usage: TU.TEXTURE_BINDING | TU.COPY_DST });
  device.queue.writeTexture({ texture: landTex }, landHeightMap(), { bytesPerRow: LAND_RES * 2 }, [LAND_RES, LAND_RES]);
  const bgOcean = [0, 1].map((i) => bg(oceanPipe, [{ buffer: frameUBO }, transView, skyView, sampClamp,
    fullArr(dispTex), fullArr(derivTex), fullArr(momTex), foamTex.createView(), envCubeView, sampRepeat,
    fullArr(foamW[i]), { buffer: sunVisBuf }, wakeH.createView(), wakeT[i].createView(), landTex.createView()], 'ocean' + i));
  const bgSky = bg(skyPipe, [{ buffer: frameUBO }, transView, skyView, sampClamp], 'sky');

  // ---- opaque meshes: ship + cliffs ----
  const meshMod = await shader(MESH_WGSL, 'mesh');
  const meshLayout = [{ arrayStride: STRIDE * 4, attributes: [
    { shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' },
    { shaderLocation: 2, offset: 24, format: 'float32x3' }, { shaderLocation: 3, offset: 36, format: 'float32x2' },
    { shaderLocation: 4, offset: 44, format: 'float32x2' }] }];
  const meshPipe = await device.createRenderPipelineAsync({
    label: 'mesh', layout: 'auto',
    vertex: { module: meshMod, entryPoint: 'vs', buffers: meshLayout },
    fragment: { module: meshMod, entryPoint: 'fs', targets: [{ format: HDR }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    multisample: { count: MSAA },
  });
  const SHADOW = 2048;
  const shadowTex = device.createTexture({ size: [SHADOW, SHADOW], format: 'depth32float', usage: TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING });
  const shadowView = shadowTex.createView();
  const shadowSamp = device.createSampler({ compare: 'less', magFilter: 'linear', minFilter: 'linear' });
  const meshBGL = meshPipe.getBindGroupLayout(0);
  const treePipe = await device.createRenderPipelineAsync({
    label: 'trees', layout: 'auto',
    vertex: { module: meshMod, entryPoint: 'vsTree', buffers: [{ arrayStride: 16, stepMode: 'instance', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }] },
    fragment: { module: meshMod, entryPoint: 'fsTree', targets: [{ format: HDR }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
    multisample: { count: MSAA, alphaToCoverageEnabled: MSAA > 1 },
  });
  const sprayPipe = await device.createRenderPipelineAsync({
    label: 'spray', layout: 'auto',
    vertex: { module: meshMod, entryPoint: 'vsSpray', buffers: [{ arrayStride: 32, stepMode: 'instance', attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x4' }, { shaderLocation: 1, offset: 16, format: 'float32x4' }] }] },
    fragment: { module: meshMod, entryPoint: 'fsSpray', targets: [{ format: HDR, blend: {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } } }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater' },
    multisample: { count: MSAA },
  });
  const shadowPipe = await device.createRenderPipelineAsync({
    label: 'shadow', layout: device.createPipelineLayout({ bindGroupLayouts: [device.createBindGroupLayout({ entries: [
      { binding: 8, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }] })] }),
    vertex: { module: meshMod, entryPoint: 'vsShadow', buffers: [{ arrayStride: STRIDE * 4, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less', depthBias: 2, depthBiasSlopeScale: 2.0 },
  });
  const shadowPass = { colorAttachments: [], depthStencilAttachment: { view: shadowView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } };
  const sampTex = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 16 });
  async function uploadImage(img, srgb) {
    if (!img) return null;
    const w = img.width, h = img.height, mips = Math.floor(Math.log2(Math.max(w, h))) + 1;
    const t = device.createTexture({ size: [w, h], format: srgb ? 'rgba8unorm-srgb' : 'rgba8unorm', mipLevelCount: mips,
      usage: TU.TEXTURE_BINDING | TU.COPY_DST | TU.RENDER_ATTACHMENT });
    for (let m = 0; m < mips; m++) {
      const mw = Math.max(1, w >> m), mh = Math.max(1, h >> m);
      const bm = await createImageBitmap(img, { resizeWidth: mw, resizeHeight: mh, resizeQuality: 'high', colorSpaceConversion: 'none' });
      device.queue.copyExternalImageToTexture({ source: bm, flipY: false }, { texture: t, mipLevel: m }, [mw, mh]);
    }
    return t.createView();
  }
  const white1 = device.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: TU.TEXTURE_BINDING | TU.COPY_DST });
  device.queue.writeTexture({ texture: white1 }, new Uint8Array([255, 255, 255, 255]), {}, [1, 1]);
  const flatN1 = device.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: TU.TEXTURE_BINDING | TU.COPY_DST });
  device.queue.writeTexture({ texture: flatN1 }, new Uint8Array([128, 128, 255, 255]), {}, [1, 1]);
  function makeMesh(mesh, label, texViews) {
    const tv = texViews || {};
    const vb = mkBuf(mesh.verts.byteLength, GU.VERTEX | GU.COPY_DST, label + ' vb');
    device.queue.writeBuffer(vb, 0, mesh.verts);
    const ib = mkBuf(Math.ceil(mesh.idx.byteLength / 4) * 4, GU.INDEX | GU.COPY_DST, label + ' ib');
    device.queue.writeBuffer(ib, 0, mesh.idx);
    const ubo = mkBuf(256, GU.UNIFORM | GU.COPY_DST, label + ' ubo');
    const u = new Float32Array(64);
    const bgm = device.createBindGroup({ layout: meshBGL, entries: [
      { binding: 0, resource: { buffer: frameUBO } }, { binding: 1, resource: transView }, { binding: 2, resource: skyView },
      { binding: 3, resource: sampClamp }, { binding: 4, resource: envCubeView }, { binding: 5, resource: { buffer: sunVisBuf } },
      { binding: 6, resource: shadowView }, { binding: 7, resource: shadowSamp }, { binding: 8, resource: { buffer: ubo } },
      { binding: 9, resource: tv.base || white1.createView() }, { binding: 10, resource: tv.mr || white1.createView() },
      { binding: 11, resource: tv.nrm || flatN1.createView() }, { binding: 12, resource: sampTex }] });
    const bgs = device.createBindGroup({ layout: shadowPipe.getBindGroupLayout(0), entries: [{ binding: 8, resource: { buffer: ubo } }] });
    return { vb, ib, ubo, u, bgm, bgs, count: mesh.idx.length, bounds: mesh.bounds, top: mesh.top, hasTex: !!tv.base, scale: mesh.scale || 1, tv };
  }
  // another copy of a loaded mesh: shares the vertex/index buffers, has its own transform
  function makeInstance(base, label) {
    const ubo = mkBuf(256, GU.UNIFORM | GU.COPY_DST, label + ' ubo');
    const tv = base.tv || {};
    const bgm = device.createBindGroup({ layout: meshBGL, entries: [
      { binding: 0, resource: { buffer: frameUBO } }, { binding: 1, resource: transView }, { binding: 2, resource: skyView },
      { binding: 3, resource: sampClamp }, { binding: 4, resource: envCubeView }, { binding: 5, resource: { buffer: sunVisBuf } },
      { binding: 6, resource: shadowView }, { binding: 7, resource: shadowSamp }, { binding: 8, resource: { buffer: ubo } },
      { binding: 9, resource: tv.base || white1.createView() }, { binding: 10, resource: tv.mr || white1.createView() },
      { binding: 11, resource: tv.nrm || flatN1.createView() }, { binding: 12, resource: sampTex }] });
    return { ...base, ubo, u: new Float32Array(64), bgm };
  }
  // island trees: positions come from a worker; drawn as instanced cards
  const trees = { buf: null, count: 0, bg: null };
  if (qs.get('trees') !== '0') {
    const tw = new Worker(new URL('./trees-worker.js', import.meta.url), { type: 'module' });
    tw.onmessage = (e) => {
      const a = e.data;
      trees.buf = mkBuf(a.byteLength, GU.VERTEX | GU.COPY_DST, 'trees');
      device.queue.writeBuffer(trees.buf, 0, a);
      trees.count = a.length / 4;
      tw.terminate();
    };
  }
  let ship = makeMesh(placeholderShip(), 'ship');
  const cliffs = ISLANDS.map((isl, i) => makeMesh(islandMesh(isl, isl.r > 2000 ? 170 : 230), 'island' + i));
  trees.bg = device.createBindGroup({ layout: treePipe.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: frameUBO } }, { binding: 1, resource: transView }, { binding: 2, resource: skyView },
    { binding: 3, resource: sampClamp }, { binding: 4, resource: envCubeView }, { binding: 5, resource: { buffer: sunVisBuf } },
    { binding: 8, resource: { buffer: cliffs[0].ubo } }] });
  const spray = makeSpray(6000);
  const sprayBuf = mkBuf(spray.data.byteLength, GU.VERTEX | GU.COPY_DST, 'spray');
  const sprayBG = device.createBindGroup({ layout: sprayPipe.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: frameUBO } }, { binding: 1, resource: transView }, { binding: 2, resource: skyView },
    { binding: 3, resource: sampClamp }, { binding: 4, resource: envCubeView }, { binding: 5, resource: { buffer: sunVisBuf } }] });
  let sprayN = 0;
  const shipUrl = qs.get('ship') || (qs.get('noship') === '1' ? '' : 'assets/ship/osv.glb');
  if (!qs.has('ship') && shipUrl) { qs.set('shipLen', qs.get('shipLen') || '62'); qs.set('draft', qs.get('draft') || '4.5'); qs.set('flip', qs.get('flip') || '1'); }
  if (shipUrl) {
    try {
      const THREE = await import('three');
      const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js');
      const gltf = await new GLTFLoader().loadAsync(shipUrl);
      const m = normalizeShip(flattenThree(THREE, gltf.scene), {
        length: Number(qs.get('shipLen')) || 60, draft: Number(qs.get('draft')) || 4.0,
        flip: qs.get('flip') === '1', yaw: Number(qs.get('shipYaw')) || 0 });
      const tv = m.tex ? { base: await uploadImage(m.tex.base, true), mr: await uploadImage(m.tex.mr, false), nrm: await uploadImage(m.tex.nrm, false) } : null;
      ship = makeMesh(m, 'ship', tv);
      log('ship loaded: ' + m.idx.length / 3 + ' tris, bounds ' + JSON.stringify(m.bounds));
    } catch (e) { log('ship load failed: ' + e); }
  }

  // ---- buoyancy probe (16 hull points) ----
  const shipProbePipe = await computePipe(SHIP_PROBE, 'ship probe');
  const shipPtsUBO = mkBuf(128, GU.UNIFORM | GU.COPY_DST, 'ship pts');
  const shipPts = new Float32Array(32);
  const shipProbeOut = mkBuf(64, GU.STORAGE | GU.COPY_SRC, 'ship probe out');
  const shipProbeRead = mkBuf(64, GU.MAP_READ | GU.COPY_DST, 'ship probe read');
  const bgShipProbe = bg(shipProbePipe, [{ buffer: frameUBO }, fullArr(dispTex), samplerSim, { buffer: shipPtsUBO }, { buffer: shipProbeOut }], 'shipprobe');
  const shipLocal = [];   // (u, v) of the probe points in ship coordinates
  // the same probe, 64 points, for boats and animals
  const lifeProbePipe = await computePipe(SHIP_PROBE.replace('array<vec4f, 8>', 'array<vec4f, 32>').replace('array<f32, 16>', 'array<f32, 64>').replace('@workgroup_size(16)', '@workgroup_size(64)'), 'life probe');
  const lifePtsUBO = mkBuf(PROBE_N * 8, GU.UNIFORM | GU.COPY_DST, 'life pts');
  const lifeProbeOut = mkBuf(PROBE_N * 4, GU.STORAGE | GU.COPY_SRC, 'life probe out');
  const lifeProbeRead = mkBuf(PROBE_N * 4, GU.MAP_READ | GU.COPY_DST, 'life probe read');
  const bgLifeProbe = bg(lifeProbePipe, [{ buffer: frameUBO }, fullArr(dispTex), samplerSim, { buffer: lifePtsUBO }, { buffer: lifeProbeOut }], 'lifeprobe');
  let lifePending = false;
  const life = makeLife(), lifeMesh = [], lifeBounds = {};
  // load the models in the background; each actor appears once its model is in
  (async () => {
    try {
      const THREE = await import('three');
      const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js');
      const loader = new GLTFLoader();
      await Promise.all(Object.entries(MODELS).map(async ([name, spec]) => {
        try {
          const g = await loader.loadAsync(`assets/world/${spec.file || 'raw/' + name}.glb`);
          const m = normalizeShip(flattenThree(THREE, g.scene), { length: spec.len, draft: spec.draft, flip: spec.flip, yaw: spec.yaw });
          const tv = m.tex ? { base: await uploadImage(m.tex.base, true), mr: m.tex.mr ? await uploadImage(m.tex.mr, false) : null, nrm: m.tex.nrm ? await uploadImage(m.tex.nrm, false) : null } : null;
          const base = makeMesh(m, name, tv);
          lifeBounds[name] = m.bounds;
          life.actors.forEach((a, i) => { if (a.kind === name) lifeMesh[i] = makeInstance(base, name + i); });
        } catch (e) { console.warn('model', name, e.message); }
      }));
    } catch (e) { console.warn('life models', e.message); }
  })();


  // Water height under the camera (async readback, a few frames of latency) so the
  // floating camera rides above passing crests instead of clipping into them.
  const probePipe = await computePipe(HEIGHT_PROBE, 'height probe');
  const probeOut = mkBuf(16, GU.STORAGE | GU.COPY_SRC, 'probe out');
  const probeRead = mkBuf(16, GU.MAP_READ | GU.COPY_DST, 'probe read');
  const bgProbe = bg(probePipe, [{ buffer: frameUBO }, fullArr(dispTex), samplerSim, { buffer: probeOut }], 'probe');
  let probePending = false, waterH = 0;
  const onProbe = () => {
    waterH = new Float32Array(probeRead.getMappedRange(0, 16))[0];
    probeRead.unmap();
    probePending = false;
  };
  const onProbeFail = () => { probePending = false; };

  // CDLOD grid mesh
  const GRID = 32;
  const LEAF = 2.0;           // finest node size (m) -> 6.25 cm vertex spacing
  const R0 = 8 * LEAF;        // LOD 0 range
  const LODS = 17;
  const MAX_DIST = 160000;
  const MAX_NODES = 8192;
  const idx = new Uint16Array(GRID * GRID * 6);
  {
    let k = 0;
    for (let j = 0; j < GRID; j++) {
      for (let i = 0; i < GRID; i++) {
        const a = i + j * (GRID + 1), b = a + 1, c = a + GRID + 1, d = c + 1;
        idx[k++] = a; idx[k++] = c; idx[k++] = d;
        idx[k++] = a; idx[k++] = d; idx[k++] = b;
      }
    }
  }
  const idxBuf = mkBuf(idx.byteLength, GU.INDEX | GU.COPY_DST, 'grid idx');
  device.queue.writeBuffer(idxBuf, 0, idx);
  const instData = new Float32Array(MAX_NODES * 4);
  const instBuf = mkBuf(instData.byteLength, GU.VERTEX | GU.COPY_DST, 'instances');

  // --------------------------------------------------------------------------------------
  // Screen-size dependent targets
  // --------------------------------------------------------------------------------------
  const BLOOM_LEVELS = 8;
  const linSamp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
  const compUBO = mkBuf(48, GU.UNIFORM | GU.COPY_DST, 'composite ubo');
  const compData = new Float32Array(12);
  const bloomUBOs = [];
  for (let i = 0; i < BLOOM_LEVELS * 2; i++) bloomUBOs.push(mkBuf(16, GU.UNIFORM | GU.COPY_DST, 'bloom ubo'));

  let W = 0, H = 0;
  let colorMS, depthMS, hdrTex, bloomTex;
  const mainPass = {
    colorAttachments: [{ view: null, resolveTarget: null, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'discard' }],
    depthStencilAttachment: { view: null, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard' },
  };
  const compPass = {
    colorAttachments: [{ view: null, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
    timestampWrites: undefined,
  };
  let downPasses = [], upPasses = [], downBGs = [], upBGs = [], bgComp = null;

  let renderScale = 1;                                  // dynamic resolution factor (see the frame loop)
  const autoScale = !qs.has('w') && !qs.has('dpr') && qs.get('autores') !== '0';
  function resize() {
    const fw = Number(qs.get('w')) || 0, fh = Number(qs.get('h')) || 0;
    // cap the render resolution: full devicePixelRatio on a phone or 4K screen costs 2-4x the pixels for little gain
    const dprCap = Number(qs.get('dpr')) || (matchMedia('(pointer: coarse)').matches ? 1.25 : 1.5);
    const dpr = Math.min(window.devicePixelRatio || 1, dprCap) * renderScale;
    const w = fw || Math.max(1, Math.round(canvas.clientWidth * dpr));
    const h = fh || Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (w === W && h === H) return;
    W = w; H = h;
    canvas.width = W; canvas.height = H;
    for (const t of [colorMS, depthMS, hdrTex, bloomTex]) t && t.destroy();
    colorMS = device.createTexture({ size: [W, H], format: HDR, sampleCount: MSAA, usage: TU.RENDER_ATTACHMENT });
    depthMS = device.createTexture({ size: [W, H], format: 'depth32float', sampleCount: MSAA, usage: TU.RENDER_ATTACHMENT });
    hdrTex = device.createTexture({ size: [W, H], format: HDR, usage: TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING });
    const bw = Math.max(1, W >> 1), bh = Math.max(1, H >> 1);
    bloomTex = device.createTexture({ size: [bw, bh], format: HDR, mipLevelCount: BLOOM_LEVELS, usage: TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING });
    mainPass.colorAttachments[0].view = colorMS.createView();
    mainPass.colorAttachments[0].resolveTarget = hdrTex.createView();
    mainPass.depthStencilAttachment.view = depthMS.createView();
    const hdrView = hdrTex.createView();
    const bv = [];
    for (let m = 0; m < BLOOM_LEVELS; m++) bv.push(bloomTex.createView({ baseMipLevel: m, mipLevelCount: 1 }));
    downPasses = []; upPasses = []; downBGs = []; upBGs = [];
    const tmp = new Float32Array(4);
    for (let m = 0; m < BLOOM_LEVELS; m++) {
      const srcW = m === 0 ? W : Math.max(1, bw >> (m - 1));
      const srcH = m === 0 ? H : Math.max(1, bh >> (m - 1));
      tmp[0] = 1 / srcW; tmp[1] = 1 / srcH; tmp[2] = m === 0 ? 1 : 0; tmp[3] = 0;
      device.queue.writeBuffer(bloomUBOs[m], 0, tmp);
      downBGs.push(bg(downPipe, [m === 0 ? hdrView : bv[m - 1], linSamp, { buffer: bloomUBOs[m] }]));
      downPasses.push({ colorAttachments: [{ view: bv[m], clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }] });
    }
    for (let m = BLOOM_LEVELS - 1; m > 0; m--) {
      const sw = Math.max(1, bw >> m), sh = Math.max(1, bh >> m);
      tmp[0] = 1 / sw; tmp[1] = 1 / sh; tmp[2] = 1.0; tmp[3] = 1.0;
      const ubo = bloomUBOs[BLOOM_LEVELS + m];
      device.queue.writeBuffer(ubo, 0, tmp);
      upBGs.push(bg(upPipe, [bv[m], linSamp, { buffer: ubo }]));
      upPasses.push({ colorAttachments: [{ view: bv[m - 1], loadOp: 'load', storeOp: 'store' }] });
    }
    bgComp = bg(compPipe, [hdrView, bv[0], linSamp, { buffer: compUBO }]);
  }

  // --------------------------------------------------------------------------------------
  // GPU timing
  // --------------------------------------------------------------------------------------
  let tsQuery = null, tsResolve = null, tsRead = null, tsPending = false, gpuMs = 0;
  let firstPassTS = undefined;
  if (hasTS) {
    tsQuery = device.createQuerySet({ type: 'timestamp', count: 2 });
    tsResolve = mkBuf(16, GU.QUERY_RESOLVE | GU.COPY_SRC, 'ts resolve');
    tsRead = mkBuf(16, GU.MAP_READ | GU.COPY_DST, 'ts read');
    firstPassTS = { querySet: tsQuery, beginningOfPassWriteIndex: 0 };
    compPass.timestampWrites = { querySet: tsQuery, endOfPassWriteIndex: 1 };
  }
  const computeDesc = { timestampWrites: firstPassTS };
  const onTsMapped = () => {
    const t = new BigUint64Array(tsRead.getMappedRange());
    const ms = Number(t[1] - t[0]) / 1e6;
    if (ms > 0 && ms < 1000) gpuMs = gpuMs ? gpuMs * 0.8 + ms * 0.2 : ms;
    tsRead.unmap();
    tsPending = false;
  };
  const onTsFail = () => { tsPending = false; };

  // --------------------------------------------------------------------------------------
  // Uniform data
  // --------------------------------------------------------------------------------------
  const simF = new Float32Array(56);
  const frameF = new Float32Array(144);
  // night: the sun hands over to the moon as the light once it is well below the horizon
  const nightK = () => { const u = Math.min(1, Math.max(0, (0.5 - P.sunElev) / 5.5));   // eyes adapt through twilight
    return u * u * (3 - 2 * u); };
  const atmoF = new Float32Array(4);
  const proj = new Float32Array(16), view = new Float32Array(16), viewProj = new Float32Array(16);
  const LOOP = 600.0;  // s, spectrum time loop (frequencies quantised to it)
  let needSpectrum = true, needLUT = true, envFull = 2, lastSpecT = -1;

  function writeSimStatic() {
    for (let c = 0; c < C; c++) {
      const L = CASC_L[c];
      simF[c] = L;
      simF[8 + c] = c === 0 ? Math.PI / L : (2 * Math.PI * 6) / L;            // kMin
      simF[16 + c] = c < C - 1 ? (2 * Math.PI * 6) / CASC_L[c + 1] : (Math.PI * N / L) * 0.98; // kMax
    }
    for (let c = 1; c < C; c++) simF[8 + c] = simF[16 + c - 1];
    simF[40] = P.windSpeed; simF[41] = P.windDir * D2R; simF[42] = P.fetchKm * 1000; simF[43] = 3.3;
    const ks = 2 * Math.PI / P.swellLength;
    simF[44] = P.swellHs; simF[45] = P.swellDir * D2R; simF[46] = Math.sqrt(9.81 * ks); simF[47] = P.swellSpread;
    simF[48] = P.choppy; simF[49] = 0.0012; simF[50] = LOOP; simF[51] = 1;
    simF[54] = 2.2; simF[55] = 1.0;
  }

  // --------------------------------------------------------------------------------------
  // Camera & input
  // --------------------------------------------------------------------------------------
  const cam = { x: 0, y: 2.4, z: 0, yaw: 0, pitch: -5.5 * D2R, fovY: 58 * D2R, speed: 6 };
  if (qs.get('cam')) {
    const v = qs.get('cam').split(',').map(Number);
    cam.x = v[0]; cam.y = v[1]; cam.z = v[2]; cam.yaw = (v[3] || 0) * D2R; cam.pitch = (v[4] || 0) * D2R;
  }
  if (qs.get('fov')) cam.fovY = Number(qs.get('fov')) * D2R;
  const keys = Object.create(null);
  addEventListener('keydown', (e) => { keys[e.code] = true; if (e.code === 'KeyH' && qs.get('dev') === '1') togglePanel(); });
  addEventListener('keyup', (e) => { keys[e.code] = false; });
  addEventListener('blur', () => { for (const k in keys) keys[k] = false; });
  canvas.addEventListener('click', () => { if (qs.get('free') === '1' && document.pointerLockElement !== canvas) canvas.requestPointerLock(); });
  let dragging = false;
  canvas.addEventListener('mousedown', (e) => { if (e.button === 2) dragging = true; });
  addEventListener('mouseup', () => { dragging = false; });
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  addEventListener('mousemove', (e) => {
    if (document.pointerLockElement === canvas || dragging) {
      cam.yaw += e.movementX * 0.0022;
      cam.pitch = Math.max(-1.5, Math.min(1.5, cam.pitch - e.movementY * 0.0022));
    }
  });
  addEventListener('wheel', (e) => {
    cam.speed = Math.max(0.5, Math.min(400, cam.speed * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
  }, { passive: true });

  function updateCamera(dt) {
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    let mx = 0, my = 0, mz = 0;
    const fwd = (keys.KeyW ? 1 : 0) - (keys.KeyS ? 1 : 0);
    const str = (keys.KeyD ? 1 : 0) - (keys.KeyA ? 1 : 0);
    const up = (keys.KeyE || keys.Space ? 1 : 0) - (keys.KeyQ || keys.KeyC ? 1 : 0);
    mx += fwd * cp * sy + str * cy;
    my += fwd * sp + up;
    mz += -fwd * cp * cy + str * sy;
    const boost = keys.ShiftLeft || keys.ShiftRight ? 5 : 1;
    const v = cam.speed * boost * dt;
    cam.x += mx * v; cam.y += my * v; cam.z += mz * v;
    cam.y = Math.max(1.0, Math.min(3000, cam.y));
    // keep clear of the actual (displaced) water surface under the camera
    if (cam.y < waterH + 0.9) cam.y += (waterH + 0.9 - cam.y) * Math.min(1, dt * 12);
  }

  // --------------------------------------------------------------------------------------
  // Ship state, buoyancy dynamics, orbit camera
  // --------------------------------------------------------------------------------------
  const S = { x: 0, z: 0, heave: 0, pitch: 0, roll: 0, vh: 0, vp: 0, vr: 0, h: null, pending: false };
  const shipLen = () => ship.bounds.max[0] - ship.bounds.min[0];
  const shipBeam = () => ship.bounds.max[2] - ship.bounds.min[2];
  function shipAxes() {
    const y = P.shipHeading * D2R;
    return { y, fx: Math.cos(y), fz: -Math.sin(y), px: Math.sin(y), pz: Math.cos(y) };
  }
  function writeShipPoints() {
    const a = shipAxes(), L = shipLen() * 0.42, B = shipBeam() * 0.36;
    shipLocal.length = 0;
    for (const u of [-1, -0.5, 0, 0.5, 1]) for (const v of [-1, 0, 1]) shipLocal.push([u * L, v * B]);
    shipLocal.push([0, 0]);
    shipLocal.forEach(([u, v], i) => { shipPts[i * 2] = S.x + a.fx * u + a.px * v; shipPts[i * 2 + 1] = S.z + a.fz * u + a.pz * v; });
    device.queue.writeBuffer(shipPtsUBO, 0, shipPts);
  }
  function updateShip(dt) {
    const a = shipAxes();
    const sw = P.shipSway || 0, dr = P.shipDrift || [0, 0];
    S.x += (a.fx * P.shipSpeed + a.px * sw + dr[0]) * dt; S.z += (a.fz * P.shipSpeed + a.pz * sw + dr[1]) * dt;
    if (!S.h) return;
    let m = 0, bu = 0, uu = 0, cv = 0, vv = 0;
    shipLocal.forEach(([u, v], i) => { m += S.h[i]; bu += S.h[i] * u; uu += u * u; cv += S.h[i] * v; vv += v * v; });
    m /= shipLocal.length;
    const tp = Math.atan(bu / uu), tr = -Math.atan(cv / vv) + P.heel * D2R;
    const n = Math.max(1, Math.ceil(dt / 0.005)), h = dt / n;
    for (let i = 0; i < n; i++) {
      S.vh += (1.6 * 1.6 * (m - S.heave) - 2 * 0.6 * 1.6 * S.vh) * h; S.heave += S.vh * h;
      S.vp += (1.3 * 1.3 * (tp - S.pitch) - 2 * 0.5 * 1.3 * S.vp) * h; S.pitch += S.vp * h;
      S.vr += (1.0 * (tr - S.roll) - 2 * 0.22 * 1.0 * S.vr) * h; S.roll += S.vr * h;
    }
  }
  const freeCam = qs.get('free') === '1';
  const rigName = qs.get('rig');
  const orbit = { az: 150, el: 6, dist: 70, fov: 46, ty: 8, idle: 0, tilt: 0, mode: 'orbit', yawS: null, look: [0, -5], eye: [0.76, 0.57] };
  // camera modes: orbit (drag around the ship), chase (behind, eases through turns), bridge (first person
  // from the wheelhouse front, drag to look around), drone (high overhead)
  const CAM_MODES = {
    orbit: null,
    chase: { az: 180, el: 9, dist: 120 },
    drone: { az: 200, el: 72, dist: 420 },
    bridge: {},
  };
  function setCamMode(m) {
    if (!(m in CAM_MODES)) return;
    orbit.mode = m; orbit.look = [0, -5]; orbit.idle = 0;
    if (CAM_MODES[m] && m !== 'bridge') Object.assign(orbit, CAM_MODES[m]);
    if (m === 'orbit') Object.assign(orbit, { az: 150, el: 7, dist: 95 });
  }
  let odrag = false, olx = 0, oly = 0;
  const ptrs = new Map();
  let pinchD = 0;
  if (!freeCam) {
    canvas.style.touchAction = 'none';                    // no browser pan / pull-to-refresh on the sea
    const pinchDist = () => { const [a, b] = [...ptrs.values()]; return Math.hypot(a.x - b.x, a.y - b.y); };
    canvas.addEventListener('pointerdown', (e) => {
      ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY }); canvas.setPointerCapture(e.pointerId);
      odrag = ptrs.size === 1; olx = e.clientX; oly = e.clientY;
      if (ptrs.size === 2) pinchD = pinchDist();
    });
    const lift = (e) => {
      ptrs.delete(e.pointerId);
      odrag = ptrs.size === 1;
      if (odrag) { const p = [...ptrs.values()][0]; olx = p.x; oly = p.y; }
    };
    canvas.addEventListener('pointerup', lift);
    canvas.addEventListener('pointercancel', lift);
    canvas.addEventListener('pointermove', (e) => {
      if (!ptrs.has(e.pointerId)) return;
      ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
      orbit.idle = 0;
      if (ptrs.size === 2) {                              // two fingers: pinch to zoom
        const d = pinchDist();
        if (pinchD > 0 && orbit.mode !== 'bridge') orbit.dist = Math.max(15, Math.min(1500, orbit.dist * pinchD / d));
        pinchD = d; return;
      }
      if (!odrag) return;
      const mx = e.clientX - olx, my = e.clientY - oly;
      if (orbit.mode === 'bridge') {
        orbit.look[0] = Math.max(-160, Math.min(160, orbit.look[0] - mx * 0.2));
        orbit.look[1] = Math.max(-40, Math.min(35, orbit.look[1] - my * 0.15));
      } else {
        orbit.az -= mx * 0.25; orbit.el = Math.max(1, Math.min(85, orbit.el + my * 0.15));
      }
      olx = e.clientX; oly = e.clientY;
    });
    canvas.addEventListener('wheel', (e) => { if (orbit.mode !== 'bridge') orbit.dist = Math.max(15, Math.min(1500, orbit.dist * (e.deltaY > 0 ? 1.08 : 1 / 1.08))); orbit.idle = 0; }, { passive: true });
    addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT') return;
      const m = { Digit1: 'orbit', Digit2: 'chase', Digit3: 'bridge', Digit4: 'drone' }[e.code];
      if (m) setCamMode(m);
      if (e.code === 'KeyC') { const ks = Object.keys(CAM_MODES); setCamMode(ks[(ks.indexOf(orbit.mode) + 1) % ks.length]); }
    });
  }
  function updateBridgeCamera(dt) {
    // eye just forward of the wheelhouse windows, riding every pitch, roll and heave of the hull
    const b = ship.bounds, L = shipLen();
    const lp = [b.max[0] * orbit.eye[0], b.min[1] + (b.max[1] - b.min[1]) * orbit.eye[1], 0];
    const R = shipRot;
    cam.x = R[0] * lp[0] + R[4] * lp[1] + R[8] * lp[2] + S.x;
    cam.y = R[1] * lp[0] + R[5] * lp[1] + R[9] * lp[2] + S.heave;
    cam.z = R[2] * lp[0] + R[6] * lp[1] + R[10] * lp[2] + S.z;
    const a = shipAxes();
    const yaw = a.y + orbit.look[0] * D2R;
    cam.yaw = Math.atan2(Math.cos(yaw), Math.sin(yaw));
    cam.pitch = S.pitch * Math.cos(orbit.look[0] * D2R) + orbit.look[1] * D2R - 0.05;
    const asp = W / H, tf = Math.tan(60 * D2R * 0.5);
    cam.fovY = asp < 1 ? 2 * Math.atan(tf / asp) : 60 * D2R;
    void L; void dt;
  }
  function updateOrbitCamera(dt, t) {
    let o = orbit;
    if (!rigName && orbit.mode === 'bridge') { updateBridgeCamera(dt); return; }
    if (rigName && RIGS[rigName]) { o = RIGS[rigName](t); if (o.bridge) { orbit.look = o.bridge; updateBridgeCamera(dt); return; } }
    // slow auto-spin only when left alone for a while with the ship stopped
    else { orbit.idle += dt; if (!odrag && orbit.mode === 'orbit' && orbit.idle > 20 && Math.abs(P.shipSpeed) < 0.5) orbit.az += dt * 3; }
    const a = shipAxes();
    // live cameras ease after the ship's heading, so a turn reads as the ship turning, not the world
    if (orbit.yawS === null || rigName) orbit.yawS = a.y;
    else orbit.yawS += Math.atan2(Math.sin(a.y - orbit.yawS), Math.cos(a.y - orbit.yawS)) * Math.min(1, dt / 1.4);
    const ang = orbit.yawS + o.az * D2R, el = o.el * D2R;
    const tg = o.target && o.target();                  // optional: look at something other than the ship
    const tx = tg ? tg[0] : S.x, ty = tg ? tg[1] : o.ty + S.heave * 0.6, tz = tg ? tg[2] : S.z;
    let ex = tx + o.dist * Math.cos(el) * Math.cos(ang), ey = ty + o.dist * Math.sin(el), ez = tz - o.dist * Math.cos(el) * Math.sin(ang);
    ey = Math.max(ey, waterH + 2.0);
    const dx = tx - ex, dy = ty - ey, dz = tz - ez, dl = Math.hypot(dx, dy, dz);
    cam.x = ex; cam.y = ey; cam.z = ez;
    cam.pitch = Math.asin(dy / dl) - (o.tilt || 0) * D2R; cam.yaw = Math.atan2(dx / dl, -dz / dl);
    // fov applies to the shorter side of the frame (square reference -> vertical reel keeps the width)
    const asp = W / H, tf = Math.tan(o.fov * D2R * 0.5);
    cam.fovY = asp < 1 ? 2 * Math.atan(tf / asp) : o.fov * D2R;
  }
  const shipRot = new Float32Array(16), lightVP = new Float32Array(16);
  function writeMeshUniforms(flash, flashPos) {
    const a = shipAxes();
    mat4Rot(shipRot, a.y, S.pitch, S.roll);
    const L = [frameF[32], frameF[33], frameF[34]];
    const r = Math.max(shipLen(), ship.bounds.max[1] - ship.bounds.min[1]) * 0.6;
    mat4Light(lightVP, L, r);
    const nk = nightK();
    let deckPos = null;
    if (nk > 0.02) {
      const b = ship.bounds, lp = [b.max[0] * 0.15, b.min[1] + (b.max[1] - b.min[1]) * 0.62, 0];
      deckPos = [shipRot[0] * lp[0] + shipRot[4] * lp[1] + S.x, shipRot[1] * lp[0] + shipRot[5] * lp[1] + S.heave, shipRot[2] * lp[0] + shipRot[6] * lp[1] + S.z];
    }
    const put = (m, rot, tx, ty, tz, isShip, mode = 2, anim = null) => {
      const u = m.u;
      let fI = flash, fP = flashPos, fR = 60;
      if (isShip && deckPos && flash < 0.05) { fI = 0.3 * nk; fP = deckPos; fR = 22; }
      u.set(rot, 0); u[12] += tx; u[13] += ty; u[14] += tz;   // model = T * rot
      u.set(rot, 16);
      u.set(lightVP, 32);
      u[48] = isShip ? 1 : 0; u[49] = isShip ? 0 : mode; u[50] = fI; u[51] = P.mist;
      u[52] = fP[0] - cam.x; u[53] = fP[1] - cam.y; u[54] = fP[2] - cam.z; u[55] = fR;
      u[56] = m.hasTex ? 1 : 0; u[57] = isShip && P.recolor ? 1 : 0; u[58] = P.deckY; u[59] = P.bootH;
      if (anim) u.set(anim, 60); else u.fill(0, 60, 64);
      device.queue.writeBuffer(m.ubo, 0, u);
    };
    put(ship, shipRot, S.x - cam.x, S.heave - cam.y, S.z - cam.z, true);
    const id = mat4Id(new Float32Array(16));
    for (const c of cliffs) put(c, id, -cam.x, -cam.y, -cam.z, false);
    // sea life and traffic
    lifeDraw.length = 0;
    for (let i = 0; i < life.actors.length; i++) {
      const a = life.actors[i], m = lifeMesh[i];
      if (!m || !a.vis) continue;
      const dx = a.x - cam.x, dz = a.z - cam.z, d = Math.hypot(dx, dz);
      if (d > (a.kind === 'cargoship' ? 30000 : a.route ? 9000 : 1500)) continue;
      mat4Rot(lifeRot, a.yaw, a.pitch, a.roll);
      put(m, lifeRot, dx, a.y - cam.y, dz, false, 0, a.anim);
      lifeDraw.push(m);
    }
  }
  const lifeRot = new Float32Array(16), lifeDraw = [];

  // --------------------------------------------------------------------------------------
  // Lightning
  // --------------------------------------------------------------------------------------
  const BOLT_WGSL = FRAME_WGSL_LOCAL + /* wgsl */ `
  @group(0) @binding(0) var<uniform> F: Frame;
  struct VO { @builtin(position) pos: vec4f, @location(0) e: vec2f };
  @vertex fn vs(@location(0) p: vec4f, @location(1) e: vec2f) -> VO {
    var o: VO; o.pos = F.viewProj * vec4f(p.xyz, 1.0); o.e = vec2f(e.x, p.w); return o;
  }
  @fragment fn fs(in: VO) -> @location(0) vec4f {
    let x = in.e.x;
    let core = exp(-x * x * 18.0);
    let halo = exp(-x * x * 2.5) * 0.25;
    return vec4f(vec3f(0.78, 0.85, 1.0) * in.e.y * (core + halo), 0.0);
  }`;
  const boltMod = await shader(BOLT_WGSL, 'bolt');
  const boltPipe = await device.createRenderPipelineAsync({
    label: 'bolt', layout: 'auto',
    vertex: { module: boltMod, entryPoint: 'vs', buffers: [{ arrayStride: 24, attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x4' }, { shaderLocation: 1, offset: 16, format: 'float32x2' }] }] },
    fragment: { module: boltMod, entryPoint: 'fs', targets: [{ format: HDR, blend: {
      color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' } } }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'greater-equal' },
    multisample: { count: MSAA },
  });
  const BOLT_MAXV = 6 * 1400;
  const boltData = new Float32Array(BOLT_MAXV * 6);
  const boltVB = mkBuf(boltData.byteLength, GU.VERTEX | GU.COPY_DST, 'bolt vb');
  const bgBolt = bg(boltPipe, [{ buffer: frameUBO }], 'bolt');
  let boltVerts = 0;
  const boltF = new Float32Array(4);
  function rng(seed) { let s = seed >>> 0; return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  // jagged polyline between a and b (world metres), midpoint displacement
  function zig(a, b, depth, rough, r, out) {
    if (depth === 0) { out.push(b); return; }
    const l = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    const m = [(a[0] + b[0]) / 2 + (r() - 0.5) * l * rough, (a[1] + b[1]) / 2 + (r() - 0.5) * l * rough * 0.3, (a[2] + b[2]) / 2 + (r() - 0.5) * l * rough];
    zig(a, m, depth - 1, rough, r, out); zig(m, b, depth - 1, rough, r, out);
  }
  let boltPaths = null, boltSeed = -1, strikeAt = null;   // strikeAt: [x, z] for a strike out at sea, null = the mast
  function buildBolt(strike, seed) {
    const r = rng(seed * 7919 + 17);
    const top = [strike[0] + (r() - 0.5) * 260, strike[1] + 850, strike[2] + (r() - 0.5) * 260];
    const main = [top]; zig(top, strike, 9, 0.30, r, main);
    const paths = [{ pts: main, w: 1.0 }];
    for (let b = 0; b < 6; b++) {
      const i0 = Math.floor(main.length * (0.1 + r() * 0.6));
      const s = main[i0];
      const len = 60 + r() * 220;
      const e = [s[0] + (r() - 0.5) * len * 1.2, s[1] - len * (0.4 + r() * 0.5), s[2] + (r() - 0.5) * len * 1.2];
      const br = [s]; zig(s, e, 5, 0.45, r, br);
      paths.push({ pts: br, w: 0.35 + r() * 0.25 });
    }
    return paths;
  }
  // flicker: main stroke + return strokes, then a short afterglow
  function boltEnvelope(dt) {
    if (dt < 0 || dt > 1.4) return 0;
    let e = 0;
    for (const [t0, a] of [[0, 1], [0.07, 0.65], [0.17, 0.9], [0.33, 0.55], [0.52, 0.35]]) {
      const x = dt - t0;
      if (x >= 0) e = Math.max(e, a * Math.exp(-x * 18));
    }
    return e + 0.05 * Math.exp(-dt * 3) * (dt < 1.2 ? 1 : 0);
  }
  const shipTop = () => ship.top || [0, ship.bounds.max[1], 0];
  function lightning(t) {
    const out = { on: false, flash: 0, shipLight: 0, pos: [0, 0, 0], env: 0 };
    boltF.fill(0);
    if (P.strikeT < 0) return out;
    const dt = t - P.strikeT;
    const env = boltEnvelope(dt);
    if (env <= 0.002) return out;
    // strike point: the top of the mast, moving with the ship
    const tp = shipTop();
    const R = shipRot;
    let wx = R[0] * tp[0] + R[4] * tp[1] + R[8] * tp[2] + S.x;
    let wy = R[1] * tp[0] + R[5] * tp[1] + R[9] * tp[2] + S.heave;
    let wz = R[2] * tp[0] + R[6] * tp[1] + R[10] * tp[2] + S.z;
    if (strikeAt) { wx = strikeAt[0]; wy = 0; wz = strikeAt[1]; }
    const sd = Math.hypot(wx - S.x, wz - S.z);              // distance from the ship
    out.pos = [wx, wy, wz]; out.on = true; out.env = env;
    const endDrop = strikeAt ? 0 : 2.5;
    out.flash = env * P.flashGain / (1 + sd / 900); out.shipLight = env * 150 / (1 + (sd / 120) ** 2);
    boltF[0] = wx - cam.x; boltF[1] = wz - cam.z; boltF[2] = wy; boltF[3] = env;
    if (boltSeed !== Math.floor(P.strikeT * 10)) { boltSeed = Math.floor(P.strikeT * 10); boltPaths = buildBolt([0, -endDrop, 0], boltSeed + 3); }
    // ribbons, camera facing
    let k = 0, v = 0;
    const push = (x, y, z, e, ex) => { boltData[k++] = x; boltData[k++] = y; boltData[k++] = z; boltData[k++] = e; boltData[k++] = ex; boltData[k++] = 0; v++; };
    for (const path of boltPaths) {
      const pts = path.pts;
      for (let i = 0; i + 1 < pts.length && v + 12 <= BOLT_MAXV; i++) {
        const a = pts[i], b = pts[i + 1];
        const ax = a[0] + wx - cam.x, ay = a[1] + wy - cam.y, az = a[2] + wz - cam.z;
        const bx = b[0] + wx - cam.x, by = b[1] + wy - cam.y, bz = b[2] + wz - cam.z;
        const dx = bx - ax, dy = by - ay, dz = bz - az;
        // side = d x view
        const mx = (ax + bx) / 2, my = (ay + by) / 2, mz = (az + bz) / 2;
        let sx = dy * mz - dz * my, sy = dz * mx - dx * mz, sz = dx * my - dy * mx;
        const dist = Math.hypot(mx, my, mz);
        const sl = Math.hypot(sx, sy, sz) || 1;
        const w = path.w * (1.2 + dist * 0.004) * P.boltWidth;
        sx *= w / sl; sy *= w / sl; sz *= w / sl;
        const I = env * P.boltGain * path.w * (path === boltPaths[0] ? 1 : 0.6);
        push(ax - sx, ay - sy, az - sz, I, -1); push(ax + sx, ay + sy, az + sz, I, 1); push(bx + sx, by + sy, bz + sz, I, 1);
        push(ax - sx, ay - sy, az - sz, I, -1); push(bx + sx, by + sy, bz + sz, I, 1); push(bx - sx, by - sy, bz - sz, I, -1);
      }
    }
    // strike glow: a big soft billboard at the mast top
    {
      const cx = wx - cam.x, cy = wy - cam.y, cz = wz - cam.z;
      const rr = 14;
      const rx = frameF[20], ry = frameF[21], rz = frameF[22], ux = frameF[24], uy = frameF[25], uz = frameF[26];
      const rl = Math.hypot(rx, ry, rz), ul = Math.hypot(ux, uy, uz);
      const R0 = [rx / rl * rr, ry / rl * rr, rz / rl * rr], U0 = [ux / ul * rr, uy / ul * rr, uz / ul * rr];
      const I = env * P.boltGain * P.burst;
      const corner = (sx, sy) => push(cx + R0[0] * sx + U0[0] * sy, cy + R0[1] * sx + U0[1] * sy, cz + R0[2] * sx + U0[2] * sy, I, 1.6);
      // a fan of triangles approximating a disc (edge coord = radius)
      for (let i = 0; i < 16; i++) {
        const a0 = i / 16 * Math.PI * 2, a1 = (i + 1) / 16 * Math.PI * 2;
        push(cx, cy, cz, I, 0); corner(Math.cos(a0), Math.sin(a0) * 1.0); corner(Math.cos(a1), Math.sin(a1));
      }
    }
    boltVerts = v;
    device.queue.writeBuffer(boltVB, 0, boltData, 0, v * 6);
    return out;
  }
  function drawLightning(rp, fl) {
    if (!fl.on || !boltVerts) return;
    rp.setPipeline(boltPipe);
    rp.setBindGroup(0, bgBolt);
    rp.setVertexBuffer(0, boltVB);
    rp.draw(boltVerts);
  }

  // --------------------------------------------------------------------------------------
  // CDLOD node selection (CPU, allocation free)
  // --------------------------------------------------------------------------------------
  const ranges = new Float64Array(LODS);
  for (let l = 0; l < LODS; l++) ranges[l] = R0 * Math.pow(2, l);
  const planes = new Float64Array(16);
  const HB = 4.0;   // vertical bound of displaced surface
  const XB = 4.0;   // horizontal displacement margin for culling
  let nodeCount = 0, ccx = 0, ccy = 0, ccz = 0;

  function sphereHit(x0, z0, size, r) {
    const dx = Math.max(x0 - ccx, 0, ccx - (x0 + size));
    const dz = Math.max(z0 - ccz, 0, ccz - (z0 + size));
    const dy = Math.max(-HB - ccy, 0, ccy - HB);
    return dx * dx + dy * dy + dz * dz <= r * r;
  }
  function inFrustum(x0, z0, size) {
    const minx = x0 - XB - ccx, maxx = x0 + size + XB - ccx;
    const minz = z0 - XB - ccz, maxz = z0 + size + XB - ccz;
    const miny = -HB - ccy, maxy = HB - ccy;
    for (let p = 0; p < 16; p += 4) {
      const a = planes[p], b = planes[p + 1], c = planes[p + 2], d = planes[p + 3];
      const px = a > 0 ? maxx : minx, py = b > 0 ? maxy : miny, pz = c > 0 ? maxz : minz;
      if (a * px + b * py + c * pz + d < 0) return false;
    }
    return true;
  }
  function addNode(x0, z0, size, lod) {
    if (nodeCount >= MAX_NODES) return;
    const o = nodeCount * 4;
    instData[o] = x0; instData[o + 1] = z0; instData[o + 2] = size; instData[o + 3] = lod;
    nodeCount++;
  }
  function selectNode(x0, z0, size, lod) {
    if (!sphereHit(x0, z0, size, ranges[lod])) return false;
    if (!sphereHit(x0, z0, size, MAX_DIST) || !inFrustum(x0, z0, size)) return true;
    if (lod === 0 || !sphereHit(x0, z0, size, ranges[lod - 1])) { addNode(x0, z0, size, lod); return true; }
    const h = size * 0.5;
    for (let i = 0; i < 4; i++) {
      const nx = x0 + (i & 1) * h, nz = z0 + (i >> 1) * h;
      if (!selectNode(nx, nz, h, lod - 1)) {
        if (sphereHit(nx, nz, h, MAX_DIST) && inFrustum(nx, nz, h)) addNode(nx, nz, h, lod - 1);
      }
    }
    return true;
  }
  function selectAll() {
    nodeCount = 0;
    ccx = cam.x; ccy = cam.y; ccz = cam.z;
    // side planes from the camera-relative view-projection (rows 3±0, 3±1)
    const m = viewProj;
    for (let i = 0; i < 4; i++) {
      const r = i >> 1, s = (i & 1) ? -1 : 1;
      planes[i * 4] = m[3] + s * m[r];
      planes[i * 4 + 1] = m[7] + s * m[4 + r];
      planes[i * 4 + 2] = m[11] + s * m[8 + r];
      planes[i * 4 + 3] = m[15] + s * m[12 + r];
    }
    const top = LODS - 1;
    const ts = LEAF * Math.pow(2, top);
    const x0 = Math.floor((ccx - MAX_DIST) / ts), x1 = Math.floor((ccx + MAX_DIST) / ts);
    const z0 = Math.floor((ccz - MAX_DIST) / ts), z1 = Math.floor((ccz + MAX_DIST) / ts);
    for (let zi = z0; zi <= z1; zi++) {
      for (let xi = x0; xi <= x1; xi++) selectNode(xi * ts, zi * ts, ts, top);
    }
  }

  // --------------------------------------------------------------------------------------
  // Per-frame uniforms
  // --------------------------------------------------------------------------------------
  let simTime = Number(qs.get('t')) || 0;
  let frameIndex = 0;

  function writeFrame(time) {
    const aspect = W / H;
    const tanY = Math.tan(cam.fovY * 0.5), tanX = tanY * aspect;
    const near = 0.05;
    proj.fill(0);
    proj[0] = 1 / tanX; proj[5] = 1 / tanY; proj[11] = -1; proj[14] = near;
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const fx = cp * sy, fy = sp, fz = -cp * cy;            // forward
    const rx = cy, ry = 0, rz = sy;                          // right
    const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx; // up = right x fwd
    view.fill(0);
    view[0] = rx; view[4] = ry; view[8] = rz;
    view[1] = ux; view[5] = uy; view[9] = uz;
    view[2] = -fx; view[6] = -fy; view[10] = -fz;
    view[15] = 1;
    mat4Mul(viewProj, proj, view);
    const f = frameF;
    f.set(viewProj, 0);
    f[16] = cam.x; f[17] = cam.y; f[18] = cam.z; f[19] = time;
    f[20] = rx * tanX; f[21] = ry * tanX; f[22] = rz * tanX; f[23] = 0;
    f[24] = ux * tanY; f[25] = uy * tanY; f[26] = uz * tanY; f[27] = 0;
    f[28] = fx; f[29] = fy; f[30] = fz; f[31] = 0;
    let se = P.sunElev * D2R, sa = P.sunAzim * D2R, sunW = 14.0;
    const nk = nightK();
    if (P.sunElev < -4) { se = 32 * D2R; sa += 2.6; sunW = 14.0 * 0.013 * Math.min(1, (-4 - P.sunElev) / 3); }   // the moon
    f[32] = Math.sin(sa) * Math.cos(se); f[33] = Math.sin(se); f[34] = -Math.cos(sa) * Math.cos(se); f[35] = sunW;
    f[128] = nk;
    f[36] = W; f[37] = H; f[38] = 1 / W; f[39] = 1 / H;
    for (let c = 0; c < C; c++) { f[40 + c] = CASC_L[c]; f[48 + c] = 1 / CASC_L[c]; }
    f[56] = Math.cos(P.windDir * D2R); f[57] = Math.sin(P.windDir * D2R); f[58] = P.windSpeed;
    f[60] = P.cloudScale; f[61] = P.cloudStretch; f[62] = P.cloudBillow; f[63] = P.cloudWarp;
    f[64] = R0; f[65] = GRID; f[66] = FOAM_LEVEL_SIZE[0]; f[67] = FOAM_LEVEL_SIZE[1];
    f[68] = P.exposure * (1 + 3.5 * nk); f[69] = P.bloom; f[70] = frameIndex; f[71] = DBG;
    f[72] = P.haze; f[73] = Math.max(cam.y, 10) * 0.001; f[74] = P.veil; f[75] = 0.9;
    // deep water body scatter colour (greenish coastal water), unresolved slope variance
    f[76] = 0.016 * P.turbidity; f[77] = 0.080 * P.turbidity; f[78] = 0.096 * P.turbidity; f[79] = 0.0024;
    f[80] = 0.035; f[81] = 0.120; f[82] = 0.085; f[83] = 2.6;
    f[84] = 0.36 + 0.12 * P.foam; f[85] = 2.5; f[86] = 1.0; f[87] = 1.0;
    f[88] = (5.802e-3 + 4.40e-3 * P.haze) * 1e-3;
    f[89] = (13.558e-3 + 4.40e-3 * P.haze) * 1e-3;
    f[90] = (33.1e-3 + 4.40e-3 * P.haze) * 1e-3;
    f[91] = 1.1e-4;
    f[92] = P.cloudAlt; f[93] = P.clouds; f[94] = 2.2; f[95] = time;
    f[96] = P.vol; f[97] = P.volBase; f[98] = P.volTop; f[99] = P.volExt;
    f[100] = P.volSteps; f[101] = P.volErode; f[102] = P.volAmb; f[103] = P.volSun;
    f[104] = boltF[0]; f[105] = boltF[1]; f[106] = boltF[2]; f[107] = boltF[3];
    f[108] = wakeCx; f[109] = wakeCz; f[110] = WAKE_SIZE; f[111] = ship ? 1 : 0;
    f[112] = P.wake; f[113] = P.wakeSlick; f[114] = P.wakeAer; f[115] = 1;
    f[116] = P.storm || 0; f[117] = P.rain || 0; f[118] = P.visibility || 20000; f[119] = time;
    const sa2 = shipAxes();
    f[120] = S.x; f[121] = S.z; f[122] = sa2.fx; f[123] = sa2.fz;
    f[124] = ship ? shipLen() * 0.5 : 0; f[125] = ship ? shipBeam() * 0.5 : 0; f[126] = S.heave; f[127] = ship ? Math.abs(P.shipSpeed) : 0;
    device.queue.writeBuffer(frameUBO, 0, f);
  }

  // --------------------------------------------------------------------------------------
  // UI
  // --------------------------------------------------------------------------------------
  const panel = document.getElementById('panel');
  function togglePanel() { panel.classList.toggle('hidden'); }
  const SLIDERS = [
    ['windSpeed', 'Wind speed (m/s)', 2, 20, 0.1, 'spec'],
    ['windDir', 'Wind direction (deg)', 0, 360, 1, 'spec'],
    ['fetchKm', 'Fetch (km)', 5, 800, 1, 'spec'],
    ['swellHs', 'Swell height (m)', 0, 4, 0.05, 'spec'],
    ['swellLength', 'Swell wavelength (m)', 30, 300, 1, 'spec'],
    ['swellDir', 'Swell direction (deg)', 0, 360, 1, 'spec'],
    ['choppy', 'Choppiness', 0, 1.6, 0.01, 'spec'],
    ['turbidity', 'Water turbidity', 0.2, 3, 0.01, ''],
    ['foam', 'Foam', 0, 3, 0.01, ''],
    ['sunElev', 'Sun elevation (deg)', -2, 60, 0.1, ''],
    ['sunAzim', 'Sun azimuth (deg)', -180, 180, 0.5, ''],
    ['haze', 'Haze', 0.5, 15, 0.1, 'lut'],
    ['clouds', 'Low clouds', 0, 1, 0.01, ''],
    ['veil', 'Cloud deck', 0, 1, 0.01, ''],
    ['exposure', 'Exposure', 0.1, 4, 0.01, ''],
    ['bloom', 'Bloom', 0, 0.3, 0.001, ''],
  ];
  for (const [key, label, min, max, step, kind] of SLIDERS) {
    const row = document.createElement('label');
    const name = document.createElement('span'); name.textContent = label;
    const val = document.createElement('output'); val.textContent = String(P[key]);
    const inp = document.createElement('input');
    Object.assign(inp, { type: 'range', min, max, step, value: P[key] });
    inp.addEventListener('input', () => {
      P[key] = Number(inp.value); val.textContent = inp.value;
      if (kind === 'spec') needSpectrum = true;
      if (kind === 'lut') needLUT = true;
      envFull = 2;
    });
    row.append(name, inp, val);
    panel.appendChild(row);
  }
  if (qs.get('dev') === '1') document.getElementById('hud').style.display = 'block'; else panel.classList.add('hidden');
  if (qs.get('ui') === '0') { document.getElementById('hud').style.display = 'none'; panel.classList.add('hidden'); }
  if (qs.get('bar') === '1') { document.getElementById('bar').style.display = 'flex'; document.getElementById('mark').style.display = 'block'; }
  for (const k of Object.keys(P)) if (qs.has(k)) P[k] = Number(qs.get(k));

  const hudFps = document.getElementById('fps');
  let loadingEl = document.getElementById('loading');
  let goodRuns = 0;

  // --------------------------------------------------------------------------------------
  // Frame
  // --------------------------------------------------------------------------------------
  const submitList = [null];
  const shotName = qs.get('shot');
  const shotFrames = Number(qs.get('frames')) || 240;
  const shotSeq = Number(qs.get('seq')) || 1;
  let shotIdx = 0;
  const fixedDt = shotName ? 1 / 60 : 0;
  let last = performance.now();
  let fpsAcc = 0, fpsN = 0, fpsT = 0;
  let shooting = false;

  function encodeSim(cp) {
    cp.setPipeline(evolvePipe);
    cp.setBindGroup(0, bgEvolve);
    cp.dispatchWorkgroups(N / 16, N / 16, C);
    cp.setPipeline(rowsPipe);
    cp.setBindGroup(0, bgRows);
    cp.dispatchWorkgroups(N, 1, C);
    cp.setPipeline(colsPipe);
    cp.setBindGroup(0, bgCols);
    cp.dispatchWorkgroups(N, 1, C);
    cp.setPipeline(simMipPipe);
    for (let m = 1; m < SIM_MIP_COUNT; m++) {
      const s = N >> m;
      cp.setBindGroup(0, bgSimMips[m - 1]);
      cp.dispatchWorkgroups(Math.ceil(s / 8), Math.ceil(s / 8), C);
    }
    // foam clipmaps
    foamCur = 1 - foamCur;
    cp.setPipeline(foamUpdPipe);
    cp.setBindGroup(0, bgFoamUpd[foamCur]);
    cp.dispatchWorkgroups(FOAM_RES / 8, FOAM_RES / 8, 2);
    cp.setPipeline(arr16MipPipe);
    const fm = bgFoamMips[foamCur];
    for (let m = 1; m < FOAMW_MIPS; m++) {
      const s = Math.max(1, FOAM_RES >> m);
      cp.setBindGroup(0, fm[m - 1]);
      cp.dispatchWorkgroups(Math.ceil(s / 8), Math.ceil(s / 8), 2);
    }
    // ship wake (same ping-pong parity as the foam)
    if (qs.get("nowave") !== "1") { cp.setPipeline(wakeWavePipe);
    cp.setBindGroup(0, bgWakeWave);
    cp.dispatchWorkgroups(WAKEH_RES / 8, WAKEH_RES / 8); }
    cp.setPipeline(wakeTrailPipe);
    cp.setBindGroup(0, bgWakeTrail[foamCur]);
    cp.dispatchWorkgroups(TRAIL_RES / 8, TRAIL_RES / 8);
  }

  function writeWakeUniforms(dt) {
    const a = shipAxes(), hl = shipLen() * 0.5, hb = shipBeam() * 0.5;
    wakeSrc.update(rigTime, { x: S.x, z: S.z, fx: a.fx, fz: a.fz }, hl, P.shipSpeed);
    device.queue.writeBuffer(wakeSrcBuf, 0, wakeSrc.buf, 0, Math.max(1, wakeSrc.count) * 4);
    // window follows the ship, most of it behind the stern; snapped to the 2 m wave grid
    const tsH = WAKE_SIZE / WAKEH_RES, tsT = WAKE_SIZE / TRAIL_RES;
    const dir = P.shipSpeed < -0.2 ? -1 : 1;
    const hx = Math.floor((S.x - a.fx * dir * WAKE_SIZE * 0.24) / tsH), hz = Math.floor((S.z - a.fz * dir * WAKE_SIZE * 0.24) / tsH);
    const tx = Math.round(hx * tsH / tsT), tz = Math.round(hz * tsH / tsT);
    if (!wakeSnapT) wakeSnapT = [tx + 100000, tz + 100000];
    wakeCx = hx * tsH; wakeCz = hz * tsH;
    wakeUF[0] = wakeCx; wakeUF[1] = wakeCz; wakeUF[2] = tsH; wakeUF[3] = tsT;
    wakeUI[4] = hx; wakeUI[5] = hz; wakeUI[6] = wakeSrc.count; wakeUI[7] = 0;
    wakeUI[8] = tx; wakeUI[9] = tz; wakeUI[10] = wakeSnapT[0]; wakeUI[11] = wakeSnapT[1];
    wakeSnapT = [tx, tz];
    wakeUF[12] = S.x; wakeUF[13] = S.z; wakeUF[14] = a.fx; wakeUF[15] = a.fz;
    wakeUF[16] = hl; wakeUF[17] = hb; wakeUF[18] = P.shipSpeed; wakeUF[19] = rigTime;
    wakeUF[20] = 600 * P.wakeWaves; wakeUF[21] = 4.0; wakeUF[22] = dt; wakeUF[23] = P.throttle || 0;
    wakeUF[24] = P.wake; wakeUF[25] = P.wakeDecay; wakeUF[26] = P.wakeFreshDecay; wakeUF[27] = 0.55;
    device.queue.writeBuffer(wakeUBO, 0, wakeUArr);
  }

  function writeFoamUniforms(dt) {
    for (let l = 0; l < 2; l++) {
      const ts = FOAM_LEVEL_SIZE[l] / FOAM_RES;
      const cx = Math.floor(cam.x / ts), cz = Math.floor(cam.z / ts);
      foamUI[l * 4] = cx; foamUI[l * 4 + 1] = cz;
      // first frame: pretend the previous window was far away so everything is reset
      foamUI[l * 4 + 2] = foamFirst ? cx + 100000 : foamSnap[l * 2];
      foamUI[l * 4 + 3] = foamFirst ? cz + 100000 : foamSnap[l * 2 + 1];
      foamSnap[l * 2] = cx; foamSnap[l * 2 + 1] = cz;
      foamUF[8 + l] = ts;
    }
    foamFirst = false;
    foamUF[10] = dt; foamUF[11] = 0.22;          // decay 1/s
    foamUF[12] = 0.52 + 0.16 * P.foam; foamUF[13] = 2.0; foamUF[14] = 1.0; foamUF[15] = 0;
    for (let c = 0; c < C; c++) { foamUF[16 + c] = CASC_L[c]; foamUF[24 + c] = 1 / CASC_L[c]; }
    const drift = 0.03 * P.windSpeed;
    foamUF[32] = Math.cos(P.windDir * D2R) * drift; foamUF[33] = Math.sin(P.windDir * D2R) * drift;
    const sa = shipAxes();
    foamUF[36] = S.x; foamUF[37] = S.z; foamUF[38] = sa.fx; foamUF[39] = sa.fz;
    foamUF[40] = shipLen() * 0.5; foamUF[41] = shipBeam() * 0.5; foamUF[42] = P.shipSpeed; foamUF[43] = 0;   // ship foam now comes from the wake trail
    device.queue.writeBuffer(foamUBO, 0, foamUArr);
  }

  let capturing = false, liveFps = 0;
  function frame(now) {
    if (shooting || capturing) return;  // paused while a screenshot is read back / capture drives frames
    requestAnimationFrame(frame);
    if (loadingEl && fpsN > 3) { const el = loadingEl; el.classList.add('gone'); setTimeout(() => el.remove(), 900); loadingEl = null; }
    resize();
    let dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    fpsAcc += dt; fpsN++; fpsT += dt;
    if (fpsT > 0.5) {
      const fps = fpsN / fpsAcc; liveFps = fps;
      hudFps.textContent = `${fps.toFixed(0)} fps  ${(1000 / fps).toFixed(2)} ms` +
        (hasTS ? `  |  GPU ${gpuMs.toFixed(2)} ms` : '') + `  |  ${nodeCount} nodes  ${W}x${H}`;
      fpsAcc = 0; fpsN = 0; fpsT = 0;
      // dynamic resolution: drop pixels quickly when frames run long, win them back slowly
      if (autoScale && frameIndex > 120) {
        if (fps < 50 && renderScale > 0.55) { renderScale = Math.max(0.55, Math.round((renderScale - 0.1) * 20) / 20); goodRuns = 0; }
        else if (fps > 58.5 && renderScale < 1 && ++goodRuns >= 6) { renderScale = Math.min(1, renderScale + 0.05); goodRuns = 0; }
      }
    }
    if (fixedDt) dt = fixedDt;
    renderStep(dt);
  }

  let rigTime = Number(qs.get('rt')) || 0;
  let flashT = -1;          // time of the lightning strike (s, rig time), < 0 = none
  function renderStep(dt) {
    rigTime += dt;
    if (window.SIMHOOK) window.SIMHOOK(rigTime, dt);
    updateShip(dt);
    {
      const a = shipAxes(), hsW = 0.0214 * P.windSpeed * P.windSpeed;
      sprayN = spray.update(dt, { x: S.x, z: S.z, fx: a.fx, fz: a.fz, px: a.px, pz: a.pz, hl: shipLen() * 0.5, hb: shipBeam() * 0.5,
        heave: S.heave, vh: S.vh, vp: S.vp, speed: Math.abs(P.shipSpeed), hs: Math.hypot(hsW, P.swellHs || 0),
        wx: Math.cos(P.windDir * D2R), wz: Math.sin(P.windDir * D2R), wind: P.windSpeed * (P.gust || 1), cx: cam.x, cz: cam.z });
      sprayN = Math.min(sprayN, spray.max - 12);
      const nk = nightK();
      if ((nk > 0.02 || (P.storm || 0) > 0.5) && ship.bounds) {
        // navigation lights: masthead and stern (white), port red, starboard green, each with its arc of visibility
        const b = ship.bounds, R = shipRot, hgt = b.max[1] - b.min[1];
        const wp = (x, y, z) => [R[0] * x + R[4] * y + R[8] * z + S.x, R[1] * x + R[5] * y + R[9] * z + S.heave, R[2] * x + R[6] * y + R[10] * z + S.z];
        const zStb = (R[8] * a.px + R[10] * a.pz) > 0 ? 1 : -1;     // which model side is starboard
        const lights = [
          [wp(b.max[0] * 0.62, b.min[1] + hgt * 0.97, 0), 0, 'ahead'],
          [wp(b.max[0] * 0.72, b.min[1] + hgt * 0.55, -zStb * b.max[2] * 0.95), 1, 'port'],
          [wp(b.max[0] * 0.72, b.min[1] + hgt * 0.55, zStb * b.max[2] * 0.95), 2, 'stbd'],
          [wp(b.min[0] * 0.98, b.min[1] + hgt * 0.32, 0), 0, 'astern'],
          [wp(b.max[0] * 0.15, b.min[1] + hgt * 0.62, 0), 3, 'all'],
        ];
        const I = Math.max(nk, (P.storm || 0) * 0.5);
        for (const [p, ci, arc] of lights) {
          const dx = cam.x - p[0], dz = cam.z - p[2], dl = Math.hypot(dx, dz) || 1;
          const ca = (dx * a.fx + dz * a.fz) / dl, side = (dx * a.px + dz * a.pz) / dl;
          const vis = arc === 'all' || (arc === 'ahead' && ca > -0.38) || (arc === 'astern' && ca <= -0.38)
            || (arc === 'port' && ca > -0.38 && side < 0.05) || (arc === 'stbd' && ca > -0.38 && side > -0.05);
          if (!vis) continue;
          const sz = 0.6 + dl * 0.004, d = spray.data;
          let q = sprayN * 8;
          d[q] = p[0]; d[q + 1] = p[1]; d[q + 2] = p[2]; d[q + 3] = sz; d[q + 4] = I * (ci === 3 ? 0.5 : 1); d[q + 5] = 10 + ci; d[q + 6] = 0; d[q + 7] = 0;
          sprayN++; q += 8;
          d[q] = p[0]; d[q + 1] = -p[1]; d[q + 2] = p[2]; d[q + 3] = sz * 2.5; d[q + 4] = I * (ci === 3 ? 0.4 : 0.7); d[q + 5] = 20 + ci; d[q + 6] = 0; d[q + 7] = 0;
          sprayN++;
        }
      }
      if (sprayN) device.queue.writeBuffer(sprayBuf, 0, spray.data, 0, sprayN * 8);
    }
    device.queue.writeBuffer(lifePtsUBO, 0, life.update(rigTime, dt, { x: S.x, z: S.z, heading: P.shipHeading * D2R, speed: P.shipSpeed }, lifeBounds));
    if (freeCam) updateCamera(dt); else updateOrbitCamera(dt, rigTime);
    simTime += dt;
    if (simTime > LOOP) simTime -= LOOP;
    frameIndex++;

    writeFrame(simTime);
    writeSimStatic();
    simF[52] = simTime; simF[53] = dt;
    device.queue.writeBuffer(simUBO, 0, simF);
    writeFoamUniforms(dt);
    writeWakeUniforms(dt);
    writeShipPoints();
    const fl = lightning(rigTime);
    device.queue.writeBuffer(frameUBO, 104 * 4, boltF);
    writeMeshUniforms(fl.shipLight, fl.pos);
    selectAll();
    if (nodeCount) device.queue.writeBuffer(instBuf, 0, instData, 0, nodeCount * 4);

    const enc = device.createCommandEncoder();
    const cp = enc.beginComputePass(computeDesc);
    if (needSpectrum && (rigTime - lastSpecT > 0.25 || rigTime < lastSpecT)) {
      lastSpecT = rigTime;
      cp.setPipeline(initPipe);
      cp.setBindGroup(0, bgInit);
      cp.dispatchWorkgroups(N / 16, N / 16, C);
      needSpectrum = false;
    }
    if (needLUT) {
      atmoF[0] = P.haze;
      device.queue.writeBuffer(atmoUBO, 0, atmoF);
      cp.setPipeline(transPipe);
      cp.setBindGroup(0, bgTrans);
      cp.dispatchWorkgroups(256 / 8, 64 / 8);
      cp.setPipeline(msPipe);
      cp.setBindGroup(0, bgMS);
      cp.dispatchWorkgroups(32 / 8, 32 / 8);
      needLUT = false;
    }
    encodeSim(cp);
    cp.setPipeline(probePipe);
    cp.setBindGroup(0, bgProbe);
    cp.dispatchWorkgroups(1);
    cp.setPipeline(shipProbePipe);
    cp.setBindGroup(0, bgShipProbe);
    cp.dispatchWorkgroups(1);
    cp.setPipeline(lifeProbePipe);
    cp.setBindGroup(0, bgLifeProbe);
    cp.dispatchWorkgroups(1);
    cp.setPipeline(skyViewPipe);
    cp.setBindGroup(0, bgSkyView);
    cp.dispatchWorkgroups(Math.ceil(SKY_W / 8), Math.ceil(SKY_H / 8));
    cp.setPipeline(sunVisPipe);
    cp.setBindGroup(0, bgSunVis);
    cp.dispatchWorkgroups(1);
    cp.setPipeline(envPipe);
    cp.setBindGroup(0, bgEnv);
    // one cube face per frame (all six on start-up / after parameter changes)
    cp.dispatchWorkgroups(ENV_SIZE / 8, ENV_SIZE / 8, envFull > 0 ? 6 : 1);
    if (envFull > 0) envFull--;
    cp.setPipeline(cubeMipPipe);
    for (let m = 1; m < ENV_MIPS; m++) {
      const s = Math.max(1, ENV_SIZE >> m);
      cp.setBindGroup(0, bgCubeMips[m - 1]);
      cp.dispatchWorkgroups(Math.ceil(s / 8), Math.ceil(s / 8), 6);
    }
    cp.end();

    {
      const sp = enc.beginRenderPass(shadowPass);
      sp.setPipeline(shadowPipe);
      sp.setBindGroup(0, ship.bgs);
      sp.setVertexBuffer(0, ship.vb);
      sp.setIndexBuffer(ship.ib, 'uint32');
      sp.drawIndexed(ship.count);
      sp.end();
    }
    const rp = enc.beginRenderPass(mainPass);
    rp.setPipeline(meshPipe);
    for (const m of [ship, ...cliffs, ...lifeDraw]) {
      rp.setBindGroup(0, m.bgm);
      rp.setVertexBuffer(0, m.vb);
      rp.setIndexBuffer(m.ib, 'uint32');
      rp.drawIndexed(m.count);
    }
    if (trees.count) {
      rp.setPipeline(treePipe);
      rp.setBindGroup(0, trees.bg);
      rp.setVertexBuffer(0, trees.buf);
      rp.draw(6, trees.count);
    }
    if (nodeCount) {
      rp.setPipeline(oceanPipe);
      rp.setBindGroup(0, bgOcean[foamCur]);
      rp.setVertexBuffer(0, instBuf);
      rp.setIndexBuffer(idxBuf, 'uint16');
      rp.drawIndexed(GRID * GRID * 6, nodeCount);
    }
    rp.setPipeline(skyPipe);
    rp.setBindGroup(0, bgSky);
    rp.draw(3);
    if (sprayN) {
      rp.setPipeline(sprayPipe);
      rp.setBindGroup(0, sprayBG);
      rp.setVertexBuffer(0, sprayBuf);
      rp.draw(6, sprayN);
    }
    drawLightning(rp, fl);
    rp.end();

    for (let m = 0; m < BLOOM_LEVELS; m++) {
      const p = enc.beginRenderPass(downPasses[m]);
      p.setPipeline(downPipe);
      p.setBindGroup(0, downBGs[m]);
      p.draw(3);
      p.end();
    }
    for (let i = 0; i < upPasses.length; i++) {
      const p = enc.beginRenderPass(upPasses[i]);
      p.setPipeline(upPipe);
      p.setBindGroup(0, upBGs[i]);
      p.draw(3);
      p.end();
    }

    const nkC = nightK();   // eyes adapt at night: brighter exposure, colour drains to cool blue-grey
    compData[0] = P.exposure * (1 + 3.5 * nkC); compData[1] = P.bloom; compData[2] = frameIndex % 64; compData[3] = P.vignette;
    compData[4] = P.sat * (1 - 0.5 * nkC); compData[5] = P.contrast; compData[6] = P.warmth - 0.35 * nkC; compData[7] = P.rain || 0;
    compData[8] = P.grain; compData[9] = fl.flash; compData[10] = P.lift; compData[11] = rigTime % 1000;
    device.queue.writeBuffer(compUBO, 0, compData);
    const swapTex = ctx.getCurrentTexture();
    compPass.colorAttachments[0].view = swapTex.createView();
    const pc = enc.beginRenderPass(compPass);
    pc.setPipeline(compPipe);
    pc.setBindGroup(0, bgComp);
    pc.draw(3);
    pc.end();

    let doProbe = false;
    if (!probePending && ((frameIndex & 7) === 0 || capturing)) {
      enc.copyBufferToBuffer(probeOut, 0, probeRead, 0, 16);
      doProbe = true;
    }
    let doShip = false;
    if (!S.pending) { enc.copyBufferToBuffer(shipProbeOut, 0, shipProbeRead, 0, 64); doShip = true; }
    let doLife = false;
    if (!lifePending) { enc.copyBufferToBuffer(lifeProbeOut, 0, lifeProbeRead, 0, PROBE_N * 4); doLife = true; }
    let doTs = false;
    if (hasTS && !tsPending && (frameIndex & 7) === 0) {
      enc.resolveQuerySet(tsQuery, 0, 2, tsResolve, 0);
      enc.copyBufferToBuffer(tsResolve, 0, tsRead, 0, 16);
      doTs = true;
    }
    let readBuf = null;
    if (shotName && shotIdx < shotSeq && frameIndex >= shotFrames + shotIdx) {
      shooting = true;
      const bpr = Math.ceil(W * 4 / 256) * 256;
      readBuf = device.createBuffer({ size: bpr * H, usage: GU.MAP_READ | GU.COPY_DST });
      enc.copyTextureToBuffer({ texture: swapTex }, { buffer: readBuf, bytesPerRow: bpr }, [W, H]);
      saveShot(readBuf, bpr);
    }
    let photoBuf = null;
    if (photoReq) {
      photoReq = false;
      const bpr = Math.ceil(W * 4 / 256) * 256;
      photoBuf = device.createBuffer({ size: bpr * H, usage: GU.MAP_READ | GU.COPY_DST });
      enc.copyTextureToBuffer({ texture: swapTex }, { buffer: photoBuf, bytesPerRow: bpr }, [W, H]);
    }
    submitList[0] = enc.finish();
    device.queue.submit(submitList);
    const waits = [];
    if (doProbe) { probePending = true; waits.push(probeRead.mapAsync(GPUMapMode.READ).then(onProbe, onProbeFail)); }
    if (doShip) {
      S.pending = true;
      waits.push(shipProbeRead.mapAsync(GPUMapMode.READ).then(() => {
        S.h = Array.from(new Float32Array(shipProbeRead.getMappedRange(0, 64)));
        shipProbeRead.unmap(); S.pending = false;
      }, () => { S.pending = false; }));
    }
    if (doLife) {
      lifePending = true;
      waits.push(lifeProbeRead.mapAsync(GPUMapMode.READ).then(() => {
        life.setHeights(new Float32Array(lifeProbeRead.getMappedRange(0, PROBE_N * 4)));
        lifeProbeRead.unmap(); lifePending = false;
      }, () => { lifePending = false; }));
    }
    if (doTs) { tsPending = true; tsRead.mapAsync(GPUMapMode.READ).then(onTsMapped, onTsFail); }
    if (readBuf) saveShot(readBuf, Math.ceil(W * 4 / 256) * 256, true);
    if (photoBuf) downloadPhoto(photoBuf, Math.ceil(W * 4 / 256) * 256);
    return Promise.all(waits);
  }

  // ---- deterministic capture API (used by tools/render.py) ----
  window.CAP = {
    // pre-roll the simulation (foam, buoyancy) without moving the rig clock
    async warm(seconds, fps) {
      capturing = true; resize();
      if (loadingEl) { loadingEl.remove(); loadingEl = null; }
      const dt = 1 / fps, n = Math.round(seconds * fps), t0 = rigTime;
      for (let i = 0; i < n; i++) { await renderStep(dt); rigTime = t0; }
      await device.queue.onSubmittedWorkDone();
      return true;
    },
    async frame(t, fps) {
      capturing = true; resize();
      rigTime = t - 1 / fps;
      await renderStep(1 / fps);
      await device.queue.onSubmittedWorkDone();
      return true;
    },
    set(p) { for (const k in p) P[k] = p[k]; needSpectrum = true; needLUT = true; envFull = 2; },
    state() { return { ship: { ...S, h: null }, cam: { ...cam }, waterH }; },
  };
  const SPEC_KEYS = new Set(['windSpeed', 'windDir', 'fetchKm', 'swellHs', 'swellLength', 'swellDir', 'swellSpread', 'choppy']);
  window.SIM = { wakeSrc: () => wakeSrc,
    P, orbit,
    set(k, v) { if (P[k] === v) return; P[k] = v; if (SPEC_KEYS.has(k)) needSpectrum = true; if (k === 'haze') needLUT = true; envFull = 2; },
    strike(delay = 0.03, at = null) { P.strikeT = rigTime + delay; strikeAt = at; },
    time: () => rigTime,
    ship: () => S,
    landH: landHeight,
    setCam: (m) => setCamMode(m),
    photo: () => { photoReq = true; },
    sprayN: () => sprayN,
    camMode: () => orbit.mode,
    life: () => life,
    fps: () => liveFps,
    capturing: () => capturing,
  };
  import('./sim-ui.js').then((m) => { m.initSimUI(window.SIM, qs); window.READY = true; })
    .catch((e) => { log('sim-ui failed: ' + (e && e.stack || e)); window.READY = true; });

  // photo mode: save the current frame as a PNG download
  let photoReq = false;
  async function downloadPhoto(buf, bpr) {
    await buf.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(buf.getMappedRange()), img = new ImageData(W, H), bgra = swapFormat === 'bgra8unorm';
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const s = y * bpr + x * 4, d = (y * W + x) * 4;
      img.data[d] = src[s + (bgra ? 2 : 0)]; img.data[d + 1] = src[s + 1]; img.data[d + 2] = src[s + (bgra ? 0 : 2)]; img.data[d + 3] = 255;
    }
    buf.unmap(); buf.destroy();
    const oc = new OffscreenCanvas(W, H);
    oc.getContext('2d').putImageData(img, 0, 0);
    const url = URL.createObjectURL(await oc.convertToBlob({ type: 'image/png' }));
    const a = document.createElement('a'); a.href = url; a.download = `storm-passage-${Date.now()}.png`; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }
  async function saveShot(buf, bpr, go) {
    if (!go) return;
    await buf.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(buf.getMappedRange());
    const img = new ImageData(W, H);
    const bgra = swapFormat === 'bgra8unorm';
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const s = y * bpr + x * 4, d = (y * W + x) * 4;
        img.data[d] = src[s + (bgra ? 2 : 0)];
        img.data[d + 1] = src[s + 1];
        img.data[d + 2] = src[s + (bgra ? 0 : 2)];
        img.data[d + 3] = 255;
      }
    }
    buf.unmap();
    const oc = new OffscreenCanvas(W, H);
    oc.getContext('2d').putImageData(img, 0, 0);
    const blob = await oc.convertToBlob({ type: 'image/png' });
    const nm = shotSeq > 1 ? shotName.replace('.png', `_${shotIdx}.png`) : shotName;
    await fetch('/__shot?name=' + encodeURIComponent(nm), { method: 'POST', body: blob });
    log('shot saved ' + nm + ' gpu ' + gpuMs.toFixed(2) + 'ms nodes ' + nodeCount);
    shotIdx++;
    shooting = false;
    if (shotIdx < shotSeq) { requestAnimationFrame(frame); return; }
    if (shotSeq > 1) await fetch('/__shot?name=' + encodeURIComponent(shotName), { method: 'POST', body: blob });
    document.title = 'SHOT DONE';
    if (qs.get('keep') === '1') requestAnimationFrame(frame);
  }

  resize();
  addEventListener('resize', resize);
  requestAnimationFrame(frame);
}

main().catch((e) => { log('init failed: ' + (e && e.stack || e)); });
