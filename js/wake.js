// Ship wake.
// 1) Kelvin waves: linear deep-water theory. The moving hull is a pressure patch; its waves are
//    the sum of the impulse responses (Cauchy-Poisson rings) of every past position along the
//    ship's real path, evaluated with stationary phase. Deep-water dispersion gives the ~19.5 deg
//    Kelvin V, transverse waves and curved wakes in turns. Computed every frame on a 512^2 grid
//    (2 m) in a window that follows the ship: r = height, g/b = slope x/z.
// 2) Trail: a persistent 1024^2 (1 m) world-locked window: r = aerated turbulent trail (minutes),
//    g = fresh white water (seconds). Injected by the propeller wash, hull sides, breaking bow wave
//    and steep wake crests; it slowly spreads and fades.

export const WAKE_SIZE = 1024;      // window size (m)
export const WAKEH_RES = 512;       // wave grid (2 m)
export const TRAIL_RES = 1024;      // trail grid (1 m)
export const WAKE_SRC = 512;        // max wave sources (bow + stern per emission)
export const WAKE_DT = 0.35;        // s between emissions
export const WAKE_AGE = 80;         // s of history

// Path history -> source list. Call every frame with sim time.
export function makeWakeSources() {
  const buf = new Float32Array(WAKE_SRC * 4);
  const ring = [];      // { x, z, t, s }
  let lastT = -1e9;
  return {
    buf,
    count: 0,
    reset() { ring.length = 0; lastT = -1e9; },
    update(t, ship, hl, speed) {
      if (t < lastT) { ring.length = 0; lastT = -1e9; }
      if (t - lastT >= WAKE_DT) {
        lastT = t;
        const s = Math.min(1.3, (speed / 8) ** 2) * WAKE_DT;   // wave-making grows ~ speed^2 (none at rest)
        ring.push({ x: ship.x + ship.fx * hl * 0.78, z: ship.z + ship.fz * hl * 0.78, t, s });
        ring.push({ x: ship.x - ship.fx * hl * 0.70, z: ship.z - ship.fz * hl * 0.70, t, s: s * 0.65 });
        while (ring.length > WAKE_SRC || (ring.length && t - ring[0].t > WAKE_AGE)) ring.shift();
      }
      this.count = ring.length;
      for (let i = 0; i < ring.length; i++) {
        const r = ring[i];
        buf[i * 4] = r.x; buf[i * 4 + 1] = r.z; buf[i * 4 + 2] = r.t; buf[i * 4 + 3] = r.s;
      }
    },
  };
}

const WAKE_COMMON = /* wgsl */ `
fn wrapIdx(i: i32, lo: i32, res: i32) -> i32 { return lo + (((i - lo) % res) + res) % res; }
`;

export const WAKE_WAVES = WAKE_COMMON + /* wgsl */ `
const RES: i32 = ${WAKEH_RES};
struct WakeU {
  win: vec4f,       // window centre x, z (snapped), texel size wave grid, texel size trail grid
  snapH: vec4i,     // wave grid centre texel x, z, source count, -
  snapT: vec4i,     // trail grid centre texel now (x, z), previous (x, z)
  ship: vec4f,      // x, z, forward x, forward z
  ship2: vec4f,     // half length, half beam, speed (signed), time now
  p0: vec4f,        // wave gain, source radius a (m), dt, throttle (signed)
  p1: vec4f,        // trail gain, trail decay, fresh decay, bow wave height
};
@group(0) @binding(0) var<uniform> U: WakeU;
@group(0) @binding(1) var<storage, read> src: array<vec4f>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;

const G: f32 = 9.81;
const PI: f32 = 3.14159265;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let s = vec2i(id.xy);
  let lo = U.snapH.xy - vec2i(RES / 2);
  let g = vec2i(wrapIdx(s.x, lo.x, RES), wrapIdx(s.y, lo.y, RES));
  let p = (vec2f(g) + 0.5) * U.win.z;
  let a = U.p0.y;
  var h = 0.0;
  var grad = vec2f(0.0);
  let n = U.snapH.z;
  for (var i = 0; i < n; i++) {
    let q = src[i];
    let tau = U.ship2.w - q.z;
    if (tau < 0.05) { continue; }
    let d = p - q.xy;
    let r = max(length(d), 0.5);
    // stationary-phase wavenumber reaching this point after tau seconds
    let k = G * tau * tau / (4.0 * r * r);
    let ka = k * a;
    if (ka > 3.2 || k < 0.004) { continue; }
    let env = exp(-0.25 * ka * ka);
    // Cauchy-Poisson amplitude for an impulsive pressure patch (stationary phase)
    let amp = k * k / sqrt(G * k) * sqrt(2.0 / (PI * k * r)) * sqrt(8.0 * PI * pow(k, 1.5) / (sqrt(G) * tau)) / (4.0 * PI);
    let ph = G * tau * tau / (4.0 * r) - 0.785398;
    let w = q.w * amp * env * (1.0 - smoothstep(${WAKE_AGE - 18}.0, ${WAKE_AGE}.0, tau));
    h += w * sin(ph);
    grad += (-k * w * cos(ph)) * (d / r);
  }
  h *= U.p0.x; grad *= U.p0.x;
  // near field: water piled up at the bow shoulders, drawn down amidships, stern wave behind
  let rp = p - U.ship.xy;
  let u = dot(rp, U.ship.zw);
  let v = abs(dot(rp, vec2f(-U.ship.w, U.ship.z)));
  let hl = U.ship2.x; let hb = U.ship2.y;
  let sp = clamp(abs(U.ship2.z) / 8.0, 0.0, 1.0);
  let dir = sign(U.ship2.z + 1e-4);
  let uu = u * dir;
  let bowU = (uu - hl * 0.78) / (hl * 0.16);
  let bowV = (v - hb * 1.05) / (hb * 0.55 + 2.0);
  let bow = exp(-bowU * bowU - bowV * bowV);
  let midU = uu / (hl * 0.45);
  let midV = (v - hb * 1.1) / (hb * 0.7);
  let mid = exp(-midU * midU - midV * midV);
  let stU = (uu + hl * 1.18) / (hl * 0.16);
  let stV = v / (hb * 0.9);
  let stern = exp(-stU * stU - stV * stV);
  let nh = U.p1.w * sp * sp * (bow - 0.45 * mid + 0.35 * stern);
  textureStore(dst, s, vec4f(h + nh, grad.x, grad.y, nh));
}
`;

export const WAKE_TRAIL = WAKE_COMMON + /* wgsl */ `
const RES: i32 = ${TRAIL_RES};
const RESH: i32 = ${WAKEH_RES};
struct WakeU {
  win: vec4f, snapH: vec4i, snapT: vec4i, ship: vec4f, ship2: vec4f, p0: vec4f, p1: vec4f,
};
@group(0) @binding(0) var<uniform> U: WakeU;
@group(0) @binding(1) var prevTex: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var waveTex: texture_2d<f32>;

fn wrapS(i: i32) -> i32 { return ((i % RES) + RES) % RES; }

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let s = vec2i(id.xy);
  let lo = U.snapT.xy - vec2i(RES / 2);
  let plo = U.snapT.zw - vec2i(RES / 2);
  let g = vec2i(wrapIdx(s.x, lo.x, RES), wrapIdx(s.y, lo.y, RES));
  let inPrev = all(g >= plo) && all(g < plo + vec2i(RES));
  var prev = vec4f(0.0);
  if (inPrev) { prev = textureLoad(prevTex, s, 0); }
  let dt = U.p0.z;
  let ts = U.win.w;
  let p = (vec2f(g) + 0.5) * ts;
  // slow spreading (turbulent diffusion) and fading
  var lap = 0.0;
  if (inPrev) {
    lap = textureLoad(prevTex, vec2i(wrapS(s.x + 1), s.y), 0).r + textureLoad(prevTex, vec2i(wrapS(s.x - 1), s.y), 0).r +
          textureLoad(prevTex, vec2i(s.x, wrapS(s.y + 1)), 0).r + textureLoad(prevTex, vec2i(s.x, wrapS(s.y - 1)), 0).r - 4.0 * prev.r;
  }
  var trail = max(prev.r + min(0.24, 0.12 * dt / (ts * ts)) * lap, 0.0) * exp(-dt * U.p1.y);
  var fresh = prev.g * exp(-dt * U.p1.z);
  var age = prev.b + dt;

  let rp = p - U.ship.xy;
  let u = dot(rp, U.ship.zw);
  let v = abs(dot(rp, vec2f(-U.ship.w, U.ship.z)));
  let hl = U.ship2.x; let hb = U.ship2.y;
  let spd = abs(U.ship2.z);
  let sp = clamp(spd / 8.0, 0.0, 1.0);
  let churn = max(sp, abs(U.p0.w) * 0.7);
  // propeller wash: churned water just behind the transom (ahead of it when going astern)
  let back = select(-hl - u, u - hl * 0.15, U.ship2.z < -0.2);
  let washW = hb * (0.45 + 0.02 * max(back, 0.0));
  let wash = smoothstep(-3.0, 1.0, back) * (1.0 - smoothstep(8.0, 20.0, back)) * (1.0 - smoothstep(washW * 0.55, washW, v));
  // turbulent boundary layer along the hull sides
  let hullW = hb * clamp(1.0 - pow(max(u / hl, 0.0), 2.0) * 0.8, 0.2, 1.0);
  let sideZ = smoothstep(hullW * 0.8, hullW * 0.98, v) * (1.0 - smoothstep(hullW * 1.1, hullW * 1.1 + 1.2 + 0.02 * (hl - u), v)) *
              smoothstep(-hl, -hl * 0.6, u) * (1.0 - smoothstep(hl * 0.9, hl * 1.04, u));
  let fwdU = u * sign(U.ship2.z + 1e-4);
  let bowZ = sideZ * smoothstep(hl * 0.4, hl * 0.9, fwdU);
  // bow "moustache": the wave piled up at the stem breaks and is pushed out to both sides
  let stemU = (fwdU - hl * 0.9) / (hl * 0.07);
  let stem = exp(-stemU * stemU) * smoothstep(hullW * 0.85, hullW * 1.0, v) * (1.0 - smoothstep(hullW + 1.0, hullW + 3.5, v));
  // breaking wake crests near the ship (steep slopes in the wave grid)
  let hs = vec2i(((g.x >> 1) % RESH + RESH) % RESH, ((g.y >> 1) % RESH + RESH) % RESH);
  let wv = textureLoad(waveTex, hs, 0);
  let steep = length(wv.yz);
  let breakW = smoothstep(0.15, 0.27, steep) * smoothstep(0.12, 0.45, wv.r) * (1.0 - smoothstep(hl * 1.5, hl * 5.0, length(rp))) * sp;
  let k = U.p1.x * dt;
  let injT = wash * churn * 2.2 + sideZ * sp * 0.5 + bowZ * sp * 0.6;
  let injF = wash * churn * 3.0 + (bowZ + stem * 1.5) * sp * sp * 4.0 + sideZ * sp * 0.6 + breakW * 1.2;
  trail = min(1.0, trail + injT * k);
  fresh = min(1.0, fresh + injF * k);
  if (injT * k > 0.002) { age = min(age, 0.0); }
  trail = max(trail, fresh * 0.8);
  textureStore(dst, s, vec4f(trail, fresh, min(age, 600.0), 0.0));
}
`;
