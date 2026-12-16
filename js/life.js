// Sea life and traffic: other boats riding the waves, sharks, a bow-riding dolphin pod, a
// humpback, jumping tuna and gulls following the ship. Pure CPU logic: each actor gets a
// transform and a vertex-animation setting every frame; boats and animals sample the real
// wave height through a GPU probe (up to PROBE_N points, read back a few frames late).
import { landHeight } from './world.js';

export const PROBE_N = 64;
export const LIFE_FX = 160;   // particle slots life.js may append to the spray buffer

// models (assets/world/raw/*.glb): length (m) of the longest axis, draft, orientation fix,
// and how the vertex shader animates it (1 = side-to-side swim, 2 = up-down swim, 3 = wing flap)
export const MODELS = {
  sailboat: { len: 11, draft: 2.5, flip: false, yaw: 0, anim: 0 },
  fishingboat: { len: 18, draft: 2.3, flip: false, yaw: 0, anim: 0 },
  motorboat: { len: 20, draft: 1.5, flip: false, yaw: 0, anim: 0 },
  cargoship: { len: 190, draft: 9, flip: false, yaw: 0, anim: 0 },
  shark: { len: 3.8, draft: 0, flip: false, yaw: 0, anim: 1 },
  dolphin: { len: 2.6, draft: 0, flip: false, yaw: 0, anim: 2 },
  // the asset's own colours are purple-blue over a yellow belly: repaint as a real whale (dark slate grey, paler belly, wet skin)
  whale: { len: 13, draft: 0, flip: false, yaw: 0, anim: 2, paint: { Top: [0.032, 0.036, 0.04, 0.45], Bottom: [0.13, 0.135, 0.14, 0.5] } },
  fish: { len: 1.3, draft: 0, flip: false, yaw: 0, anim: 1 },
  gull: { len: 1.3, draft: 0, flip: false, yaw: 90, anim: 3 },
  marker: { len: 3, draft: 1.0, flip: false, yaw: 0, anim: 0, file: 'real/lateral_sea_marker' },   // Poly Haven, CC0
  buoy: { len: 1.07, draft: 0.45, flip: false, yaw: 0, anim: 0, file: 'real/ocean_buoy' },
};

function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}
const yawOf = (dx, dz) => Math.atan2(-dz, dx);
const clamp01 = (x) => Math.max(0, Math.min(1, x));
const smooth = (a, b, x) => { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const hash = (a, b) => { const q = Math.sin(a * 12.9898 + b * 78.233) * 43758.5453; return q - Math.floor(q); };
const wrapPi = (a) => Math.atan2(Math.sin(a), Math.cos(a));

export function makeLife() {
  const actors = [];
  let probes = 0;
  const add = (kind, o, nProbe = 1) => {
    const a = { kind, x: 0, y: -50, z: 0, yaw: 0, pitch: 0, roll: 0, anim: [MODELS[kind].anim, 0, 0, MODELS[kind].len],
      vis: true, p0: probes, np: nProbe, heave: 0, vh: 0, ...o };
    probes += nProbe;
    actors.push(a);
    return a;
  };
  const r = rng(20261215);

  // ---- traffic (4 probe points each: bow, stern, port, starboard) ----
  // loops are checked to stay in open water (see tools/check-routes)
  add('sailboat', { route: 'loop', cx: 1700, cz: 2900, rad: 650, speed: 2.8, ph: 0.3 }, 4);
  add('sailboat', { route: 'loop', cx: -2600, cz: 3600, rad: 800, speed: 3.2, ph: 2.1 }, 4);
  add('sailboat', { route: 'loop', cx: 300, cz: -6400, rad: 900, speed: 3.0, ph: 4.0 }, 4);
  add('fishingboat', { route: 'drift', cx: -300, cz: 1250, ph: 0.7 }, 4);
  add('fishingboat', { route: 'drift', cx: 1300, cz: -4300, ph: 2.9 }, 4);
  add('fishingboat', { route: 'drift', cx: -1900, cz: 2700, ph: 5.1 }, 4);
  add('motorboat', { route: 'loop', cx: 2600, cz: 3100, rad: 1150, speed: 6.5, ph: 1.0 }, 4);
  add('motorboat', { route: 'loop', cx: -800, cz: -6500, rad: 1300, speed: -6.0, ph: 3.3 }, 4);
  add('cargoship', { route: 'line', z0: -13000, x0: -16000, x1: 16000, speed: 7.5, ph: 0.35 }, 4);
  // channel markers down the west side of the passage and a buoy on the shoal off the islet
  for (const [cx, cz, ph] of [[-560, -300, 0.4], [-640, -1500, 2.2], [-520, -2600, 4.1]]) add('marker', { route: 'moored', cx, cz, ph }, 4);
  add('buoy', { route: 'moored', cx: 230, cz: -3050, ph: 1.3 }, 4);

  // ---- animals ----
  const sharks = [0, 1].map((i) => add('shark', { ring: 26 + i * 14, w: (i ? -1 : 1) * 0.075, ph: i * 2.4, side: i ? -1 : 1 }));
  // bow riders keep tight to the stem: slot 0-1 just ahead of it, 2-3 at its shoulders, 4 a little further out
  const dolphins = [0, 1, 2, 3, 4].map((i) => add('dolphin', { slot: i, ph: r() * 6.28, per: 4.6 + r() * 3.2, lat: [-2.4, 2.6, -6.2, 6.0, 0.4][i], fwd: [7, 3.5, -3, -4, 12][i], air: false, blown: false }));
  const whale = add('whale', { lastBlow: -9 });
  const whaleFar = add('whale', { lastBlow: -9, far: true }, 0);   // a second whale far off: mostly its blow shows
  const fishes = [0, 1, 2, 3, 4, 5].map((i) => add('fish', { ph: r() * 40, lat: (r() - 0.5) * 90, fwd: 20 + r() * 80 }, 0));
  const restP = probes++;                                          // one wave probe shared by the gulls sitting on the water
  const gulls = [];
  for (let i = 0; i < 12; i++) gulls.push(add('gull', { i, ph: r() * 6.28, flap: 2.6 + r() * 1, mode: 'init', tm: 0, gx: 0, gz: 0, vx: 0, vz: 0, vy: 0, psi: 0, rate: 0, amp: 0.05, fph: r() * 6, fold: 0, flapping: false, ft: r() * 2,
    force: 0, rest: i < 4, ox: (r() - 0.5) * 9, oz: (r() - 0.5) * 9, orb: 0, ow: 0, R: 0, tu: 0, tv: 0, th: 10, vmax: 9, dip: 0 }, 0));
  const fishPhase = fishes.map(() => 0);

  // ---- splash and blow particles (same layout as spray.js output, appended to its buffer by main.js) ----
  const FX = LIFE_FX, fp = new Float32Array(FX * 12), fxOut = new Float32Array(FX * 8);
  let fn = 0, fseed = 7;
  const fr = () => { fseed = (fseed * 16807) % 2147483647; return fseed / 2147483647; };
  // kind 0 = water drop, 1 = soft mist; amul scales the mist's opacity
  // hang: 0 = falls like spray, 1 = exhaled mist that rises against air drag, then hangs and drifts downwind
  const emit = (kind, x, y, z, vx, vy, vz, life, size, amul = 1, hang = 0) => {
    if (fn >= FX) return;
    const o = fn++ * 12;
    fp[o] = x; fp[o + 1] = y; fp[o + 2] = z; fp[o + 3] = vx; fp[o + 4] = vy; fp[o + 5] = vz; fp[o + 6] = 0; fp[o + 7] = life; fp[o + 8] = size;
    fp[o + 9] = (kind === 0 ? 2 : 0) + fr() * 0.99; fp[o + 10] = amul; fp[o + 11] = hang;
  };
  // a splash at a point of the water, thrown forward with the animal's own speed (gx, gz)
  const splash = (x, y, z, gx, gz, k) => {
    const nd = Math.round(5 + 16 * k);
    for (let i = 0; i < nd; i++) {
      const an = fr() * 6.283, v = (0.6 + fr() * 2.2) * (0.5 + k), up = (1.6 + fr() * 3.2) * (0.55 + k);
      emit(0, x + Math.cos(an) * 0.3, y, z + Math.sin(an) * 0.3, gx * 0.85 + Math.cos(an) * v, up, gz * 0.85 + Math.sin(an) * v, 0.9 + fr() * 0.7, 0.025 + fr() * 0.05);
    }
    // only a little fine mist with it (big soft puffs read as grey smoke against the hull)
    for (let i = 0; i < 1 + Math.round(2 * k); i++) emit(1, x + (fr() - 0.5) * 0.6, y + 0.15, z + (fr() - 0.5) * 0.6, gx * 0.5 + (fr() - 0.5), 0.4 + fr() * 1.0 * (0.5 + k), gz * 0.5 + (fr() - 0.5), 0.6 + fr() * 0.5, 0.1 + 0.22 * k, 0.45);
  };
  // an exhaled breath: a column of fine mist from the blowhole. Launch speeds are spread so the mist fills the
  // whole height (air drag stops each part at ~vy/2.2 m), the upper parts wider; it then hangs and drifts downwind
  const blow = (x, y, z, gx, gz, vy, size, n, amul) => {
    for (let i = 0; i < n; i++) {
      const f = (i + fr()) / n;
      emit(1, x + (fr() - 0.5) * 0.2, y, z + (fr() - 0.5) * 0.2, gx + (fr() - 0.5) * 0.6 * f, vy * (0.08 + 0.92 * f), gz + (fr() - 0.5) * 0.6 * f, 2.0 + fr() * 1.0, size * (0.4 + 2.6 * f * f), amul, 1);
    }
  };

  // centres that drift lazily after the ship (animals that "live" near where you are)
  const lazy = { sx: 0, sz: 0, init: false };

  const H = new Float32Array(PROBE_N);
  const pts = new Float32Array(PROBE_N * 2);
  const hAt = (a, k = 0) => (a.np ? H[a.p0 + k] : 0) || 0;

  function boatPose(a, dt, L, B, heel = 0) {
    // heave / pitch / roll from 4 probes, smoothed with a damped spring like the ship
    const hb = hAt(a, 0), hs = hAt(a, 1), hp = hAt(a, 2), hst = hAt(a, 3);
    const m = (hb + hs + hp + hst) / 4;
    const tp = Math.atan((hb - hs) / (0.8 * L)), tr = -Math.atan((hst - hp) / (0.8 * B)) + heel;
    const w = 2.2 * Math.sqrt(20 / L);
    a.vh += (w * w * (m - a.heave) - 2 * 0.6 * w * a.vh) * dt; a.heave += a.vh * dt;
    a.pitch += (tp - a.pitch) * Math.min(1, dt * w);
    a.roll += (tr - a.roll) * Math.min(1, dt * w * 0.8);
    a.y = a.heave;
  }
  function setBoatProbes(a, L, B) {
    const fx = Math.cos(a.yaw), fz = -Math.sin(a.yaw), px = Math.sin(a.yaw), pz = Math.cos(a.yaw);
    const P = [[0.4 * L, 0], [-0.4 * L, 0], [0, -0.4 * B], [0, 0.4 * B]];
    P.forEach(([u, v], k) => { pts[(a.p0 + k) * 2] = a.x + fx * u + px * v; pts[(a.p0 + k) * 2 + 1] = a.z + fz * u + pz * v; });
  }

  function update(t, dt, ship, bounds) {
    const fx = Math.cos(ship.heading), fz = -Math.sin(ship.heading), px = Math.sin(ship.heading), pz = Math.cos(ship.heading);
    if (!lazy.init) { lazy.sx = ship.x; lazy.sz = ship.z; lazy.init = true; }
    const k = Math.min(1, dt / 40);
    lazy.sx += (ship.x - lazy.sx) * k; lazy.sz += (ship.z - lazy.sz) * k;
    const bnd = (kind) => bounds[kind] || { min: [0, 0, 0], max: [1, 1, 1] };

    for (const a of actors) {
      if (!MODELS[a.kind].isBoat && !a.route) continue;
      const L = MODELS[a.kind].len, B = a.route === 'moored' ? L : L * (a.kind === 'cargoship' ? 0.15 : 0.32);
      if (a.route === 'loop') {
        const ang = a.ph + t * a.speed / a.rad;
        a.x = a.cx + Math.cos(ang) * a.rad; a.z = a.cz + Math.sin(ang) * a.rad;
        const s = Math.sign(a.speed);
        a.yaw = yawOf(-Math.sin(ang) * s, Math.cos(ang) * s);
      } else if (a.route === 'drift') {
        a.x = a.cx + Math.sin(t * 0.01 + a.ph) * 15; a.z = a.cz + Math.cos(t * 0.013 + a.ph) * 15;
        a.yaw = a.ph + Math.sin(t * 0.02 + a.ph) * 0.6;   // swinging slowly on its anchor
      } else if (a.route === 'moored') {
        // swinging a metre or so around its mooring chain
        a.x = a.cx + Math.sin(t * 0.05 + a.ph) * 1.2; a.z = a.cz + Math.cos(t * 0.037 + a.ph) * 1.2;
        a.yaw = a.ph + Math.sin(t * 0.03 + a.ph) * 0.4;
      } else if (a.route === 'line') {
        const span = a.x1 - a.x0, u = ((a.ph * span + t * a.speed) % span + span) % span;
        a.x = a.x0 + u; a.z = a.z0; a.yaw = 0;
      }
      setBoatProbes(a, L, B);
      boatPose(a, dt, L, B, a.kind === 'sailboat' ? 0.14 : 0);   // sailboats heel under sail
    }

    // sharks: two dorsal fins circling a spot that drifts after the ship, 60 m off its beam
    for (const a of sharks) {
      const cx = lazy.sx + px * 60 * a.side, cz = lazy.sz + pz * 60 * a.side;
      const ang = a.ph + t * a.w;
      a.x = cx + Math.cos(ang) * a.ring; a.z = cz + Math.sin(ang) * a.ring;
      a.yaw = yawOf(-Math.sin(ang) * Math.sign(a.w), Math.cos(ang) * Math.sign(a.w));
      pts[a.p0 * 2] = a.x; pts[a.p0 * 2 + 1] = a.z;
      const b = bnd('shark');
      a.y = hAt(a) - (b.max[1] - 0.42);                      // only the fin tip (~0.4 m) cuts the surface
      a.pitch = 0; a.roll = Math.sign(a.w) * 0.08;
      a.anim[1] = t * 5.5; a.anim[2] = 0.05;
    }

    // ---- weather the animals react to ----
    const W = ship.wind || 0, wx = ship.wx || 0, wz = ship.wz || 0, hsea = ship.hs || 1;
    const sev = smooth(13, 24, W);                       // 0 = fine, 1 = storm: dolphins leave, gulls stay low
    const svx = fx * ship.speed, svz = fz * ship.speed;
    const wsx = wx * W * 0.55, wsz = wz * W * 0.55;      // wind near the water

    // dolphins: ride the pressure wave at the bow. They stay under and come up for a breath every few seconds:
    // mostly a low skim (back, fin, blow), now and then a leap. Faster ship = quicker, flatter porpoising.
    const sp = Math.abs(ship.speed);
    const nDol = Math.round(5 * (1 - smooth(14, 24.5, W)));
    for (const a of dolphins) {
      a.hide = a.slot >= nDol;
      let x, z, yaw;
      if (sp > 2.2) {
        const bow = 33, wob = Math.sin(t * 0.3 + a.ph) * 1.6, sw = Math.sin(t * 0.21 + a.ph) * 0.9;
        x = ship.x + fx * (bow + a.fwd + wob) + px * (a.lat + sw);
        z = ship.z + fz * (bow + a.fwd + wob) + pz * (a.lat + sw);
        yaw = ship.heading + Math.sin(t * 0.45 + a.ph * 2) * 0.05;
      } else {
        const ang = a.ph + t * 0.12;
        x = lazy.sx - px * 45 + Math.cos(ang) * 25 + a.lat; z = lazy.sz - pz * 45 + Math.sin(ang) * 25 + a.fwd;
        yaw = yawOf(-Math.sin(ang), Math.cos(ang));
      }
      a.x = x; a.z = z; a.yaw = yaw;
      pts[a.p0 * 2] = x; pts[a.p0 * 2 + 1] = z;
      const b = bnd('dolphin'), hgt = b.max[1] - b.min[1], sv = Math.max(sp, 3.5);
      const hx = Math.cos(yaw), hz = -Math.sin(yaw), gx = hx * sv, gz = hz * sv, wl = hAt(a);
      const fast = clamp01((sv - 3.5) / 9), D0 = 1.7 - 0.8 * fast;
      const tt = t + a.ph * 3, cyc = Math.floor(tt / a.per), q = hash(cyc, a.slot);
      const big = q < 0.24 * (1 - sev) && sp < 11;       // a full leap, mostly in easy seas
      const D = big ? D0 * 1.6 : D0, u = (tt - cyc * a.per) / D;
      const hmax = big ? 1.5 + hash(cyc, a.slot + 9) * 1.3 : 0.2 + q * 0.35;     // peak height of the body centre above the water
      const dh = hgt * 0.5 + 0.12;
      if (u < 1) {
        a.y = wl - dh + (hmax + dh) * 4 * u * (1 - u);
        a.pitch = Math.atan2((hmax + dh) * 4 * (1 - 2 * u) / D, sv) * 0.95;
        a.roll = Math.sin(u * Math.PI) * 0.22 * (q > 0.5 ? 1 : -1);
        if (!a.air) { a.air = true; a.blown = false; splash(x + hx * 0.8, wl, z + hz * 0.8, gx, gz, big ? 0.75 : 0.25); }
        if (!a.blown && u > (big ? 0.3 : 0.4)) { a.blown = true; if (hash(cyc, a.slot + 3) < 0.85) blow(x + hx * 0.4, a.y + hgt * 0.45, z + hz * 0.4, gx * 0.8, gz * 0.8, 1.6 + 1.0 * fr(), 0.12, 5, 0.4); }
        if (!big && sv > 5 && fr() < dt * 14) emit(0, x - hx * (0.4 + fr()), wl + 0.1, z - hz * (0.4 + fr()), gx * 0.8 + (fr() - 0.5), 0.8 + fr() * 1.6, gz * 0.8 + (fr() - 0.5), 0.5 + fr() * 0.4, 0.03 + fr() * 0.03);
      } else {
        a.y = wl - hgt - 1.6;                            // swimming just under the surface
        a.pitch = 0; a.roll = 0;
        if (a.air) { a.air = false; splash(x, wl, z, gx, gz, big ? 1 : 0.6); }
      }
      a.anim[1] = t * (7 + 3 * fast); a.anim[2] = 0.06 + (u < 1 ? 0.05 : 0);
    }

    // whales: the back rolls at the surface, a blow every few seconds, then the dive with the fluke up
    const whaleStep = (a, cx, cz, dir, per, off, vy, size, amul, far) => {
      const u = (t + off) % per, b = bnd('whale'), hgt = b.max[1] - b.min[1];
      const along = (u - 10) * 1.6;
      a.x = cx + Math.cos(dir) * along; a.z = cz - Math.sin(dir) * along; a.yaw = dir;
      pts[a.p0 * 2] = a.x; pts[a.p0 * 2 + 1] = a.z;
      const w = hAt(a);
      if (u < 14) {
        const roll = Math.sin(u / 14 * Math.PI * 3);
        a.y = w - hgt * 0.78 + 0.25 * roll; a.pitch = -0.05 * roll;
        if (t - a.lastBlow > (far ? 4.6 : 4.0) && u > 0.8 && sev < 0.97) {
          a.lastBlow = t;
          // the blow leaves the blowhole, just ahead of the middle of the back, and leans downwind
          blow(a.x + Math.cos(dir) * 2.8, w + 0.9, a.z - Math.sin(dir) * 2.8, 0, 0, vy, size, far ? 26 : 22, amul);
        }
      } else if (u < 20) {
        const d = (u - 14) / 6;
        a.pitch = -0.95 * Math.sin(d * Math.PI * 0.5) ** 1.5;
        a.y = w - hgt * 0.78 - d * d * 9 + Math.sin(d * Math.PI) * 2.5;
      } else { a.y = w - 60; a.pitch = 0; }
      a.roll = 0;
      a.anim[1] = t * 1.6; a.anim[2] = 0.05;
    };
    whaleStep(whale, lazy.sx - px * 260 + fx * 80, lazy.sz - pz * 260 + fz * 80, ship.heading + 0.6, 70, 20, 9.5, 0.6, 0.9, false);
    whaleStep(whaleFar, lazy.sx - px * 330 + fx * 720, lazy.sz - pz * 330 + fz * 720, ship.heading - 0.5, 95, 41, 11, 0.9, 1.7, true);

    // tuna: now and then one clears the water near the ship
    fishes.forEach((a, i) => {
      const per = 9 + (i % 3) * 4, u = ((t + a.ph) % per) / 0.75;
      if (u >= 1) { a.y = -40; fishPhase[i] = 0; return; }
      if (!fishPhase[i]) { fishPhase[i] = 1; a.bx = ship.x + fx * a.fwd + px * a.lat; a.bz = ship.z + fz * a.fwd + pz * a.lat; a.byaw = ship.heading + (Math.sin(a.ph * 7) * 1.2); }
      a.x = a.bx + Math.cos(a.byaw) * u * 3; a.z = a.bz - Math.sin(a.byaw) * u * 3; a.yaw = a.byaw;
      a.y = -0.6 + 4 * u * (1 - u) * 1.4; a.pitch = Math.atan2((1 - 2 * u) * 4 * 1.4 / 0.75, 4); a.roll = 0;
      a.anim[1] = t * 14; a.anim[2] = 0.1;
    });

    // gulls: follow the ship and hang over the stern in the apparent wind, wheel in loose circles, drop to the
    // wake for scraps, and settle on the water in a flock when the sea is calm and the ship has stopped.
    // Wings: a burst of beats, then a long glide. In rough weather they stay low.
    const hub = lazy.hub || (lazy.hub = { x: 0, z: 0, ok: false });
    const slow = sp < 3 && W < 9;
    if (!slow) hub.ok = false;
    else if (!hub.ok || Math.hypot(hub.x - ship.x, hub.z - ship.z) > 260) { hub.x = lazy.sx + px * 55 + fx * 15; hub.z = lazy.sz + pz * 55 + fz * 15; hub.ok = true; }
    pts[restP * 2] = hub.x; pts[restP * 2 + 1] = hub.z;
    const hubH = H[restP] || 0;
    const GDT = Math.min(dt, 0.05);
    for (const a of gulls) {
      a.hide = sev > 0.75 && a.i % 3 === 0;            // some find shelter in a storm
      if (a.mode === 'init') {
        a.x = ship.x - fx * (8 + fr() * 45) + px * (fr() - 0.5) * 30; a.z = ship.z - fz * (8 + fr() * 45) + pz * (fr() - 0.5) * 30;
        a.y = 5 + fr() * 12; a.vx = svx; a.vz = svz; a.psi = ship.heading; a.tm = 0; a.mode = 'orbit';
      }
      // pick what to do next
      a.tm -= GDT;
      if ((a.mode === 'sit' || a.mode === 'land') && !slow) a.tm = 0;
      const relAir = Math.hypot(svx - wsx, svz - wsz);
      if (a.tm <= 0) {
        const x = fr(), lowH = 1.4 + 0.5 * hsea;
        a.force = 0;
        if (a.mode === 'sit' && !slow) a.force = 3.5;
        if (a.rest && slow && hub.ok && (a.mode === 'sit' || x < 0.5)) {
          a.mode = 'land'; a.tm = a.mode === 'sit' ? 25 : 60; a.tm = 60;
        } else if (x < 0.4 && relAir > 4.5) {                       // hang over the stern, nose to the wind
          a.mode = 'hover'; a.tu = -(4 + fr() * 24); a.tv = (fr() - 0.5) * 12; a.th = (3 + fr() * 10) * (1 - sev) + lowH * sev; a.vmax = 8; a.tm = 5 + fr() * 9;
        } else if (x < 0.55 && hsea < 1.7 && sev < 0.3) {          // drop to the wake and skim the water
          a.mode = 'dip'; a.tu = -(10 + fr() * 35); a.tv = (fr() - 0.5) * 10; a.th = 0.6; a.vmax = 10; a.tm = 4.2; a.dip = 0;
        } else {
          a.mode = 'orbit'; a.tu = -(8 + fr() * 40); a.tv = (fr() - 0.5) * 30; a.R = 8 + fr() * 28; a.orb = fr() * 6.28;
          a.ow = (6.5 + fr() * 3) / a.R * (fr() < 0.5 ? -1 : 1); a.th = (6 + fr() * 16) * (1 - sev) + lowH * sev; a.vmax = 12; a.tm = 10 + fr() * 18;
        }
      }
      // where it is heading, in the world
      let tx, tz, th = a.th, fvx = 0, fvz = 0, vmax = a.vmax;
      if (a.mode === 'land' || a.mode === 'sit') {
        tx = hub.x + a.ox; tz = hub.z + a.oz; th = 0.2; vmax = 7;
        if (a.mode === 'land' && Math.hypot(tx - a.x, tz - a.z) < 4 && a.y < 1.2) { a.mode = 'sit'; a.tm = 20 + fr() * 30; }
      } else {
        tx = ship.x + fx * a.tu + px * a.tv; tz = ship.z + fz * a.tu + pz * a.tv;
        if (a.mode === 'orbit') {
          a.orb += a.ow * GDT; tx += Math.cos(a.orb) * a.R; tz += Math.sin(a.orb) * a.R;
          fvx = -Math.sin(a.orb) * a.ow * a.R; fvz = Math.cos(a.orb) * a.ow * a.R;
        }
      }
      if (a.mode === 'sit') {
        // on the water: bobbing, facing the wind, wings folded
        a.fold += (1 - a.fold) * Math.min(1, GDT * 4); a.amp = 0;
        a.x += (tx - a.x) * Math.min(1, GDT * 2); a.z += (tz - a.z) * Math.min(1, GDT * 2);
        a.y = hubH + 0.1 + Math.sin(t * 1.1 + a.ph) * 0.12;
        a.yaw += wrapPi(yawOf(-wx, -wz) + Math.sin(t * 0.13 + a.ph * 3) * 0.5 - a.yaw) * Math.min(1, GDT * 0.8);
        a.pitch = Math.sin(t * 0.9 + a.ph) * 0.06; a.roll = Math.sin(t * 0.7 + a.ph * 2) * 0.07; a.vx = a.vz = a.vy = 0;
        a.anim[0] = 3 + a.fold; a.anim[1] = 0; a.anim[2] = 0;
        continue;
      }
      // fly there: ground velocity follows the target, with the ship's own motion added
      let vdx = svx + (tx - a.x) * 0.8 + fvx, vdz = svz + (tz - a.z) * 0.8 + fvz;
      const rx = vdx - svx, rz = vdz - svz, rl = Math.hypot(rx, rz);
      if (rl > vmax) { vdx = svx + rx / rl * vmax; vdz = svz + rz / rl * vmax; }
      const k = Math.min(1, GDT * 1.3);
      a.vx += (vdx - a.vx) * k; a.vz += (vdz - a.vz) * k;
      a.x += a.vx * GDT; a.z += a.vz * GDT;
      // height: eased towards the wanted height, with slow lift and sink
      const hw = th + Math.sin(t * 0.7 + a.ph) * 0.5 * (1 - sev * 0.7);
      const vyd = Math.max(-2.6, Math.min(2.2, (hw - a.y) * 0.7));
      a.vy += (vyd - a.vy) * Math.min(1, GDT * 1.5);
      a.y = Math.max(a.mode === 'dip' ? 0.4 : 0.9, a.y + a.vy * GDT);
      if (a.mode === 'dip') {
        a.dip += GDT;
        if (a.dip > 1.9 && a.y < 1.1 && !a.dipped) { a.dipped = true; splash(a.x, 0.1, a.z, a.vx, a.vz, 0.05); }
        if (a.dip > 2.4) { a.th = 6 + fr() * 6; a.dipped = false; a.mode = 'orbit'; a.tm = 3; a.R = 14; a.ow = 0.5 / 1.4; a.orb = 0; a.tu = -20; a.tv = 0; a.vmax = 12; }
      }
      // heading follows the air velocity (nose into the apparent wind); bank follows the turn
      const vax = a.vx - wsx, vaz = a.vz - wsz, air = Math.hypot(vax, vaz);
      let psiT = air > 2 ? yawOf(vax, vaz) : yawOf(-wx, -wz);
      const dpsi = wrapPi(psiT - a.psi) * Math.min(1, GDT * 2.5);
      a.psi += dpsi; a.rate += (dpsi / Math.max(GDT, 1e-3) - a.rate) * Math.min(1, GDT * 3);
      a.yaw = a.psi;
      // bank into the turn: rate > 0 turns to port, and roll > 0 dips the starboard (+z) wing, so the sign is negative
      a.roll += (-Math.max(-0.95, Math.min(0.95, Math.atan(a.rate * Math.max(air, 6) / 9.81) * 0.9)) - a.roll) * Math.min(1, GDT * 4);
      a.pitch += (Math.atan2(a.vy, Math.max(air, 5)) * 0.8 - a.pitch) * Math.min(1, GDT * 4);
      // wings: bursts of beats then glides; always beating when climbing, taking off or slow
      a.ft -= GDT;
      if (a.ft <= 0) { a.flapping = !a.flapping; a.ft = a.flapping ? 1.0 + fr() * 1.8 : (a.mode === 'hover' ? 2.5 + fr() * 4 : 1.5 + fr() * 3.5) * (1 - 0.6 * sev); }
      a.force = Math.max(0, a.force - GDT);
      const beat = a.flapping || a.vy > 0.9 || a.force > 0 || air < 6.5 || a.mode === 'land';
      a.amp += ((beat ? 0.34 : 0.05) - a.amp) * Math.min(1, GDT * 5);
      a.fold += (0 - a.fold) * Math.min(1, GDT * 6);
      a.fph += 6.283 * (beat ? a.flap * (a.vy > 0.9 ? 1.2 : 1) : 0.7) * GDT;
      a.anim[0] = 3 + a.fold; a.anim[1] = a.fph; a.anim[2] = a.amp;
    }

    // splash and blow particles: age, fall, drift with the wind, write out for the spray pass
    {
      const wxs = wx * W * 0.8, wzs = wz * W * 0.8, dtp = Math.min(dt, 0.05);
      for (let i = 0; i < fn; i++) {
        const o = i * 12;
        fp[o + 6] += dtp;
        if (fp[o + 6] > fp[o + 7] || fp[o + 1] < -1.5) {
          const last = (fn - 1) * 12;
          for (let k2 = 0; k2 < 12; k2++) fp[o + k2] = fp[last + k2];
          fn--; i--; continue;
        }
        const drop = fp[o + 9] >= 2, hang = fp[o + 11] > 0, drag = (drop ? 0.25 : 1.2) * dtp;
        fp[o + 3] += (wxs - fp[o + 3]) * drag; fp[o + 5] += (wzs - fp[o + 5]) * drag;
        if (hang) fp[o + 4] += (-0.25 - fp[o + 4]) * Math.min(1, 2.2 * dtp);   // drag to a slow settle
        else fp[o + 4] -= 9.81 * dtp * (drop ? 1 : 0.8);
        fp[o] += fp[o + 3] * dtp; fp[o + 1] += fp[o + 4] * dtp; fp[o + 2] += fp[o + 5] * dtp;
      }
      for (let i = 0; i < fn; i++) {
        const o = i * 12, tq = fp[o + 6] / fp[o + 7], q = i * 8, drop = fp[o + 9] >= 2;
        fxOut[q] = fp[o]; fxOut[q + 1] = fp[o + 1]; fxOut[q + 2] = fp[o + 2];
        fxOut[q + 3] = drop ? fp[o + 8] : fp[o + 8] * (0.6 + 1.6 * tq);
        fxOut[q + 4] = drop ? Math.min(1, (1 - tq) * 4) * 0.75 : Math.min(1, tq * 8) * (1 - tq) ** 1.2 * 0.5 * fp[o + 10];
        fxOut[q + 5] = fp[o + 9]; fxOut[q + 6] = 0; fxOut[q + 7] = 0;
      }
    }

    // nothing on land: hide anything (animals) whose spot is ashore
    for (const a of actors) a.vis = !a.hide && (a.route ? true : landHeight(a.x, a.z) < -3);
    return pts;
  }
  function setHeights(arr) { H.set(arr.subarray(0, PROBE_N)); }
  return { actors, update, setHeights, probes: () => probes, fx: fxOut, fxCount: () => fn };
}
