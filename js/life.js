// Sea life and traffic: other boats riding the waves, sharks, a bow-riding dolphin pod, a
// humpback, jumping tuna and gulls following the ship. Pure CPU logic: each actor gets a
// transform and a vertex-animation setting every frame; boats and animals sample the real
// wave height through a GPU probe (up to PROBE_N points, read back a few frames late).
import { landHeight } from './world.js';

export const PROBE_N = 64;

// models (assets/world/raw/*.glb): length (m) of the longest axis, draft, orientation fix,
// and how the vertex shader animates it (1 = side-to-side swim, 2 = up-down swim, 3 = wing flap)
export const MODELS = {
  sailboat: { len: 11, draft: 2.5, flip: false, yaw: 0, anim: 0 },
  fishingboat: { len: 18, draft: 2.3, flip: false, yaw: 0, anim: 0 },
  motorboat: { len: 20, draft: 1.5, flip: false, yaw: 0, anim: 0 },
  cargoship: { len: 190, draft: 9, flip: false, yaw: 0, anim: 0 },
  shark: { len: 3.8, draft: 0, flip: false, yaw: 0, anim: 1 },
  dolphin: { len: 2.6, draft: 0, flip: false, yaw: 0, anim: 2 },
  whale: { len: 13, draft: 0, flip: false, yaw: 0, anim: 2 },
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
  const dolphins = [0, 1, 2, 3, 4].map((i) => add('dolphin', { slot: i, ph: r() * 6.28, per: 5.5 + r() * 2.5, lat: [-7, 6, -12, 11, -2][i], fwd: [6, 4, -1, -3, 10][i] }));
  const whale = add('whale', {});
  const fishes = [0, 1, 2, 3, 4, 5].map((i) => add('fish', { ph: r() * 40, lat: (r() - 0.5) * 90, fwd: 20 + r() * 80 }, 0));
  const gulls = [];
  for (let i = 0; i < 10; i++) gulls.push(add('gull', { rad: 18 + r() * 45, hgt: 14 + r() * 26, w: (0.18 + r() * 0.2) * (r() < 0.5 ? -1 : 1), ph: r() * 6.28, aft: 10 + r() * 40, flap: 3.2 + r() * 1.2 }, 0));
  const fishPhase = fishes.map(() => 0);

  // centres that drift lazily after the ship (animals that "live" near where you are)
  const lazy = { sx: 0, sz: 0, init: false };

  const H = new Float32Array(PROBE_N);
  const pts = new Float32Array(PROBE_N * 2);
  const hAt = (a, k = 0) => H[a.p0 + k] || 0;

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

    // dolphins: ride the bow wave when the ship is under way, leaping every few seconds
    const sp = Math.abs(ship.speed);
    for (const a of dolphins) {
      let x, z, yaw;
      if (sp > 2.2) {
        const bow = 33;
        x = ship.x + fx * (bow + a.fwd + Math.sin(t * 0.3 + a.ph) * 3) + px * (a.lat + Math.sin(t * 0.21 + a.ph) * 2);
        z = ship.z + fz * (bow + a.fwd + Math.sin(t * 0.3 + a.ph) * 3) + pz * (a.lat + Math.sin(t * 0.21 + a.ph) * 2);
        yaw = ship.heading;
      } else {
        const ang = a.ph + t * 0.12;
        x = lazy.sx - px * 45 + Math.cos(ang) * 25 + a.lat; z = lazy.sz - pz * 45 + Math.sin(ang) * 25 + a.fwd;
        yaw = yawOf(-Math.sin(ang), Math.cos(ang));
      }
      a.x = x; a.z = z; a.yaw = yaw;
      pts[a.p0 * 2] = x; pts[a.p0 * 2 + 1] = z;
      const u = ((t + a.ph * 3) % a.per) / 1.15;             // leap takes 1.15 s of every period
      const b = bnd('dolphin'), hgt = b.max[1] - b.min[1];
      if (u < 1) {
        const lift = 4 * u * (1 - u);
        a.y = hAt(a) - hgt * 0.5 - 1.2 + lift * (2.6 + hgt);
        const sv = Math.max(sp, 4);
        a.pitch = Math.atan2((1 - 2 * u) * 4 * (2.6 + hgt) / 1.15, sv);
      } else {
        a.y = hAt(a) - hgt - 1.6;                            // swimming just under the surface
        a.pitch = 0;
      }
      a.roll = 0;
      a.anim[1] = t * 7; a.anim[2] = 0.06;
    }

    // humpback: surfaces for a few breaths 250 m off the port side, then dives with its fluke up
    {
      const a = whale, per = 70, u = (t + 20) % per, b = bnd('whale'), hgt = b.max[1] - b.min[1];
      const cx = lazy.sx - px * 260 + fx * 80, cz = lazy.sz - pz * 260 + fz * 80;
      const dir = ship.heading + 0.6;
      const along = (u - 10) * 1.6;
      a.x = cx + Math.cos(dir) * along; a.z = cz - Math.sin(dir) * along; a.yaw = dir;
      pts[a.p0 * 2] = a.x; pts[a.p0 * 2 + 1] = a.z;
      const w = hAt(a);
      if (u < 14) {                                          // rolling along the surface, back showing
        const roll = Math.sin(u / 14 * Math.PI * 3);
        a.y = w - hgt * 0.78 + 0.25 * roll; a.pitch = -0.05 * roll;
      } else if (u < 20) {                                   // the dive: arch, then the fluke rises
        const d = (u - 14) / 6;
        a.pitch = -0.95 * Math.sin(d * Math.PI * 0.5) ** 1.5;
        a.y = w - hgt * 0.78 - d * d * 9 + Math.sin(d * Math.PI) * 2.5;
      } else { a.y = w - 60; a.pitch = 0; }
      a.roll = 0;
      a.anim[1] = t * 1.6; a.anim[2] = 0.05;
    }

    // tuna: now and then one clears the water near the ship
    fishes.forEach((a, i) => {
      const per = 9 + (i % 3) * 4, u = ((t + a.ph) % per) / 0.75;
      if (u >= 1) { a.y = -40; fishPhase[i] = 0; return; }
      if (!fishPhase[i]) { fishPhase[i] = 1; a.bx = ship.x + fx * a.fwd + px * a.lat; a.bz = ship.z + fz * a.fwd + pz * a.lat; a.byaw = ship.heading + (Math.sin(a.ph * 7) * 1.2); }
      a.x = a.bx + Math.cos(a.byaw) * u * 3; a.z = a.bz - Math.sin(a.byaw) * u * 3; a.yaw = a.byaw;
      a.y = -0.6 + 4 * u * (1 - u) * 1.4; a.pitch = Math.atan2((1 - 2 * u) * 4 * 1.4 / 0.75, 4); a.roll = 0;
      a.anim[1] = t * 14; a.anim[2] = 0.1;
    });

    // gulls: wheeling over the wake, flapping in bursts and gliding, banking into the turn
    for (const a of gulls) {
      const cx = ship.x - fx * a.aft, cz = ship.z - fz * a.aft;
      const ang = a.ph + t * a.w;
      a.x = cx + Math.cos(ang) * a.rad; a.z = cz + Math.sin(ang) * a.rad;
      a.y = a.hgt + Math.sin(t * 0.4 + a.ph) * 3;
      const s = Math.sign(a.w);
      a.yaw = yawOf(-Math.sin(ang) * s, Math.cos(ang) * s);
      const v = Math.abs(a.w) * a.rad;
      a.roll = -s * Math.atan(v * v / (a.rad * 9.81)) * 0.8;
      a.pitch = Math.cos(t * 0.4 + a.ph) * 0.08;
      const flapping = Math.sin(t * 0.35 + a.ph * 2) > -0.1;
      a.anim[1] = t * a.flap * 6.283; a.anim[2] = flapping ? 0.35 : 0.02;
    }

    // nothing on land: hide anything (animals) whose spot is ashore
    for (const a of actors) a.vis = a.route ? true : landHeight(a.x, a.z) < -3;
    return pts;
  }
  function setHeights(arr) { H.set(arr.subarray(0, PROBE_N)); }
  return { actors, update, setHeights, probes: () => probes };
}
