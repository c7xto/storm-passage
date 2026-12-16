// Our ship's lights: COLREG navigation lights as sprites (with sector fade and halos that grow in wet air),
// deck floodlights and an optional searchlight (volumetric cones, see beams.js), and a funnel exhaust plume
// (sprites). Called once per frame from main.js; appends light/plume sprites to the spray buffer.
export const PLUME_N = 44;
const D2R = Math.PI / 180;
const sm = (x) => { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x); };

export function makeLights({ beams, P, S, cam, qs, nightK, spray, ship, rot, time }) {
  const plume = [];
  let mast = null, mastOf = null;
  let info = null, emitAcc = 0, seed = 7;
  const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  const search = () => (qs.get('search') === '1') || P.searchlight > 0;

  function step(dt, a, sprayN) {
    const sh = ship();
    const nk = nightK(), storm = P.storm || 0, rain = P.rain || 0;
    if (!sh || !sh.bounds) return sprayN;
    const b = sh.bounds, R = rot(), hgt = b.max[1] - b.min[1], d = spray().data;
    const wp = (x, y, z) => [R[0] * x + R[4] * y + R[8] * z + S.x, R[1] * x + R[5] * y + R[9] * z + S.heave, R[2] * x + R[6] * y + R[10] * z + S.z];
    const wd = (x, y, z) => [R[0] * x + R[4] * y + R[8] * z, R[1] * x + R[5] * y + R[9] * z, R[2] * x + R[6] * y + R[10] * z];
    const unit = (v) => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
    const zStb = (R[8] * a.px + R[10] * a.pz) > 0 ? 1 : -1;     // which model side is starboard
    // masthead light: at the highest point of the model (the mast top), found once
    if (mastOf !== sh) {
      mastOf = sh; mast = [b.max[0] * 0.15, b.max[1], 0];
      const v = sh.verts;
      if (v) { let hy = -1e9; for (let k = 0; k < v.length; k += 13) if (v[k + 1] > hy) { hy = v[k + 1]; mast = [v[k], hy, v[k + 2]]; } }
    }
    // wet air around a lamp: rain, spray in a gale, thin visibility
    const vis = P.visibility || 20000;
    const wet = Math.min(1, rain * 0.9 + storm * 0.35 + Math.max(0, 1 - vis / 9000) * 0.7);
    const I = Math.max(nk, storm * 0.5);
    const on = (nk > 0.02 || storm > 0.5);
    const list = [];
    const nav = [];
    if (on) {
      // COLREGs sectors: masthead 225 deg (dead ahead to 22.5 abaft each beam), sidelights 112.5 deg each, stern 135 deg
      const lamps = [
        [wp(mast[0], mast[1] - 0.5, mast[2]), 0, 'ahead'],   // on the mast top (it hung in the air ahead of the mast)
        [wp(b.max[0] * 0.72, b.min[1] + hgt * 0.55, -zStb * b.max[2] * 0.95), 1, 'port'],
        [wp(b.max[0] * 0.72, b.min[1] + hgt * 0.55, zStb * b.max[2] * 0.95), 2, 'stbd'],
        [wp(b.min[0] * 0.98, b.min[1] + hgt * 0.32, 0), 0, 'astern'],
        [wp(b.max[0] * 0.15, b.min[1] + hgt * 0.62, 0), 3, 'all'],
      ];
      let q = sprayN * 8;
      for (const [p, ci, arc] of lamps) {
        const dx = cam.x - p[0], dz = cam.z - p[2], dl = Math.hypot(dx, dz) || 1;
        const ca = (dx * a.fx + dz * a.fz) / dl, side = (dx * a.px + dz * a.pz) / dl;
        const E = 0.045;   // soft edge of the sector (about 2.5 deg)
        const fwd = sm((ca + 0.3827) / E), aft = sm((-0.3827 - ca) / E);
        const w = arc === 'all' ? 1 : arc === 'ahead' ? fwd : arc === 'astern' ? aft
          : arc === 'port' ? fwd * sm((0.03 - side) / 0.06) : fwd * sm((side + 0.03) / 0.06);
        if (w < 0.01) continue;
        // by day a lit lamp is only a small point: no glare halo, no wet-air veil
        const day = 1 - Math.min(1, nk * 1.5);
        const sz = (0.6 + dl * 0.004) * (1 - 0.7 * day);
        const code = ci + Math.min(0.9, wet * 0.9 * (1 - 0.9 * day));
        const pw = I * w * (ci === 3 ? 0.5 : 1) * (1 - 0.6 * day);
        d[q] = p[0]; d[q + 1] = p[1]; d[q + 2] = p[2]; d[q + 3] = sz; d[q + 4] = pw; d[q + 5] = 10 + code; d[q + 6] = 0; d[q + 7] = 0;
        q += 8; sprayN++;
        d[q] = p[0]; d[q + 1] = -p[1]; d[q + 2] = p[2]; d[q + 3] = sz * 2.5; d[q + 4] = pw * 0.7; d[q + 5] = 20 + code; d[q + 6] = 0; d[q + 7] = 0;
        q += 8; sprayN++;
        nav.push({ arc, p, w });
      }
      // deck floodlights on the aft face of the wheelhouse, aimed over the working deck
      const deckLocal = P.deckY || 3.3, deckY = deckLocal + S.heave;        // working-deck height, world (approx.)
      const fl = [[1.0, hgt * 0.60, 4.2], [1.0, hgt * 0.60, -4.2], [-9, hgt * 0.5, 5.6], [-9, hgt * 0.5, -5.6]];
      for (let i = 0; i < 4; i++) {
        const [fx, fy, fz] = fl[i];
        const p = wp(fx, b.min[1] + fy, fz);
        const tx = i < 2 ? -16 : -22, tz = fz * 0.2;
        const dir = unit(wd(tx - fx, deckLocal - (b.min[1] + fy), tz - fz));
        const h = p[1] - deckY;
        const len = Math.min(60, h / Math.max(-dir[1], 0.2) * 1.15);
        // in daylight (storm by day) the lamps are on but their beams barely show against the daylight
        list.push({ p, d: dir, half: 24 * D2R, len, col: [1, 0.93, 0.78], power: Math.max(nk, storm * 0.15) * 0.9, soft: 0.3, floor: deckY, deck: true });
      }
      if (search()) {
        const yaw = 0.25 * Math.sin(time() / 6.0);
        const ca2 = Math.cos(yaw), sa2 = Math.sin(yaw);
        const p = wp(b.max[0] * 0.2, b.min[1] + hgt * 0.8, 0);
        const dir = unit(wd(ca2, -0.09, sa2));
        list.push({ p, d: dir, half: 2.4 * D2R, len: 260, col: [1, 0.97, 0.9], power: Math.max(nk, 0.5 * storm) * 2.2, soft: 1, floor: 0, deck: false });
      }
    }
    beams.set(on ? list : []);
    // ---- funnel exhaust: a wind-driven plume ----
    // exhaust uptakes at the aft end of the wheelhouse roof (the model has no funnel of its own)
    const fp = wp(3.0, b.min[1] + hgt * 0.74, 0);
    const wx = Math.cos(P.windDir * D2R), wz = Math.sin(P.windDir * D2R), ws = P.windSpeed * (P.gust || 1);
    const sp = P.shipSpeed || 0;
    emitAcc += dt * 5;
    while (emitAcc >= 1 && plume.length < PLUME_N) {
      emitAcc -= 1;
      plume.push({ x: fp[0], y: fp[1], z: fp[2], vx: a.fx * sp + wx * ws * 0.2, vy: 2.5 + rnd(), vz: a.fz * sp + wz * ws * 0.2,
        age: 0, life: 7 + rnd() * 2, size: 0.9, seed: rnd() });
    }
    emitAcc = Math.min(emitAcc, 1);
    const k = 1 - Math.exp(-dt / 2.0), kv = 1 - Math.exp(-dt / 1.6);
    let q = sprayN * 8;
    for (let i = plume.length - 1; i >= 0; i--) {
      const s = plume[i];
      s.age += dt;
      if (s.age > s.life) { plume.splice(i, 1); continue; }
      s.vx += (wx * ws * 0.85 - s.vx) * k; s.vz += (wz * ws * 0.85 - s.vz) * k;
      s.vy += (0.5 - s.vy) * kv;
      s.x += s.vx * dt; s.y += s.vy * dt; s.z += s.vz * dt;
      const u = s.age / s.life;
      // a light diesel haze, visible from the uptake on (not a black cloud that appears in mid-air)
      // strong wind tears it up and thins it fast
      const al = Math.min(1, s.age / 0.3) * (1 - u) * (1 - u) * 0.2 / (1 + ws / 18);
      d[q] = s.x; d[q + 1] = s.y; d[q + 2] = s.z; d[q + 3] = 1.4 + 6.0 * Math.sqrt(u) * (1 + ws / 30); d[q + 4] = al; d[q + 5] = 30 + s.seed * 0.99; d[q + 6] = 0; d[q + 7] = 0;
      q += 8; sprayN++;
    }
    info = { on, wet, bounds: b, nav, beams: list.map((l) => ({ p: l.p, d: l.d, half: l.half, len: l.len })), funnel: fp, deckY: P.deckY || 3.3 };
    return sprayN;
  }
  step.info = () => info;
  return step;
}
