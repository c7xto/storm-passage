// Spray and spindrift particles, simulated on the CPU.
// Droplets: small sharp drops churned up all along the waterline while under way, densest at the
// bow, with bursts when the bow plunges into a sea. Mist: a few light sheets at the stem only.
// Kinds travel in the seed: 0..1 mist and spindrift, 2..3 droplets.
// Spindrift: in strong wind, spray torn off crests and blown downwind near the camera.
export function makeSpray(N = 3000) {
  const p = new Float32Array(N * 12);   // x y z vx vy vz age life size seed streak frame (1 = ship frame, on deck)
  const out = new Float32Array(N * 8);
  let n = 0, acc = 0, accC = 0, accW = 0, accG = 0, accA = 0, accP = 0, seedK = 1;
  const rnd = () => { seedK = (seedK * 16807) % 2147483647; return seedK / 2147483647; };
  function emit(x, y, z, vx, vy, vz, life, size, streak = 0, kind = 0, frame = 0) {
    if (n >= N) return;
    const o = n * 12;
    p[o + 11] = frame;
    p[o] = x; p[o + 1] = y; p[o + 2] = z; p[o + 3] = vx; p[o + 4] = vy; p[o + 5] = vz;
    p[o + 6] = 0; p[o + 7] = life; p[o + 8] = size; p[o + 9] = (kind === 2 ? 2 : kind === 4 ? 4 : 0) + rnd() * 0.99; p[o + 10] = streak + (kind === 1 ? 2 : 0);
    n++;
  }
  // [swarm:motion] water on deck, ship frame: gravity tilts with pitch and roll, the deck holds it inside the
  // bulwarks, a step up (superstructure) throws it back and outboard, past the side it falls overboard
  function deckStep(o, dt, s) {
    const R = s.R, pr = s.prof;
    if (!R || !pr) { p[o + 7] = 0; return; }
    const g = 9.81, gx = -g * R[1], gy = -g * R[5], gz = -g * R[9];
    p[o + 3] += gx * dt; p[o + 4] += gy * dt; p[o + 5] += gz * dt;
    const x0 = p[o], nx = p[o] + p[o + 3] * dt;
    let y = p[o + 1] + p[o + 4] * dt, z = p[o + 2] + p[o + 5] * dt;
    const i = pr.bin(nx), hw = pr.half[i], fl = pr.deck[i] - 0.9;
    if (Math.abs(z) < hw) {
      if (fl > y + 1.2 && fl > pr.deck[pr.bin(x0)] + 1.0 - 0.9) {   // ran into a wall: splash back and outboard
        p[o + 3] *= -0.25; p[o + 5] += Math.sign(z || 1) * 2.5; p[o + 4] = Math.max(p[o + 4], 1.2);
      } else {
        p[o] = nx;
        if (y < fl) { y = fl; p[o + 4] = Math.max(0, p[o + 4]); const f = Math.max(0, 1 - 1.8 * dt); p[o + 3] *= f; p[o + 5] *= f; }
      }
    } else p[o] = nx;
    p[o + 1] = y; p[o + 2] = z;
    if (y < pr.keel[i] - 1 || y < -6) p[o + 7] = 0;   // gone into the sea
  }
  function update(dt, s) {
    dt = Math.min(dt, 0.05);
    // bow: downward speed of the stem relative to the ship's mean motion
    const bowV = s.vh + s.vp * s.hl * 0.85;
    const plunge = Math.max(0, -bowV - 0.6) * Math.min(1, s.speed / 3 + 0.3);
    const cruise = Math.max(0, s.speed - 4.5) * 0.4 * Math.min(1, s.hs / 1.5);
    // a point on the waterline: u metres ahead of the centre (waterplane narrows to the stem)
    const hullPt = (u, side) => {
      const fu = Math.min(1, Math.max(0, (u - s.hl * 0.3) / (s.hl * 0.62)));
      const v = side * (s.hb * 0.9 * Math.sqrt(Math.max(0, 1 - fu * fu)) + 0.2);
      return [s.x + s.fx * u + s.px * v, s.z + s.fz * u + s.pz * v, fu];
    };
    // churn: droplets thrown off the bow wave along the sides, more with speed and sea state
    accC += Math.max(0, s.speed - 0.8) * (160 + 90 * Math.min(3, s.hs)) * dt;
    while (accC >= 1) {
      accC -= 1;
      const side = rnd() < 0.5 ? -1 : 1, r = rnd();
      const [x, z, fu] = hullPt(s.hl * (0.97 - 1.2 * r * r), side);
      const k = 0.4 + 0.9 * fu + 0.12 * s.speed;
      const out = (0.3 + 1.4 * rnd()) * k, up = (0.3 + 1.8 * rnd() * rnd()) * k, fw = s.speed * (0.72 + 0.25 * rnd());
      emit(x, 0.15 + s.heave + 0.4 * rnd(), z, s.fx * fw + s.px * side * out, up, s.fz * fw + s.pz * side * out,
        0.3 + 0.6 * rnd(), 0.012 + 0.03 * rnd(), 0, 2);
    }
    // plunge: a burst of drops from the stem and forward sides, and a little mist at the stem
    acc += (plunge * plunge * 900 + cruise * 25) * dt;
    while (acc >= 1) {
      acc -= 1;
      const side = rnd() < 0.5 ? -1 : 1;
      const k = 0.5 + Math.min(1.5, plunge) + rnd() * 0.6;
      for (let j = 0; j < 12; j++) {
        const [x, z] = hullPt(s.hl * (0.6 + 0.37 * rnd()), side);
        const out = (1.5 + 4.5 * rnd()) * k, up = (2.5 + 7 * rnd()) * k, fw = s.speed * (0.6 + 0.3 * rnd());
        emit(x, 0.4 + s.heave, z, s.fx * fw + s.px * side * out, up, s.fz * fw + s.pz * side * out, 0.8 + 1.0 * rnd(), 0.02 + 0.05 * rnd(), 0, 2);
      }
      if (rnd() < 0.75) {
        const [x, z] = hullPt(s.hl * (0.82 + 0.13 * rnd()), side);
        const out = (1 + 2 * rnd()) * k, up = (1.5 + 3 * rnd()) * k, fw = s.speed * 0.7;
        emit(x, 0.6 + s.heave, z, s.fx * fw + s.px * side * out, up, s.fz * fw + s.pz * side * out, 1.0 + 0.8 * rnd(), 0.9 + 1.0 * rnd(), 0, 1);
      }
    }
    // [swarm:motion] slam: the flare hits the sea and throws a white sheet out and up from both bows;
    // most of it is drops and drop clusters (white mass), only a little light mist at the stem
    const R = s.R, pr = s.prof;
    if (s.slam > 0) {
      const I = s.slam, k0 = 0.7 + 0.5 * I;
      for (let j = 0; j < 1100 * I; j++) {
        const side = rnd() < 0.5 ? -1 : 1, clump = rnd() < 0.3;
        const [x, z] = hullPt(s.hl * (0.6 + 0.38 * Math.sqrt(rnd())), side);
        const k = k0 * (0.35 + 0.65 * rnd());
        const out = (3 + 8 * rnd()) * k, up = (7 + 14 * rnd()) * k, fw = s.speed * (0.55 + 0.3 * rnd());
        emit(x, 0.3 + s.heave + 1.2 * rnd(), z, s.fx * fw + s.px * side * out, up, s.fz * fw + s.pz * side * out,
          clump ? 1.0 + 1.2 * rnd() : 1.6 + 1.8 * rnd(), clump ? 0.5 + 1.1 * rnd() : 0.025 + 0.05 * rnd(), 0, clump ? 4 : 2);
      }
      for (let j = 0; j < 8 * I; j++) {
        const side = rnd() < 0.5 ? -1 : 1, [x, z] = hullPt(s.hl * (0.8 + 0.15 * rnd()), side);
        const out = (1.5 + 3 * rnd()) * k0, up = (3 + 4 * rnd()) * k0, fw = s.speed * 0.6;
        emit(x, 1 + s.heave, z, s.fx * fw + s.px * side * out, up, s.fz * fw + s.pz * side * out, 1.4 + rnd(), 1.4 + 1.4 * rnd(), 0, 1);
      }
    }
    // green water: sea over the bow bulwark (and over the low aft deck), simulated on deck in the ship frame
    if (R && pr && s.b) {
      const bx = s.b.max[0], ax = s.b.min[0];
      accG += Math.min(3, s.green) * (40 + 30 * Math.max(0, s.vrel)) * dt;
      while (accG >= 1) {
        accG -= 1;
        const x = bx * (0.9 + 0.06 * rnd()), i = pr.bin(x), hw = pr.half[i] || 1;
        const vin = 2 + Math.max(0, s.vrel) * 0.8 + s.speed * 0.5;
        emit(x, pr.deck[i] + 0.2 + 0.6 * rnd(), (rnd() * 2 - 1) * hw * 0.9, -vin * (0.6 + 0.5 * rnd()), 1 + 2.5 * rnd(), (rnd() * 2 - 1) * 1.5,
          2.0 + 1.5 * rnd(), 0.35 + 0.5 * rnd(), 0, 4, 1);
      }
      accA += Math.min(2, s.greenAft) * 60 * dt;
      while (accA >= 1) {
        accA -= 1;
        const x = ax * (0.6 + 0.35 * rnd()), i = pr.bin(x), hw = pr.half[i] || 1, side = rnd() < 0.5 ? -1 : 1;
        emit(x, pr.deck[i] + 0.1 + 0.4 * rnd(), side * hw * 0.95, (rnd() - 0.5) * 2, 0.5 + 1.5 * rnd(), -side * (1.5 + 2.5 * rnd()),
          2.0 + 1.5 * rnd(), 0.35 + 0.5 * rnd(), 0, 4, 1);
      }
    }
    // propeller churn: water boiling up at the stern, thrown aft going ahead, along the hull going astern
    if (s.b && s.churn > 0.05) {
      accP += s.churn * 140 * dt;
      const dir = s.thr < -0.02 ? 1 : -1;
      while (accP >= 1) {
        accP -= 1;
        const side = rnd() * 2 - 1, back = -s.hl * 0.98 - (dir < 0 ? 6 * rnd() : 1.5 * rnd());
        const x = s.x + s.fx * back + s.px * side * s.hb * 0.6, z = s.z + s.fz * back + s.pz * side * s.hb * 0.6;
        const fw = s.sv + dir * (2 + 4 * rnd()) * Math.min(1, s.churn);
        emit(x, 0.1 + s.heave * 0.5, z, s.fx * fw + s.px * side * 1.2, 0.8 + 2.2 * rnd() * rnd(), s.fz * fw + s.pz * side * 1.2,
          0.5 + 0.6 * rnd(), rnd() < 0.3 ? 0.3 + 0.5 * rnd() : 0.02 + 0.04 * rnd(), 0, rnd() < 0.3 ? 4 : 2);
      }
    }
    // spindrift: grows with the cube of the wind over the threshold for spray (~14 m/s)
    const wx = s.wx, wz = s.wz, W = s.wind;
    accW += Math.max(0, W - 14) ** 2 * 2.5 * dt;
    while (accW >= 1) {
      accW -= 1;
      const a = rnd() * Math.PI * 2, r = 25 + 320 * Math.sqrt(rnd());
      const x = s.cx + Math.cos(a) * r, z = s.cz + Math.sin(a) * r;
      emit(x, 0.3 + 1.6 * rnd(), z, wx * W * 0.6, 0.4 + rnd() * 1.0, wz * W * 0.6, 1.0 + 1.6 * rnd(), 1.0 + 2.2 * rnd(), 1, 0);
    }
    // integrate: gravity, air drag towards the wind, remove dead or fallen particles
    for (let i = 0; i < n; i++) {
      const o = i * 12;
      p[o + 6] += dt;
      if (p[o + 6] > p[o + 7] || (p[o + 11] === 0 && p[o + 1] < -1.5)) {
        const last = (n - 1) * 12;
        for (let k = 0; k < 12; k++) p[o + k] = p[last + k];
        n--; i--; continue;
      }
      if (p[o + 11] === 1) { deckStep(o, dt, s); continue; }
      const drag = (p[o + 9] >= 4 ? 0.4 : p[o + 9] >= 2 ? 0.25 : 1.2) * dt;   // drops and spume are heavy: little drag
      p[o + 3] += (wx * W * 0.8 - p[o + 3]) * drag;
      p[o + 5] += (wz * W * 0.8 - p[o + 5]) * drag;
      p[o + 4] -= 9.81 * dt * (p[o + 9] >= 2 ? 1.0 : 0.8);
      p[o] += p[o + 3] * dt; p[o + 1] += p[o + 4] * dt; p[o + 2] += p[o + 5] * dt;
    }
    for (let i = 0; i < n; i++) {
      const o = i * 12, t = p[o + 6] / p[o + 7], q = i * 8;
      out[q] = p[o]; out[q + 1] = p[o + 1]; out[q + 2] = p[o + 2];
      if (p[o + 11] === 1 && R) {                    // ship frame -> world
        const x = p[o], y = p[o + 1], z = p[o + 2];
        out[q] = R[0] * x + R[4] * y + R[8] * z + s.sx; out[q + 1] = R[1] * x + R[5] * y + R[9] * z + s.heave; out[q + 2] = R[2] * x + R[6] * y + R[10] * z + s.sz;
      }
      const spume = p[o + 9] >= 4, drop = !spume && p[o + 9] >= 2, mist = p[o + 10] >= 2, streak = mist ? 0 : p[o + 10];
      out[q + 3] = drop ? p[o + 8] : p[o + 8] * (spume ? 0.7 + 0.9 * t : 0.6 + 1.6 * t);   // mist, spindrift and spume spread as they age
      out[q + 4] = drop ? Math.min(1, (1 - t) * 4) * 0.75                 // drops stay solid, then vanish into the sea
        : spume ? Math.min(1, t * 14) * (1 - t) ** 1.4 * 0.9              // white water mass: dense, breaks up
        : Math.min(1, t * 8) * (1 - t) ** 1.2 * (mist ? 0.5 : 0.85);
      out[q + 5] = p[o + 9];
      out[q + 6] = streak * p[o + 3]; out[q + 7] = streak * p[o + 5];   // streak along the wind (spindrift)
    }
    return n;
  }
  // [swarm:motion] a world-space splash of n drops (for animals, objects hitting the sea)
  function splash(x, y, z, cnt = 60, up = 4) {
    for (let j = 0; j < cnt; j++) {
      const a = rnd() * 6.283, r = (0.4 + rnd()) * up * 0.35;
      emit(x, y, z, Math.cos(a) * r, up * (0.4 + 0.8 * rnd()), Math.sin(a) * r, 0.6 + 0.8 * rnd(), rnd() < 0.35 ? 0.08 + 0.12 * rnd() : 0.02 + 0.04 * rnd(), 0, 2);
    }
  }
  return { update, splash, data: out, max: N };
}
