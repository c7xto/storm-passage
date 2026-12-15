// Spray and spindrift particles, simulated on the CPU and drawn as soft lit sheets.
// Bow spray: thrown up and outward when the bow plunges into a sea, more at speed.
// Spindrift: in strong wind, spray torn off crests and blown downwind near the camera.
export function makeSpray(N = 3000) {
  const p = new Float32Array(N * 11);   // x y z vx vy vz age life size seed streak
  const out = new Float32Array(N * 8);
  let n = 0, acc = 0, accW = 0, seedK = 1;
  const rnd = () => { seedK = (seedK * 16807) % 2147483647; return seedK / 2147483647; };
  function emit(x, y, z, vx, vy, vz, life, size, streak = 0) {
    if (n >= N) return;
    const o = n * 11;
    p[o] = x; p[o + 1] = y; p[o + 2] = z; p[o + 3] = vx; p[o + 4] = vy; p[o + 5] = vz;
    p[o + 6] = 0; p[o + 7] = life; p[o + 8] = size; p[o + 9] = rnd(); p[o + 10] = streak;
    n++;
  }
  function update(dt, s) {
    dt = Math.min(dt, 0.05);
    // bow: downward speed of the stem relative to the ship's mean motion
    const bowV = s.vh + s.vp * s.hl * 0.85;
    const plunge = Math.max(0, -bowV - 0.6) * Math.min(1, s.speed / 3 + 0.3);
    const cruise = Math.max(0, s.speed - 4.5) * 0.4 * Math.min(1, s.hs / 1.5);
    acc += (plunge * plunge * 900 + cruise * 25) * dt;
    while (acc >= 1) {
      acc -= 1;
      const side = rnd() < 0.5 ? -1 : 1, u = s.hl * (0.55 + 0.37 * rnd());
      const fu = Math.min(1, Math.max(0, (u - s.hl * 0.3) / (s.hl * 0.62))), v = side * s.hb * 0.9 * Math.sqrt(Math.max(0, 1 - fu * fu));
      const k = 0.5 + Math.min(1.5, plunge) + rnd() * 0.6;
      const out = (2 + 5 * rnd()) * k, up = (3 + 8 * rnd()) * k, fw = s.speed * (0.6 + 0.3 * rnd());
      emit(s.x + s.fx * u + s.px * v, 0.6 + s.heave, s.z + s.fz * u + s.pz * v,
        s.fx * fw + s.px * side * out, up, s.fz * fw + s.pz * side * out, 1.0 + 1.4 * rnd(), 0.8 + 1.2 * rnd());
      if (rnd() < 0.5) emit(s.x + s.fx * u + s.px * v, 0.4 + s.heave, s.z + s.fz * u + s.pz * v, s.fx * fw + s.px * side * out * 0.5, up * 0.45, s.fz * fw + s.pz * side * out * 0.5, 1.6 + rnd(), 2.0 + 2.0 * rnd());
    }
    // spindrift: grows with the cube of the wind over the threshold for spray (~14 m/s)
    const wx = s.wx, wz = s.wz, W = s.wind;
    accW += Math.max(0, W - 14) ** 2 * 2.5 * dt;
    while (accW >= 1) {
      accW -= 1;
      const a = rnd() * Math.PI * 2, r = 25 + 320 * Math.sqrt(rnd());
      const x = s.cx + Math.cos(a) * r, z = s.cz + Math.sin(a) * r;
      emit(x, 0.3 + 1.6 * rnd(), z, wx * W * 0.6, 0.4 + rnd() * 1.0, wz * W * 0.6, 1.0 + 1.6 * rnd(), 1.0 + 2.2 * rnd(), 1);
    }
    // integrate: gravity, air drag towards the wind, remove dead or fallen particles
    for (let i = 0; i < n; i++) {
      const o = i * 11;
      p[o + 6] += dt;
      if (p[o + 6] > p[o + 7] || p[o + 1] < -1.5) {
        const last = (n - 1) * 11;
        for (let k = 0; k < 11; k++) p[o + k] = p[last + k];
        n--; i--; continue;
      }
      const drag = 1.2 * dt;
      p[o + 3] += (wx * W * 0.8 - p[o + 3]) * drag;
      p[o + 5] += (wz * W * 0.8 - p[o + 5]) * drag;
      p[o + 4] -= 9.81 * dt * 0.8;
      p[o] += p[o + 3] * dt; p[o + 1] += p[o + 4] * dt; p[o + 2] += p[o + 5] * dt;
    }
    for (let i = 0; i < n; i++) {
      const o = i * 11, t = p[o + 6] / p[o + 7], q = i * 8;
      out[q] = p[o]; out[q + 1] = p[o + 1]; out[q + 2] = p[o + 2];
      out[q + 3] = p[o + 8] * (0.6 + 1.6 * t);                       // sheets spread as they age
      out[q + 4] = Math.min(1, t * 8) * (1 - t) ** 1.2 * 0.85;         // alpha
      out[q + 5] = p[o + 9];
      out[q + 6] = p[o + 10] * p[o + 3]; out[q + 7] = p[o + 10] * p[o + 5];   // streak along the wind (spindrift)
    }
    return n;
  }
  return { update, data: out, max: N };
}
