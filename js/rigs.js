// Camera rigs: functions of time (s) -> orbit around the ship.
// az: degrees around the ship measured from its bow (0 = in front of the bow, 180 = behind
// the stern, 90 = starboard side), el: elevation (deg), dist: metres, fov: vertical deg,
// ty: height of the look-at point above the waterline.
const ease = (x) => x * x * (3 - 2 * x);
function keys(list) {
  return (t) => {
    let i = 0;
    while (i < list.length - 2 && t > list[i + 1].t) i++;
    const a = list[i], b = list[i + 1];
    const u = ease(Math.min(1, Math.max(0, (t - a.t) / (b.t - a.t))));
    const o = {};
    for (const k of ['az', 'el', 'dist', 'fov', 'ty']) o[k] = a[k] + (b[k] - a[k]) * u;
    return o;
  };
}

export const RIGS = {
  // Reel: one slow orbit like a hand-dragged orbit camera, cut at 11.7 s to the strike.
  reel: (t) => {
    if (t < 11.7) {
      return keys([
        { t: 0.0, az: 60, el: 7, dist: 95, fov: 46, ty: 7 },
        { t: 3.2, az: 150, el: 5, dist: 80, fov: 48, ty: 8 },
        { t: 4.6, az: 178, el: 4, dist: 72, fov: 50, ty: 9 },
        { t: 6.8, az: 250, el: 6, dist: 92, fov: 48, ty: 7 },
        { t: 9.0, az: 310, el: 7, dist: 105, fov: 44, ty: 6 },
        { t: 11.7, az: 350, el: 7, dist: 110, fov: 44, ty: 6 },
      ])(t);
    }
    return keys([
      { t: 11.7, az: 282, el: 5, dist: 125, fov: 46, ty: 11 },
      { t: 13.5, az: 300, el: 6, dist: 105, fov: 46, ty: 8 },
      { t: 16.2, az: 335, el: 10, dist: 92, fov: 46, ty: 6 },
    ])(t);
  },
  still: (t) => ({ az: 150, el: 6, dist: 70, fov: 46, ty: 8 }),
};

// ---- film shots for reel v3 (?reel=1&film=<name>&rig=film_<name>) ----
// wx: weather at t = 0 (through the UI controls, so storm, rain and mist follow);
// ev: [time, fn(api)] fired once; api = { tween(to, dur), set(k, v), strike(delay, at), P }
// a point fixed to the ship: fwd metres ahead of the centre, lat to starboard, y above the water
const onShip = (fwd, lat, y) => () => {
  const S = globalThis.SIM.ship(), h = globalThis.SIM.P.shipHeading * Math.PI / 180;
  const fx = Math.cos(h), fz = -Math.sin(h), px = Math.sin(h), pz = Math.cos(h);
  return [S.x + fx * fwd + px * lat, y, S.z + fz * fwd + pz * lat];
};
const aim = (k, tg) => (t) => ({ ...k(t), target: tg });
export const FILM = {
  // hook: dusk storm, low at the bow quarter, the bolt finds the mast
  hook: { wx: { windSpeed: 24, swellHs: 4.0, clouds: 0.95, sunElev: 3 }, throttle: 0.45,
    cam: keys([{ t: 0, az: 35, el: 3, dist: 70, fov: 50, ty: 14 }, { t: 2, az: 40, el: 4, dist: 60, fov: 50, ty: 15 }]),
    ev: [[0.35, (a) => a.strike(0.0)]] },
  // golden calm, high pull-back over the ship towards the island and the sun path
  reveal: { wx: { windSpeed: 5, swellHs: 0.7, clouds: 0.3, sunElev: 7 }, throttle: 0.55,
    cam: keys([{ t: 0, az: 75, el: 14, dist: 110, fov: 46, ty: 6 }, { t: 2.2, az: 70, el: 22, dist: 240, fov: 46, ty: 6 }]) },
  // dolphins riding the bow wave, gulls overhead
  dolphins: { wx: { windSpeed: 9, swellHs: 1.2, clouds: 0.4, sunElev: 28 }, throttle: 0.6,
    cam: aim(keys([{ t: 0, az: 75, el: 14, dist: 30, fov: 50, ty: 0 }, { t: 30, az: 65, el: 12, dist: 26, fov: 50, ty: 0 }]), onShip(40, 0, 0)) },
  // over the stern towards the forested island the ship is heading for
  coast: { wx: { windSpeed: 7, swellHs: 1.0, clouds: 0.35, sunElev: 22 }, throttle: 0.6,
    cam: keys([{ t: 0, az: 176, el: 7, dist: 150, fov: 46, ty: 30 }, { t: 2.4, az: 170, el: 8, dist: 135, fov: 46, ty: 34 }]) },
  // one slider: breeze to storm in one continuous shot
  // the real panel: the cursor taps the Storm chip and the whole sea follows (live behaviour, same tween)
  transform: { ui: true, tap: { chip: 'Storm', t: 1.0 }, wx: { windSpeed: 9, swellHs: 1.4, clouds: 0.4, sunElev: 30 }, throttle: 0.7,
    cam: (t) => ({ ...keys([{ t: 0, az: 150, el: 6, dist: 95, fov: 48, ty: 8 }, { t: 5.2, az: 132, el: 7, dist: 72, fov: 48, ty: 8 }])(t), tilt: 9 }) },
  // storm, low at the bow: the stem plunges and throws spray
  bow: { wx: { windSpeed: 26, swellHs: 4.6, clouds: 0.95, sunElev: 18 }, throttle: 0.9,
    cam: aim(keys([{ t: 0, az: 18, el: 2, dist: 95, fov: 46, ty: 0 }, { t: 2, az: 22, el: 2.5, dist: 88, fov: 46, ty: 0 }]), onShip(22, 0, 3)) },
  // storm from the bridge, a far bolt on the horizon
  bridge: { wx: { windSpeed: 24, swellHs: 4.2, clouds: 0.95, sunElev: 14 }, throttle: 0.8,
    cam: (t) => ({ bridge: [-6 + t * 1.5, -3] }),
    ev: [[0.6, (a) => { const S = a.ship(), h = a.P.shipHeading * Math.PI / 180; a.strike(0.0, [S.x + Math.cos(h - 0.12) * 2600, S.z - Math.sin(h - 0.12) * 2600]); }]] },
  // sunset to night in one shot: stars, moon path, navigation lights come on
  dusk: { wx: { windSpeed: 8, swellHs: 1.3, clouds: 0.35, sunElev: 6 }, throttle: 0.55,
    cam: keys([{ t: 0, az: 215, el: 5, dist: 90, fov: 48, ty: 8 }, { t: 5, az: 245, el: 6, dist: 80, fov: 48, ty: 8 }]),
    ev: [[0.3, (a) => a.tween({ sunElev: -1.2 }, 2.6)], [2.95, (a) => a.tween({ sunElev: -10 }, 1.1)]] },
  // night, ship passing close: lights and their reflections
  night: { wx: { windSpeed: 9, swellHs: 1.4, clouds: 0.35, sunElev: -10 }, throttle: 0.6,
    cam: keys([{ t: 0, az: 60, el: 3, dist: 130, fov: 46, ty: 8 }, { t: 1.6, az: 75, el: 3, dist: 120, fov: 46, ty: 8 }]) },
  // end: night storm, the bolt hits the mast again (matches the hook for the loop)
  end: { wx: { windSpeed: 24, swellHs: 4.0, clouds: 0.95, sunElev: 3 }, throttle: 0.45,
    cam: keys([{ t: 0, az: 47, el: 4, dist: 60, fov: 50, ty: 15 }, { t: 2.8, az: 35, el: 3, dist: 70, fov: 50, ty: 14 }]),
    ev: [[0.35, (a) => a.strike(0.0)]] },
};
for (const k in FILM) RIGS['film_' + k] = FILM[k].cam;
