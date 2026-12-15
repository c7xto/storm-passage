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
