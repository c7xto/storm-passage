// Real sea: the actual sea state, wind, cloud, rain, visibility and sun of a real place right now.
// Data: Open-Meteo Marine API + Forecast API (no key, CORS open, CC-BY 4.0 data, https://open-meteo.com).
// Pure module (no DOM): sim-ui.js owns the picker, the caption and the smooth transitions.

export const SEAS = [
  { id: 'north-sea', name: 'North Sea', lat: 58.5, lon: 1.5 },
  { id: 'norwegian', name: 'Norwegian Sea', lat: 67.0, lon: 3.0 },
  { id: 'biscay', name: 'Bay of Biscay', lat: 46.0, lon: -6.0 },
  { id: 'cape-horn', name: 'Cape Horn', lat: -57.0, lon: -67.0 },
  { id: 'kerala', name: 'Arabian Sea · Kerala', lat: 9.8, lon: 75.5 },
  { id: 'forties', name: 'Roaring Forties', lat: -45.0, lon: 60.0 },
];

const MARINE = 'https://marine-api.open-meteo.com/v1/marine';
const FORECAST = 'https://api.open-meteo.com/v1/forecast';
const WAVE_VARS = 'wave_height,wave_period,wave_direction,wind_wave_height,wind_wave_period,swell_wave_height,swell_wave_period,swell_wave_direction';
const WX_VARS = 'wind_speed_10m,wind_direction_10m,wind_gusts_10m,cloud_cover,cloud_cover_low,precipitation,visibility,is_day';

const D2R = Math.PI / 180, G = 9.81;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const sstep = (a, b, x) => { const u = clamp((x - a) / (b - a), 0, 1); return u * u * (3 - 2 * u); };
const num = (v) => (typeof v === 'number' && isFinite(v) ? v : null);

// Both calls in parallel. The forecast is required (wind, cloud, rain); waves may be null on a land cell.
export async function fetchSea(sea, { timeoutMs = 9000 } = {}) {
  const ctl = new AbortController(), to = setTimeout(() => ctl.abort(), timeoutMs);
  const get = async (url) => {
    const r = await fetch(url, { signal: ctl.signal });
    if (!r.ok) throw new Error(`${r.status} ${url.split('?')[0]}`);
    return (await r.json()).current;
  };
  const q = `latitude=${sea.lat}&longitude=${sea.lon}&timezone=UTC`;
  try {
    const [m, w] = await Promise.allSettled([get(`${MARINE}?${q}&current=${WAVE_VARS}`), get(`${FORECAST}?${q}&wind_speed_unit=ms&current=${WX_VARS}`)]);
    if (w.status !== 'fulfilled' || !w.value) throw new Error('forecast failed: ' + (w.reason && w.reason.message));
    return { marine: m.status === 'fulfilled' ? m.value : null, wx: w.value, fetched: Date.now() };
  } finally { clearTimeout(to); }
}

// Sun position (NOAA low-precision series, ~0.01 deg). azim = compass bearing, clockwise from north.
export function sunPos(lat, lon, date) {
  const n = date.getTime() / 86400000 + 2440587.5 - 2451545.0;
  const L = (280.460 + 0.9856474 * n) % 360, g = ((357.528 + 0.9856003 * n) % 360) * D2R;
  const lam = (L + 1.915 * Math.sin(g) + 0.020 * Math.sin(2 * g)) * D2R, eps = (23.439 - 4e-7 * n) * D2R;
  const ra = Math.atan2(Math.cos(eps) * Math.sin(lam), Math.cos(lam)), dec = Math.asin(Math.sin(eps) * Math.sin(lam));
  const ha = (((280.46061837 + 360.98564736629 * n + lon) % 360) * D2R) - ra, la = lat * D2R;
  const elev = Math.asin(Math.sin(la) * Math.sin(dec) + Math.cos(la) * Math.cos(dec) * Math.cos(ha));
  const az = Math.atan2(Math.sin(ha), Math.cos(ha) * Math.sin(la) - Math.tan(dec) * Math.cos(la)) / D2R + 180;
  return { elev: elev / D2R, azim: ((az % 360) + 360) % 360 };
}

// Map the API values to sim params. Sim axes: -Z = north, +X = east (so windDir = from-bearing + 90, sunAzim = bearing).
// target: tweenable P keys. rain / visibility / gust are applied by sim-ui (they are derived, not slider values).
export function mapSea(raw, sea, now = new Date()) {
  const { marine: m, wx } = raw;
  const U = clamp(num(wx.wind_speed_10m) ?? 6, 0.5, 32), gustU = num(wx.wind_gusts_10m) ?? U;
  const from = num(wx.wind_direction_10m) ?? 270;
  const low = (num(wx.cloud_cover_low) ?? 30) / 100, tot = (num(wx.cloud_cover) ?? 50) / 100;
  const interval = num(wx.interval) || 900, rate = Math.max(0, (num(wx.precipitation) ?? 0) * 3600 / interval);   // mm/h
  const vis = clamp(num(wx.visibility) ?? 30000, 200, 60000);
  const sun = sunPos(sea.lat, sea.lon, now);

  const target = {
    windSpeed: U, windDir: (from + 90) % 360,
    clouds: clamp(0.10 + 0.5 * low + 0.3 * tot + 0.15 * sstep(12, 22, U), 0.1, 0.95),
    sunElev: clamp(sun.elev, -12, 60), sunAzim: sun.azim,
  };
  if (rate > 0.3) target.clouds = Math.max(target.clouds, 0.8);

  let Hs = null;
  const hs = num(m && m.wave_height);
  if (hs != null) {
    Hs = hs;
    const swell = num(m.swell_wave_height) ?? 0;
    const hsW = num(m.wind_wave_height) ?? Math.sqrt(Math.max(0, hs * hs - swell * swell));
    // fetch that gives the measured wind-sea height (Hs = 1.6e-3 U sqrt(F/g), the sim's own fetch law)
    const Fm = G * (hsW / (1.6e-3 * Math.max(U, 2))) ** 2;
    target.fetchKm = clamp(Fm / 1000, 5, 800);
    // the sim's own wind sea at that fetch; the swell makes up the rest so the total Hs matches the data
    const Uw = Math.max(U, 2), hsWSim = Math.min(0.21 * Uw * Uw / G, 1.6e-3 * Uw * Math.sqrt(target.fetchKm * 1000 / G));
    target.swellHs = clamp(Math.sqrt(Math.max(0, hs * hs - hsWSim * hsWSim)), 0, 7);
    const sdir = num(m.swell_wave_direction) ?? num(m.wave_direction);
    if (sdir != null) target.swellDir = (sdir + 90) % 360;
    const T = num(m.swell_wave_period) ?? num(m.wave_period);
    if (T != null) target.swellLength = clamp(G * T * T / (2 * Math.PI), 30, 300);
  }
  // Koschmieder visibility -> extra haze/mist (0 at 30 km, ~1.5 at 10 km, ~6 at 2 km, 12 at 500 m)
  const vt = clamp(Math.log10(30000 / vis) / Math.log10(60), 0, 1), hazeX = 12 * Math.pow(vt, 1.6);
  return {
    sea, target, Hs, sun, isDay: wx.is_day, time: wx.time,
    rain: rate < 0.02 ? 0 : Math.min(1, Math.sqrt(rate / 4)), rateMmH: rate,
    visibility: vis, hazeX, mistX: 3 * vt,
    gustAmp: clamp((gustU / U - 1) / 1.1, 0.06, 0.3),
    caption: `${sea.name} · ${Hs != null ? Hs.toFixed(1) + ' m' : 'no wave data'} · ${Math.round(U * 1.94384)} kn`,
    fetched: raw.fetched,
  };
}
