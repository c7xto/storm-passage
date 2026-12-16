// Simulator UI: stats card, control dock (presets, sliders, strike), live sound,
// auto lightning in storms, and the scripted "driven live" reel (?script=reel).

import { FILM } from './rigs.js';
import { SEAS, fetchSea, mapSea, sunPos } from './live.js';   // [swarm:live] real sea

// Base look (the approved reel grade). Query params still override any of these.
const BASE = {
  windSpeed: 13, choppy: 1.4, sunElev: 35, veil: 0, foam: 0.4, swellHs: 2, turbidity: 0.035,
  cloudStretch: 1, cloudWarp: 1, cloudScale: 1.0, clouds: 0.48, volBase: 2.2, volTop: 3.2, volErode: 0.9,
  volSteps: 64, haze: 1.6, exposure: 0.6, volSun: 1.6, volAmb: 0.65, wake: 0.9, mist: 0.9, contrast: 1.2,
  grain: 0.03, bloom: 0.16, sat: 1.0, warmth: -0.19,
};

const TELEGRAPH = (v) => v < -0.02 ? 'Astern' : v < 0.03 ? 'Stop' : v < 0.4 ? 'Slow' : v < 0.75 ? 'Half' : 'Full';
const CTLS = [
  { k: 'throttle', label: 'Throttle', min: -0.3, max: 1, fmt: (v) => `${TELEGRAPH(v)} ${Math.round(Math.abs(v) * 100)}%` },
  { k: 'rudder', label: 'Rudder', min: -35, max: 35, center: true, fmt: (v) => Math.abs(v) < 0.5 ? 'Midships' : `${Math.abs(v).toFixed(0)}° ${v > 0 ? 'stbd' : 'port'}` },
  { k: 'windSpeed', label: 'Wind', min: 2, max: 30, fmt: (v) => `${v.toFixed(1)} m/s` },
  { k: 'swellHs', label: 'Swell', min: 0, max: 7, fmt: (v) => `${v.toFixed(1)} m` },
  { k: 'clouds', label: 'Clouds', min: 0.1, max: 0.95, fmt: (v) => `${Math.round(v * 100)}%` },
  { k: 'sunElev', label: 'Sun', min: -12, max: 60, fmt: (v) => v < -4 ? 'Night' : `${Math.round(v)}°` },
];

const PRESETS = {
  Calm: { windSpeed: 4, swellHs: 0.5, clouds: 0.3, sunElev: 42 },
  Breeze: { windSpeed: 13, swellHs: 2, clouds: 0.48, sunElev: 35 },
  Gale: { windSpeed: 19, swellHs: 3.2, clouds: 0.78, sunElev: 26 },
  Storm: { windSpeed: 26, swellHs: 4.6, clouds: 0.95, sunElev: 18 },
  Night: { windSpeed: 9, swellHs: 1.4, clouds: 0.35, sunElev: -10 },
};

const BEAUFORT = [[0.5, 'Calm'], [1.6, 'Light air'], [3.4, 'Light breeze'], [5.5, 'Gentle breeze'], [8, 'Moderate breeze'],
  [10.8, 'Fresh breeze'], [13.9, 'Strong breeze'], [17.2, 'Near gale'], [20.8, 'Gale'], [24.5, 'Strong gale'], [99, 'Storm']];

// Ship handling: an offshore supply vessel, about 15.5 kn flat out, bow thruster for slow turns.
const VMAX = 8.0;          // m/s at full ahead
function stepHelm(h, throttle, rudder, dt) {
  const target = throttle * VMAX;
  h.v += (target - h.v) * Math.min(1, dt / 4.0);                       // ~4 s to pick up speed
  const flow = Math.max(-1, Math.min(1, h.v / VMAX * 1.4));
  const rate = -(rudder / 35) * (5.0 * flow + 1.2 * (1 - Math.abs(flow)));  // deg/s, + thruster
  h.yaw += (rate - h.yaw) * Math.min(1, dt / 1.5);
  h.heading += h.yaw * dt;
  h.heel = (rudder / 35) * (h.v / VMAX) ** 2 * 4.0;
  return h;
}
// Live manoeuvring model (surge, sway, yaw). Scripted reels keep stepHelm above so the approved reel stays the same.
// Units: m, s, deg. Starboard rudder (+) turns to starboard (heading decreases). Sway v is + to starboard.
function stepShip(h, P, thruster, dt) {
  const D = Math.PI / 180;
  h.thr = h.thr ?? 0; h.sway = h.sway ?? 0; h.dx = h.dx ?? 0; h.dz = h.dz ?? 0;
  h.thr += (P.throttle - h.thr) * Math.min(1, dt / 2.5);                       // engine and pitch lag
  const fx = Math.cos(h.heading * D), fz = -Math.sin(h.heading * D);
  const wx = Math.cos(P.windDir * D), wz = Math.sin(P.windDir * D);             // wind and wind-sea travel direction
  const hsW = 0.0214 * P.windSpeed * P.windSpeed, hs = Math.hypot(hsW, P.swellHs || 0);
  const head = Math.max(0, -(fx * wx + fz * wz));                               // 1 = steaming straight into the seas
  const thrust = Math.sign(h.thr) * h.thr * h.thr * VMAX * VMAX * (h.thr < 0 ? 0.55 : 1);
  const sp = Math.abs(h.v) / VMAX;
  const rTurn = 2.8 * h.yaw * h.yaw * Math.min(1, sp * 3);                     // drag from the hull sliding through a turn
  const rWave = 0.42 * hs * hs * (0.25 + head) * sp;                            // added resistance in a seaway
  const drag = h.v * Math.abs(h.v) + Math.sign(h.v) * (rTurn + rWave);
  h.v += (thrust - drag) / (VMAX * 10) * dt;
  if (Math.abs(h.v) < 0.02 && Math.abs(h.thr) < 0.02) h.v = 0;
  // yaw: first-order Nomoto, rudder force grows with flow past it (speed plus propeller wash), plus bow thruster
  const flow = Math.max(-1, Math.min(1, (h.v + 2.2 * h.thr) / VMAX));
  const rT = -(P.rudder / 35) * 5.2 * flow - thruster * 2.2 * Math.max(0, 1 - Math.abs(h.v) / 3);
  const T = 3 + 8 / (1 + Math.abs(h.v));
  h.yaw += (rT - h.yaw) * Math.min(1, dt / T);
  h.heading += h.yaw * dt;
  // sway: the hull drifts out of a turn (drift angle), the thruster pushes the bow sideways
  const vT = 0.22 * 60 * h.yaw * D * Math.sign(h.v || 1) + thruster * 0.35 * Math.max(0, 1 - Math.abs(h.v) / 3);
  h.sway += (vT - h.sway) * Math.min(1, dt / 4);
  // leeway from wind on the superstructure plus slow wave drift, in world space
  const lee = 0.022 * P.windSpeed * (P.gust || 1) * (1 - 0.6 * Math.min(1, Math.abs(h.v) / VMAX)) + 0.03 * hs;
  h.dx += (wx * lee - h.dx) * Math.min(1, dt / 20); h.dz += (wz * lee - h.dz) * Math.min(1, dt / 20);
  // heel: outward in a steady turn (speed x turn rate) plus a steady list away from the wind
  const px = Math.sin(h.heading * D), pz = Math.cos(h.heading * D);
  h.heel = -h.yaw * h.v * 0.12 + (wx * px + wz * pz) * P.windSpeed * P.windSpeed * 0.0035;
  return h;
}
// Cliff walls (same as main.js) for a simple aground check in live play.
const BASE_HEADING = 200;

const sstep = (a, b, x) => { const u = Math.min(1, Math.max(0, (x - a) / (b - a))); return u * u * (3 - 2 * u); };
const ease = (u) => u * u * (3 - 2 * u);

const CSS = `
  html { font-size: 14px; }
  html.reel { font-size: 30px; }
  .sim { position: fixed; color: #eef2f6; font-family: "Segoe UI", system-ui, sans-serif; user-select: none; z-index: 5; }
  .glass { background: rgba(10, 14, 20, 0.52); border: 1px solid rgba(255,255,255,0.10); border-radius: 0.9rem;
           backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px); box-shadow: 0 0.4rem 1.6rem rgba(0,0,0,0.25); }
  #stats { left: 1.4rem; top: 1.4rem; padding: 0.85rem 1.1rem; min-width: 17rem; pointer-events: none; }
  html.reel #stats { left: 5.5%; top: 5.5%; zoom: 0.8; }
  #stats h1 { margin: 0; font-size: 1.05rem; letter-spacing: 0.16em; font-weight: 800; }
  #stats .sub { font-size: 0.72rem; opacity: 0.7; margin: 0.15rem 0 0.6rem; letter-spacing: 0.04em; }
  #stats .live { display: inline-block; width: 0.5rem; height: 0.5rem; border-radius: 50%; background: #ff5a4e; margin-right: 0.4rem; vertical-align: 0.08rem;
                 box-shadow: 0 0 0.5rem #ff5a4e; }
  #stats table { border-collapse: collapse; font-size: 0.78rem; }
  #stats td { padding: 0.16rem 0; vertical-align: baseline; }
  #stats td:first-child { opacity: 0.55; letter-spacing: 0.1em; font-size: 0.66rem; padding-right: 0.9rem; }
  #stats b { font-variant-numeric: tabular-nums; font-weight: 650; }
  #stats .tag { opacity: 0.75; margin-left: 0.4rem; }
  #stats .cap { display: none; font-size: 0.72rem; margin: -0.25rem 0 0.6rem; letter-spacing: 0.03em; color: #8fd3ff; font-weight: 600; }
  #seaSel { width: 100%; box-sizing: border-box; margin-bottom: 0.45rem; font-size: 0.78rem; padding: 0.42rem 0.8rem; border-radius: 2rem; cursor: pointer; color: #eef2f6;
            background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.10); font-family: inherit; appearance: none; -webkit-appearance: none; text-align: center; }
  #seaSel.on { background: rgba(255,255,255,0.9); color: #0b1016; font-weight: 700; }
  #seaSel option { background: #121a24; color: #eef2f6; }
  #stats .foot { margin-top: 0.55rem; font-size: 0.66rem; opacity: 0.6; letter-spacing: 0.05em; }
  #dock { right: 1.4rem; bottom: 1.4rem; width: min(25rem, 94vw); padding: 0.9rem 1.1rem 1rem; }
  @media (max-width: 700px) { html:not(.reel) #dock { right: 3vw; left: 3vw; width: auto; } }
  html.reel #dock { left: 5.5%; transform: none; width: 80%; bottom: 13%; box-sizing: border-box; padding: 0.7rem 1rem 0.8rem; }
  .sec { font-size: 0.64rem; letter-spacing: 0.14em; text-transform: uppercase; opacity: 0.55; margin: 0.1rem 0 0.35rem; }
  .ctls.helm { margin-bottom: 0.6rem; }
  .chips { display: flex; gap: 0.45rem; margin-bottom: 0.45rem; }
  .chip { flex: 1; text-align: center; font-size: 0.78rem; padding: 0.42rem 0; border-radius: 2rem; cursor: pointer;
          background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.10); transition: background .2s; }
  .chip.on { background: rgba(255,255,255,0.9); color: #0b1016; font-weight: 700; }
  .ctl { display: grid; grid-template-columns: 4.2rem 1fr 4.6rem; align-items: center; gap: 0.7rem; height: 1.75rem; }
  .ctl .lab { font-size: 0.8rem; opacity: 0.75; }
  .ctl .val { font-size: 0.8rem; text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }
  .trk { position: relative; height: 0.32rem; border-radius: 1rem; background: rgba(255,255,255,0.18); cursor: pointer; }
  .trk::after { content: ""; position: absolute; inset: -1rem 0; }
  .trk, .chip, .btn { touch-action: none; -webkit-user-select: none; user-select: none; }
  @media (hover: none) { .chip { padding: 0.6rem 0; } }
  #dock.min .fold { display: none; }
  @media (max-width: 700px) { html:not(.reel) #stats { zoom: 0.78; left: 3vw; top: 3vw; } }
  @media (max-height: 500px) { html:not(.reel) #stats { display: none; } html:not(.reel) #dock { width: min(22rem, 46vw); right: 2vw; bottom: 2vw; zoom: 0.85; } }
  .fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 1rem; background: linear-gradient(90deg, #8fd3ff, #ffffff); }
  .th { position: absolute; top: 50%; width: 1.05rem; height: 1.05rem; border-radius: 50%; background: #fff; transform: translate(-50%, -50%);
        box-shadow: 0 0.1rem 0.5rem rgba(0,0,0,0.4); transition: width .12s, height .12s; }
  .ctl.active .th { width: 1.35rem; height: 1.35rem; }
  .btns { display: flex; gap: 0.6rem; margin-top: 0.55rem; }
  .btn { display: flex; align-items: center; justify-content: center; gap: 0.45rem; font-size: 0.86rem; font-weight: 700; height: 2.4rem;
         border-radius: 0.65rem; cursor: pointer; background: rgba(255,255,255,0.10); border: 1px solid rgba(255,255,255,0.14); }
  .btn.strike { flex: 1; background: linear-gradient(180deg, #ffe873, #ffc21a); color: #1a1405; border: none; letter-spacing: 0.04em; }
  .btn.strike.press { transform: scale(0.96); filter: brightness(1.15); }
  .btn.small { width: 3.2rem; font-size: 0.8rem; font-weight: 600; }
  #cursor { position: fixed; left: 0; top: 0; width: 1.5rem; height: 1.5rem; z-index: 9; pointer-events: none; display: none;
            filter: drop-shadow(0 0.08rem 0.18rem rgba(0,0,0,0.55)); }
  #cursor svg { width: 100%; height: 100%; transform-origin: 2px 2px; transition: transform .08s; }
  #cursor.down svg { transform: scale(0.86); }
  #ripple { position: fixed; width: 2.6rem; height: 2.6rem; margin: -1.3rem 0 0 -1.3rem; border-radius: 50%; border: 0.12rem solid #fff;
            z-index: 8; pointer-events: none; opacity: 0; }
  html:not(.reel) #stats { padding-right: 5.8rem; } html.reel #compass { display: none; }
  #compass { position: absolute; right: 0.8rem; top: 0.75rem; width: 4.4rem; height: 4.4rem; }
  html.photo .sim { display: none !important; }
  #photobar { position: fixed; left: 50%; bottom: 1.4rem; transform: translateX(-50%); display: none; gap: 0.6rem; z-index: 7; }
  html.photo #photobar { display: flex; }
  html.filmui #stats { display: none; }
  #photobar .btn { padding: 0 1.1rem; color: #fff; background: rgba(12,18,26,0.55); backdrop-filter: blur(8px); }
  #credits { left: 1.4rem; bottom: 1.1rem; font-size: 0.66rem; opacity: 0.55; cursor: pointer; padding: 0.2rem 0.5rem; }
  #credits .list { display: none; max-width: 26rem; margin-top: 0.4rem; line-height: 1.45; }
  #credits.open { opacity: 0.9; } #credits.open .list { display: block; }
  #credits a { color: inherit; }
  @media (max-width: 700px) { html:not(.reel) #credits { display: none; } }
  #hint { left: 50%; transform: translateX(-50%); top: 1.2rem; font-size: 0.75rem; opacity: 0.65; pointer-events: none; }
  html.reel #hint { display: none; }
  @media (hover: none), (max-width: 700px) { #hint { display: none; } }
`;

export function initSimUI(SIM, qs) {
  const P = SIM.P;
  const reel = qs.get('reel') === '1';
  const scripted = qs.get('script') === 'reel';
  if (reel) document.documentElement.classList.add('reel');
  const film = qs.get('film') ? FILM[qs.get('film')] : null;
  let filmTap = null;
  if (film && !film.ui) document.documentElement.classList.add('photo');
  if (film && film.ui) document.documentElement.classList.add('filmui');
  for (const k in BASE) if (!qs.has(k)) P[k] = BASE[k];
  if (!qs.has('volSteps') && reel) P.volSteps = 96;
  for (const el of ['bar', 'mark']) { const e = document.getElementById(el); if (e) e.remove(); }
  if (qs.get('ui') === '0' && !reel) return;

  const st = document.createElement('style'); st.textContent = CSS; document.head.appendChild(st);
  const html = (s) => { const t = document.createElement('template'); t.innerHTML = s.trim(); return t.content.firstChild; };

  // ---- stats card ----
  const stats = html(`<div id="stats" class="sim glass">
    <h1>STORM PASSAGE</h1><div class="sub"><span class="live"></span>LIVE OCEAN SIMULATION · WEBGPU</div><div class="cap" id="seaCap"></div>
    <table>
      <tr><td>WIND</td><td><b id="sWind"></b><span class="tag" id="sBft"></span></td></tr>
      <tr><td>WAVES</td><td><b id="sHs"></b><span class="tag" id="sSwell"></span></td></tr>
      <tr><td>HELM</td><td><b id="sHelm"></b><span class="tag" id="sHdg"></span></td></tr>
      <tr><td>SHIP</td><td><b id="sShip"></b></td></tr>
      <tr><td>ENGINE</td><td><b id="sGpu"></b></td></tr>
    </table>
    <div class="foot">@zevcodes · real-time FFT ocean</div>
    <svg id="compass" viewBox="-50 -50 100 100"><circle r="44" fill="none" stroke="rgba(255,255,255,.35)" stroke-width="2"/>
      <g id="cRing"><text y="-31" text-anchor="middle" font-size="14" font-weight="800" fill="#ff8a7a">N</text>
        <text x="33" y="5" text-anchor="middle" font-size="11" fill="#fff" opacity=".7">E</text><text y="41" text-anchor="middle" font-size="11" fill="#fff" opacity=".7">S</text>
        <text x="-33" y="5" text-anchor="middle" font-size="11" fill="#fff" opacity=".7">W</text></g>
      <path d="M0 -14 L6 10 L0 6 L-6 10 Z" fill="#fff"/>
      <g id="cWind"><path d="M0 -46 L0 -22 M-5 -28 L0 -21 L5 -28" stroke="#8fd3ff" stroke-width="3.5" fill="none" stroke-linecap="round"/></g></svg></div>`);
  document.body.appendChild(stats);
  const $ = (id) => document.getElementById(id);
  if (!reel) {
    // photo mode: hide every panel, keep the camera controls, save the frame as a PNG
    const bar = html(`<div id="photobar"><div class="btn glass" id="pSave">Save photo</div><div class="btn glass" id="pExit">Exit</div></div>`);
    document.body.appendChild(bar);
    const togglePhoto = () => document.documentElement.classList.toggle('photo');
    bar.querySelector('#pSave').addEventListener('click', () => SIM.photo());
    bar.querySelector('#pExit').addEventListener('click', togglePhoto);
    addEventListener('keydown', (e) => { if (e.code === 'KeyP' && e.target.tagName !== 'INPUT') togglePhoto(); });
    window.__togglePhoto = togglePhoto;
    // model credits (CC-BY models must be credited)
    const cr = html(`<div id="credits" class="sim glass">Credits
      <div class="list">Ocean renderer based on web-ocean by Noniv (MIT). Ship: offshore supply vessel (CC0).<br>
      Shark, Dolphin, Whale, Fish Tuna by Quaternius (CC0).<br>
      Flying seagull, Sailboat, Boat by Poly by Google; Yacht, Container Ship by Alex Safayan:
      <a href="https://creativecommons.org/licenses/by/3.0/" target="_blank" rel="noopener">CC-BY 3.0</a>, via <a href="https://poly.pizza" target="_blank" rel="noopener">Poly Pizza</a>.<br>
      Buoys: Ocean Buoy, Lateral Sea Marker from <a href="https://polyhaven.com" target="_blank" rel="noopener">Poly Haven</a> (CC0).<br>
      Sound: Joseph Sardin, <a href="https://bigsoundbank.com" target="_blank" rel="noopener">BigSoundBank</a> (CC0).</div></div>`);
    cr.addEventListener('click', (e) => { if (e.target.tagName !== 'A') cr.classList.toggle('open'); });
    document.body.appendChild(cr);
  }

  // ---- dock ----
  const dock = html(`<div id="dock" class="sim glass"><div class="sec">Helm</div><div class="ctls helm"></div><div class="sec">Weather</div><div class="chips"></div><div class="ctls wx"></div>
    <div class="btns"><div class="btn strike" id="strike">⚡ LIGHTNING STRIKE</div><div class="btn small" id="snd">🔊</div>${reel ? '' : '<div class="btn small" id="photo" title="Photo mode (P)">📷</div>'}${reel ? '' : '<div class="btn small" id="fold" title="More / fewer controls">▾</div>'}</div></div>`);
  document.body.appendChild(dock);
  const chipEls = {};
  for (const name of Object.keys(PRESETS)) {
    const c = html(`<div class="chip">${name}</div>`);
    c.addEventListener('click', () => { stopReal(); tweenTo(PRESETS[name], 1.6); wx.base = { ...PRESETS[name] }; wx.next = SIM.time() + 90 + Math.random() * 90; });
    dock.querySelector('.chips').appendChild(c); chipEls[name] = c;
  }
  // live weather: gusts always; with Live on, the weather also drifts around the chosen preset every few minutes
  const wx = { live: !scripted, base: { windSpeed: P.windSpeed, swellHs: P.swellHs, clouds: P.clouds, sunElev: P.sunElev }, next: 120, ph: Math.random() * 100 };
  if (!reel) {
    const lc = html(`<div class="chip" title="Weather changes on its own">Live</div>`);
    lc.classList.toggle('on', wx.live);
    lc.addEventListener('click', () => { wx.live = !wx.live; lc.classList.toggle('on', wx.live); });
    dock.querySelector('.chips').appendChild(lc);
  }
  // ---- [swarm:live] real sea: actual sea state, wind, cloud, rain, visibility and sun of a real place (Open-Meteo, js/live.js) ----
  const seaSel = html(`<select id="seaSel" class="fold" title="Show the real sea state and weather of a place, right now (Open-Meteo)"><option value="">Real sea: off</option>${SEAS.map((s) => `<option value="${s.id}">${s.name}</option>`).join('')}</select>`);
  const seaCap = () => document.getElementById('seaCap');
  const nowDate = () => (wx.fakeT0 != null ? new Date(wx.fakeT0 + Date.now() - wx.realT0) : new Date());
  const shortAngle = (from, to) => from + (((to - from) % 360) + 540) % 360 - 180;
  function setCaption() {
    const el = seaCap(), R = wx.real; if (!el || wx.capMsg) return;
    if (!R) { if (!wx.capMsg) el.style.display = 'none'; return; }
    const age = (Date.now() - R.m.fetched) / 60000;
    el.textContent = `${R.m.caption} · ${age < 20 ? 'live' : `cached ${Math.round(age)} min`}`; el.style.display = 'block';
  }
  function msg(text, ms) { const el = seaCap(); if (!el) return; wx.capMsg = true; el.textContent = text; el.style.display = 'block';
    setTimeout(() => { wx.capMsg = false; setCaption(); }, ms); }
  function applyReal(raw, sea, first) {
    const m = mapSea(raw, sea, nowDate()), tgt = { ...m.target };
    for (const k of ['windDir', 'swellDir', 'sunAzim']) if (tgt[k] != null) tgt[k] = shortAngle(P[k] ?? 0, tgt[k]);
    const R = wx.real || (wx.real = { rainNow: P.rain || 0, hazeNow: 0, mistNow: 0, sunT: 0 });
    R.m = m; R.id = sea.id;
    if (first) { wx.prevSky = { lat: P.lat, lon: P.lon, skyDate: P.skyDate }; }
    SIM.set('lat', sea.lat); SIM.set('lon', sea.lon); SIM.set('skyDate', wx.fakeT0 != null ? nowDate().toISOString() : '');   // @sky: real moon and stars for this place
    SIM.set('visibility', m.visibility);
    wx.base = { windSpeed: tgt.windSpeed, swellHs: tgt.swellHs ?? P.swellHs, clouds: tgt.clouds, sunElev: tgt.sunElev };
    tweenTo(tgt, first || wx.fast ? 8 : 60); wx.fast = false;
    console.log('[live]', sea.name, m.time, 'Hs', m.Hs, JSON.stringify(Object.fromEntries(Object.entries(tgt).map(([k, v]) => [k, +v.toFixed(2)]))),
      'rain', m.rain.toFixed(2), 'vis', m.visibility, 'hazeX', m.hazeX.toFixed(1), 'gust', m.gustAmp.toFixed(2), 'sun', m.sun.elev.toFixed(1), m.sun.azim.toFixed(0));
    wx.capMsg = false; setCaption();
  }
  async function refreshReal(first) {
    const sea = wx.real ? SEAS.find((s) => s.id === wx.real.id) : null, id = wx.pending;
    try { const raw = await fetchSea(sea || SEAS.find((s) => s.id === id)); if (first && wx.pending !== id) return; applyReal(raw, sea || SEAS.find((s) => s.id === id), first); }
    catch (e) {
      console.log('[live] fetch failed:', e.message);
      if (first) { stopReal(); msg('Offline · simulated weather', 5000); }
      else { if (wx.fast && wx.prevId) { wx.real.id = wx.prevId; seaSel.value = wx.prevId; msg('Offline · keeping ' + wx.real.m.sea.name, 4000); } wx.fast = false; setCaption(); }
    }
  }
  function stopReal() {
    clearInterval(wx.timer); wx.timer = null; wx.pending = null; seaSel.value = ''; seaSel.classList.remove('on');
    if (wx.real) { wx.real = null; if (wx.prevSky) { for (const k in wx.prevSky) SIM.set(k, wx.prevSky[k] ?? (k === 'skyDate' ? '' : undefined)); wx.prevSky = null; } SIM.set('visibility', 20000); applyDerived(); }
    setCaption();
  }
  function startReal(id) {
    if (!id) return stopReal();
    wx.pending = id; seaSel.classList.add('on'); clearInterval(wx.timer);
    const first = !wx.real; wx.prevId = wx.real && wx.real.id; wx.fast = !first; seaSel.value = id; msg('Loading ' + SEAS.find((s) => s.id === id).name + '…', 9500);
    if (wx.real) wx.real.id = id;
    refreshReal(first);
    wx.timer = setInterval(() => refreshReal(false), 15 * 60 * 1000);
  }
  seaSel.addEventListener('change', () => startReal(seaSel.value));
  if (!reel) dock.querySelector('.chips').after(seaSel);
  document.addEventListener('visibilitychange', () => { if (!document.hidden && wx.real && Date.now() - wx.real.m.fetched > 15 * 60 * 1000) refreshReal(false); });
  window.LIVE = { SEAS, start: startReal, stop: stopReal, state: () => wx.real, setFakeTime: (iso) => { wx.fakeT0 = new Date(iso).getTime(); wx.realT0 = Date.now(); }, sunPos, mapSea };
  function weather(t, dt) {
    // gust factor: a few incommensurate waves plus short lulls, about +-20 % in a breeze
    wx.ph += dt;
    const g = Math.sin(wx.ph * 0.21) * 0.5 + Math.sin(wx.ph * 0.067 + 1.3) * 0.35 + Math.sin(wx.ph * 0.53 + 4.1) * 0.25;
    P.gust = 1 + (wx.real ? wx.real.m.gustAmp : 0.17) * g;
    if (wx.real) {   // [swarm:live] real sea: ease the derived values (rain, haze), follow the sun, no random drift
      const R = wx.real, k = Math.min(1, dt / 15);
      const dR = R.m.rain - R.rainNow, dH = R.m.hazeX - R.hazeNow, dM = R.m.mistX - R.mistNow;
      if (Math.abs(dR) + Math.abs(dH) + Math.abs(dM) > 1e-3) { R.rainNow += dR * k; R.hazeNow += dH * k; R.mistNow += dM * k; applyDerived(); }
      if (!tween && t - R.sunT > 20) {
        R.sunT = t; const s = sunPos(R.m.sea.lat, R.m.sea.lon, nowDate());
        SIM.set('sunElev', Math.max(-12, Math.min(60, s.elev))); SIM.set('sunAzim', shortAngle(P.sunAzim, s.azim)); setCaption();
      }
      return;
    }
    if (!wx.live || tween || t < wx.next) return;
    const b = wx.base, j = (a) => (Math.random() * 2 - 1) * a;
    const target = {
      windSpeed: Math.max(2, Math.min(28, b.windSpeed * (1 + j(0.22)))),
      swellHs: Math.max(0.3, Math.min(5, b.swellHs * (1 + j(0.2)))),
      clouds: Math.max(0.05, Math.min(1, b.clouds + j(0.18))),
    };
    tweenTo(target, 70 + Math.random() * 50);
    wx.next = t + 150 + Math.random() * 150;
  }
  if (!reel) {
    // camera views (keys 1-4, C cycles)
    const camRow = html(`<div><div class="sec">View</div><div class="chips cams"></div></div>`);
    dock.insertBefore(camRow, dock.querySelector('.btns'));
    const camEls = {};
    for (const [m, label] of [['orbit', 'Orbit'], ['chase', 'Chase'], ['bridge', 'Bridge'], ['drone', 'Drone']]) {
      const c = html(`<div class="chip">${label}</div>`);
      c.addEventListener('click', () => { SIM.setCam(m); });
      camRow.querySelector('.cams').appendChild(c); camEls[m] = c;
    }
    setInterval(() => { for (const m in camEls) camEls[m].classList.toggle('on', SIM.camMode() === m); }, 250);
    // fold the weather and view rows away (starts folded on phones, where the sea needs the room)
    const secs = dock.querySelectorAll('.sec');
    for (const el of [secs[1], dock.querySelector('.chips'), dock.querySelector('.ctls.wx'), camRow]) el.classList.add('fold');
    const fold = $('fold');
    const setFold = (v) => { dock.classList.toggle('min', v); fold.textContent = v ? '▴' : '▾'; };
    fold.addEventListener('click', () => setFold(!dock.classList.contains('min')));
    setFold(matchMedia('(max-width: 700px), (max-height: 500px)').matches);
  }
  const ctl = {};
  for (const c of CTLS) {
    const row = html(`<div class="ctl"><span class="lab">${c.label}</span><div class="trk"><div class="fill"></div><div class="th"></div></div><span class="val"></span></div>`);
    dock.querySelector(c.k === 'throttle' || c.k === 'rudder' ? '.helm' : '.wx').appendChild(row);
    const trk = row.querySelector('.trk');
    ctl[c.k] = { c, row, trk, fill: row.querySelector('.fill'), th: row.querySelector('.th'), val: row.querySelector('.val') };
    const fromX = (x) => { const r = trk.getBoundingClientRect(); return c.min + Math.min(1, Math.max(0, (x - r.left) / r.width)) * (c.max - c.min); };
    trk.addEventListener('pointerdown', (e) => {
      if (c.k !== 'throttle' && c.k !== 'rudder') stopReal(); tween = null; trk.setPointerCapture(e.pointerId); row.classList.add('active'); setCtl(c.k, fromX(e.clientX)); audioOn();
      const mv = (ev) => setCtl(c.k, fromX(ev.clientX));
      const up = () => { row.classList.remove('active'); trk.removeEventListener('pointermove', mv); trk.removeEventListener('pointerup', up); };
      trk.addEventListener('pointermove', mv); trk.addEventListener('pointerup', up);
    });
  }
  const strikeBtn = $('strike');
  strikeBtn.addEventListener('click', () => { audioOn(); doStrike(); });
  strikeBtn.addEventListener('pointerdown', () => strikeBtn.classList.add('press'));
  addEventListener('pointerup', () => strikeBtn.classList.remove('press'));
  if (!reel) {
    const hint = html(`<div id="hint" class="sim">W/S throttle · A/D rudder · Q/E bow thruster · drag to orbit · scroll to zoom · 1-4 views · V wipers · P photo</div>`);
    document.body.appendChild(hint);
  }

  // ---- weather coupling: more cloud = darker, greyer, mistier ----
  function applyDerived() {
    const storm = sstep(0.5, 0.92, P.clouds);
    SIM.set('exposure', BASE.exposure * (1 - 0.38 * storm));
    SIM.set('sat', BASE.sat * (1 - 0.3 * storm));
    const R = wx.real;   // [swarm:live]
    SIM.set('mist', BASE.mist + 7 * storm + (R ? R.mistNow : 0));
    SIM.set('haze', BASE.haze + 1.6 * storm + (R ? R.hazeNow : 0));
    SIM.set('volSun', BASE.volSun * (1 - 0.55 * storm));
    SIM.set('volAmb', BASE.volAmb * (1 - 0.35 * storm));
    SIM.set('warmth', BASE.warmth - 0.12 * storm);
    SIM.set('contrast', BASE.contrast + 0.08 * storm);
    SIM.set('storm', storm);
    SIM.set('rain', R ? R.rainNow : sstep(0.8, 0.94, P.clouds) * sstep(14, 22, P.windSpeed));
    // whitecap cover follows the measured law W = 3.84e-6 U^3.41 (Monahan & O'Muircheartaigh)
    const W = (u) => 3.84e-6 * Math.pow(Math.max(u, 0), 3.41);
    SIM.set('foam', Math.min(1.3, Math.max(0.15, BASE.foam + 6 * (W(P.windSpeed) - W(13)))));
  }
  function setCtl(k, v) {
    if (!ctl[k]) { SIM.set(k, v); return; }   // [swarm:live] keys without a slider (wind/swell direction, fetch, sun azimuth)
    const c = ctl[k].c; v = Math.min(c.max, Math.max(c.min, v));
    if (k === 'throttle' || k === 'rudder') P[k] = v; else SIM.set(k, v);
    if (k === 'clouds' || k === 'windSpeed') applyDerived();
    refreshCtl(k);
  }
  function refreshCtl(k) {
    const { c, fill, th, val } = ctl[k]; const u = (P[k] - c.min) / (c.max - c.min);
    if (c.center) { fill.style.left = `${Math.min(u, 0.5) * 100}%`; fill.style.width = `${Math.abs(u - 0.5) * 100}%`; }
    else fill.style.width = `${u * 100}%`;
    th.style.left = `${u * 100}%`; val.textContent = c.fmt(P[k]);
  }
  if (!reel) Object.assign(SIM.orbit, { dist: 95, el: 7, tilt: 3 });
  P.throttle = 0.4; P.rudder = 0; P.shipSpeed = 0.4 * VMAX;
  const helm = { v: P.shipSpeed, yaw: 0, heading: P.shipHeading, heel: 0 };
  for (const c of CTLS) refreshCtl(c.k);
  applyDerived();

  let tween = null;
  function tweenTo(target, dur) { tween = { from: Object.fromEntries(Object.keys(target).map((k) => [k, P[k]])), to: target, t0: SIM.time(), dur }; }

  function doStrike() {
    SIM.strike(0.03);
    strikeBtn.classList.add('press'); setTimeout(() => strikeBtn.classList.remove('press'), 140);
    AU.legacyThunder(0, null);
  }

  // ---- stats ----
  function updateStats() {
    const U = P.windSpeed;
    const bft = BEAUFORT.findIndex(([v]) => U < v);
    $('sWind').textContent = `${(U * (P.gust || 1)).toFixed(1)} m/s`;
    $('sBft').textContent = `Bft ${bft} · ${BEAUFORT[bft][1]}`;
    const hsW = Math.min(0.21 * U * U / 9.81, 1.6e-3 * U * Math.sqrt(P.fetchKm * 1000 / 9.81));
    const hs = Math.hypot(hsW, P.swellHs);
    $('sHs').textContent = `Hs ${hs.toFixed(1)} m`;
    $('sSwell').textContent = `swell ${P.swellHs.toFixed(1)} m`;
    const S = SIM.ship(), R = 180 / Math.PI;
    {
      // compass: ship's head up; the blue arrow shows where the wind blows from, relative to the bow
      const brg = ((90 - P.shipHeading) % 360 + 360) % 360;
      const wFrom = ((90 + P.windDir + 180) % 360 + 360) % 360;
      const ring = $('cRing'), wind = $('cWind');
      if (ring) { ring.setAttribute('transform', `rotate(${-brg})`); wind.setAttribute('transform', `rotate(${wFrom - brg})`); }
    }
    $('sShip').textContent = `roll ${(S.roll * R).toFixed(1).padStart(5)}°  pitch ${(S.pitch * R).toFixed(1).padStart(5)}°`;
    const kn = P.shipSpeed * 1.94384, brg = ((90 - P.shipHeading) % 360 + 360) % 360;
    $('sHelm').textContent = `${kn.toFixed(1)} kn`;
    $('sHdg').textContent = `heading ${String(Math.round(brg) % 360).padStart(3, '0')}°` + (aground > 0 ? ' · AGROUND, back off' : '');
    const fps = SIM.fps();
    $('sGpu').textContent = (fps > 0 && !SIM.capturing() ? `${Math.round(fps)} fps · ` : '') + 'FFT 6 × 256²';
    const name = U < 8 ? 'Calm' : U < 16 ? 'Breeze' : P.clouds < 0.8 ? 'Gale' : 'Storm';
    for (const n in chipEls) chipEls[n].classList.toggle('on', n === name && !wx.real);   // [swarm:live]
  }

  // ---- live sound (WebAudio, starts on first interaction): real recordings only, mixed from the simulation ----
  // Graph: every layer is a crossfaded loop of a real recording -> (own panner) -> one of five buses:
  //   ext   = weather heard from outside (sea, wind, surf, gulls, rain on water, thunder); lowpassed + ducked in the bridge
  //   eng   = engine; open outside, a low hum behind glass inside
  //   hull  = water along the hull, wave slaps, bow slams
  //   roof / glass = rain on the wheelhouse roof and windows; only heard inside
  // Bridge camera = inside the wheelhouse; orbit, chase and drone = outside. Panning follows the camera yaw.
  let ac = null, master = null, an = null, sndOn = true, bus = null, verb = null, inside = -1;
  const bufs = {}, layers = {};
  const AU = window.__audio = {
    wiper: { on: false, period: 2.6 },          // @bridge: set AU.wiper.on / period, or expose SIM.bridge.wipers = { on, period }
    thunder: (d, az) => thunder(d, az),         // distance in m, azimuth (rad, world x-z) of the strike
    legacyThunder: (d, az) => { if (typeof SIM.flashes !== 'function') thunder(d, az); },   // old direct callers; @sky's SIM.flashes events replace them
    slam: (k) => slamHit(k),                    // @motion: k 0..1 = how hard the bow came down
    mix: () => mixLog(),
  };
  if ($('photo')) $('photo').addEventListener('click', () => window.__togglePhoto());
  const sndBtn = $('snd');
  sndBtn.addEventListener('click', () => {
    sndOn = !sndOn; sndBtn.textContent = sndOn ? '🔊' : '🔇'; audioOn();
    if (master) master.gain.setTargetAtTime(sndOn ? 0.9 : 0, ac.currentTime, 0.1);
  });
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  // a loop played as overlapping copies with long crossfades, so there is no gap at the join
  function crossLoop(name, dest) {
    const out = ac.createGain(); out.gain.value = 0;
    const pan = ac.createStereoPanner();
    const rate = ac.createGain(); rate.connect(out); out.connect(pan).connect(dest);
    const L = { out, pan, next: 0, rate: 1, srcs: [] };
    L.tick = () => {
      const b = bufs[name]; if (!b) return;
      const now = ac.currentTime, X = Math.min(3, b.duration * 0.2);
      if (now < L.next - 0.5) return;
      const t0 = Math.max(now, L.next), s = ac.createBufferSource(), g = ac.createGain();
      s.buffer = b; s.playbackRate.value = L.rate;
      const len = b.duration / L.rate, off = L.next === 0 ? Math.random() * b.duration * 0.5 : 0;
      g.gain.setValueAtTime(0, t0); g.gain.linearRampToValueAtTime(1, t0 + X);
      g.gain.setValueAtTime(1, t0 + len - off - X); g.gain.linearRampToValueAtTime(0, t0 + len - off);
      s.connect(g).connect(rate); s.start(t0, off); s.stop(t0 + len - off + 0.05);
      L.next = t0 + len - off - X;
      L.srcs = L.srcs.filter((x) => x.t > now); L.srcs.push({ s, t: t0 + len - off });
    };
    L.setRate = (r) => { L.rate = r; for (const x of L.srcs) x.s.playbackRate.setTargetAtTime(r, ac.currentTime, 0.4); };
    return L;
  }
  function audioOn() {
    if (ac || scripted || !sndOn) return;
    ac = new AudioContext();
    const comp = ac.createDynamicsCompressor(); comp.threshold.value = -10; comp.ratio.value = 6;
    master = ac.createGain(); master.gain.value = 0.9; master.connect(comp).connect(ac.destination);
    an = ac.createAnalyser(); an.fftSize = 8192; comp.connect(an);
    const filt = (type, f, q = 0.7) => { const b = ac.createBiquadFilter(); b.type = type; b.frequency.value = f; b.Q.value = q; return b; };
    const mkBus = (f, g = 1) => { const lp = filt('lowpass', f), gain = ac.createGain(); gain.gain.value = g; lp.connect(gain).connect(master); return { lp, g: gain }; };
    bus = { ext: mkBus(20000), eng: mkBus(9000, 0.8), hull: mkBus(20000), rainHP: filt('highpass', 900, 0.5), howl: filt('bandpass', 1400, 1.6), roof: filt('lowpass', 7000), glassBP: filt('bandpass', 3200, 0.4) };
    bus.rainHP.connect(bus.ext.lp); bus.howl.connect(bus.ext.lp);
    bus.roof.connect(master); bus.glassBP.connect(master);
    verb = { conv: ac.createConvolver(), wet: ac.createGain(), ready: false }; verb.wet.gain.value = 1; verb.conv.connect(verb.wet).connect(bus.ext.lp);
    for (const n of ['sea', 'hullwash', 'wind', 'rain', 'glass', 'engine', 'gulls', 'surf', 'slam', 'thunder_close', 'thunder_far']) {
      fetch(`assets/sound/${n}.ogg`).then((r) => r.arrayBuffer()).then((a) => ac.decodeAudioData(a)).then((b) => { bufs[n] = b; }).catch(() => {});
    }
    layers.sea = crossLoop('sea', bus.ext.lp); layers.wind = crossLoop('wind', bus.ext.lp);
    layers.howl = crossLoop('wind', bus.howl);            // the same gale recording, pitched up and band-filtered: the wail in the rigging
    layers.rainOut = crossLoop('rain', bus.rainHP);       // rain hitting water: only the hiss
    layers.rainRoof = crossLoop('rain', bus.roof);        // rain on the roof (inside only)
    layers.glass = crossLoop('glass', bus.glassBP);       // rain running on the windows (inside only)
    layers.gulls = crossLoop('gulls', bus.ext.lp); layers.surf = crossLoop('surf', bus.ext.lp);
    layers.engine = crossLoop('engine', bus.eng.lp); layers.hullwash = crossLoop('hullwash', bus.hull.lp);
  }
  addEventListener('pointerdown', audioOn, { once: true });
  function mixLog() {
    const g = (n) => +(layers[n] ? layers[n].out.gain.value : 0).toFixed(3);
    const o = { inside, ext: +bus.ext.g.gain.value.toFixed(3), extLP: Math.round(bus.ext.lp.frequency.value), engLP: Math.round(bus.eng.lp.frequency.value) };
    for (const n in layers) o[n] = g(n);
    o.pan = { wind: +layers.wind.pan.pan.value.toFixed(2), eng: +layers.engine.pan.pan.value.toFixed(2) };
    return o;
  }
  window.__sound = () => {
    let peak = 0, rms = 0, lo = -200, hi = -200;
    if (an) {
      const d = new Float32Array(an.fftSize); an.getFloatTimeDomainData(d); for (const v of d) { peak = Math.max(peak, Math.abs(v)); rms += v * v; } rms = Math.sqrt(rms / d.length);
      const f = new Float32Array(an.frequencyBinCount); an.getFloatFrequencyData(f);
      const bw = ac.sampleRate / an.fftSize, band = (a, b) => { let s = 0; for (let i = Math.floor(a / bw); i < b / bw; i++) s += 10 ** (f[i] / 10); return 10 * Math.log10(s + 1e-12); };
      lo = band(40, 500); hi = band(2000, 10000);
    }
    const db = (x) => (20 * Math.log10(x + 1e-9)).toFixed(1);
    return { state: ac && ac.state, loaded: Object.keys(bufs).length, rmsDb: db(rms), peakDb: db(peak), loDb: lo.toFixed(1), hiDb: hi.toFixed(1), mix: bus && mixLog() };
  };
  // impulse response for the open-sea tail of thunder: cut from the real sea recording, with a decaying envelope
  function buildVerb() {
    const b = bufs.sea; if (!b || verb.ready) return;
    const sr = ac.sampleRate, n = Math.floor(sr * 2.6), ir = ac.createBuffer(2, n, sr), src = b.getChannelData(0);
    for (let c = 0; c < 2; c++) { const d = ir.getChannelData(c), o = Math.floor(sr * (3 + 9 * c)); for (let i = 0; i < n; i++) d[i] = src[(o + i) % src.length] * Math.exp(-3.2 * i / n) * Math.min(1, i / (0.01 * sr)); }
    verb.conv.buffer = ir; verb.ready = true;
  }
  function oneShot(name, t, gain, lowpass = 20000, rate = 1, dest = null, pan = 0, wet = 0) {
    const b = bufs[name]; if (!b) return false;
    const s = ac.createBufferSource(); s.buffer = b; s.playbackRate.value = rate;
    const f = ac.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = lowpass;
    const g = ac.createGain(), p = ac.createStereoPanner(); g.gain.value = gain; p.pan.value = clamp(pan, -1, 1);
    s.connect(f).connect(g).connect(p).connect(dest || bus.ext.lp);
    if (wet > 0 && verb && verb.ready) { const w = ac.createGain(); w.gain.value = wet; g.connect(w).connect(verb.conv); }
    s.start(t); return true;
  }
  // camera right vector on the x-z plane (cam.yaw: forward = (sin yaw, -cos yaw))
  let camR = [1, 0], camPos = [0, 0, 0];
  const panOf = (dx, dz) => clamp(dx * camR[0] + dz * camR[1], -1, 1);
  // thunder: sound travels 343 m/s, so a far strike is heard seconds later, quieter, duller and more reverberant
  function thunder(dist = 0, az = null, k = 1, delay = null) {
    if (!ac || !sndOn) return;
    dist = Math.max(dist, 30);                       // even a mast strike is ~30 m from the listener: 90 ms after the flash
    const t = ac.currentTime + (delay === null ? dist / 343 : delay), far = 1 / (1 + dist / 1500);
    const pan = az === null ? 0 : 0.85 * panOf(Math.cos(az), Math.sin(az));
    const wet = 0.12 + 0.55 * (1 - far);
    const ok = dist < 1200 ? oneShot('thunder_close', t, k * (1.1 * far + 0.15), 1500 + 18000 * far, 0.95 + Math.random() * 0.1, null, pan, wet)
      : oneShot('thunder_far', t, k * (0.4 + 0.8 * far), 400 + 4000 * far, 0.9 + Math.random() * 0.15, null, pan, wet);
    AU.last = { dist, delay: +(t - ac.currentTime).toFixed(2), gain: +(k * (dist < 1200 ? 1.1 * far + 0.15 : 0.4 + 0.8 * far)).toFixed(2), pan: +pan.toFixed(2), ok };
    // until the recordings have loaded there is simply no thunder (no synthetic fallback: the sound is real recordings only)
    void ok;
  }
  let lastStroke = 0, lastAge = 9, lastFlash = 0, lastSlam = 0, slamT = 0, surfT = 0, surfG = 0, surfAng = 0, mixT = 0, slapT = 0, wipeT = 0, wipeDir = 1, near = 1;
  function slamHit(k) {
    if (!ac || !sndOn) return;
    const t = ac.currentTime; if (t - slamT < 1.6) return; slamT = t;
    oneShot('slam', t, clamp(k, 0.05, 1.2) * (0.3 + 0.7 * near), 2500 + 6000 * near, 0.9 + Math.random() * 0.2, bus.hull.lp, 0);
  }
  // one sweep of a wiper across wet glass: a short band-passed burst of the real rain-on-glass recording
  function wiperSweep(t, rain) {
    const b = bufs.glass; if (!b) return;
    const s = ac.createBufferSource(); s.buffer = b; const f = ac.createBiquadFilter(); f.type = 'bandpass'; f.frequency.value = 1800 + 900 * Math.random(); f.Q.value = 0.9;
    const g = ac.createGain(), p = ac.createStereoPanner(); p.pan.value = 0.25 * wipeDir;
    const a = 0.25 + 0.5 * rain; g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(a, t + 0.12); g.gain.linearRampToValueAtTime(0, t + 0.5);
    s.connect(f).connect(g).connect(p).connect(master); s.start(t, Math.random() * (b.duration - 1)); s.stop(t + 0.55);
  }
  // a sheet of spray hitting the windows: a heavier burst of the same rain-on-glass recording
  function glassSplash(t, amp) {
    const b = bufs.glass; if (!b) return;
    const s = ac.createBufferSource(); s.buffer = b; const f = ac.createBiquadFilter(); f.type = 'bandpass'; f.frequency.value = 1400; f.Q.value = 0.5;
    const g = ac.createGain(); g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(0.5 + 0.8 * amp, t + 0.04); g.gain.exponentialRampToValueAtTime(0.01, t + 0.9);
    s.connect(f).connect(g).connect(master); s.start(t, Math.random() * (b.duration - 1)); s.stop(t + 1);
  }
  function updateSound() {
    if (!ac) return;
    const t = ac.currentTime, W = P.windSpeed * (P.gust || 1), w = clamp((W - 2) / 22, 0, 1.05), sh = SIM.ship();
    const bridge = SIM.camMode() === 'bridge', rain = P.rain || 0;
    if (!verb.ready && bufs.sea) buildVerb();
    for (const n in layers) layers[n].tick();
    // camera, 10 Hz: listener position, yaw -> pan vectors, and how far the ship is
    if (t - mixT > 0.1) {
      mixT = t;
      const c = (window.CAP && window.CAP.state().cam) || { yaw: 0, x: sh.x, y: 5, z: sh.z }; camR = [Math.cos(c.yaw), Math.sin(c.yaw)]; camPos = [c.x, c.y, c.z];
      const d = bridge ? 0 : Math.hypot(c.x - sh.x, c.y, c.z - sh.z);
      near = bridge ? 1 : 1 / (1 + Math.max(0, d - 30) / 90);
      const ins = bridge ? 1 : 0, T = 0.3;
      if (ins !== inside) {   // door shut: exterior lowpassed and ducked; engine becomes a low hum behind the bulkhead
        inside = ins;
        bus.ext.lp.frequency.setTargetAtTime(ins ? 650 : 20000, t, T); bus.ext.g.gain.setTargetAtTime(ins ? 0.5 : 1, t, T);
        bus.hull.lp.frequency.setTargetAtTime(ins ? 1100 : 20000, t, T); bus.hull.g.gain.setTargetAtTime(ins ? 0.6 : 1, t, T);
      }
      bus.eng.lp.frequency.setTargetAtTime(ins ? 420 : 2500 + 9000 * Math.abs(P.throttle), t, 0.5);
      // direction: wind comes from where the waves go away from; swell from its own heading; surf from the shore; engine from the ship
      const wd = P.windDir * Math.PI / 180, sd = (P.swellDir || P.windDir) * Math.PI / 180;
      const pw = -panOf(Math.cos(wd), Math.sin(wd)) * 0.55, ps = -panOf(Math.cos(sd), Math.sin(sd)) * 0.35;
      const pe = bridge ? 0 : (() => { const dx = sh.x - c.x, dz = sh.z - c.z, h = Math.hypot(dx, dz); return h < 4 ? 0 : 0.7 * panOf(dx / h, dz / h); })();
      const pan = (n, v) => layers[n] && layers[n].pan.pan.setTargetAtTime(clamp(v, -1, 1), t, 0.3);
      pan('wind', pw); pan('howl', pw * 1.2); pan('sea', ps); pan('rainOut', 0); pan('surf', 0.8 * panOf(Math.cos(surfAng), Math.sin(surfAng)));
      pan('engine', pe); pan('hullwash', pe * 0.6);
    }
    const sp = Math.min(1, Math.abs(P.shipSpeed) / 8), thr = Math.abs(P.throttle);
    const day = 1 - Math.min(1, Math.max(0, (-1 - P.sunElev) / 6));
    const hi = 1 / (1 + Math.max(0, camPos[1] - 10) / 250);              // a drone up high hears less of the surface
    const set = (n, g) => layers[n] && layers[n].out.gain.setTargetAtTime(g, t, 0.4);
    set('sea', (0.35 + 0.35 * w + 0.06 * P.swellHs) * hi);
    set('wind', (0.03 + 0.8 * w * w) * (0.6 + 0.4 * hi));
    set('howl', 0.65 * w * w * w * (0.5 + 0.5 * (P.gust || 1) / 1.17));  // appears at gale force, louder in the gusts
    set('rainOut', 0.9 * rain * (bridge ? 1 : 0.5 + 0.5 * near));
    set('rainRoof', bridge ? 0.85 * rain : 0);
    set('glass', bridge ? 0.55 * Math.pow(rain, 0.7) : 0);
    set('hullwash', (0.05 + 0.75 * sp) * near);
    set('engine', (0.12 + 0.45 * thr) * near * (bridge ? 0.9 : 1));
    set('gulls', 0.32 * day * (1 - (P.storm || 0)) * (0.6 + 0.4 * near) * hi);
    if (layers.wind) layers.wind.setRate(0.85 + 0.2 * ((P.gust || 1) - 0.8));
    if (layers.howl) { layers.howl.setRate(1.25 + 0.35 * ((P.gust || 1) - 0.8)); bus.howl.frequency.setTargetAtTime(900 + 1500 * w, t, 0.5); }
    if (layers.engine) layers.engine.setRate(0.8 + 0.4 * thr);
    if (layers.hullwash) layers.hullwash.setRate(0.85 + 0.3 * sp);
    // surf grows as the ship nears a shore (checked twice a second)
    if (t - surfT > 0.5) {
      surfT = t; surfG = 0;
      for (const [r, g] of [[200, 0.7], [500, 0.4], [1100, 0.18]]) {
        let hit = false;
        for (let k = 0; k < 8 && !hit; k++) { hit = SIM.landH(sh.x + Math.cos(k * 0.785) * r, sh.z + Math.sin(k * 0.785) * r) > 0; if (hit) surfAng = k * 0.785; }
        if (hit) { surfG = g; break; }
      }
    }
    set('surf', surfG);
    // bow slam: the stem plunging hard into a sea (or @motion calls __audio.slam)
    if ('slamT' in sh) { if (sh.slamT !== lastSlam) { lastSlam = sh.slamT; if (sh.slamT > 0) slamHit(0.8 * (sh.slamI || 0.6)); } }   // @motion's slam event
    else { const bowV = sh.vh + sh.vp * 25; if (bowV < -2.6) slamHit(Math.min(1.2, (-bowV - 2) * 0.4)); }
    // lightning events from @sky: thunder follows each flash after dist / 343 s
    if (typeof SIM.flashes === 'function') {
      const now = SIM.time();
      if (lastFlash > now) lastFlash = now;
      for (const f of SIM.flashes(lastFlash, now)) thunder(f.dist, f.az * Math.PI / 180, f.kind === 'ic' ? 0.55 : 1, Math.max(0, f.dist / 343 - (now - f.t)));
      lastFlash = now;
    }
    // wave slaps against the hull, more often and harder in a bigger sea
    if (t > slapT && near > 0.15) {
      const hs = Math.hypot(0.0213 * W * W / 9.81 * 0.3, P.swellHs);
      slapT = t + (0.5 + Math.random() * 2.2) / (0.4 + 0.6 * clamp(hs, 0, 5));
      oneShot('slam', t, (0.04 + 0.05 * hs) * near * Math.random(), 1600 + 800 * Math.random(), 1.35 + 0.5 * Math.random(), bus.hull.lp, (Math.random() - 0.5) * 0.8);
    }
    // wipers (bridge only): the state comes from the bridge stream
    const G = window.GLASS;
    if (G && typeof G.phase === 'number') {      // @bridge: a blade stroke = phase crossing 0 / 0.5; a spray hit = sheetAge reset
      const stroke = Math.floor(G.phase * 2);
      if (bridge && G.wipers && stroke !== lastStroke && rain > 0.02) { wiperSweep(t, rain); wipeDir = -wipeDir; }
      lastStroke = stroke;
      if (bridge && G.sheetAge < lastAge) glassSplash(t, G.sheetAmp || 0.5);
      lastAge = G.sheetAge;
    } else if (bridge && AU.wiper.on && rain > 0.02 && t > wipeT) { wiperSweep(t, rain); wipeDir = -wipeDir; wipeT = t + (AU.wiper.period || 2.6) / 2; }
  }

  // ---- helm keys (live) ----
  const keys = {};
  let rudderByKey = false, aground = 0;
  if (!scripted && qs.get('free') !== '1') {
    addEventListener('keydown', (e) => { if (e.target.tagName === 'INPUT') return; keys[e.code] = true; if (/^(Arrow|Key[WASDQE])/.test(e.code)) { e.preventDefault(); audioOn(); } });
    addEventListener('keyup', (e) => { keys[e.code] = false; });
    addEventListener('blur', () => { for (const k in keys) keys[k] = false; });
  }
  function liveHelm(dt) {
    const up = keys.KeyW || keys.ArrowUp, dn = keys.KeyS || keys.ArrowDown;
    const lt = keys.KeyA || keys.ArrowLeft, rt = keys.KeyD || keys.ArrowRight;
    if (up || dn) setCtl('throttle', P.throttle + (up ? 0.5 : -0.5) * dt);
    if (lt || rt) { rudderByKey = true; setCtl('rudder', P.rudder + (rt ? 45 : -45) * dt); }
    else if (rudderByKey) { const r = P.rudder; setCtl('rudder', Math.sign(r) * Math.max(0, Math.abs(r) - 35 * dt)); if (Math.abs(P.rudder) < 0.01) rudderByKey = false; }
    const thruster = (keys.KeyE ? 1 : 0) - (keys.KeyQ ? 1 : 0);
    stepShip(helm, P, thruster, dt);
    // aground: the keel (4.5 m draft) drags on the bottom just ahead of the bow and the ship grinds to a halt
    const S = SIM.ship(), fx = Math.cos(helm.heading * Math.PI / 180), fz = -Math.sin(helm.heading * Math.PI / 180);
    aground = Math.max(0, aground - dt);
    const sv = Math.sign(helm.v) || 1;
    if (SIM.landH(S.x + fx * sv * 42, S.z + fz * sv * 42) > -4.5) {
      helm.v *= Math.max(0, 1 - dt * 3);
      if (Math.abs(helm.v) < 0.3) helm.v = 0;
      if (P.throttle * sv > 0) setCtl('throttle', 0);
      aground = 2.5;
    }
    if (Math.abs(helm.v) > 0.3 || up || dn || lt || rt) SIM.orbit.idle = 0;
  }
  function applyHelm(h) { P.shipSpeed = h.v; P.shipHeading = h.heading; P.heel = h.heel; P.shipSway = h.sway || 0; P.shipDrift = [h.dx || 0, h.dz || 0]; }

  // ---- auto lightning in storms (live only) ----
  let nextAuto = 4;
  function autoLightning(t) {
    if (scripted || P.clouds < 0.8 || P.windSpeed < 15) { nextAuto = t + 3; return; }
    if (t > nextAuto) {
      // most strikes land out at sea, 0.8 to 6 km away; now and then one finds the mast
      if (Math.random() < 0.15) doStrike();
      else {
        const S = SIM.ship(), a = Math.random() * Math.PI * 2, d = 800 + Math.random() * 5200;
        SIM.strike(0.03, [S.x + Math.cos(a) * d, S.z + Math.sin(a) * d]);
        AU.legacyThunder(d, a);
      }
      nextAuto = t + 5 + Math.random() * 8;
    }
  }

  // ---- per-frame hook ----
  const script = scripted ? makeReelScript(SIM, ctl, setCtl, strikeBtn) : null;
  // scripted: integrate the helm from 0 to t every call, so any single frame is exact
  const scriptHelm = (t) => {
    const h = { v: 0.35 * VMAX, yaw: 0, heading: BASE_HEADING, heel: 0 }, n = Math.ceil(t * 60);
    for (let i = 0; i < n; i++) { const ti = (i + 0.5) / 60; stepHelm(h, script.throttle(ti), script.rudder(ti), 1 / 60); }
    return h;
  };
  let lastStats = -1;
  window.SIMHOOK = (t, dt) => {
    if (script) { script(t); applyHelm(scriptHelm(t)); }
    else { liveHelm(dt); applyHelm(helm); }
    if (tween) {
      const u = ease(Math.min(1, (t - tween.t0) / tween.dur));
      for (const k in tween.to) setCtl(k, tween.from[k] + (tween.to[k] - tween.from[k]) * u);
      if (u >= 1) tween = null;
    }
    if (film) {
      if (filmTap) filmTap(t);
      for (const e of film.ev || []) if (!e.done && t >= e[0]) { e.done = true; e[1]({ tween: tweenTo, set: setCtl, strike: SIM.strike, ship: SIM.ship, P }); }
    } else if (!scripted) { autoLightning(t); weather(t, dt); }
    if (scripted || t - lastStats > 0.12 || t < lastStats) { updateStats(); lastStats = t; }
    updateSound();
  };
  if (qs.get('sea') && !film && !reel && !scripted) {   // [swarm:live] ?sea=north-sea (&seaTime=ISO for a fixed test time)
    if (qs.get('seaTime')) window.LIVE.setFakeTime(qs.get('seaTime'));
    startReal(qs.get('sea'));
  }
  if (film) {
    // start the shot already under way in its weather
    for (const k in film.wx) setCtl(k, film.wx[k]);
    setCtl('throttle', film.throttle); helm.thr = film.throttle; helm.v = film.throttle * VMAX;
    if (film.heading != null) helm.heading = film.heading;
    if (film.tap) {
      // a cursor glides to the chip, taps it (the chip's own click handler runs), then drifts off
      const cur = html('<div id="cursor" style="display:block"><svg viewBox="0 0 24 24"><path d="M3 2 L3 19 L7.6 14.8 L10.6 21.4 L13.4 20.2 L10.5 13.7 L16.8 13.7 Z" fill="#fff" stroke="#111" stroke-width="1.4" stroke-linejoin="round"/></svg></div>');
      const rip = html('<div id="ripple"></div>');
      document.body.append(cur, rip);
      const chip = chipEls[film.tap.chip], T = film.tap.t;
      let tapped = false;
      filmTap = (t) => {
        const r = chip.getBoundingClientRect(), cx = r.left + r.width * 0.55, cy = r.top + r.height * 0.6;
        const x0 = innerWidth * 0.7, y0 = innerHeight * 0.48, x1 = innerWidth * 0.78, y1 = innerHeight * 0.52;
        const u1 = ease(Math.min(1, Math.max(0, t / (T - 0.1)))), u2 = ease(Math.min(1, Math.max(0, (t - T - 0.5) / 1.2)));
        const x = x0 + (cx - x0) * u1 + (x1 - cx) * u2, y = y0 + (cy - y0) * u1 + (y1 - cy) * u2;
        cur.style.transform = `translate(${x - 2}px, ${y - 2}px)`;
        cur.classList.toggle('down', t >= T && t < T + 0.15);
        if (!tapped && t >= T) { tapped = true; chip.click(); }
        const k = (t - T) / 0.45;
        if (k >= 0 && k < 1) { rip.style.left = `${cx}px`; rip.style.top = `${cy}px`; rip.style.opacity = String(0.7 * (1 - k)); rip.style.transform = `scale(${0.4 + 0.9 * k})`; }
        else rip.style.opacity = '0';
      };
    }
  }
  updateStats();
}

// ------------------------------------------------------------------------------------------
// Scripted reel: a cursor drives the simulator like a screen recording.
// ------------------------------------------------------------------------------------------
export const REEL_EVENTS = {   // for the sound mix
  grab: [1.35, 4.15, 7.25, 9.05, 10.95, 12.6, 13.7], release: [3.4, 6.6, 8.4, 10.3, 11.9, 12.75, 15.8], strikes: [12.65, 16.4],
};

function makeReelScript(SIM, ctl, setCtl, strikeBtn) {
  const cur = document.createElement('div'); cur.id = 'cursor';
  cur.innerHTML = '<svg viewBox="0 0 24 24"><path d="M3 2 L3 19 L7.6 14.8 L10.6 21.4 L13.4 20.2 L10.5 13.7 L16.8 13.7 Z" fill="#fff" stroke="#111" stroke-width="1.4" stroke-linejoin="round"/></svg>';
  const rip = document.createElement('div'); rip.id = 'ripple';
  document.body.append(cur, rip);
  cur.style.display = 'block';

  const thumb = (k) => () => { const r = ctl[k].th.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; };
  const at = (fx, fy) => () => [fx * innerWidth, fy * innerHeight];
  const btn = () => { const r = strikeBtn.getBoundingClientRect(); return [r.left + r.width * 0.45, r.top + r.height * 0.55]; };
  // waypoints: [t, position fn, mouse down]
  const W = [
    [0.0, at(0.72, 0.50), 0], [0.8, at(0.66, 0.55), 0],
    [1.2, thumb('throttle'), 0], [1.35, thumb('throttle'), 1], [3.4, thumb('throttle'), 1], [3.55, thumb('throttle'), 0],
    [4.0, thumb('windSpeed'), 0], [4.15, thumb('windSpeed'), 1], [6.6, thumb('windSpeed'), 1], [6.75, thumb('windSpeed'), 0],
    [7.1, thumb('swellHs'), 0], [7.25, thumb('swellHs'), 1], [8.4, thumb('swellHs'), 1], [8.55, thumb('swellHs'), 0],
    [8.9, thumb('clouds'), 0], [9.05, thumb('clouds'), 1], [10.3, thumb('clouds'), 1], [10.45, thumb('clouds'), 0],
    [10.8, thumb('rudder'), 0], [10.95, thumb('rudder'), 1], [11.9, thumb('rudder'), 1], [12.05, thumb('rudder'), 0],
    [12.5, btn, 0], [12.6, btn, 1], [12.75, btn, 0],
    [13.5, at(0.76, 0.36), 0], [13.7, at(0.76, 0.36), 1], [15.8, at(0.54, 0.39), 1], [16.0, at(0.54, 0.39), 0],
    [18.0, at(0.56, 0.42), 0],
  ];
  const track = (keys) => (t) => {
    if (t <= keys[0][0]) return keys[0][1];
    for (let i = 0; i < keys.length - 1; i++) {
      const [ta, va] = keys[i], [tb, vb] = keys[i + 1];
      if (t <= tb) return va + (vb - va) * ease((t - ta) / (tb - ta));
    }
    return keys[keys.length - 1][1];
  };
  const throttle = track([[0, 0.35], [1.35, 0.35], [3.4, 1.0]]);
  const rudder = track([[0, 0], [10.95, 0], [11.9, 22]]);
  const wind = track([[0, 6], [4.15, 6], [6.6, 19]]);
  const swell = track([[0, 0.8], [7.25, 0.8], [8.4, 3.0]]);
  const clouds = track([[0, 0.35], [9.05, 0.35], [10.3, 0.88]]);
  const sun = track([[0, 38], [9.05, 38], [10.3, 30]]);
  const azBase = track([[0, 118], [13.7, 196]]);
  const rows = { throttle: [1.35, 3.4], windSpeed: [4.15, 6.6], swellHs: [7.25, 8.4], clouds: [9.05, 10.3], rudder: [10.95, 11.9] };

  const run = (t) => {
    setCtl('throttle', throttle(t)); setCtl('rudder', rudder(t));
    setCtl('windSpeed', wind(t)); setCtl('swellHs', swell(t)); setCtl('clouds', clouds(t)); setCtl('sunElev', sun(t));
    for (const k in rows) ctl[k].row.classList.toggle('active', t >= rows[k][0] && t <= rows[k][1]);
    // cursor
    let i = 0; while (i < W.length - 2 && t > W[i + 1][0]) i++;
    const [ta, fa, da] = W[i], [tb, fb] = W[i + 1];
    const u = ease(Math.min(1, Math.max(0, (t - ta) / (tb - ta))));
    const a = fa(), b = fb(); const x = a[0] + (b[0] - a[0]) * u, y = a[1] + (b[1] - a[1]) * u;
    cur.style.transform = `translate(${x - 2}px, ${y - 2}px)`;
    cur.style.opacity = String(Math.min(1, t / 0.5));
    cur.classList.toggle('down', !!da && t < tb);
    // click ripple on each press
    const press = W.find(([tw, , d], j) => d && j > 0 && !W[j - 1][2] && t >= tw && t < tw + 0.45);
    if (press) { const k = (t - press[0]) / 0.45; const p = press[1](); rip.style.left = `${p[0]}px`; rip.style.top = `${p[1]}px`;
      rip.style.opacity = String(0.7 * (1 - k)); rip.style.transform = `scale(${0.4 + 0.9 * k})`; } else rip.style.opacity = '0';
    strikeBtn.classList.toggle('press', t >= 12.6 && t < 12.75);
    // camera: slow drift, then the visible drag on the canvas turns it (live mapping: 0.25 deg per px)
    let az = azBase(t);
    if (t > 13.7) { const k = ease(Math.min(1, (t - 13.7) / 2.1)); az += (0.76 - 0.54) * innerWidth * 0.25 * k; }
    Object.assign(SIM.orbit, { az, el: 7 + 2 * sstep(13.7, 15.8, t), dist: 112 + 18 * sstep(2, 11, t) - 10 * sstep(13.7, 15.8, t), fov: 46, ty: 8, idle: 0, tilt: 10 });
    // strikes: the click, then one automatic storm strike
    if (t >= REEL_EVENTS.strikes[1]) SIM.P.strikeT = REEL_EVENTS.strikes[1];
    else if (t >= REEL_EVENTS.strikes[0]) SIM.P.strikeT = REEL_EVENTS.strikes[0];
    else SIM.P.strikeT = -1;
  };
  run.throttle = throttle; run.rudder = rudder;
  return run;
}
