// Simulator UI: stats card, control dock (presets, sliders, strike), live sound,
// auto lightning in storms, and the scripted "driven live" reel (?script=reel).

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
  { k: 'windSpeed', label: 'Wind', min: 2, max: 28, fmt: (v) => `${v.toFixed(1)} m/s` },
  { k: 'swellHs', label: 'Swell', min: 0, max: 5, fmt: (v) => `${v.toFixed(1)} m` },
  { k: 'clouds', label: 'Clouds', min: 0.1, max: 0.95, fmt: (v) => `${Math.round(v * 100)}%` },
  { k: 'sunElev', label: 'Sun', min: 4, max: 60, fmt: (v) => `${Math.round(v)}°` },
];

const PRESETS = {
  Calm: { windSpeed: 4, swellHs: 0.5, clouds: 0.3, sunElev: 42 },
  Breeze: { windSpeed: 13, swellHs: 2, clouds: 0.48, sunElev: 35 },
  Gale: { windSpeed: 19, swellHs: 3.2, clouds: 0.78, sunElev: 26 },
  Storm: { windSpeed: 26, swellHs: 4.6, clouds: 0.95, sunElev: 18 },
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
  for (const k in BASE) if (!qs.has(k)) P[k] = BASE[k];
  if (!qs.has('volSteps') && reel) P.volSteps = 96;
  for (const el of ['bar', 'mark']) { const e = document.getElementById(el); if (e) e.remove(); }
  if (qs.get('ui') === '0' && !reel) return;

  const st = document.createElement('style'); st.textContent = CSS; document.head.appendChild(st);
  const html = (s) => { const t = document.createElement('template'); t.innerHTML = s.trim(); return t.content.firstChild; };

  // ---- stats card ----
  const stats = html(`<div id="stats" class="sim glass">
    <h1>STORM PASSAGE</h1><div class="sub"><span class="live"></span>LIVE OCEAN SIMULATION · WEBGPU</div>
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
      <a href="https://creativecommons.org/licenses/by/3.0/" target="_blank" rel="noopener">CC-BY 3.0</a>, via <a href="https://poly.pizza" target="_blank" rel="noopener">Poly Pizza</a>.</div></div>`);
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
    c.addEventListener('click', () => tweenTo(PRESETS[name], 1.6));
    dock.querySelector('.chips').appendChild(c); chipEls[name] = c;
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
      tween = null; trk.setPointerCapture(e.pointerId); row.classList.add('active'); setCtl(c.k, fromX(e.clientX)); audioOn();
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
    const hint = html(`<div id="hint" class="sim">W/S throttle · A/D rudder · drag to orbit · scroll to zoom · 1-4 views · P photo</div>`);
    document.body.appendChild(hint);
  }

  // ---- weather coupling: more cloud = darker, greyer, mistier ----
  function applyDerived() {
    const storm = sstep(0.5, 0.92, P.clouds);
    SIM.set('exposure', BASE.exposure * (1 - 0.38 * storm));
    SIM.set('sat', BASE.sat * (1 - 0.3 * storm));
    SIM.set('mist', BASE.mist + 7 * storm);
    SIM.set('haze', BASE.haze + 1.6 * storm);
    SIM.set('volSun', BASE.volSun * (1 - 0.55 * storm));
    SIM.set('volAmb', BASE.volAmb * (1 - 0.35 * storm));
    SIM.set('warmth', BASE.warmth - 0.12 * storm);
    SIM.set('contrast', BASE.contrast + 0.08 * storm);
    SIM.set('storm', storm);
    SIM.set('rain', sstep(0.8, 0.94, P.clouds) * sstep(14, 22, P.windSpeed));
    // whitecap cover follows the measured law W = 3.84e-6 U^3.41 (Monahan & O'Muircheartaigh)
    const W = (u) => 3.84e-6 * Math.pow(Math.max(u, 0), 3.41);
    SIM.set('foam', Math.min(1.3, Math.max(0.15, BASE.foam + 6 * (W(P.windSpeed) - W(13)))));
  }
  function setCtl(k, v) {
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
    thunder();
  }

  // ---- stats ----
  function updateStats() {
    const U = P.windSpeed;
    const bft = BEAUFORT.findIndex(([v]) => U < v);
    $('sWind').textContent = `${U.toFixed(1)} m/s`;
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
    for (const n in chipEls) chipEls[n].classList.toggle('on', n === name);
  }

  // ---- live sound (WebAudio, starts on first interaction) ----
  let ac = null, gSea = null, gWind = null, sndOn = true, noiseBuf = null;
  if ($('photo')) $('photo').addEventListener('click', () => window.__togglePhoto());
  const sndBtn = $('snd');
  sndBtn.addEventListener('click', () => { sndOn = !sndOn; sndBtn.textContent = sndOn ? '🔊' : '🔇'; audioOn(); if (ac) (sndOn ? ac.resume() : ac.suspend()); });
  function audioOn() {
    if (ac || scripted || !sndOn) return;
    ac = new AudioContext();
    noiseBuf = ac.createBuffer(2, ac.sampleRate * 4, ac.sampleRate);
    for (let ch = 0; ch < 2; ch++) { const d = noiseBuf.getChannelData(ch); for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1; }
    const loop = (type, f, q) => {
      const s = ac.createBufferSource(); s.buffer = noiseBuf; s.loop = true;
      const fl = ac.createBiquadFilter(); fl.type = type; fl.frequency.value = f; fl.Q.value = q;
      const g = ac.createGain(); g.gain.value = 0; s.connect(fl).connect(g).connect(ac.destination); s.start(); return g;
    };
    gSea = loop('lowpass', 420, 0.5); gWind = loop('bandpass', 700, 0.7);
  }
  addEventListener('pointerdown', audioOn, { once: true });
  // thunder: sound travels 343 m/s, so a far strike is heard seconds later, quieter and duller
  function thunder(dist = 0) {
    if (!ac || !sndOn) return;
    const t = ac.currentTime + dist / 343, far = 1 / (1 + dist / 1500);
    const crack = ac.createBufferSource(); crack.buffer = noiseBuf;
    const hp = ac.createBiquadFilter(); hp.type = 'highpass'; hp.frequency.value = 900;
    const gc = ac.createGain(); gc.gain.setValueAtTime(0.9 * far * far + 0.001, t); gc.gain.exponentialRampToValueAtTime(0.001, t + 0.35);
    crack.connect(hp).connect(gc).connect(ac.destination); crack.start(t); crack.stop(t + 0.4);
    const boom = ac.createBufferSource(); boom.buffer = noiseBuf; boom.loop = true;
    const lp = ac.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 70 + 70 * far;
    const gb = ac.createGain(); gb.gain.setValueAtTime(0, t); gb.gain.linearRampToValueAtTime(2.6 * far, t + 0.05 + 0.4 * (1 - far));
    gb.gain.exponentialRampToValueAtTime(0.001, t + 5.5 + 3 * (1 - far));
    boom.connect(lp).connect(gb).connect(ac.destination); boom.start(t); boom.stop(t + 8.6);
  }
  function updateSound() {
    if (!ac) return;
    const w = (P.windSpeed - 2) / 18, t = ac.currentTime;
    gSea.gain.setTargetAtTime(0.18 + 0.35 * w + 0.08 * P.swellHs / 4, t, 0.3);
    gWind.gain.setTargetAtTime(0.02 + 0.22 * w * w, t, 0.3);
  }

  // ---- helm keys (live) ----
  const keys = {};
  let rudderByKey = false, aground = 0;
  if (!scripted && qs.get('free') !== '1') {
    addEventListener('keydown', (e) => { if (e.target.tagName === 'INPUT') return; keys[e.code] = true; if (/^(Arrow|Key[WASD])/.test(e.code)) { e.preventDefault(); audioOn(); } });
    addEventListener('keyup', (e) => { keys[e.code] = false; });
    addEventListener('blur', () => { for (const k in keys) keys[k] = false; });
  }
  function liveHelm(dt) {
    const up = keys.KeyW || keys.ArrowUp, dn = keys.KeyS || keys.ArrowDown;
    const lt = keys.KeyA || keys.ArrowLeft, rt = keys.KeyD || keys.ArrowRight;
    if (up || dn) setCtl('throttle', P.throttle + (up ? 0.5 : -0.5) * dt);
    if (lt || rt) { rudderByKey = true; setCtl('rudder', P.rudder + (rt ? 45 : -45) * dt); }
    else if (rudderByKey) { const r = P.rudder; setCtl('rudder', Math.sign(r) * Math.max(0, Math.abs(r) - 35 * dt)); if (Math.abs(P.rudder) < 0.01) rudderByKey = false; }
    stepHelm(helm, P.throttle, P.rudder, dt);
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
  function applyHelm(h) { P.shipSpeed = h.v; P.shipHeading = h.heading; P.heel = h.heel; }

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
        thunder(d);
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
    if (!scripted) autoLightning(t);
    if (scripted || t - lastStats > 0.12 || t < lastStats) { updateStats(); lastStats = t; }
    updateSound();
  };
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
