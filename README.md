# Storm Passage

A drivable ocean simulator that runs live in the browser with WebGPU. Steer a ship through a simulated sea, change the wind, swell, clouds and sun, and call down lightning.

**Live demo:** https://c7xto.github.io/storm-passage/

## Controls

| Input | Does |
|---|---|
| W / ↑ and S / ↓ | Throttle up and down |
| A / ← and D / → | Rudder to port or starboard |
| Q / E | Bow thruster to port or starboard (strong at low speed) |
| V | Wipers on or off (bridge view) |
| Drag on the sea | Orbit the camera (on the Bridge view: look around) |
| Scroll / pinch | Zoom |
| 1 2 3 4 (or C) | Orbit, Chase, Bridge and Drone views |
| P | Photo mode: hides the panels, saves a PNG |
| Dock sliders | Throttle, rudder, wind, swell, clouds, sun (below the horizon: night) |
| Weather chips | Calm, Breeze, Gale, Storm, Night; Live lets the weather drift on its own |
| Lightning strike | Brings a bolt down on the mast; in a storm, strikes also land out at sea |

Needs a browser with WebGPU: Chrome or Edge on a computer, Chrome on Android, or Safari on iOS 26 or later.

## What is inside

- Ocean waves from an FFT spectrum (6 cascades of 256²) that responds to wind speed.
- Physically based sky, ray-marched volumetric clouds, bloom and tone mapping.
- Ship buoyancy from 16 points sampled on the water, and handling with engine lag, sway, yaw inertia, leeway in the wind, turn and wave resistance, and a bow thruster.
- A physical ship wake: Kelvin waves summed from the ship's past positions, plus a world-locked trail of white water, aerated turquoise water and a long smoothed slick.
- Storms with rain, whitecaps that follow the measured wind law, distant lightning and thunder that arrives at the speed of sound.
- Islands with beaches, cliffs, shallow turquoise water and surf, covered by about 120,000 instanced trees (broadleaf, conifer, palm) that sway in the wind.
- Ship shadow on the water, a foam line along the hull, bow spray and wind-blown spindrift.
- Gusty wind, live weather that drifts around the chosen preset, and cloud shadows that move across sea and islands.
- Night: moonlight on the water, stars, navigation lights with their proper arcs and reflections, and a deck floodlight.
- Real sea: pick a sea area and the waves, wind, cloud, rain and sun follow the live conditions there.
- Real recorded sound (sea, wind, rain, hull wash, engine, gulls, surf, bow slams, thunder) mixed live from the simulation.
- Channel markers and a buoy moored on the shoal.
- Sea life and traffic: dolphins riding the bow wave, circling sharks, a humpback, jumping tuna, gulls following the ship, and sailboats, trawlers, a motor yacht and a container ship riding the same waves.
- Lightning with flicker, sea reflection and ship lighting.

## Credits

- Ocean renderer based on [web-ocean](https://github.com/Noniv/web-ocean) by Maksymilian Dendura, MIT license (see LICENSE).
- Ship model from mint.gg, CC0.
- Shark, Dolphin, Whale and Fish Tuna by Quaternius, CC0, via [Poly Pizza](https://poly.pizza).
- Flying seagull, Sailboat and Boat by Poly by Google; Yacht and Container Ship by Alex Safayan. All [CC-BY 3.0](https://creativecommons.org/licenses/by/3.0/), via Poly Pizza. Model pages are listed in assets/world/CREDITS.md.
- Ocean Buoy and Lateral Sea Marker from [Poly Haven](https://polyhaven.com), CC0.
- Sound recordings by Joseph Sardin, [BigSoundBank](https://bigsoundbank.com), CC0 (see assets/sound/CREDITS.md).
- Live sea data from [Open-Meteo](https://open-meteo.com) (Marine and Forecast APIs), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Star positions from the Yale Bright Star Catalogue, 5th revised edition (Hoffleit and Warren, 1991), via NASA HEASARC.
- Moon map from the NASA Scientific Visualization Studio CGI Moon Kit, public domain.
- glTF loading with [three.js](https://threejs.org), MIT license (see vendor/three/LICENSE).

Made by ZEV CODES (@zevcodes).
