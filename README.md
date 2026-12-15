# Storm Passage

A drivable ocean simulator that runs live in the browser with WebGPU. Steer a ship through a simulated sea, change the wind, swell, clouds and sun, and call down lightning.

**Live demo:** https://c7xto.github.io/storm-passage/

## Controls

| Input | Does |
|---|---|
| W / ↑ and S / ↓ | Throttle up and down |
| A / ← and D / → | Rudder to port or starboard |
| Drag on the sea | Orbit the camera |
| Scroll | Zoom |
| Dock sliders | Throttle, rudder, wind, swell, clouds, sun |
| Lightning strike | Brings a bolt down on the mast |

Needs a browser with WebGPU: Chrome or Edge on a computer, Chrome on Android, or Safari on iOS 26 or later.

## What is inside

- Ocean waves from an FFT spectrum (6 cascades of 256²) that responds to wind speed.
- Physically based sky, ray-marched volumetric clouds, bloom and tone mapping.
- Ship buoyancy from 16 points sampled on the water, wake foam, throttle and rudder handling.
- Lightning with flicker, sea reflection and ship lighting.

## Credits

- Ocean renderer based on [web-ocean](https://github.com/Noniv/web-ocean) by Maksymilian Dendura, MIT license (see LICENSE).
- Ship model from mint.gg, CC0.
- glTF loading with [three.js](https://threejs.org), MIT license (see vendor/three/LICENSE).

Made by ZEV CODES (@zevcodes).
