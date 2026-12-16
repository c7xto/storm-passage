// Auto exposure (eye / camera adaptation) from the measured scene luminance.
// One workgroup reads a small bloom mip (1/8 res), takes a centre-weighted log-average of the luminance
// with the log range clamped like a trimmed histogram (Unreal: histogram log min/max), adapts it over time
// (Unreal defaults: ~3 EV/s brightening, ~1 EV/s darkening) and writes the exposure the composite uses.
// Exposure = nominal * 2^(-(Lscene - Lref)) with partial compensation for scenes darker than the reference,
// so night stays darker than day the way an adapted eye still sees it, within [min, max] stops.
export const EXPOSURE = /* wgsl */ `
struct EP { p: vec4f, q: vec4f };   // p: dt, log2(nominal exposure), min log2 E, max log2 E; q: speed up, speed down, dark compensation, reference log2 L
struct ES { adapted: f32, goal: f32, exposure: f32, frame: f32 };
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> U: EP;
@group(0) @binding(2) var<storage, read_write> S: ES;
var<workgroup> sh: array<vec2f, 256>;
@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) li: u32) {
  let dim = textureDimensions(src);
  let n = dim.x * dim.y;
  let lo = U.q.w - 9.0;
  let hi = U.q.w + 5.0;
  var acc = vec2f(0.0);
  for (var i = li; i < n; i += 256u) {
    let px = vec2u(i % dim.x, i / dim.x);
    let c = textureLoad(src, px, 0).rgb;
    let l = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    let ll = clamp(log2(max(l, 1e-7)), lo, hi);
    // centre-weighted metering, a little wider along the horizon
    let d = ((vec2f(px) + 0.5) / vec2f(dim) - 0.5) * vec2f(1.4, 2.0);
    let w = 1.0 / (1.0 + 2.5 * dot(d, d));
    acc += vec2f(ll * w, w);
  }
  sh[li] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (li < s) { sh[li] += sh[li + s]; }
    workgroupBarrier();
  }
  if (li == 0u) {
    let tgt = sh[0].x / max(sh[0].y, 1e-6);
    var cur = S.adapted;
    if (S.frame < 0.5) { cur = tgt; }
    let d = tgt - cur;
    let rate = select(U.q.y, U.q.x, d > 0.0);
    cur += d * (1.0 - exp(-U.p.x * rate));
    let rel = cur - U.q.w;
    let comp = select(rel, rel * U.q.z, rel < 0.0);
    S.adapted = cur;
    S.goal = tgt;
    S.exposure = exp2(clamp(U.p.y - comp, U.p.z, U.p.w));
    S.frame = 1.0;
  }
}
`;
