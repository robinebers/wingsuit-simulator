#include "render/post/post.wgsl"
#include "render/post/color.wgsl"

// Bakes the look into a 3D table. Contrast is applied to brightness and the ratios of the scene colours are kept, because a
// contrast curve per channel multiplies saturation in the shadows (blue shade turns indigo) and shifts bright skies to cyan.
// Only mid and bright tones get a share of the per-channel curve: it makes colours rich and lets them roll off to white.
// Constants come from look.ts.

struct Look {
  red: f32, blue: f32, peak: f32, channel: f32,
  saturation: f32, vibrance: f32, bleach: f32, shadeTurn: f32,
  shade: f32, skyTurn: f32, sky: f32, skyDeep: f32,
  greenTurn: f32, green: f32, white: f32, signal: f32,
  curve: array<f32, 256>,
}
@group(2) @binding(1) var table: texture_storage_3d<rgba16float, write>;
@group(2) @binding(2) var<storage, read> look: Look;

/** Exposed light to display light. */
fn film(x: f32) -> f32 {
  let t = saturate((log2(max(x, 1e-7) / MID) - LUT_LOW) / (LUT_HIGH - LUT_LOW)) * 255.0;
  let i = min(u32(t), 254u);
  return srgbDecode(vec3f(mix(look.curve[i], look.curve[i + 1u], t - f32(i)))).x;
}
/** 1 at a hue in degrees, falling to 0 at `width` away. */
fn band(hue: f32, centre: f32, width: f32) -> f32 {
  return smoothstep(width, 0.0, abs(fract((hue - centre) / 360.0 + 0.5) - 0.5) * 360.0);
}

@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = textureDimensions(table).x;
  if (any(id >= vec3u(n))) { return; }
  let c = unshaper(vec3f(id) / (f32(n) - 1.0)) * vec3f(look.red, 1.0, look.blue);
  let top = max(c.r, max(c.g, c.b));
  let scene = toOklab(c / max(top, 1e-7));
  let sceneChroma = length(scene.yz);
  let hue = degrees(atan2(scene.z, scene.y));
  // Orange fabric and red roofs: their strongest channel alone drives the curve, so nothing clips and turns salmon.
  let signal = smoothstep(0.07, 0.13, sceneChroma) * band(hue, 45.0, 55.0);
  let drive = max(mix(luminance(c), top, mix(look.peak, 1.0, signal)), 1e-7);
  let kept = c * (film(drive) / drive);
  let single = vec3f(film(c.r), film(c.g), film(c.b));
  var lab = toOklab(mix(kept, single, look.channel * (1.0 - signal) * smoothstep(-2.2, 1.0, log2(drive / MID))));

  // Which colour is it? Judged on the scene, not on what the curve made of it.
  let chroma = length(lab.yz);
  if (sceneChroma > 1e-5 && chroma > 1e-6) {
    let blue = band(hue, 250.0, 50.0);
    let green = band(hue, 128.0, 38.0);
    // Shade is lit by the sky and only a little less blue than the sky itself. Photographs show one quiet and the other deep.
    let deep = smoothstep(0.099, 0.135, sceneChroma);
    let sky = blue * deep;
    let shade = blue * (1.0 - deep);
    let angle = radians(hue + look.shadeTurn * shade * smoothstep(0.02, 0.06, sceneChroma) + look.skyTurn * sky + look.greenTurn * green);
    var gain = look.saturation * (1.0 + look.vibrance * (1.0 - smoothstep(0.04, 0.2, chroma)));
    gain *= 1.0 + look.sky * sky + look.green * green - look.shade * shade + look.signal * signal;
    gain *= 1.0 - look.bleach * (1.0 - 0.8 * signal) * smoothstep(0.86, 0.99, lab.x);
    lab.x *= 1.0 - look.skyDeep * sky * smoothstep(0.3, 0.6, lab.x) * smoothstep(0.97, 0.85, lab.x);
    lab = vec3f(lab.x, vec2f(cos(angle), sin(angle)) * (chroma * gain));
  }

  // Into the gamut of the display by giving up chroma, never by clipping a channel.
  let wide = post.outMode != 0u;
  let peak = srgbDecode(vec3f(look.white)).x;
  var rgb = fromOklab(lab);
  if (wide) { rgb = REC709_TO_P3 * rgb; }
  let l = clamp(select(luminance(rgb), dot(rgb, vec3f(0.2289746, 0.6917385, 0.0792869)), wide), 0.0, peak);
  let low = min(rgb.r, min(rgb.g, rgb.b));
  let high = max(rgb.r, max(rgb.g, rgb.b));
  var k = 1.0;
  if (low < 0.0) { k = min(k, l / max(l - low, 1e-6)); }
  if (high > peak) { k = min(k, (peak - l) / max(high - l, 1e-6)); }
  rgb = clamp(mix(vec3f(l), rgb, saturate(k)), vec3f(0.0), vec3f(peak));
  textureStore(table, id, vec4f(srgbEncode(rgb), 1.0));
}
