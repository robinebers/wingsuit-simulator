// Runs once per level (0 and 1) at load. Low-resolution maps that steer the materials:
//   guide  rg horizontal part of the normal averaged over about 12 m (which way a wall faces), b share of bare steep rock, a share of green
//   tint   rgb colour of the rock alone, averaged over about 12 m without the meadows and trees next to it, a its weight
struct Params {
  origin: vec2f,   // of the level, metres
  size: f32,       // extent of the level
  range: f32,      // elevation range
  photoOrigin: vec2f, // of the photo, metres
  photoSize: f32,
}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var heights: texture_2d<f32>;
@group(0) @binding(2) var colour: texture_2d<f32>;
@group(0) @binding(3) var classes: texture_2d<u32>;  // two per texel, see classTexel() in world.wgsl
@group(0) @binding(4) var linear: sampler;

#if GUIDE
@group(0) @binding(5) var guide: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(6) var weighted: texture_storage_2d<rgba16float, write>;

fn heightAt(p: vec2i, mip: i32) -> f32 {
  let top = vec2i(textureDimensions(heights, mip)) - 1;
  return textureLoad(heights, clamp(p, vec2i(0), top), mip).r * P.range;
}

@compute @workgroup_size(8, 8) fn guideMain(@builtin(global_invocation_id) id: vec3u) {
  let n = textureDimensions(guide);
  if (any(id.xy >= n)) { return; }
  let texel = P.size / f32(n.x);                        // metres per guide texel
  let cell = P.size / f32(textureDimensions(heights).x);
  let k = i32(round(texel / cell));                     // height samples per guide texel
  let mip = i32(round(log2(f32(k))));

  // Direction: slope of the ground averaged over the neighbourhood.
  var g = vec2f(0.0);
  for (var j = -2; j <= 2; j++) { for (var i = -2; i <= 2; i++) {
    let q = vec2i(id.xy) + vec2i(i, j);
    let w = exp(-f32(i * i + j * j) * 0.35);
    let s = vec2f(heightAt(q + vec2i(1, 0), mip) - heightAt(q - vec2i(1, 0), mip), heightAt(q + vec2i(0, 1), mip) - heightAt(q - vec2i(0, 1), mip)) / (2.0 * texel);
    // Unit normals, so that one cliff edge does not outvote everything else.
    g += w * -s / sqrt(1.0 + dot(s, s));
  } }
  g /= 5.6;

  // Rock: how much of the texel is steep in the full raster.
  var rock = 0.0;
  for (var j = 0; j < k; j++) { for (var i = 0; i < k; i++) {
    let q = vec2i(id.xy) * k + vec2i(i, j);
    let s = length(vec2f(heightAt(q + vec2i(1, 0), 0) - heightAt(q - vec2i(1, 0), 0), heightAt(q + vec2i(0, 1), 0) - heightAt(q - vec2i(0, 1), 0))) / (2.0 * cell);
    var r = smoothstep(0.8, 1.45, s);
    if (textureDimensions(classes).y > 1u) {
      let at = vec2u((vec2f(q) + 0.5) * cell / P.size * f32(textureDimensions(classes).y));
      let c = (textureLoad(classes, vec2u(at.x >> 1u, at.y), 0).r >> ((at.x & 1u) * 4u)) & 15u;
      if (c == 2u || c == 3u) { r *= 0.0; }
      else if (c == 0u) { r = max(r, smoothstep(0.35, 0.9, s)); }
      else { r *= smoothstep(1.3, 2.4, s); }
    }
    rock += r;
  } }
  rock /= f32(k * k);
  let uv = (P.origin + (vec2f(id.xy) + 0.5) * texel - P.photoOrigin) / P.photoSize;
  let c = textureSampleLevel(colour, linear, uv, log2(texel * f32(textureDimensions(colour).x) / P.photoSize)).rgb;
  let l = dot(c, vec3f(0.2126, 0.7152, 0.0722));
  let green = clamp((c.g - max(c.r, c.b)) / max(l, 0.01) * 5.0, 0.0, 1.0);
  textureStore(guide, id.xy, vec4f(g * 0.5 + 0.5, rock, green));
  // Colour of the steep parts. Bright green pixels say little about the rock beneath.
  let w = rock * (1.0 - 0.85 * green) + 1e-4;
  textureStore(weighted, id.xy, vec4f(c * w, w));
}
#endif

#if TINT
@group(0) @binding(5) var source: texture_2d<f32>;
@group(0) @binding(6) var tint: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn tintMain(@builtin(global_invocation_id) id: vec3u) {
  let n = vec2i(textureDimensions(tint));
  if (any(vec2i(id.xy) >= n)) { return; }
  let k = vec2i(textureDimensions(source)) / n;
  var sum = vec4f(0.0);
  for (var j = -4; j <= 4; j++) { for (var i = -4; i <= 4; i++) {
    let q = clamp(vec2i(id.xy) * k + vec2i(i, j), vec2i(0), n * k - 1);
    sum += textureLoad(source, q, 0) * exp(-f32(i * i + j * j) / 4.0);
  } }
  textureStore(tint, id.xy, vec4f(sum.rgb / sum.a, clamp(sum.a / 2.0, 0.0, 1.0)));
}
#endif
