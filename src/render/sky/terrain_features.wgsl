// What the clouds, the fog and the mist need to know about the ground, on the warped map. Runs when height data changes.
//   r ground elevation averaged over about 100 m   g highest ground nearby, falling off with distance (what clouds cling to)
//   b lowest ground within about 700 m (valley floor)   a steepness of the slopes around, 0..1
#include "render/sky/common.wgsl"
#include "shaders/world.wgsl"
@group(2) @binding(1) var outTex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2f(textureDimensions(outTex));
  let p = unwarp((vec2f(id.xy) + 0.5) / size);
  let cell = warpCell(p, size.x);
  let here = groundHeightLod(p, max(100.0, cell));
  var high = here;
  var low = here;
  var steep = 0.0;
  // Golden spiral out to 1,100 m.
  for (var i = 0; i < 56; i++) {
    let r = 1100.0 * sqrt((f32(i) + 0.5) / 56.0);
    let a = f32(i) * 2.39996323;
    let h = groundHeightLod(p + vec2f(cos(a), sin(a)) * r, max(70.0, cell * 0.5));
    high = max(high, h - r * 0.42);
    if (r < 700.0) { low = min(low, h); }
    if (r < 330.0) { steep = max(steep, abs(h - here) / (r + 60.0)); }
  }
  textureStore(outTex, id.xy, vec4f(here, high, low, saturate(steep * 0.85)));
}
