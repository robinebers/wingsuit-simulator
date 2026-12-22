// Runs once per height raster at load: bounds for culling, normal maps.
struct Params {
  blocks: vec2u,    // size of the job in blocks
  stride: u32,      // blocks per output row
  offset: u32,      // first output block
  metres: vec2f,    // elevation range, sample spacing of this mip
}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var src: texture_2d<f32>;

#if BOUNDS
/** Smallest and largest sample of every 8x8 block as two u16. */
@group(0) @binding(2) var<storage, read_write> bounds: array<u32>;
@compute @workgroup_size(8, 8) fn boundsMain(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= P.blocks)) { return; }
  var lo = 1.0; var hi = 0.0;
  for (var j = 0u; j < 8u; j++) { for (var i = 0u; i < 8u; i++) {
    let v = textureLoad(src, id.xy * 8u + vec2u(i, j), 0).r;
    lo = min(lo, v); hi = max(hi, v);
  } }
  bounds[id.y * P.stride + id.x] = u32(round(lo * 65535.0)) | (u32(round(hi * 65535.0)) << 16u);
}
#endif

#if NORMALS
#include "render/terrain/hemi.wgsl"
@group(0) @binding(2) var<storage, read_write> blocks: array<vec4u>;

/** One bc4 snorm block, eight levels between the largest and the smallest value. */
fn encodeChannel(v: array<f32, 16>) -> vec2u {
  var values = v;
  var lo = 1.0; var hi = -1.0;
  for (var i = 0; i < 16; i++) { lo = min(lo, values[i]); hi = max(hi, values[i]); }
  let a = i32(clamp(ceil(hi * 127.0), -127.0, 127.0));
  let b = i32(clamp(floor(lo * 127.0), -127.0, 127.0));
  var w = vec2u((u32(a) & 0xffu) | ((u32(b) & 0xffu) << 8u), 0u);
  if (a == b) { return w; }
  for (var i = 0u; i < 16u; i++) {
    let k = u32(clamp(round((f32(a) - values[i] * 127.0) / f32(a - b) * 7.0), 0.0, 7.0));
    let index = select(select(k + 1u, 1u, k == 7u), 0u, k == 0u);
    let at = 16u + 3u * i;
    if (at < 32u) { w.x |= index << at; if (at > 29u) { w.y |= index >> (32u - at); } }
    else { w.y |= index << (at - 32u); }
  }
  return w;
}

@compute @workgroup_size(8, 8) fn normalsMain(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= P.blocks)) { return; }
  let top = vec2i(textureDimensions(src)) - 1;
  var h: array<f32, 36>;
  for (var j = 0; j < 6; j++) { for (var i = 0; i < 6; i++) {
    h[j * 6 + i] = textureLoad(src, clamp(vec2i(id.xy) * 4 + vec2i(i, j) - 1, vec2i(0), top), 0).r;
  } }
  var x: array<f32, 16>;
  var y: array<f32, 16>;
  let scale = P.metres.x / (12.0 * P.metres.y);  // B-spline gradient at a sample: central difference, 1 4 1 across
  for (var j = 0; j < 4; j++) { for (var i = 0; i < 4; i++) {
    let k = (j + 1) * 6 + i + 1;
    let gx = (h[k - 5] - h[k - 7]) + 4.0 * (h[k + 1] - h[k - 1]) + (h[k + 7] - h[k + 5]);
    let gz = (h[k + 5] - h[k - 7]) + 4.0 * (h[k + 6] - h[k - 6]) + (h[k + 7] - h[k - 5]);
    let e = hemiEncode(normalize(vec3f(-gx * scale, 1.0, -gz * scale)));
    x[j * 4 + i] = e.x; y[j * 4 + i] = e.y;
  } }
  blocks[P.offset + id.y * P.stride + id.x] = vec4u(encodeChannel(x), encodeChannel(y));
}
#endif
