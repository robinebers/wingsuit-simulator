// Bounds of a height raster as fragment shaders, one output pixel per block. `blocks` and `combine` keep the lowest height
// in red and the highest in green for the GPU, `peaks` and `combinePeaks` only the highest for the CPU.

@group(0) @binding(0) var src: texture_2d<f32>;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, 1.0 - f32(i & 2u) * 2.0, 0.0, 1.0);
}

/**
 * 16 x 16 texels plus the ring around them. Bilinear interpolation next to the block's edge already uses the neighbouring
 * texels, so without the ring the surface could stick out of its own bounds.
 */
@fragment fn blocks(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let o = vec2i(pos.xy) * 16;
  let last = vec2i(textureDimensions(src)) - 1;
  var lo = 1.0;
  var hi = 0.0;
  for (var y = -1; y <= 16; y++) { for (var x = -1; x <= 16; x++) {
    let h = textureLoad(src, clamp(o + vec2i(x, y), vec2i(0), last), 0).r;
    lo = min(lo, h);
    hi = max(hi, h);
  } }
  return vec4f(lo, hi, 0.0, 1.0);
}

/** 8 x 8 quads between sample centres, so 9 x 9 samples. */
@fragment fn peaks(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let o = vec2i(pos.xy) * 8;
  let last = vec2i(textureDimensions(src)) - 1;
  var hi = 0.0;
  for (var y = 0; y <= 8; y++) { for (var x = 0; x <= 8; x++) { hi = max(hi, textureLoad(src, min(o + vec2i(x, y), last), 0).r); } }
  return vec4f(hi, 0.0, 0.0, 1.0);
}

@fragment fn combinePeaks(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let p = vec2i(pos.xy) * 2;
  let last = vec2i(textureDimensions(src)) - 1;
  let top = max(textureLoad(src, p, 0).r, textureLoad(src, min(p + vec2i(1, 0), last), 0).r);
  let bottom = max(textureLoad(src, min(p + vec2i(0, 1), last), 0).r, textureLoad(src, min(p + vec2i(1, 1), last), 0).r);
  return vec4f(max(top, bottom), 0.0, 0.0, 1.0);
}

@fragment fn combine(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let p = vec2i(pos.xy) * 2;
  let last = vec2i(textureDimensions(src)) - 1;
  let a = textureLoad(src, p, 0).rg;
  let b = textureLoad(src, min(p + vec2i(1, 0), last), 0).rg;
  let c = textureLoad(src, min(p + vec2i(0, 1), last), 0).rg;
  let d = textureLoad(src, min(p + vec2i(1, 1), last), 0).rg;
  return vec4f(min(min(a.r, b.r), min(c.r, d.r)), max(max(a.g, b.g), max(c.g, d.g)), 0.0, 1.0);
}
