// Mips of a packed normal map: normal x and y in red and green (0.5 is zero), roughness in blue, occlusion in alpha.
//
// Averaging normals makes them shorter where they disagree. The visible surface gets smoother with every mip, but the
// light it scatters does not, so the lost length has to become roughness (Toksvig 2005). For microfacet models with
// alpha = roughness² the slope variances add up: alpha'² = mean(alpha²) + 2 (1 - r) / r, with r the length of the mean
// normal. All means are taken from mip 0 through two float textures and not from already packed mips.
//
// `first`: the source is the packed image itself.

@group(0) @binding(0) var src: texture_2d<f32>;       // first: packed, otherwise mean normal and mean occlusion
@group(0) @binding(1) var srcAlpha: texture_2d<f32>;  // mean alpha², not used by the first
@group(0) @binding(2) var<uniform> first: vec4u;

struct Out {
  @location(0) normal: vec4f,
  @location(1) alpha: vec4f,
  @location(2) packed: vec4f,
}

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, 1.0 - f32(i & 2u) * 2.0, 0.0, 1.0);
}

@fragment fn reduce(@builtin(position) pos: vec4f) -> Out {
  let last = vec2i(textureDimensions(src)) - 1;
  var mean = vec4f(0);
  var alpha2 = 0.0;
  for (var i = 0; i < 4; i++) {
    let p = min(vec2i(pos.xy) * 2 + vec2i(i & 1, i >> 1), last);
    let c = textureLoad(src, p, 0);
    if (first.x == 1u) {
      let xy = c.rg * 2.0 - 1.0;
      mean += vec4f(xy, sqrt(max(0.0, 1.0 - dot(xy, xy))), c.a) * 0.25;
      alpha2 += c.b * c.b * c.b * c.b * 0.25;
    } else {
      mean += c * 0.25;
      alpha2 += textureLoad(srcAlpha, p, 0).r * 0.25;
    }
  }
  let r = clamp(length(mean.xyz), 1e-3, 1.0);
  let rough = sqrt(sqrt(clamp(alpha2 + 2.0 * (1.0 - r) / r, 0.0, 1.0)));
  return Out(mean, vec4f(alpha2), vec4f(mean.xy / r * 0.5 + 0.5, rough, mean.w));
}
