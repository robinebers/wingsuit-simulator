#include "render/post/post.wgsl"
#include "render/post/color.wgsl"
#include "shaders/fullscreen.wgsl"

// Puts the picture together at output resolution: sharp image, streaks, glare, water on the glass, vignette, film curve,
// grain. Bloom and glare were computed with the exposure of the history (exposure.taa); everything is brought to this
// frame's exposure at the end.
//
//   post.lens[1] = sharpening, chromatic aberration (px at the corner), vignette, grain
//   post.lens[2] = share of light that bloom takes from the picture, defocus, 0, 0

@group(2) @binding(1) var<storage, read> exposure: Exposure;   // of this frame
@group(2) @binding(2) var image: texture_2d<f32>;              // upscaler output (YCoCg)
@group(2) @binding(3) var streaks: texture_2d<f32>;            // motion blur, premultiplied
@group(2) @binding(4) var glare: texture_2d<f32>;
@group(2) @binding(5) var table: texture_3d<f32>;
@group(2) @binding(6) var glass: texture_2d<f32>;              // water and snow on the lens
@group(2) @binding(7) var soft: texture_2d<f32>;               // blurred versions of the picture (bloom chain)

@fragment fn fs(in: FsIn) -> @location(0) vec4f {
  let px = vec2i(in.pos.xy);
  let uv = in.uv;
  let blurred = textureSampleLevel(streaks, sLinearClamp, uv, 0.0);
  let m = uv * 2.0 - 1.0;
  let r2 = dot(m, m) * 0.5;       // 1 in the corners

  var c = blurred.rgb;
  if (blurred.a < 0.996) {
    let centre = textureLoad(image, px, 0).rgb;
    // In-camera sharpening on brightness only, held inside the range of the neighbours so that no halo can appear.
    let g0 = textureGather(0, image, sLinearClamp, vec2f(px) * frame.invDisplaySize);
    let g1 = textureGather(0, image, sLinearClamp, (vec2f(px) + 1.0) * frame.invDisplaySize);
    let lo = min(min(g0.x, g0.z), min(g1.x, g1.z));
    let hi = max(max(g0.x, g0.z), max(g1.x, g1.z));
    let mean = (g0.x + g0.z + g1.x + g1.z) * 0.25;
    // Less where contrast is already high.
    let gain = post.lens[1].x * saturate(1.0 - (hi - lo) * 1.6);
    let y = clamp(centre.x + (centre.x - mean) * gain, min(lo, centre.x) - (hi - lo) * 0.06, max(hi, centre.x) + (hi - lo) * 0.06);
    var ycc = vec3f(y, centre.yz * (max(y, 0.0) / max(centre.x, 1e-4)));
    var sharp = decodeColor(ycc);
    // Lateral colour: red images slightly larger, blue slightly smaller. Only visible towards the corners.
    let shift = post.lens[1].y * r2 * r2;
    if (shift > 0.3) {
      let o = normalize(m * frame.displaySize) * shift * frame.invDisplaySize;
      let a = decodeColor(textureSampleLevel(image, sLinearClamp, uv - o, 0.0).rgb);
      let b = decodeColor(textureSampleLevel(image, sLinearClamp, uv + o, 0.0).rgb);
      let k = smoothstep(0.3, 0.8, shift);
      sharp = vec3f(mix(sharp.r, a.r, k), sharp.g, mix(sharp.b, b.b, k));
    }
    c += sharp * (1.0 - blurred.a);
  }

  if (post.lens[0].z > 0.5) {
    let l = textureSampleLevel(glass, sLinearClamp, uv, 0.0);
    if (l.a + l.b > 0.002) {
      let cover = saturate(l.a);
      let q = uv + l.rg;
      // Thin fog keeps some detail, thick water does not.
      let view = textureSampleLevel(soft, sLinearClamp, q, 0.6 + 2.0 * cover).rgb;
      c = mix(c, view * 0.97, cover);
      if (l.b > 0.002) {
        let lit = textureSampleLevel(soft, sLinearClamp, uv, 4.5).rgb;
        c = mix(c, vec3f(luminance(lit)) * vec3f(1.12, 1.16, 1.22) * 1.25 + lit * 0.15, saturate(l.b));
      }
    }
  }

  c = c * (1.0 - post.lens[2].x) + textureSampleLevel(glare, sLinearClamp, uv, 0.0).rgb;
  let shade = 1.0 - post.lens[1].z * r2 * (0.55 + 0.45 * r2);
  c *= shade * post.fade * (exposure.now / exposure.taa);

  let n = LUT;
  var o = textureSampleLevel(table, sLinearClamp, saturate(shaper(c)) * ((n - 1.0) / n) + 0.5 / n, 0.0).rgb;

  // Grain: amplified sensor noise. It lives in shadows and midtones and grows with the gain; clean light areas stay clean.
  let noise = blueNoise(vec2u(px), 5u);
  let l = saturate(dot(o, vec3f(0.3, 0.6, 0.1)));
  let iso = clamp(0.08 + 0.34 * exposure.gain, 0.03, 1.5);   // base sensitivity in the sun is practically clean
  let body = smoothstep(0.0, 0.14, l) * (1.0 - smoothstep(0.3, 0.78, l)) * post.lens[1].w * iso;
  let coarse = textureSampleLevel(blueNoiseTex, sLinearRepeat, vec2f(px) * (0.55 / 128.0) + noise0(), 0.0).rgb - 0.5;
  o += (coarse * vec3f(0.8, 0.6, 1.0) + (noise.a - 0.5) * 0.5) * body;
  o += (noise.xyz + noise.yzx - 1.0) * (1.0 / 255.0);     // triangular dither for 8 bit
  return vec4f(o, 1.0);
}

/** Moves the grain pattern somewhere else every frame. */
fn noise0() -> vec2f { return fract(f32(post.tick % 4096u) * vec2f(0.7548776662, 0.5698402910)); }
