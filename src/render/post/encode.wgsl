#include "render/post/post.wgsl"
#include "shaders/fullscreen.wgsl"

// The finished picture of this frame in the working space of the upscaler, which reads every pixel of it many times.
// rgb = exposed, compressed colour as YCoCg; a = brightness added by transparent things since prep.wgsl.

@group(2) @binding(1) var<storage, read> exposure: Exposure;   // state of the last frame
@group(2) @binding(2) var hdr: texture_2d<f32>;
@group(2) @binding(3) var motion: texture_2d<f32>;             // from prep.wgsl

@fragment fn fs(in: FsIn) -> @location(0) vec4f {
  let px = vec2u(in.pos.xy);
  let c = encodeColor(textureLoad(hdr, px, 0).rgb, exposure.now);
  return vec4f(c, abs(c.x - textureLoad(motion, px, 0).a));
}
