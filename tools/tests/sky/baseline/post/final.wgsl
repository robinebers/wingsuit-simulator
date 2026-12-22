// BASELINE tone mapping. The post owner replaces this file.
#include "shaders/frame.wgsl"
#include "shaders/fullscreen.wgsl"
@group(1) @binding(0) var hdr: texture_2d<f32>;
fn aces(x: vec3f) -> vec3f { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0)); }
@fragment fn fs(in: FsIn) -> @location(0) vec4f {
  let c = textureSampleLevel(hdr, sLinearClamp, in.uv, 0.0).rgb * vec3f(0.90, 1.0, 1.16) * @{EXPOSURE};
  return vec4f(pow(aces(c), vec3f(1.0 / 2.2)), 1.0);
}
