#if LIT
#include "shaders/light.wgsl"
#endif
#include "render/post/post.wgsl"

// How much of the sun reaches the lens. The part of the disc that is covered is counted in the depth buffer, so a ridge, a
// tree or the pilot's helmet eats into the glare gradually. Air and clouds come from the sky's own sunLight().

@group(2) @binding(1) var<storage, read> last: Exposure;
@group(2) @binding(2) var<storage, read_write> next: Exposure;
@group(2) @binding(3) var gDepth: texture_depth_2d;

@compute @workgroup_size(1) fn main() {
#if LIT
  let light_ = sunLight(frame.camPos);
  let ridge = terrainSunVisibility(frame.camPos);
#else
  let light_ = frame.sunIlluminance * vec3f(0.82, 0.74, 0.62);
  let ridge = 1.0;
#endif
  var open = ridge;
  let clip = frame.viewProj * vec4f(frame.sunDir, 0.0);
  if (clip.w > 0.05) {
    let uv = clip.xy / clip.w * vec2f(0.5, -0.5) + 0.5;
    let radius = frame.sunAngularRadius * 1.15 / (2.0 * frame.tanHalfFov);
    var sum = 0.0;
    for (var i = 0; i < 32; i++) {
      let r = sqrt((f32(i) + 0.5) / 32.0);
      let a = f32(i) * 2.399963;
      let p = uv + vec2f(cos(a), sin(a)) * r * radius;
      if (all(p > vec2f(0.0)) && all(p < vec2f(1.0))) {
        sum += select(0.0, 1.0, textureLoad(gDepth, vec2u(p * frame.renderSize), 0) == 0.0);
      } else {
        sum += ridge;
      }
    }
    open = sum / 32.0;
  }
  let up = smoothstep(-0.02, 0.01, frame.sunDir.y);
  let follow = select(1.0 - exp(-post.dt * 40.0), 1.0, last.valid < 0.5 || post.historyValid < 0.5);
  next.sunVisible = mix(last.sunVisible, open * up, follow);
  next.sunColor = mix(last.sunColor, max(light_, vec3f(0.0)), follow);
}
