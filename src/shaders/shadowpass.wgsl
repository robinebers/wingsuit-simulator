#include "shaders/frame.wgsl"
// Bind group 1 inside the shadow hook. Do not include shaders/light.wgsl in the same module.
struct ShadowPass {
  viewProj: mat4x4f,   // takes rel positions (no curve() here), reverse-Z
  sunDir: vec3f,
  texel: f32,          // metres per shadow texel
  index: u32,
  _a: u32, _b: u32, _c: u32,
}
@group(1) @binding(0) var<uniform> cascade: ShadowPass;
