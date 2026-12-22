#include "shaders/frame.wgsl"

// Bind group 1: everything needed to light a surface or a volume. Bind it in lighting, forward and cloud passes, never
// in a pass that writes one of these textures. The engine builds the group from eng.shared.
//
// Two files implement the interface below. Include THIS file, not them:
//   render/sky/api.wgsl       (owner: sky)       sunLight, skyRadiance, skyIrradiance, applyAtmosphere, cloudShadow
//   render/lighting/api.wgsl  (owner: lighting)  sunVisibility, ambientLight, environment

struct Light {
  cascadeViewProj: array<mat4x4f, 4>, // takes rel positions (this frame's camera), outputs reverse-Z shadow clip space
  cascadeSplit: vec4f,                // view distance where each cascade ends, metres
  cascadeTexel: vec4f,                // metres per texel of each cascade
  shadowParams: vec4f,                // free for the lighting owner
  skyParams: array<vec4f, 12>,        // free for the sky owner
}

@group(1) @binding(0) var<uniform> light: Light;
@group(1) @binding(1) var shadowCascades: texture_depth_2d_array;    // 4 layers
@group(1) @binding(2) var terrainShadowL1: texture_2d<f32>;          // rg16unorm, read with shadowEdges(): shadow height (abs y) for the sun's upper and lower edge, L1 extent
@group(1) @binding(3) var terrainShadowL2: texture_2d<f32>;          // the same over the L2 extent
@group(1) @binding(4) var transmittanceLut: texture_2d<f32>;
@group(1) @binding(5) var multiScatterLut: texture_2d<f32>;
@group(1) @binding(6) var skyViewLut: texture_2d<f32>;
@group(1) @binding(7) var aerialLut: texture_3d<f32>;
@group(1) @binding(8) var cloudShadowTex: texture_2d<f32>;
@group(1) @binding(9) var<storage, read> skySH: array<vec4f, 9>;     // sky irradiance, klux
@group(1) @binding(10) var skySpecular: texture_2d<f32>;             // octahedral sky + distant terrain radiance, mips = roughness
@group(1) @binding(11) var horizonTex: texture_2d<f32>;              // L1 extent: rgb bent normal (snorm), a sky openness 0..1
@group(1) @binding(12) var bounceTex: texture_2d<f32>;               // L1 extent: radiance leaving the lit terrain, with mips

#if SKY_BASELINE
#include "shaders/baseline/sky.wgsl"
#else
#include "render/sky/api.wgsl"
#endif
#if LIGHTING_BASELINE
#include "shaders/baseline/lighting.wgsl"
#else
#include "render/lighting/api.wgsl"
#endif
