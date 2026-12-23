// Bind group 3 of every terrain pass: static textures. Created in resources.ts, in this order.
#include "render/terrain/hemi.wgsl"

// Normals of the smooth raster, hemi-octahedral, bc5-rg-snorm with mips.
@group(3) @binding(0) var normals0: texture_2d<f32>;
@group(3) @binding(1) var normals1: texture_2d<f32>;
@group(3) @binding(2) var normals2: texture_2d<f32>;
@group(3) @binding(3) var normals3: texture_2d<f32>;
// Steering maps for levels 0 and 1, see guide.wgsl.
@group(3) @binding(4) var guide0: texture_2d<f32>;
@group(3) @binding(5) var guide1: texture_2d<f32>;
@group(3) @binding(6) var tint0: texture_2d<f32>;
@group(3) @binding(7) var tint1: texture_2d<f32>;
@group(3) @binding(8) var noiseTex: texture_3d<f32>;             // smooth noise 0..1, 8 lattice cells per side, repeats
// Material layers of public/materials: colour factor / 2 with height in a; normal x, y (y up), roughness, occlusion.
@group(3) @binding(9) var detailTex: texture_2d_array<f32>;
@group(3) @binding(10) var surfaceTex: texture_2d_array<f32>;
// The 128 m relief of a whole wall: height 0..1, normal x, y and occlusion.
@group(3) @binding(11) var macroHeightTex: texture_2d<f32>;
@group(3) @binding(12) var macroSurfaceTex: texture_2d<f32>;
struct MaterialTable {
  shape: array<vec4f, 13>,  // metres per tile, relief in metres, middle of the height 0..1, finest mip that is there. The last one is the macro relief
  mean: array<vec4f, 13>,   // mean albedo
}
@group(3) @binding(13) var<uniform> materials: MaterialTable;
@group(3) @binding(14) var rockSampler: sampler;                 // repeat, trilinear, 4x anisotropic
// What covers the ground, see cover.wgsl.
@group(3) @binding(15) var cover0: texture_2d<f32>;
@group(3) @binding(16) var cover1: texture_2d<f32>;
@group(3) @binding(17) var cover2: texture_2d<f32>;
@group(3) @binding(18) var cover3: texture_2d<f32>;
// Laser-measured walls, see cliff.wgsl.
@group(3) @binding(19) var cliffTable: texture_2d<f32>;          // lower 24 bits of the key or -1, upper 8 bits and 16 of the brick
@group(3) @binding(20) var cliffBricks: texture_3d<f32>;         // 5³ samples per brick, distance / 3 m
@group(3) @binding(21) var cliffMask: texture_2d<f32>;           // level 0, 2 m
@group(3) @binding(22) var macroSampler: sampler;                // like rockSampler, without the mips of the relief that are still on their way

/** Gradients for textureSampleGrad on a material layer. While its image is on its way (engine/assets/finer.ts), they reach only the mips that are there. */
fn finest(layer: u32, dx: vec2f, dy: vec2f) -> mat2x2f {
  let mip = materials.shape[layer].w;
  if (mip <= 0.0) { return mat2x2f(dx, dy); }
  let least = exp2(mip) / f32(textureDimensions(detailTex).x);
  let long = select(dy, dx, dot(dx, dx) > dot(dy, dy));
  let l = max(length(long), 1e-9);
  if (abs(dx.x * dy.y - dx.y * dy.x) / l >= least) { return mat2x2f(dx, dy); }
  let u = long / l;
  return mat2x2f(u * max(l, least), vec2f(-u.y, u.x) * least);
}

const LIMESTONE_A = 0u;  // blocky, bedded
const LIMESTONE_B = 1u;  // massive, with water streaks
const GNEISS = 2u;
const SCREE = 3u;
const SNOW = 4u;
const ICE = 5u;
const MEADOW = 6u;
const FOREST = 7u;
const GRAVEL = 8u;
const RIVERBED = 9u;
const ASPHALT = 10u;
const LEDGES = 11u;      // rock steps with moss and grass
const MACRO_CLIFF = 12u;
