#include "render/water/common.wgsl"

// Bindings and helpers for everything the water module draws in the transparent pass.

@group(2) @binding(0) var<uniform> water: WaterU;
@group(2) @binding(1) var<storage, read> falls: array<FallInfo>;
@group(2) @binding(2) var<storage, read> visible: array<Visible>;
@group(2) @binding(3) var rows: texture_2d<f32>;             // see fall_table.wgsl
@group(2) @binding(4) var spray3: texture_3d<f32>;           // see volume_noise.wgsl
@group(2) @binding(5) var phaseTex: texture_2d<f32>;         // Mie scattering: x angle 0..180 deg, row 0 spray, row 1 fine mist
@group(2) @binding(6) var cometTex: texture_2d_array<f32>;   // clump * 6 + age
@group(2) @binding(7) var sceneDepth: texture_2d<f32>;
@group(2) @binding(8) var<storage, read> comets: array<Comet>;
@group(2) @binding(9) var<storage, read> sway: array<vec4f>;  // see fall_table.wgsl

/** Wind at a fall right now, m/s. */
fn fallWind(slot: u32) -> vec3f { return sway[MAX_FALLS * FALL_ROWS + slot].xyz; }

/** Row of a fall at height v (0 lip .. 1 foot). Layers, one below the other: 0 centre xz rel, radius, time; 1 extinction, fell, mist shift xz; 2 sun, free; 3 around, speed. */
fn fallRow(v: f32, slot: u32, layer: u32) -> vec4f {
  let n = f32(FALL_ROWS);
  let uv = vec2f((clamp(v, 0.0, 1.0) * (n - 1.0) + 0.5) / n, (f32(layer * MAX_FALLS + slot) + 0.5) / f32(4u * MAX_FALLS));
  return textureSampleLevel(rows, sLinearClamp, uv, 0.0);
}

/**
 * Sunlight scattered towards the camera per steradian. The rainbow is in here: 42 and 51 degrees around the antisolar point.
 * Half of what a drop scatters is diffraction, which goes on almost straight. Our optical depths leave that half out, so
 * the rest of the phase function counts double and its peak around the sun is cut.
 */
fn sprayPhase(dir: vec3f, fine: f32) -> vec3f {
  let a = acos(clamp(dot(dir, frame.sunDir), -1.0, 1.0)) / PI;
  let u = (a * 1800.0 + 0.5) / 1801.0;
  let p = mix(textureSampleLevel(phaseTex, sLinearClamp, vec2f(u, 0.25), 0.0).rgb, textureSampleLevel(phaseTex, sLinearClamp, vec2f(u, 0.75), 0.0).rgb, fine);
  return min(p * 2.0, vec3f(2.4));
}

/** Metres along the view ray to the opaque scene. */
fn sceneDistance(px: vec2f, dir: vec3f) -> f32 {
  let d = textureLoad(sceneDepth, vec2i(px), 0).x;
  return linearDepth(d) / max(dot(dir, frame.camFwd), 1e-3);
}

/**
 * Fine strands of falling water at one place, a factor around 1 for the optical depth. p: metres from the axis of the fall,
 * left: when the water left the lip, foot: metres per pixel. Sampled where the ray meets the first dense water, so it
 * keeps its contrast and moves with the right parallax. Fades to 1 when a pixel is wider than a strand.
 */
fn strands(p: vec2f, left: f32, foot: f32) -> f32 {
  let lod = log2(max(foot / 0.021, 0.6));
  if (lod > 3.6) { return 1.0; }
  let a = textureSampleLevel(spray3, sLinearRepeat, vec3f(p / 2.0, left / 1.45), lod);
  let b = textureSampleLevel(spray3, sLinearRepeat, vec3f(p / 0.83 + 0.31, left / 0.61), lod + 1.3);
  let x = (a.b - 0.5) * 3.4 + (b.b - 0.5) * 2.2 + (a.r - 0.5) * 1.2;
  return mix(1.0, exp(clamp(x, -2.6, 1.5)), 1.0 - smoothstep(1.4, 3.6, lod));
}

/** Mask that keeps the share `amount` of an evenly spread noise r. blur 0..1: finer than a pixel, only the mean is left. */
fn covering(r: f32, amount: f32, soft: f32, blur: f32) -> f32 {
  let k = amount * (1.0 + 2.0 * soft) - soft;
  return mix(smoothstep(1.0 - k - soft, 1.0 - k + soft, r), clamp(amount, 0.0, 1.0), blur);
}

/** 0..1 blue noise that moves on every frame. */
fn jitter(px: vec2f) -> f32 {
  let b = textureLoad(blueNoiseTex, vec2u(px) & vec2u(127u), 0).r;
  return fract(b + f32(frame.index % 1024u) * 0.61803398875);
}

/** Haze in front of a small thing, worked out once per card: colour = colour * mul + add. */
struct Haze { add: vec3f, mul: vec3f }
fn hazeAt(rel: vec3f) -> Haze {
  let a = applyAtmosphere(vec3f(0.0), rel);
  return Haze(a, applyAtmosphere(vec3f(1.0), rel) - a);
}

/** Haze in front of something that covers the background by `a`. Returns premultiplied colour. */
fn hazed(radiance: vec3f, a: f32, rel: vec3f) -> vec4f { return vec4f(applyAtmosphere(radiance, rel) * a, a); }
