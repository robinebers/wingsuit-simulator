// Stand-in for render/lighting/api.wgsl, used until render/lighting/index.ts is the real module. See compose() in src/engine/wgsl.ts.

/** 0..1 direct sun visibility at a point: near cascades plus terrain-scale shadow. n is the geometric normal. */
fn sunVisibility(rel: vec3f, n: vec3f, viewDepth: f32) -> f32 { return 1.0; }

/** Sun visibility from the terrain alone, cheap, works for any point in the air (fog, clouds, particles). */
fn terrainSunVisibility(abs_: vec3f) -> f32 { return 1.0; }

/** Diffuse irradiance (klux) from sky and lit surroundings, already reduced by large-scale terrain occlusion. */
fn ambientLight(abs_: vec3f, n: vec3f) -> vec3f { return skyIrradiance(n); }

/** Reflected radiance (kcd/m2) from the environment. */
fn environment(abs_: vec3f, dir: vec3f, roughness: f32) -> vec3f { return skyRadiance(dir); }
