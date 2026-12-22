// Stand-in for render/sky/api.wgsl, used until render/sky/index.ts is the real module. See compose() in src/engine/wgsl.ts.

/** Sun illuminance (klux) reaching abs, after the atmosphere and clouds. Terrain and cascade shadows are separate. */
fn sunLight(abs_: vec3f) -> vec3f { return frame.sunIlluminance * vec3f(0.82, 0.74, 0.62) * cloudShadow(abs_); }

/** 0..1 sunlight left after passing the clouds. */
fn cloudShadow(abs_: vec3f) -> f32 { return 1.0; }

/** Sky radiance (kcd/m2) in a direction, no sun disc, no clouds. */
fn skyRadiance(dir: vec3f) -> vec3f {
  let h = max(dir.y, 0.0);
  return mix(vec3f(5.2, 6.3, 7.6), vec3f(0.9, 2.0, 4.6), pow(h, 0.45)) * smoothstep(-0.12, 0.12, frame.sunDir.y);
}

/** Irradiance (klux) of the unobstructed sky on a surface facing n. */
fn skyIrradiance(n: vec3f) -> vec3f { return mix(vec3f(5.0, 6.0, 7.5), vec3f(9.0, 14.0, 22.0), n.y * 0.5 + 0.5); }

/** Adds haze and fog between the camera and rel. */
fn applyAtmosphere(color: vec3f, rel: vec3f) -> vec3f {
  let d = length(rel);
  let t = exp(-d * vec3f(0.9, 1.3, 2.2) * 1.1e-5);
  return color * t + skyRadiance(normalize(vec3f(rel.x, max(rel.y, 0.0) + d * 0.02, rel.z))) * (1.0 - t);
}
