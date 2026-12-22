#include "render/sky/clouds.wgsl"
#include "render/sky/atmosphere.wgsl"
// Light inside the low clouds, for view rays and probes. Radiance scattered per unit of optical depth, kcd/m2.

struct CloudSky {
  sun: vec3f,      // sunlight at cloud height, klux
  up: vec3f,       // mean radiance of the sky above
  down: vec3f,     // mean radiance of the ground below
  peak: vec3f,     // droplet phase function for this view ray
  broad: f32,      // the same after a few more scattering events
}

/**
 * tau: optical depths to the sun, away from the sun and upwards; below: downwards. shade: terrain shadow. mu: cosine between the
 * sun and the cloud surface nearby (estimated from depth below the surface over depth along the sun).
 * The diffuse part is the two-sided slab solution of radiative diffusion: a photon at scaled depth x under the lit side and y
 * above the dark side leaves through the lit side with probability (y + q) / (x + y + 2 q), q = 0.71. It gives white tops, grey
 * undersides and nearly black storm bases from one formula. A thick cloud facing the sun reflects about 90 %.
 * beam: optical depth for sunlight that is scattered once (silver lining, glory). The volume blurs the surface by 1 or 2.
 */
fn cloudRadiance(l: CloudSky, tau: vec3f, below: f32, shade: f32, mu: f32, beam: f32) -> vec3f {
  const Q = 0.71;
  // Cumulus is finite: light also leaks in through the flanks, so depth counts less the deeper it gets. Closed decks and
  // storm cells have no flanks.
  let leak = 0.30 * (1.0 - smoothstep(0.55, 0.95, max(frame.weather.cloudCover, frame.weather.storm)));
  let x = tau.x * DIFFUSE_K / (1.0 + leak * tau.x * DIFFUSE_K);
  let y = tau.y * DIFFUSE_K;
  let u = tau.z * DIFFUSE_K;
  let d = below * DIFFUSE_K;
  let lit = (y + Q) / (x + y + 2.0 * Q);
  let open = (d + Q) / (u + d + 2.0 * Q);
  let direct = l.peak * exp(-beam) + l.broad * (exp(-0.45 * tau.x) * 0.50 + exp(-0.12 * tau.x) * 0.20);
  return l.sun * shade * (direct + 0.25 * mu * lit) + l.up * open + l.down * (1.0 - open);
}

/** Lightning inside the cloud: light diffuses a few hundred metres through the droplets. */
fn flashRadiance(p: vec3f) -> vec3f {
  if (frame.weather.lightning <= 0.0) { return vec3f(0.0); }
  let d = distance(p, frame.weather.lightningPos);
  return vec3f(0.82, 0.88, 1.12) * (frame.weather.lightning * 95.0 * exp(-d / 850.0) / (1.0 + d * d / 160000.0));
}
