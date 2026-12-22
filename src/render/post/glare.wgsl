#include "render/post/post.wgsl"
#include "shaders/fullscreen.wgsl"

// Everything the lens adds to the picture, in exposed linear light: scattered light of the whole scene (bloom), the veil and
// star of the sun, and reflections between the glass surfaces. Drawn additively at motion blur resolution.
//
//   post.sun[0] = sun direction in camera space (x right, y up, -z forward), bloom share
//   post.sun[1] = veil strength, star strength, ghost strength, star half size in tan units

@group(2) @binding(1) var<storage, read> exposure: Exposure;
@group(2) @binding(2) var bloom: texture_2d<f32>;
@group(2) @binding(3) var star: texture_2d<f32>;

/** Direction in camera space seen at an output uv. */
fn lensDir(uv: vec2f) -> vec3f {
  let d = (uv * 2.0 - 1.0) * post.outS;
  let u = d / (1.0 + post.lambda * dot(d, d));
  return normalize(vec3f(u.x, -u.y, -1.0));
}

/** Point spread of scattered light, 1/sr, normalised to 1 over the plane. */
fn spread(t2: f32, a: f32) -> f32 { let k = 1.0 + t2 / (a * a); return 1.0 / (PI * a * a * k * k); }

@fragment fn base(in: FsIn) -> @location(0) vec4f {
  let e = 1.0 / vec2f(textureDimensions(bloom));
  var c = textureSampleLevel(bloom, sLinearClamp, in.uv, 0.0).rgb * 0.25;
  c += (textureSampleLevel(bloom, sLinearClamp, in.uv + e * vec2f(0.75, 0.75), 0.0).rgb
    + textureSampleLevel(bloom, sLinearClamp, in.uv + e * vec2f(-0.75, 0.75), 0.0).rgb
    + textureSampleLevel(bloom, sLinearClamp, in.uv + e * vec2f(0.75, -0.75), 0.0).rgb
    + textureSampleLevel(bloom, sLinearClamp, in.uv + e * vec2f(-0.75, -0.75), 0.0).rgb) * 0.1875;
  c *= post.sun[0].w;

  let power = exposure.sunColor * (exposure.sunVisible * exposure.taa * post.sun[1].x);
  if (power.g > 1e-5) {
    let cosT = dot(lensDir(in.uv), post.sun[0].xyz);
    let t2 = max(2.0 - 2.0 * cosT, 0.0);
    // Core that blinds the sensor, glow of the cover glass, and stray light inside the housing. The sun may be outside the frame.
    let k = vec3f(0.0042) * spread(t2, 0.0085) + vec3f(0.0060, 0.0056, 0.0050) * spread(t2, 0.045)
      + vec3f(0.0100, 0.0094, 0.0092) * spread(t2, 0.24) + vec3f(0.0095, 0.0100, 0.0116) * spread(t2, 0.8);
    // Beyond about 80 degrees the housing shades the front element.
    c += power * k * smoothstep(0.02, 0.45, cosT);
  }
  return vec4f(c, 1.0);
}

// Star and ghosts: quads ------------------------------------------------------------------------------------------------

struct Quad {
  @builtin(position) pos: vec4f,
  @location(0) q: vec2f,                         // -1..1 on the quad
  @location(1) @interpolate(flat) kind: u32,
  @location(2) @interpolate(flat) light: vec3f,
  @location(3) @interpolate(flat) axis: vec2f,   // from the picture centre to the sun, lens units
}

/** Ghost: position along the axis through the centre, radius (lens units), rim (0 disc, 1 ring), colour. */
struct Ghost { along: f32, radius: f32, rim: f32, soft: f32, color: vec3f }
const GHOSTS = array<Ghost, 11>(
  Ghost(-0.34, 0.016, 0.1, 0.35, vec3f(0.10, 0.75, 0.42)),    // the small green dot every action camera has
  Ghost(-0.98, 0.040, 0.2, 0.25, vec3f(0.05, 0.30, 0.42)),
  Ghost(-0.72, 0.105, 0.75, 0.10, vec3f(0.050, 0.030, 0.085)),
  Ghost(-0.52, 0.030, 0.2, 0.30, vec3f(0.36, 0.16, 0.05)),
  Ghost(-1.32, 0.190, 0.9, 0.06, vec3f(0.030, 0.050, 0.060)),
  Ghost(-0.18, 0.055, 0.3, 0.20, vec3f(0.045, 0.020, 0.012)),
  Ghost(0.26, 0.022, 0.2, 0.35, vec3f(0.20, 0.09, 0.03)),
  Ghost(0.44, 0.070, 0.5, 0.15, vec3f(0.018, 0.035, 0.030)),
  Ghost(0.63, 0.012, 0.0, 0.50, vec3f(0.30, 0.22, 0.34)),
  Ghost(1.42, 0.085, 0.6, 0.15, vec3f(0.030, 0.022, 0.012)),
  Ghost(-1.75, 0.330, 0.95, 0.04, vec3f(0.012, 0.016, 0.024)),
);

@vertex fn vsQuad(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Quad {
  var o: Quad;
  o.pos = vec4f(2.0, 2.0, 0.0, 1.0);   // nothing
  let s = post.sun[0].xyz;
  let light = exposure.sunColor * (exposure.sunVisible * exposure.taa);
  if (s.z > -0.15 || light.g < 1e-4) { return o; }
  let u = vec2f(s.x, -s.y) / -s.z;
  let d = u * (2.0 / (1.0 + sqrt(max(1.0 - 4.0 * post.lambda * dot(u, u), 0.0))));   // sun in lens units, y down
  let q = vec2f(f32(v & 1u), f32(v >> 1u)) * 2.0 - 1.0;
  var centre = d;
  var half_ = post.sun[1].w;
  o.kind = i;
  o.axis = d;
  if (i == 0u) {
    o.light = light * post.sun[1].y;
    if (any(abs(d) > post.outS + 0.12)) { return o; }     // no star without the sun in the picture
  } else {
    let g = GHOSTS[i - 1u];
    centre = d * g.along;
    half_ = g.radius * (1.0 + 0.35 * dot(d, d)) * 1.12;
    // Off-axis light is cut off by the lens barrel before it can bounce around.
    let inside = 1.0 - smoothstep(0.75, 1.15, max(abs(d.x) / post.outS.x, abs(d.y) / post.outS.y));
    o.light = light * g.color * (post.sun[1].z * inside * mix(0.25, 1.0, smoothstep(0.02, 0.35, length(d))));
    if (inside <= 0.0) { return o; }
  }
  let p = (centre + q * half_) / post.outS;
  o.pos = vec4f(p.x, -p.y, 0.0, 1.0);
  o.q = q;
  return o;
}

@fragment fn fsQuad(in: Quad) -> @location(0) vec4f {
  if (in.kind == 0u) {
    // The mean of the star is 1: dividing by its area gives light per solid angle.
    let side = 2.0 * post.sun[1].w;
    return vec4f(textureSampleLevel(star, sLinearClamp, in.q * 0.5 + 0.5, 0.0).rgb * in.light / (side * side), 1.0);
  }
  let g = GHOSTS[in.kind - 1u];
  // Slightly different size per colour (dispersion), clipped by a second aperture that slides along the axis.
  let slide = in.axis * (0.35 * g.along);
  let r = length(in.q * 1.12) * vec3f(1.035, 1.0, 0.965);
  let clip = length(in.q * 1.12 + slide);
  let edge = smoothstep(vec3f(1.0), vec3f(1.0 - g.soft), r) * smoothstep(1.12, 1.12 - g.soft * 1.4, clip);
  let ring = mix(vec3f(1.0), 0.16 + 0.84 * smoothstep(vec3f(0.55), vec3f(0.97), r), g.rim);
  return vec4f(in.light * edge * ring, 1.0);
}
