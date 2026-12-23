// Gates of the ring course with the drones that carry them, and the two turbines on the pilot's pack. Meshes: props.ts.
#if SHADOW
#include "shaders/shadowpass.wgsl"
#else
#include "shaders/gbuffer.wgsl"
#endif

struct In {
  @location(0) p: vec3f,
  @location(1) n: vec3f,
  @location(2) uv: vec2f,         // hoop: share of the way around, around the tube. rotor blades: x, z of their hub
  @location(3) part: u32,
  @location(4) q: vec4f,
  @location(5) rel: vec3f,
  @location(6) size: f32,         // a hoop's radius, otherwise 1
  @location(7) pq: vec4f,
  @location(8) prel: vec3f,       // last frame, relative to last frame's camera
  @location(9) thick: f32,        // radius of the tube, 0 for everything else
  @location(10) look: vec4f,      // kind of gate, what became of it, light 0..1, phase
}
const HOOP = 0u;
const CARBON = 1u;
const SHELL = 2u;
const BLADE = 3u;
const LAMP = 4u;
const STEEL = 5u;
const COWL = 6u;
const HOT = 7u;

fn turn(q: vec4f, v: vec3f) -> vec3f { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
fn shape(i: In) -> vec3f {
  var p = i.p * i.size + i.n * i.thick;
  if (i.part == BLADE) {
    let a = frame.time * 47.0 + i.look.w * 9.0 + i.uv.x * 3.0;
    let d = p.xz - i.uv;
    p = vec3f(i.uv.x + d.x * cos(a) - d.y * sin(a), p.y, i.uv.y + d.x * sin(a) + d.y * cos(a));
  }
  return p;
}

#if SHADOW
@vertex fn vs(i: In) -> @builtin(position) vec4f { return cascade.viewProj * vec4f(turn(i.q, shape(i)) + i.rel, 1.0); }
#else
struct Out {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) prel: vec3f,
  @location(2) n: vec3f,
  @location(3) uv: vec2f,
  @location(4) @interpolate(flat) part: u32,
  @location(5) @interpolate(flat) look: vec4f,
  @location(6) local: vec3f,
}
@vertex fn vs(i: In) -> Out {
  let p = shape(i);
  var o: Out;
  o.rel = turn(i.q, p) + i.rel;
  o.prel = turn(i.pq, p) + i.prel;
  o.pos = frame.viewProj * vec4f(curve(o.rel), 1.0);
  o.n = turn(i.q, i.n);
  o.uv = i.uv;
  o.part = i.part;
  o.look = i.look;
  o.local = p;
  return o;
}

fn paint(kind: u32) -> vec3f {
  switch (kind) {
    case 1u: { return vec3f(0.36, 0.62, 0.02); }
    case 2u: { return vec3f(0.86, 0.47, 0.02); }
    case 3u: { return vec3f(0.0, 0.32, 0.8); }
    case 4u: { return vec3f(0.015); }
    default: { return vec3f(0.86, 0.12, 0.01); }
  }
}

@fragment fn fs(i: Out) -> GBuffer {
  var s = defaultSurface();
  // The lacquer model, as on the pilot's hard gear: the weather leaves no snow on it.
  s.shade = SHADE_GLASS;
  s.normal = normalize(i.n);
  s.velocity = motionVector(i.rel, i.prel);
  let kind = u32(i.look.x + 0.5);
  let along = i.uv.x * select(24.0, 48.0, kind == 4u);
  let px = max(fwidth(along), 1e-4);
  switch (i.part) {
    case HOOP: {
      // Blown up fabric: panels in two colours with a seam between them, and a strip of lamps along the inside.
      let f = select(select((fract(along * 0.5) - 0.66) / 0.34, fract(along * 0.5) / 0.66, fract(along * 0.5) < 0.66), fract(along), kind == 4u);
      // Wide panels of colour, narrow dark ones: one of them stands out against snow, the other against forest.
      let at = along * 0.5 - floor(along * 0.5);
      let odd = select(select(0u, 1u, at < 0.66), u32(floor(along)) & 1u, kind == 4u);
      let half_ = select(0u, 1u, kind == 4u && fract(i.uv.y * 4.0) > 0.5);
      let seam = 1.0 - smoothstep(0.0, 0.03 + px, min(f, 1.0 - f));
      s.albedo = select(select(vec3f(0.03, 0.032, 0.038), vec3f(0.78), kind == 4u), paint(kind), (odd ^ half_) == 1u) * (1.0 - 0.45 * seam * clamp(0.1 / px, 0.0, 1.0));
      // The skin bulges between the seams.
      s.normal = normalize(s.normal + normalize(cross(turnAxis(i), s.normal)) * (0.32 * (f - 0.5)));
      s.roughness = 0.36;
      s.custom = 0.55;
      let lamp = abs(i.uv.y - 0.5);
      if (lamp < 0.035) {
        s.shade = SHADE_EMISSIVE;
        s.albedo = mix(paint(select(kind, 0u, kind == 4u)), vec3f(1.0), 0.25);
        s.custom = i.look.z;
      }
    }
    case CARBON: { s.albedo = vec3f(0.022); s.roughness = 0.42; }
    case SHELL: { s.albedo = vec3f(0.74); s.roughness = 0.3; }
    case BLADE: { s.albedo = vec3f(0.05); s.roughness = 0.5; }
    case LAMP: { s.shade = SHADE_EMISSIVE; s.albedo = select(vec3f(1.0, 0.05, 0.02), vec3f(0.05, 1.0, 0.2), i.local.x > 0.0); s.custom = select(0.15, 1.0, fract(frame.time * 1.3 + i.look.w) < 0.25); }
    case STEEL: { s.albedo = vec3f(0.26, 0.255, 0.25); s.roughness = 0.38; }
    case COWL: {
      // Carbon with an orange band, like the suit.
      let band = smoothstep(0.004, 0.0, abs(i.local.z + 0.13) - 0.03);
      s.albedo = mix(vec3f(0.028), vec3f(0.78, 0.13, 0.015), band);
      s.roughness = 0.24;
      s.custom = 0.6;
    }
    default: {
      s.shade = SHADE_EMISSIVE;
      s.albedo = mix(vec3f(0.05, 0.045, 0.04), vec3f(1.0, 0.3, 0.06), i.look.z);
      s.custom = i.look.z;
      s.roughness = 0.6;
    }
  }
  return packGBuffer(s);
}
fn turnAxis(i: Out) -> vec3f { return normalize(cross(i.n, i.rel + vec3f(1e-4, 2e-4, 1e-4))); }
#endif
