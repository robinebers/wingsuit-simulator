#include "render/water/streak.wgsl"

// What floats in the air around the camera: snow grains blown over the ground, glittering ice crystals, dust and pollen,
// insects, cloud droplets and spray. Each kind fills a box that follows the camera, but every particle keeps its place in
// the air mass: it leaves the box on one side and enters it on the other. At 60 m/s they rush past as streaks, and since
// the pilot moves through the same air as they do, they show speed, scale and wind.

struct AirU {
  cam: vec3f, snow: f32,          // camera position modulo 32 m, loose snow on the ground here 0..1
  moved: vec3f, glitter: f32,     // how far the air has moved modulo 32 m, ice crystals 0..1
  wind: vec3f, spray: f32,        // m/s at the camera, spray from falls 0..1
  agl: f32, dust: f32, insects: f32, cloud: f32,
}
@group(3) @binding(0) var<uniform> air: AirU;
@group(3) @binding(1) var<storage, read> ridges: array<vec4f>;   // x, y, z, sharpness | direction x, z, exposure, length

const KIND = 4096u;               // instance numbers per kind

/** Place in a box of `size` metres (a divisor of 32) around the camera, moving with the air and with `own` m/s through it. */
fn floating(seed: vec3f, size: f32, own: vec3f) -> vec3f {
  return (fract(seed + (air.moved + own * water.time - air.cam) / size) - 0.5) * size;
}
fn seeds(i: u32) -> vec3f { return vec3f(hashUf(i * 3u + 11u), hashUf(i * 3u + 12u), hashUf(i * 3u + 13u)); }

/** Ice scatters mostly forward, with a weak side light from the faces of the crystals. */
fn icePhase(c: f32) -> f32 {
  let f = 1.0 + 0.7225 - 1.7 * c;             // g = 0.85
  return 0.55 * 0.2775 / (4.0 * PI * f * sqrt(f)) + 0.45 * (0.85 + 0.35 * c) / (4.0 * PI);
}

@vertex fn vsAir(@builtin(vertex_index) vi: u32, @builtin(instance_index) id: u32) -> StreakIn {
  let kind = id / KIND;
  let i = id % KIND;
  let s = seeds(id);
  let r = hashUf(id * 7u + 5u);
  let q = hashUf(id * 7u + 6u);
  let sun = sunLight(frame.camPos) * terrainSunVisibility(frame.camPos);
  var p: vec3f; var v = air.wind; var size = 0.004; var body = 0.0; var light: vec3f; var cover = 1.0; var least = 0.10;

  switch (kind) {
    case 0u: {                                                       // grains of blown snow, bouncing along the ground
      p = floating(s, 32.0, vec3f(0.0));
      let gust = windAt(vec3f(frame.camPos.x + p.x, frame.camPos.y, frame.camPos.z + p.z), frame.time);
      let speed = length(gust.xz);
      // Off an edge the grains fly on where the ground falls away: they keep the height of the ground they came from.
      let here = frame.camPos.xz + p.xz;
      let from_ = here - gust.xz * (0.15 + 1.1 * q);
      let g = max(groundHeight(here), groundHeight(from_) - 1.2 * q);
      let hop = -log(max(r, 0.004)) * (0.10 + 0.030 * speed);
      p.y = g + 0.02 + hop - frame.camPos.y;
      v = vec3f(gust.x, gust.y * 0.5, gust.z) * (0.55 + 0.45 * min(hop, 1.0)) + vec3f(0.0, (s.y - 0.5) * 1.6, 0.0);
      size = 0.0016 + 0.0022 * s.y;
      cover = smoothstep(4.5, 13.0, speed) * air.snow * exp(-hop * 0.35);
      least = 0.18;
    }
    case 1u: {                                                       // diamond dust: thin plates that flash when they face the sun
      p = floating(s, 16.0, vec3f(0.35 * (r - 0.5), -0.35 - 0.3 * q, 0.35 * (s.x - 0.5)));
      v += vec3f(0.0, -0.4, 0.0);
      size = 0.0014 + 0.0016 * r;
      cover = air.glitter;
      least = 0.20;
    }
    case 2u: {                                                       // dust and pollen
      p = floating(s, 16.0, vec3f(0.2 * (r - 0.5), 0.05 - 0.12 * q, 0.2 * (s.z - 0.5)));
      size = 0.0010 + 0.0022 * r * r * r;
      cover = air.dust * (0.4 + 0.6 * r);
      least = 0.14;
    }
    case 3u: {                                                       // insects: they circle in the warm air over the meadow
      let t = water.time * (1.4 + 1.6 * q) + r * 40.0;
      let loop_ = vec3f(sin(t) + 0.6 * sin(2.3 * t + r * 9.0), 0.5 * sin(1.7 * t + 2.0), cos(1.1 * t) + 0.5 * sin(2.9 * t));
      p = floating(s, 32.0, vec3f(0.6 * (q - 0.5), 0.0, 0.6 * (r - 0.5))) + loop_ * 0.7;
      v = v * 0.4 + vec3f(cos(t) + 1.4 * cos(2.3 * t + r * 9.0), 0.85 * cos(1.7 * t + 2.0), -1.1 * sin(1.1 * t) + 1.45 * cos(2.9 * t)) * (1.0 + q);
      size = 0.004 + 0.006 * r;
      body = size * 1.6;
      least = 0.30;
      let up = p.y + air.agl;
      cover = air.insects * smoothstep(0.1, 0.6, up) * (1.0 - smoothstep(6.0, 22.0, up));
    }
    case 4u: {                                                       // droplets inside a cloud
      p = floating(s, 16.0, vec3f(0.0, -0.05, 0.0));
      size = 0.0012 + 0.0012 * r;
      cover = air.cloud * 0.55;
    }
    default: {                                                       // spray around a waterfall
      p = floating(s, 16.0, vec3f((r - 0.5) * 2.0, -2.5 - 5.0 * q, (s.x - 0.5) * 2.0));
      v += vec3f((r - 0.5) * 2.0, -2.5 - 5.0 * q, (s.x - 0.5) * 2.0);
      size = 0.0014 + 0.0042 * r * r;
      cover = air.spray;
    }
  }
  let dist = length(p);
  let reach = select(8.0, 16.0, kind == 0u || kind == 3u);
  cover *= (1.0 - smoothstep(reach * 0.6, reach, dist)) * smoothstep(0.12, 0.5, dist);
  if (cover < 0.004) { return nothing(); }
  let dir = p / dist;
  let c = dot(dir, frame.sunDir);
  let around = ambientLight(frame.camPos, vec3f(0.0, 1.0, 0.0)) / PI;
  switch (kind) {
    case 0u: { light = sun * (icePhase(c) * 2.2 + 0.10) + around; }
    case 1u: {
      // A plate mirrors the sun only for an instant. Its normal tumbles slowly.
      let w = water.time * (1.5 + 3.0 * q) + r * 50.0;
      let n = normalize(vec3f(sin(w) * 0.8, 1.0 + 0.6 * cos(w * 0.7), cos(w * 1.3) * 0.8));
      let flash = pow(abs(dot(n, normalize(frame.sunDir - dir))), 180.0);
      light = sun * (icePhase(c) + 7.0 * flash) + around * 0.6;
      cover *= min(0.25 + 3.0 * flash, 1.0);
    }
    case 2u: { light = (sun * (icePhase(c) * 1.4 + 0.10) + around * 0.7) * vec3f(1.0, 0.95, 0.80); }
    case 3u: { light = (sun * (0.05 + 0.6 * icePhase(c)) + around * 0.12) * vec3f(0.50, 0.42, 0.32); }
    case 4u: { light = sun * sprayPhase(dir, 1.0) * 0.5 + around; }
    default: { light = sprayRadiance(sprayPhase(dir, 0.0), sun, around, 0.3, 1.6); }
  }
  return streak(vi, p, v, size, body, light, cover, least);
}

// Snow plumes on the ridges -------------------------------------------------------------------------------------------------

struct PlumeIn {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,                          // metres downwind of the crest, metres above the axis
  @location(1) rel: vec3f,
  @location(2) @interpolate(flat) shape: vec3f,    // length, thickness, wind speed
  @location(7) strength: f32,                      // of the snow that is here now, at the far end older than at the crest
  @location(3) @interpolate(flat) sun: vec4f,      // rgb, seed
  @location(4) @interpolate(flat) around: vec3f,
  @location(5) @interpolate(flat) hazeAdd: vec3f,
  @location(6) @interpolate(flat) hazeMul: vec3f,
}

@vertex fn vsPlume(@builtin(vertex_index) vi: u32, @builtin(instance_index) id: u32) -> PlumeIn {
  var o: PlumeIn;
  o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
  let k = id / 2u;                                  // two layers: a dense one close to the snow, a thin one above
  let high = f32(id % 2u);
  let a = ridges[k * 2u]; let b = ridges[k * 2u + 1u];
  let base = a.xyz - frame.camPos;
  let dist = length(base);
  // Skip what is behind the camera before asking for the wind.
  if (dot(base, frame.camFwd) < -90.0 || dist > 14000.0) { return o; }
  // The air is squeezed over the crest and speeds up on a scale that the 16 m wind field cannot see.
  let crest = a.xyz + vec3f(0.0, 4.0, 0.0);
  let new_ = windAt(crest, frame.time) * 1.45;
  let old_ = windAt(crest, frame.time - 3.0 / max(frame.timeScale, 0.05)) * 1.45;
  let wind = mix(old_, new_, 0.5);
  let speed = max(length(wind), 0.5);
  // Dry snow starts to move at about 5 m/s, and the amount grows with the cube of what is above that. Wet snow stays.
  let dry = smoothstep(-150.0, 150.0, a.y - frame.weather.freezingLevel);
  let seed = hashUf(k * 5u + 3u);
  // A gust runs down the plume: the snow at the far end left the crest three seconds ago.
  let push = max(vec2f(length(new_), length(old_)) - 4.5, vec2f(0.0)) / 9.0;
  let strength = min(push * push * (0.6 + push), vec2f(1.8)) * dry * (0.6 + 0.9 * frame.weather.freshSnow) * (0.6 + 0.5 * b.z) * (0.6 + 0.8 * seed) * mix(1.0, 0.33, high);
  // Close by a few cards fill the view: keep some of them and make those denser.
  let keep = clamp(dist / 110.0, 0.22, 1.0);
  if (max(strength.x, strength.y) < 0.012 || hashUf(k * 5u + 9u + id) > keep) { return o; }
  let way = wind / speed;
  let len = speed * (1.9 + 2.2 * seed) * mix(0.8, 1.6, high);
  let thick = (0.55 + 0.055 * speed) * (0.8 + 0.6 * seed) * mix(1.0, 2.4, high);
  if (len < dist * frame.pixelAngle * 2.0) { return o; }
  // The plume leaves the crest along the wind. The card turns around this axis to face the camera.
  let side = normalize(cross(way, base + way * len * 0.4) + vec3f(0.0, 1e-4, 0.0));
  let up = side * select(-1.0, 1.0, side.y >= 0.0);
  let uv = vec2f(f32(vi & 1u), f32(vi >> 1u) * 2.0 - 1.0);
  let x = uv.x * len;
  let grow = thick + 0.11 * x;
  let y = uv.y * grow * 1.75;
  let shift = (seed - 0.5) * b.w;                   // points stand for a piece of ridge, not for a pole
  let rel = base + vec3f(b.x, 0.0, b.y) * shift + way * (x - 1.5) + up * y + vec3f(0.0, 0.3 + high * 1.2 + 0.05 * x - 0.0011 * x * x, 0.0);
  o.pos = frame.viewProj * vec4f(curve(rel), 1.0);
  o.uv = vec2f(x, y);
  o.rel = rel;
  o.shape = vec3f(len, thick, speed);
  o.strength = mix(strength.x, strength.y, uv.x) / sqrt(keep);
  let lit = a.xyz + way * (len * 0.3) + vec3f(0.0, 2.0, 0.0);
  let haze = hazeAt(lit - frame.camPos);
  o.hazeAdd = haze.add; o.hazeMul = haze.mul;
  o.sun = vec4f(sunLight(lit) * terrainSunVisibility(lit), seed + high * 0.5);
  o.around = (ambientLight(lit, vec3f(0.0, 1.0, 0.0)) + ambientLight(lit, vec3f(0.0, -1.0, 0.0))) / (2.0 * PI);
  return o;
}

@fragment fn fsPlume(in: PlumeIn) -> @location(0) vec4f {
  let x = in.uv.x; let len = in.shape.x; let thick = in.shape.y;
  let dist = length(in.rel);
  let foot = dist * frame.pixelAngle;
  // Snow streams in fine strands along the wind, bundled by gusts.
  let h = in.uv.y / (thick + 0.11 * x);
  let shape = smoothstep(0.0, 2.5, x) * pow(max(1.0 - x / len, 0.0), 1.5) * exp(-1.6 * h * h);
  if (shape * in.strength < 0.012) { discard; return vec4f(); }
  let run = x - in.shape.z * water.time * 0.9;
  let lod = log2(max(foot / 0.14, 0.7));
  let a = textureSampleLevel(spray3, sLinearRepeat, vec3f(in.uv.y / 13.0 + 0.0022 * x, in.sun.w * 7.0, run / 62.0), lod);
  let b = textureSampleLevel(spray3, sLinearRepeat, vec3f(in.uv.y / 5.1, in.sun.w * 3.0 + 0.4, run / 23.0), lod + 1.4);
  let strands = smoothstep(0.16, 0.80, 0.62 * a.g + 0.75 * b.b * a.g + 0.12 * a.r);
  var depth = in.strength * shape * (0.05 + 1.6 * strands * strands) * (0.35 + 1.3 * b.b) * 0.75;
  let dir = in.rel / dist;
  depth *= smoothstep(0.0, 2.5, sceneDistance(in.pos.xy, dir) - dist) * smoothstep(0.5, 6.0, dist);
  let cover = 1.0 - exp(-depth);
  if (cover < 0.003) { discard; }
  let c = dot(dir, frame.sunDir);
  let col = in.sun.rgb * (icePhase(c) * exp(-0.5 * depth) + 0.07 + 0.10 * cover) + in.around;
  return vec4f((col * in.hazeMul + in.hazeAdd) * cover, cover);
}
