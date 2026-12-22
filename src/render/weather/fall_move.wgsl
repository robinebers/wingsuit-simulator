// Moves every snowflake and raindrop with the wind, then sends the visible ones to the draw pass with their light.
#include "shaders/light.wgsl"
#include "shaders/weather.wgsl"
#include "render/weather/fall.wgsl"

struct Particle { pos: vec3f, age: f32, vel: vec3f, spin: f32 }
struct Args { vertices: u32, instances: atomic<u32>, first: u32, base: u32 }

@group(2) @binding(0) var<uniform> fall: Fall;
@group(2) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(2) @binding(2) var<storage, read_write> drawn: array<Drawn>;
@group(2) @binding(3) var<storage, read_write> args: Args;

const LIFE = 17.0;
const NEAR_W = 0.16;         // metres in front of the lens where streaks are cut off

/** Eddies of about 7 and 2.5 m: Beltrami flow, which neither piles flakes up nor thins them out. */
fn eddies(p: vec3f) -> vec3f {
  let a = p * 0.9 + vec3f(fall.eddy.x, fall.time * 0.55, fall.eddy.y);
  let b = p.yzx * 2.5 + vec3f(fall.time * 1.3, fall.eddy.w, fall.eddy.z);
  return vec3f(sin(a.z) + cos(a.y), sin(a.x) + cos(a.z), sin(a.y) + cos(a.x)) * 0.62
    + vec3f(sin(b.z) + cos(b.y), sin(b.x) + cos(b.z), sin(b.y) + cos(b.x)) * 0.38;
}

@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= FIRST[3]) { return; }
  var k = 0u;
  if (i >= FIRST[1]) { k = 1u; }
  if (i >= FIRST[2]) { k = 2u; }
  let layer = fall.layers[k];
  let used = saturate1(layer.count - f32(i - FIRST[k]));
  if (used <= 0.0) { return; }

  var p = particles[i];
  let h = hash33(vec3f(f32(i % 641u), f32(i / 641u), 3.7));
  let g = hash33(vec3f(f32(i % 523u), f32(i / 523u), 91.3));

  // A new life at a new place now and then, so that the field stays even however the wind converges.
  p.age += fall.step;
  if (p.age > LIFE) {
    p.age -= LIFE;
    p.pos = hash33(vec3f(f32(i % 757u), f32(i / 757u), fall.epoch)) * layer.edge;
  }

  // Place relative to the camera: the copy of the box that surrounds the lens.
  let off = p.pos - layer.cam - layer.centre;
  let inBox = off - layer.edge * round(off / layer.edge);
  let rel = layer.centre + inBox;
  let abs_ = rel + frame.camPos;

  // What it is. Cold air has small dry crystals, near the freezing level flakes stick together, grow, melt and turn to rain.
  let frozen = frozenAt(abs_.y);
  let snow = g.x < frozen;
  // Light rain has few drops, light snow still has many crystals.
  let few = snow || h.z < sqrt(sqrt(fall.amount));
  let warm = 1.0 - smoothstep(-60.0, 750.0, abs_.y - frame.weather.freezingLevel);
  let spread = -log(1.0 - 0.985 * h.x);                  // exponential: many small, a few big
  let much = pow(fall.amount, 0.35);
  var size: f32;
  var sink: f32;
  if (snow) {
    size = 0.001 * (0.9 + spread * mix(0.8, 3.6, much) * mix(1.0, 1.8, warm));
    size = min(size, 0.021);
    sink = mix(0.35 + 90.0 * size, 1.9 + 120.0 * size, warm * (1.0 - frozen));
  } else {
    size = 0.001 * min(0.9 + spread * mix(0.4, 0.95, much), 5.0);
    sink = 9.6 * (1.0 - exp(-560.0 * size)) * mix(1.0, 0.62, frozen);
  }

  // Motion. Flakes follow the air at once, drops take their time.
  let air = windAt(abs_, frame.time);
  let rough = 0.16 + 0.07 * length(air) + 0.5 * frame.weather.storm;
  var want = air + eddies(abs_) * rough + vec3f(0.0, -sink, 0.0);
  if (snow) {
    let beat = fall.time * (2.0 + 5.0 * h.z) + 6.2832 * g.y;
    want += vec3f(sin(beat), 0.35 * sin(2.0 * beat), cos(beat * 0.83)) * (0.16 + 0.2 * h.y);
  }
  let follow = select(1.0 - exp(-fall.step / select(0.7, 0.12, snow)), 1.0, fall.fresh > 0.5);
  p.vel = mix(p.vel, want, follow);
  let moved = p.vel * fall.step;
  p.pos += moved;
  p.pos -= layer.edge * floor(p.pos / layer.edge);
  p.spin += fall.step * (1.5 + 6.0 * g.z);
  particles[i] = p;

  // Visible? Fade at the walls of the box, where the next layer takes over, and right at the lens.
  let wall = max(abs(inBox.x), max(abs(inBox.y), abs(inBox.z))) * 2.0 / layer.edge;
  let dist = length(rel);
  var fade = used * smoothstep(1.0, 0.72, wall) * smoothstep(layer.near.x, layer.near.y, dist) * smoothstep(0.2, 0.6, dist);
  fade *= saturate1(p.age * 1.5) * saturate1((LIFE - p.age) * 1.5);
  if (!snow) { fade *= smoothstep(0.5, 3.2, dist); }        // drops right at the lens are out of focus
  if (fade < 0.004 || !few) { return; }

  // The way it goes on screen while the shutter is open, in clip space so that it stays straight in the world.
  let now = (frame.viewProjNoJitter * vec4f(rel, 1.0)).xyw;
  let old = (frame.prevViewProj * vec4f(rel + frame.camDelta - moved, 1.0)).xyw;
  let way = (now - old) * (0.5 * select(fall.shutterRain, fall.shutter, snow));
  var a = now - way;
  var b = now + way;
  if (max(a.z, b.z) < NEAR_W) { return; }
  if (a.z < NEAR_W) { a = mix(b, a, (b.z - NEAR_W) / (b.z - a.z)); }
  if (b.z < NEAR_W) { b = mix(a, b, (a.z - NEAR_W) / (a.z - b.z)); }
  let half_ = 0.5 * frame.renderSize;
  let pa = a.xy / a.z * half_;
  let pb = b.xy / b.z * half_;
  let mid = 0.5 * (pa + pb);
  let streak = pb - pa;
  var len = length(streak);
  let view = 0.5 * (a.z + b.z);
  let px = size * layer.scale / (view * frame.pixelAngle);
  let reach = 0.5 * abs(streak) + px + 3.0;
  if (any(abs(mid) - reach > half_)) { return; }

  // Light: sun through the crystals, sky and ground from all around, a flash now and then.
  let dir = rel / dist;
  let sun = sunLight(abs_) * terrainSunVisibility(abs_);
  let cosT = dot(dir, frame.sunDir);
  let around = (ambientLight(abs_, vec3f(0.0, 1.0, 0.0)) + ambientLight(abs_, vec3f(0.0, -1.0, 0.0))) * (0.5 / PI);
  var light_: vec3f;
  var solid = 0.92;
  if (snow) {
    // Thin crystals glow against the light, clumps are bright all around like little snowballs. While they tumble they flare
    // up and go dim, which is what lets the eye pick single flakes out of a bright shower.
    let clump = smoothstep(0.0015, 0.007, size);
    let ball = 0.0675 * max(0.0, 1.0 - 0.9 * cosT + 0.55 * cosT * cosT);
    let glow = 0.2 * wxLobe(cosT, 0.87) + 0.3 * wxLobe(cosT, 0.55);
    let turn = 0.5 + 0.5 * sin(p.spin * 1.3 + 40.0 * g.x);
    light_ = sun * (glow * mix(1.35, 0.8, clump) + ball * mix(0.7, 1.15, clump)) * mix(0.45, 2.3, turn * turn) + around * mix(0.7, 1.25, turn);
    // Sparkle: a facet throws the sun at the lens for a moment while the crystal turns.
    let facet = abs(sin(p.spin * 1.7 + 6.2832 * h.y) * cos(p.spin * 0.61 + 17.0 * g.y));
    let flash = pow(facet, 44.0) * (1.0 - 0.8 * clump) * (1.0 - warm);
    light_ += sun * flash * (2.2 + 20.0 * smoothstep(0.55, 0.99, cosT));
  } else {
    // A drop is a tiny fisheye: it shows the sky, and the sun when it stands behind it.
    light_ = around * 1.2 + sun * (0.45 * wxLobe(cosT, 0.9) + 0.3 * wxLobe(cosT, 0.6) + 0.02);
    solid = 0.55;
  }
  if (frame.weather.lightning > 0.0) { light_ += lightningAt(abs_).klux * 0.16; }
  light_ = applyAtmosphere(light_, rel);

  // Coverage keeps the light honest: what one particle stands for is spread over the area it is drawn on.
  let real = 0.7854 * pow(size / (view * frame.pixelAngle), 2.0);
  let spread_ = max(px, 1.0);
  let area = min(real * layer.stands * fall.boost * pow(1.0 + len / spread_, 0.45), 0.7854 * px * px + len * spread_ * 0.55);
  let slot = atomicAdd(&args.instances, 1u);
  if (slot >= arrayLength(&drawn)) { return; }
  var d: Drawn;
  d.centre = mid / half_;
  d.axis = select(vec2f(0.0, 1.0), streak / max(len, 1e-4), len > 0.01);
  d.len = len;
  d.size = px;
  d.area = area * fade * solid;
  d.depth = frame.near / max(view, 1e-3);
  d.light = light_;
  d.kind = 0xffffu;
  if (snow && px > 2.6) {
    // A tilted, turning plate. Clumps look alike from all sides, crystals flip from full face to a thin line.
    let t = p.spin;
    let m = normalize(vec3f(sin(t * 0.9 + g.x * 40.0), cos(t * 0.7 + h.y * 40.0) + 0.4, sin(t * 0.53 + g.z * 40.0)));
    let u = normalize(cross(m, vec3f(0.31, 0.17, 0.93)));
    let v = cross(m, u);
    let c = cos(t); let s = sin(t);
    let e1 = u * c + v * s;
    let e2 = v * c - u * s;
    let round_ = smoothstep(0.002, 0.006, size) * 0.55;
    var s1 = vec2f(dot(e1, frame.camRight), dot(e1, frame.camUp));
    var s2 = vec2f(dot(e2, frame.camRight), dot(e2, frame.camUp));
    s1 = mix(s1, vec2f(c, s), round_);
    s2 = mix(s2, vec2f(-s, c), round_);
    d.spanA = s1;
    d.spanB = s2;
    let big = select(0u, 8u, size > 0.0034);
    d.kind = big + u32(h.y * select(8.0, 24.0, big > 0u));
  }
  drawn[slot] = d;
}
