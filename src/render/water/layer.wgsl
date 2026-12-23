#include "shaders/noise.wgsl"
#include "shaders/world.wgsl"
#include "shaders/gbuffer.wgsl"

// Water that lies on the ground, painted into the G-buffer before lighting: rivers, streams, wet banks, wet rock and the
// white threads where a fall slides over a ledge. A box is drawn around each piece, the shader looks up which bit of
// ground is visible in the pixel and changes its material. So water always sits exactly on the terrain.
//
// Two kinds of output:
//   coat   blended over what is there: albedo and roughness only. rgb is premultiplied, a = what is covered or darkened
//   water  replaces albedo, normal, material and motion. Soft edges are dithered, temporal AA resolves them

struct WaterU {
  time: f32, dt: f32, shutter: f32, swell: f32,
  turbid: f32, falls: u32, comets: u32, grounded: f32,
}

@group(1) @binding(0) var<uniform> water: WaterU;
@group(1) @binding(1) var sceneDepth: texture_2d<f32>;
@group(1) @binding(2) var spray3: texture_3d<f32>;
@group(1) @binding(3) var<storage, read> points: array<vec4f>;     // stream points x 3: see hydro.ts
@group(1) @binding(4) var<storage, read> table: array<vec4f>;      // falls, see hydro.ts
@group(1) @binding(5) var<storage, read> falls: array<FallInfo>;
@group(1) @binding(6) var<storage, read> visible: array<Visible>;

struct FallInfo { lip: vec3f, drop: f32, foot: vec3f, flow: f32, seed: f32, cls: f32, time: f32, widthFoot: f32, burst: array<vec4f, 3> }
struct Visible { id: u32, comets: u32, dist: f32, steps: f32 }

#include "render/water/river.wgsl"

struct Coat { @location(0) albedo: vec4f, @location(2) material: vec4f }
struct Water { @location(0) albedo: vec4f, @location(1) normal: vec2f, @location(2) material: vec4f, @location(3) velocity: vec2f }

/** Corner of a box for vertex 0 .. 13 of a strip that wraps all six faces: three bits, one per axis. */
fn boxCorner(vi: u32) -> u32 { return ((0x287au >> vi) & 1u) | (((0x02afu >> vi) & 1u) << 1u) | (((0x31e3u >> vi) & 1u) << 2u); }

/** What the ground looks like through this pixel. Returns rel, w = 0 for the sky. */
fn groundAt(px: vec2f) -> vec4f {
  let d = textureLoad(sceneDepth, vec2i(px), 0).x;
  if (d <= 0.0) { return vec4f(0.0); }
  return vec4f(relFromDepth(px * frame.invRenderSize, d), 1.0);
}

/** Dark and shiny, on top of what the weather adds later: the two must not darken twice. wet 0..1. */
fn wetCoat(wet: f32, abs_: vec3f) -> f32 {
  let rain = frame.weather.wetness * (1.0 - smoothstep(-120.0, 120.0, abs_.y - frame.weather.freezingLevel));
  return mix(1.0, 0.46, max(wet, rain)) / mix(1.0, 0.46, rain);
}

// Streams ----------------------------------------------------------------------------------------------------------------

struct StreamIn {
  @builtin(position) pos: vec4f,
  @location(0) @interpolate(flat) a: vec4f,      // rel position of the upstream end, width
  @location(1) @interpolate(flat) b: vec4f,      // the same downstream
  @location(2) @interpolate(flat) ta: vec4f,     // tangent xz, speed, slope
  @location(3) @interpolate(flat) tb: vec4f,
  @location(4) @interpolate(flat) run: vec3f,    // distance along the stream at both ends, flags
  @location(5) @interpolate(flat) phase: vec4f,  // wave and foam phase at both ends
}

const BANK = 2.4;                                // metres of wet ground beside the water at most

@vertex fn vsStream(@builtin(vertex_index) vi: u32, @builtin(instance_index) i: u32) -> StreamIn {
  var o: StreamIn;
  o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
  let a0 = points[i * 3u]; let a1 = points[i * 3u + 1u]; let a2 = points[i * 3u + 2u];
  let b0 = points[i * 3u + 3u]; let b1 = points[i * 3u + 4u]; let b2 = points[i * 3u + 5u];
  if ((u32(a1.w) & 16u) != 0u) { return o; }     // the last point of a run starts nothing
  o.a = vec4f(a0.xyz - frame.camPos, a0.w);
  o.b = vec4f(b0.xyz - frame.camPos, b0.w);
  // Threads far below the size of a pixel only cost time.
  if (max(a0.w, b0.w) * water.swell < length(o.a.xyz) * frame.pixelAngle * 0.35) { return o; }
  o.ta = vec4f(a2.xy, a1.x, a1.y);
  o.tb = vec4f(b2.xy, b1.x, b1.y);
  o.run = vec3f(a1.z, b1.z, a1.w);
  o.phase = vec4f(a2.zw, b2.zw);
  let k = boxCorner(vi);
  let down = (k & 1u) == 1u; let side = f32((k >> 1u) & 1u) * 2.0 - 1.0; let up = (k >> 2u) == 1u;
  let c = select(o.a, o.b, down); let t = select(o.ta, o.tb, down).xy;
  let river = (u32(a1.w) & 8u) != 0u;
  let reach = c.w * 0.5 * select(1.25, 1.5, river) + min(BANK, 0.7 + c.w * 0.5);
  let high = 0.7 + 0.35 * c.w * select(0.6, 0.12, river);
  let rel = c.xyz + vec3f(-t.y, 0.0, t.x) * side * reach + vec3f(0.0, select(-high, high, up), 0.0);
  o.pos = frame.viewProj * vec4f(curve(rel), 1.0);
  return o;
}

fn spotOf(in: StreamIn) -> Spot {
  var o: Spot;
  let g = groundAt(in.pos.xy);
  if (g.w == 0.0) { return o; }
  // Between the two mitre planes, so that neighbouring pieces meet without overlap.
  let da = dot(g.xz - in.a.xz, in.ta.xy); let db = dot(in.b.xz - g.xz, in.tb.xy);
  if (da < 0.0 || db <= 0.0) { return o; }
  let f = da / (da + db);
  let c = mix(in.a, in.b, f);
  o.t = normalize(mix(in.ta.xy, in.tb.xy, f));
  o.n = dot(g.xz - c.xz, vec2f(-o.t.y, o.t.x));
  o.p = g.xyz;
  o.s = mix(in.run.x, in.run.y, f);
  o.phase = mix(in.phase.xy, in.phase.zw, f);
  o.width = c.w;
  o.speed = mix(in.ta.z, in.tb.z, f);
  o.slope = max(mix(in.ta.w, in.tb.w, f), 0.0);
  o.above = g.y - c.y;
  o.river = (u32(in.run.z) & 8u) != 0u;
  o.foot = length(g.xyz) * frame.pixelAngle;
  o.ok = o.above > -1.2 - 0.4 * o.slope && abs(o.n) < c.w + 4.0;
  return o;
}

/** Signed distance to the water line in metres, positive on dry ground. The line follows the shape of the banks. */
fn shore(q: Spot) -> f32 {
  let rise = 0.05 + 0.035 * q.width * (water.swell - 1.0) + 0.02 * q.width;        // level now over the mapped one
  let rough = 0.30 * vnoise2(vec2f(q.s, q.n) * 0.9) + 0.16 * vnoise2(vec2f(q.s, q.n + 40.0) * 2.9);
  let byWidth = abs(q.n) - q.width * 0.5 * (1.0 + 0.22 * (water.swell - 1.0)) + rough * min(q.width * 0.22, 1.0);
  // In the middle everything up to the height of a wave is water, only at the sides the ground decides.
  let side = smoothstep(0.62, 0.95, abs(q.n) / (q.width * 0.5));
  let byLevel = mix(-3.0, min((q.above - rise) * 2.2, 3.0), side);
  return max(byWidth, byLevel);
}

/** Meltwater carries rock flour: pale green-blue. After heavy rain it turns brown. */
fn milk() -> vec3f { return mix(vec3f(0.185, 0.245, 0.237), vec3f(0.200, 0.170, 0.130), water.turbid); }
fn froth() -> vec3f { return mix(vec3f(0.80, 0.84, 0.85), vec3f(0.60, 0.54, 0.45), water.turbid); }

@fragment fn fsStreamBank(in: StreamIn) -> Coat {
  let q = spotOf(in);
  if (!q.ok) { discard; return Coat(); }
  let d = shore(q);
  let reach = min(BANK, 0.45 + q.width * 0.32);
  let high = 0.18 + 0.05 * q.width;                                                // splash zone over the water level
  let n = vnoise2(vec2f(q.s, q.n) * 2.3);
  var wet = (1.0 - smoothstep(reach * 0.25, reach, d + 0.35 * n)) * (1.0 - smoothstep(high * 0.6, high * 2.4, q.above + 0.05 * n));
  wet *= mix(0.45, 1.0, smoothstep(0.6, 4.0, q.width));                              // brooks run between grass, not gravel
  if (wet < 0.01) { discard; return Coat(); }
  let k = wetCoat(wet, q.p + frame.camPos);
  return Coat(vec4f(0.0, 0.0, 0.0, 1.0 - k), vec4f(0.0, 0.0, 0.0, 0.62 * wet));
}

@fragment fn fsStream(in: StreamIn) -> Water {
  let q = spotOf(in);
  var seen = 0.5;
  if (q.ok && q.river) {
    let photo = groundColor(q.p.xz + frame.camPos.xz, max(q.foot, 0.7));
    // White water is bright and hardly coloured. Trees and shadows over the river are neither.
    seen = smoothstep(0.16, 0.46, min(photo.r, photo.b));
  }
  // The slope of the waves comes from neighbouring pixels, so the surface is only worked out once.
  let c = runningWater(q, 0.0, 0.0, seen);
  let px = dpdxFine(q.p.xz); let py = dpdyFine(q.p.xz);
  let hx = dpdxFine(c.h); let hy = dpdyFine(c.h);
  if (!q.ok) { discard; return Water(); }
  let d = shore(q);
  let soft = max(0.10, q.foot);
  let cover = 1.0 - smoothstep(-soft, soft, d);
  // Threads narrower than a pixel cover only a part of it.
  let thin = min(q.width * 1.3 / max(q.foot, 0.01), 1.0);
  if (cover * thin <= ign(in.pos.xy, frame.index)) { discard; return Water(); }

  let det = px.x * py.y - px.y * py.x;
  var grad = vec2f(hx * py.y - hy * px.y, hy * px.x - hx * py.x) / select(det, 1e-9, abs(det) < 1e-9);
  grad *= min(1.0, 1.1 / max(length(grad), 1e-4));
  grad -= q.t * q.slope;
  let foam = c.foam;
  // Shallow margins let the bed show through as a darker, browner tone.
  let deep = smoothstep(0.0, 0.5 + 0.08 * q.width, -d);
  let body = mix(milk() * vec3f(0.62, 0.58, 0.50), milk(), deep) * (0.9 + 0.5 * clamp(c.h * 2.5, -0.3, 0.6));
  var o: Water;
  // Froth is a pile of bubbles: bright on top, grey in its hollows, thin at the rim.
  let bubbles = froth() * clamp(0.62 + 0.62 * c.froth, 0.5, 1.05);
  o.albedo = vec4f(mix(body, bubbles, foam), 1.0);
  o.normal = octEncode(normalize(vec3f(-grad.x, 1.0, -grad.y)));
  // Ripples that no longer fit into a pixel make the water look rougher instead.
  let hidden = smoothstep(0.03, 0.8, q.foot);
  o.material = vec4f(mix(mix(0.07, 0.30, hidden), 0.75, foam), (f32(SHADE_WATER) + 0.5) / 255.0, 0.0, 0.5);
  // Foam and ripples travel with the water. Without this temporal AA would drag them into lines.
  let v = flowSpeed(q) * water.dt;
  o.velocity = motionVector(q.p, q.p + frame.camDelta - vec3f(q.t.x * v, -q.slope * v, q.t.y * v));
  return o;
}

// Falls: wet rock and threads of water on it --------------------------------------------------------------------------------

const PIECES = 20u;

struct RockIn {
  @builtin(position) pos: vec4f,
  @location(0) @interpolate(flat) id: u32,
  @location(1) @interpolate(flat) piece: f32,
}

struct FallAt { c: vec2f, radius: f32, time: f32, fell: f32, stand: f32, speed: f32, out: vec2f, free: f32 }

fn fallAt(id: u32, v: f32) -> FallAt {
  let x = clamp(v, 0.0, 1.0) * 127.0;
  let i = min(u32(x), 126u); let f = x - f32(i);
  let k = (id * 128u + i) * 3u;
  let a = mix(table[k], table[k + 3u], f); let b = mix(table[k + 1u], table[k + 4u], f); let c = mix(table[k + 2u], table[k + 5u], f);
  return FallAt(a.xy, a.z, a.w, b.x, b.z, b.w, normalize(c.xy + vec2f(1e-4, 0.0)), c.z);
}
/** How far beside the falling water the rock is wet. */
fn wetReach(w: FallAt, flow: f32) -> f32 { return w.radius * 1.5 + 2.5 + 8.0 * min(sqrt(flow), 1.3); }

@vertex fn vsRock(@builtin(vertex_index) vi: u32, @builtin(instance_index) i: u32) -> RockIn {
  var o: RockIn;
  o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
  let vis = visible[i / PIECES];
  if (vis.dist > 6000.0) { return o; }
  let info = falls[vis.id];
  let piece = f32(i % PIECES);
  let k = boxCorner(vi);
  let low = (k & 1u) == 1u; let side = f32((k >> 1u) & 1u) * 2.0 - 1.0; let outer = (k >> 2u) == 1u;
  // One frame for the whole piece keeps its faces flat. It reaches back to the rock and a little in front of the water.
  let w0 = fallAt(vis.id, piece / f32(PIECES)); let w1 = fallAt(vis.id, (piece + 1.0) / f32(PIECES)); let wm = fallAt(vis.id, (piece + 0.5) / f32(PIECES));
  let last = piece + 1.0 == f32(PIECES);
  let reach = max(wetReach(w0, info.flow), wetReach(w1, info.flow)) * 1.25 + distance(w0.c, w1.c) * 0.5 + select(0.0, 9.0, last);
  let back = min(max(max(w0.stand, w1.stand), wm.stand), 26.0) + 4.0 + distance(w0.c, w1.c) * 0.5;
  let front = 3.0 + distance(w0.c, w1.c) * 0.6 + select(0.0, reach, last);
  let u = vec2f(-wm.out.y, wm.out.x);
  let xz = (w0.c + w1.c) * 0.5 + u * side * reach + wm.out * select(-back, front, outer);
  let y = info.lip.y - info.drop * (piece + select(0.0, 1.0, low)) / f32(PIECES) + select(0.0, 1.5, !low && piece == 0.0) - select(0.0, 5.0, low && last);
  let rel = vec3f(xz.x, y, xz.y) - frame.camPos;
  o.pos = frame.viewProj * vec4f(curve(rel), 1.0);
  o.id = vis.id;
  o.piece = piece;
  return o;
}

@fragment fn fsRock(in: RockIn) -> Coat {
  let g = groundAt(in.pos.xy);
  let face = normalize(cross(dpdxFine(g.xyz), dpdyFine(g.xyz)) + vec3f(0.0, 1e-9, 0.0));
  if (g.w == 0.0) { discard; return Coat(); }
  let steep = 1.0 - smoothstep(0.55, 0.86, abs(face.y));
  let p = g.xyz + frame.camPos;
  let info = falls[in.id];
  let v = (info.lip.y - p.y) / info.drop;
  // Boxes overlap, every height belongs to exactly one of them.
  if (v < -0.03 || v > 1.06 || clamp(floor(v * f32(PIECES)), 0.0, f32(PIECES) - 1.0) != in.piece) { discard; return Coat(); }
  let w = fallAt(in.id, v);
  let d = p.xz - w.c;
  let u = dot(d, vec2f(-w.out.y, w.out.x));
  let o = dot(d, w.out);                                      // negative: behind the water
  let foot = length(g.xyz) * frame.pixelAngle;
  let flow = info.flow * (1.0 + (water.swell - 1.0) * (1.0 + 0.10 / (info.flow + 0.04)));
  // Below an impact the rock is soaked. Where the water flies free only drifting spray reaches the wall.
  let soak = mix(1.0, exp(-max(-o - w.radius - 2.0, 0.0) / 12.0), w.free);
  let reach = wetReach(w, flow);
  // Water runs down in tongues that keep their place on the wall.
  let far = clamp(log2(max(foot / 0.12, 0.7)), 0.0, 5.0);
  let t1 = noiseAt(vec3f(u / 46.0 + info.seed * 3.0, info.seed * 11.0, p.y / 420.0), far);
  let t2 = noiseAt(vec3f(u / 11.0, info.seed * 5.0, p.y / 150.0), far + 1.0);
  let tongue = (t1.b - 0.5) * 1.1 + (t2.b - 0.5) * 0.8;
  let edge = abs(u) / (reach * max(0.72 + 1.15 * tongue, 0.25)) + 0.35 * (t2.a - 0.5);
  let foot_ = smoothstep(0.9, 1.0, v) * exp(-max(length(d) - reach, 0.0) / 7.0) * 0.8;
  let wet = clamp(max((1.0 - smoothstep(0.52, 1.06, edge)) * soak * smoothstep(-0.02, 0.02, v), foot_), 0.0, 1.0);

  // Threads: only where the water touches the rock, braided, running down at the speed of the fall.
  let left = water.time - w.time;
  let q = u / max(w.radius, 0.3);
  let touch = ((1.0 - w.free) + 0.30 * w.free * exp(-max(-o, 0.0) / 1.5)) * (1.0 - smoothstep(0.93, 0.99, v));
  let lod = log2(max(foot * 96.0 / (w.radius * 2.6), 0.7));
  let weave = 0.09 * (t1.a - 0.5) + 0.05 * (t2.a - 0.5);
  let n1 = noiseAt(vec3f(q * 0.38 + weave, info.seed * 5.0, left / 6.0), lod);
  let n2 = noiseAt(vec3f(q * 1.05 + weave * 2.0 + 0.4, info.seed * 9.0, left / 2.6), lod + 1.0);
  let fixed_ = t2.r;                                           // channels in the rock
  let much = clamp(sqrt(flow) * 1.5, 0.12, 1.2);
  let x = rank(n1.r * 0.55 + n2.r * 0.35 + n2.b * 0.30 + 0.45 * (fixed_ - 0.5), 0.60, 0.21);
  let white = covering(x, clamp(0.55 * much * exp(-q * q * 0.9) * touch, 0.0, 1.0), 0.45, smoothstep(2.0, 5.0, lod)) * steep * smoothstep(-0.01, 0.01, v) * step(v, 1.01);

  if (max(wet, white) < 0.01) { discard; return Coat(); }
  // Algae and lichen live where the wall never dries: darker than wet stone alone.
  let k = wetCoat(wet, p) * (1.0 - 0.38 * wet * clamp(0.7 + tongue, 0.0, 1.0));
  let foam = froth() * mix(0.55, 0.95, n2.b);
  // The aerial photo shows the real fall too, smeared down the cliff as a white band. Cover it with wet limestone.
  let bare = 0.72 * wet * (1.0 - smoothstep(0.7, 1.5, abs(u) / (w.radius + 1.0))) * steep * smoothstep(0.3, 1.5, length(d) + 1.0);
  let stone = vec3f(0.092, 0.086, 0.074) * (0.75 + 0.5 * tongue) * (1.0 - white) * bare;
  let keep = (1.0 - white) * k * (1.0 - bare);
  let rough = 0.60 * wet;                                      // how much smoother wet rock is
  return Coat(vec4f(foam * white + stone, 1.0 - keep), vec4f(0.35 * white, 0.0, 0.0, 1.0 - (1.0 - white) * (1.0 - rough)));
}
