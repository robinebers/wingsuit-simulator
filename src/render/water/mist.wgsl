#include "render/water/draw.wgsl"

// Clouds of spray where falling water hits rock: one ellipsoid per impact, marched with a handful of steps. It leans and
// stretches with the wind. This is where the rainbow stands.

struct MistIn {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) @interpolate(flat) center: vec3f,     // rel
  @location(2) @interpolate(flat) radii: vec3f,      // across the wind, up, along the wind
  @location(3) @interpolate(flat) wind: vec4f,       // unit direction xz, speed, extinction 1/m
  @location(4) @interpolate(flat) sun: vec3f,
  @location(5) @interpolate(flat) around: vec4f,     // rgb, seed
}

@vertex fn vsMist(@builtin(vertex_index) vi: u32, @builtin(instance_index) i: u32) -> MistIn {
  var o: MistIn;
  o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
  let slot = i / 3u;
  let info = falls[visible[slot].id];
  let b = info.burst[i % 3u];
  if (b.y <= 0.0) { return o; }
  let flow = swollen(info.flow, water.swell);
  let row = fallRow(b.x, slot, 0u);
  let c = vec3f(row.x, b.w - frame.camPos.y, row.y);
  let air = fallWind(slot);
  let speed = length(air.xz);
  let way = select(vec2f(1.0, 0.0), air.xz / speed, speed > 0.05);
  // Energy of the impact sets the size.
  let power = clamp(sqrt(flow) * b.y / 15.0, 0.05, 2.2);
  let r = b.z * 0.55 + 2.0 + 15.0 * power;
  o.radii = vec3f(r, r * 0.62 + 1.0, r + speed * 2.6);
  o.center = c + vec3f(way.x * speed * 1.6, o.radii.y * 0.42, way.y * speed * 1.6);
  if (r / length(o.center) < frame.pixelAngle * 3.0) { return o; }
  o.wind = vec4f(way, speed, 0.095 * power * (22.0 / (r + 8.0)) * (r / o.radii.z));
  o.sun = fallRow(b.x, slot, 2u).rgb;
  o.around = vec4f(fallRow(b.x, slot, 3u).rgb, info.seed + f32(i % 3u) * 0.37);

  // A box around the ellipsoid, back faces.
  let k = array<u32, 36>(0u,1u,2u,2u,1u,3u, 4u,6u,5u,5u,6u,7u, 0u,4u,1u,1u,4u,5u, 2u,3u,6u,6u,3u,7u, 0u,2u,4u,4u,2u,6u, 1u,5u,3u,3u,5u,7u)[vi];
  let e = (vec3f(f32(k & 1u), f32((k >> 1u) & 1u), f32(k >> 2u)) * 2.0 - 1.0) * o.radii;
  let rel = o.center + vec3f(-way.y * e.x + way.x * e.z, e.y, way.x * e.x + way.y * e.z);
  o.rel = rel;
  o.pos = frame.viewProj * vec4f(curve(rel), 1.0);
  return o;
}

@fragment fn fsMist(in: MistIn) -> @location(0) vec4f {
  let dir = normalize(in.rel);
  // Into the space where the cloud is a unit sphere.
  let w = in.wind.xy;
  let toLocal = mat3x3f(vec3f(-w.y, 0.0, w.x), vec3f(0.0, 1.0, 0.0), vec3f(w.x, 0.0, w.y));
  let o = (-in.center * toLocal) / in.radii;
  let d = (dir * toLocal) / in.radii;
  let a = dot(d, d); let b = dot(o, d); let c = dot(o, o) - 1.0;
  let q = b * b - a * c;
  if (q <= 0.0) { discard; return vec4f(); }
  let t0 = max((-b - sqrt(q)) / a, 0.0);
  let t1 = min((-b + sqrt(q)) / a, sceneDistance(in.pos.xy, dir));
  if (t1 <= t0) { discard; return vec4f(); }
  let steps = clamp(ceil((t1 - t0) / (in.radii.x * 0.30)), 3.0, 6.0);
  let dt = (t1 - t0) / steps;
  let j = mix(jitter(in.pos.xy + 37.0), 0.5, smoothstep(60.0, 260.0, t0));
  let lod = clamp(log2(max(t0, 1.0) * frame.pixelAngle * 64.0 / (in.radii.x * 1.6)), 0.0, 5.0);
  var depth = 0.0;
  var lift = 0.0;
  for (var i = 0.0; i < steps; i += 1.0) {
    let p = o + d * (t0 + (i + j) * dt);
    let r2 = dot(p, p);
    if (r2 >= 1.0) { continue; }
    // Rolls outwards from the impact, up and away with the wind.
    let m = p * in.radii / in.radii.x;
    let flow = vec3f(m.x * 0.55, m.z * 0.55 - water.time * in.wind.z * 0.55 / in.radii.x, (m.y * 0.55 - water.time * 0.9 / in.radii.x) * 0.25);
    let n = textureSampleLevel(spray3, sLinearRepeat, flow + in.around.w * 3.1, lod);
    let n2 = textureSampleLevel(spray3, sLinearRepeat, flow * vec3f(2.7, 2.7, 2.7) - in.around.w, lod + 1.0);
    // Dense at the ground in the middle, thin towards the edge.
    let fall = (1.0 - r2) * (1.0 - r2) * exp(-1.6 * max(p.y + 0.45, 0.0));
    let e = fall * smoothstep(0.12, 0.85, n.g * 0.8 + n2.g * 0.35 - 0.35 * r2) * 2.6;
    depth += e * in.wind.w * dt;
    lift += e * p.y;
  }
  let cover = 1.0 - exp(-depth);
  if (cover < 0.003) { discard; }
  let col = sprayRadiance(sprayPhase(dir, 0.35), in.sun, in.around.rgb, in.wind.w * in.radii.x * 0.5, depth + in.wind.w * in.radii.x * 0.6);
  return hazed(col, cover, dir * mix(t0, t1, 0.5));
}
