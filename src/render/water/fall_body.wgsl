#include "render/water/draw.wgsl"

// The body of a fall: ropes at the lip, torn veils further down, fine spray that the wind pulls out of it. A tube around
// the falling water is rasterised (back faces, so it also works from the inside) and marched in the fragment shader.
// The pattern lives in "time since the water left the lip", so it falls and stretches exactly like the water does.

const RINGS = 16u;
const SIDES = 8u;

struct BodyIn {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) @interpolate(flat) slot: u32,
}

@vertex fn vsBody(@builtin(vertex_index) vi: u32, @builtin(instance_index) slot: u32) -> BodyIn {
  let info = falls[visible[slot].id];
  let quad = vi / 6u;
  var corner = array<vec2u, 6>(vec2u(0u, 0u), vec2u(0u, 1u), vec2u(1u, 0u), vec2u(1u, 0u), vec2u(0u, 1u), vec2u(1u, 1u))[vi % 6u];
  let ring = quad / SIDES + corner.y;                   // 0 and RINGS + 1 are the closed ends
  let side = f32(quad % SIDES + corner.x);
  let k = clamp(f32(ring) - 1.0, 0.0, f32(RINGS) - 1.0) / (f32(RINGS) - 1.0);
  let a = fallRow(k, slot, 0u);
  let shift = fallRow(k, slot, 1u).zw;
  let y = info.lip.y - k * info.drop - frame.camPos.y;
  let e = vec2f(cos(side * PI * 2.0 / f32(SIDES)), sin(side * PI * 2.0 / f32(SIDES)));
  // Never thinner than a pixel. Wide enough for the body and for the spray that drifts away from it.
  let px = length(vec3f(a.x, y, a.y)) * frame.pixelAngle;
  let r = max(a.z * 1.42 + 0.15, px * 1.1);
  var xz = a.xy + shift * 0.5 + (e * r + shift * dot(e, normalize(shift + vec2f(1e-5, 0.0))) * 0.62) * select(1.0, 0.0, ring == 0u || ring == RINGS + 1u);
  let rel = vec3f(xz.x, y, xz.y);
  return BodyIn(frame.viewProj * vec4f(curve(rel), 1.0), rel, slot);
}

struct Marched {
  cover: f32, t: f32,           // coverage, distance of the water
  last: f32,                    // where the ray leaves the tube
  fine: f32, relief: f32,       // share of fine spray, light and shade between clumps
  toSun: f32, thick: f32,       // optical depth towards the sun and through the fall
  v: f32,                       // height in the fall, 0..1
}

/** Walks through the fall along the view ray. */
fn march(in: BodyIn) -> Marched {
  var o: Marched;
  let exit = length(in.rel);
  let dir = in.rel / exit;
  let slot = in.slot;
  let info = falls[visible[slot].id];
  let top = info.lip.y - frame.camPos.y;
  let scene = sceneDistance(in.pos.xy, dir);

  // Closest approach of the ray to the falling water.
  let flat2 = max(dot(dir.xz, dir.xz), 0.004);
  var t = exit;
  var v = clamp((top - in.rel.y) / info.drop, 0.0, 1.0);
  var a = fallRow(v, slot, 0u);
  for (var i = 0; i < 3; i++) {
    t = clamp(dot(a.xy, dir.xz) / flat2, 0.0, exit);
    v = clamp((top - dir.y * t) / info.drop, 0.0, 1.0);
    a = fallRow(v, slot, 0u);
  }
  let b = fallRow(v, slot, 1u);
  let foot = max(t, 1.0) * frame.pixelAngle;            // metres per pixel here
  let reach = max(a.z * 1.35, foot) + length(b.zw) * 0.9;
  let miss = a.xy - dir.xz * t;
  let half = sqrt(max(reach * reach - dot(miss, miss), 0.0) / flat2);
  var t0 = max(t - half, 0.0);
  // The water hangs a few metres off its wall, but distant terrain is coarser than that and would swallow it. Trees and hills
  // much closer to the camera still hide it.
  var t1 = min(min(t + half, exit), scene + farShare(t) * (8.0 + 0.012 * t));
  // Only between lip and foot.
  if (abs(dir.y) > 1e-4) {
    let e0 = (top + 0.3) / dir.y; let e1 = (top - info.drop) / dir.y;
    t0 = max(t0, min(e0, e1)); t1 = min(t1, max(e0, e1));
  }
  t1 = min(t1, t0 + 90.0);
  if (t1 <= t0) { return o; }

  // Patterns that are finer than a pixel fade into their mean through the mips. One texel is about radius / 27.
  let lod = clamp(log2(max(foot / max(a.z / 27.0, 0.01), 0.7)), 0.0, 6.0);
  let steps = clamp(ceil((t1 - t0) / max(a.z * 0.17, foot)), 2.0, visible[slot].steps);
  let dt = (t1 - t0) / steps;
  // Detail between two steps would only turn into noise.
  let calm = max(lod, min(log2(max(dt * 27.0 / max(a.z, 0.1), 1.0)) - 2.0, 2.0));
  // Dithering hides the steps close by. Far away the pattern is as smooth as the pixels, dithering would only make it flicker.
  let j = mix(jitter(in.pos.xy), 0.5, smoothstep(90.0, 320.0, t));
  let thin = min(a.z / foot, 1.0);                      // the proxy is wider than the water when far away
  let seed = info.seed * 7.31;
  let tear = 0.6 * smoothstep(1.5, 7.0, length(fallWind(slot)));   // gusts tear the veils

  var depth = 0.0;                                      // optical depth so far
  var front = t0;                                       // where the ray meets the first dense water
  var found = 0.0;
  var veilSum = 0.0; var mistSum = 0.0; var shade = 0.0; var reliefSum = 0.0;
  let fineSteps = visible[slot].steps > 5.0;
  // Along a flat ray the fall hardly changes: look it up at both ends. Rays that run up or down the fall look at every step.
  let y0 = (top - dir.y * t0) / info.drop; let y1 = (top - dir.y * t1) / info.drop;
  let flat_ = abs(y1 - y0) * info.drop < 9.0;
  let a0 = fallRow(y0, slot, 0u); let a1 = fallRow(y1, slot, 0u);
  let b0 = fallRow(y0, slot, 1u); let b1 = fallRow(y1, slot, 1u);
  let knot = textureSampleLevel(spray3, sLinearRepeat, vec3f(seed, seed * 0.37, (water.time - a.w) / 14.0), lod).g;
  for (var i = 0.0; i < steps; i += 1.0) {
    let s = t0 + (i + j) * dt;
    let p = dir * s;
    let along = (i + j) / steps;
    var ra = mix(a0, a1, along);
    var rb = mix(b0, b1, along);
    if (!flat_) {
      let h = (top - p.y) / info.drop;
      ra = fallRow(h, slot, 0u);
      rb = fallRow(h, slot, 1u);
    }
    let q = (p.xz - ra.xy) / max(ra.z, foot);
    let r2 = dot(q, q);
    let left = water.time - ra.w;                       // when this water left the lip
    let old = smoothstep(3.0, 70.0, torn(rb.y, top - p.y));
    var d = 0.0;
    var relief = 1.0;
    var puff = 0.5;
    // Everything fades to nothing inside the tube, or its hull would show as an edge.
    let rim = clamp(1.0 - r2 / 1.8, 0.0, 1.0);
    if (rim > 0.0) {
      // Around the axis the pattern turns slowly so that no two falls and no two heights look the same.
      let at = vec3f(q * 0.40 + seed, left / 8.0);
      let n = textureSampleLevel(spray3, sLinearRepeat, at, calm);
      let f = textureSampleLevel(spray3, sLinearRepeat, vec3f(q * 1.10 + seed * 1.7, left / 3.3), calm + 1.4);
      // A closed jet at the lip. Then gaps open, from the edge inwards, until clumps and their tails are left.
      let share = clamp(mix(1.05, 0.40, min(old * 1.6, 1.0)) - old * (0.16 * r2 + 0.15 * tear), 0.05, 1.05);
      let r = n.r + (0.40 * (f.r - 0.5) - 0.30 * (f.a - 0.49)) * old;
      let body = covering(r, share, mix(0.5, 0.16, old), smoothstep(1.5, 4.5, lod));
      let knots = 0.35 + 1.5 * smoothstep(0.30, 0.75, knot);
      puff = f.g + 0.30 * n.r;
      d = body * exp(-r2 * mix(3.0, 0.75, old)) * rim * (2.0 - rim) * mix(1.0, knots, 0.35 + 0.35 * old) * (0.35 + 1.3 * f.b) / max(share, 0.25);
      // Clumps shade themselves: compare with the water a bit closer to the sun.
      if (fineSteps && d > 0.02) {
        let sunward = textureSampleLevel(spray3, sLinearRepeat, at + vec3f(frame.sunDir.xz * 0.055, frame.sunDir.y * 0.055 * ra.z * 2.5 / 8.0 / 17.0), lod + 0.6).r;
        relief = clamp(1.0 + 1.3 * (n.r - sunward), 0.5, 1.5);
      }
    }
    // Fine spray falls slower and drifts further.
    let qm = (p.xz - ra.xy - rb.zw) / (max(ra.z, foot) * 1.15 + 0.35 * length(rb.zw) + 0.1);
    let m2 = dot(qm, qm);
    var m = 0.0;
    let veil = clamp(1.0 - m2 / 1.9, 0.0, 1.0);
    if (veil > 0.0) {
      m = smoothstep(0.12, 0.95, puff) * exp(-m2 * 0.8) * veil * veil * old * (0.42 + 0.35 * tear);
    }
    let e = rb.x * thin * dt * exp(-depth);
    veilSum += d * e; mistSum += m * e;
    let add = rb.x * thin * (d + m) * dt;
    let near = add * exp(-2.5 * depth);                 // weight of the first layers
    front += (s - front) * near / max(found + near, 1e-5);
    found += near;
    depth += add;
    // Path to the sun through the spray, from where in the tube this sample lies.
    let l = frame.sunDir.xz;
    let toSun = max(-dot(q, l) + sqrt(max(dot(q, l) * dot(q, l) - r2 * dot(l, l) + 1.4 * dot(l, l), 0.0)), 0.0) / max(dot(l, l), 0.05);
    shade += (d + m) * e * min(rb.x * toSun * ra.z * 0.42, 12.0);
    reliefSum += (d * relief + m) * e;
    if (depth > 3.0) { break; }
  }
  let sum = veilSum + mistSum;
  if (sum < 0.002) { return o; }
  // Fine strands on the first dense layer.
  if (foot < 0.2) {
    let p = dir * front;
    let ra = fallRow((top - p.y) / info.drop, slot, 0u);
    depth *= mix(1.0, strands(p.xz - ra.xy + seed, water.time - ra.w, foot), smoothstep(2.0, 20.0, b.y) * 0.85 + 0.15);
  }
  // Far away the clumps are not drawn one by one, their water is in the body.
  depth *= 1.0 + 0.8 * farShare(t);
  o.cover = 1.0 - exp(-depth);
  o.t = t; o.last = t1; o.v = v;
  o.fine = mistSum / sum;
  o.relief = reliefSum / sum;
  o.toSun = shade / sum;
  o.thick = max(b.x * a.z * 1.3, depth);
  return o;
}

@fragment fn fsBody(in: BodyIn) -> @location(0) vec4f {
  let m = march(in);
  let near = 1.0 - farShare(m.t);
  if (m.cover * near < 0.002) { discard; return vec4f(); }
  let dir = normalize(in.rel);
  let sun = fallRow(m.v, in.slot, 2u).rgb; let around = fallRow(m.v, in.slot, 3u).rgb;
  let c = sprayRadiance(sprayPhase(dir, m.fine * 0.4), sun * (m.relief * 0.8), around * mix(1.0, m.relief, 0.35), m.toSun, m.thick);
  // Close to the camera the tube must not end in a hard edge.
  let a = m.cover * near * smoothstep(0.0, 0.8, m.last);
  if (m.t < 60.0) { return vec4f(c * a, a); }          // no haze worth its price this close
  return hazed(c, a, dir * max(m.t, 0.1));
}

// From afar a fall is a few pixels wide and right in front of its wall. There it is painted into the G-buffer: lighting and
// haze come for free, and temporal AA keeps it steady, which it cannot do for thin bright things in the transparent pass.
struct Painted { @location(0) albedo: vec4f, @location(1) normal: vec2f, @location(2) material: vec4f, @location(3) velocity: vec2f }

@fragment fn fsBodyFar(in: BodyIn) -> Painted {
  let m = march(in);
  let a = m.cover * farShare(m.t);
  if (a < 0.03) { discard; }
  let white = vec3f(0.37, 0.38, 0.395) * silt(water.turbid) * mix(1.0, m.relief, 0.5);
  // 4 is SHADE_WATER in gbuffer.wgsl: scatters like snow, and rain does not darken it.
  return Painted(vec4f(white * a, a), vec2f(0.0), vec4f(0.8, 4.5 / 255.0, 0.0, 0.5), vec2f(0.0));
}
