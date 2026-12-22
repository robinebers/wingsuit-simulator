// Sweeps a height raster away from the sun. Every invocation follows one pair of neighbouring lines across the whole
// raster and carries the highest shadow edge along, so a 65 km region costs one step per texel instead of a ray march.
//
// Per texel it stores the elevation below which a point is hidden from the upper edge of the solar disc (r, minus LT_SHADOW_ZERO)
// and how much higher one has to climb to see its lower edge (g). That gap grows with the distance to the ridge: it is the
// penumbra. Half floats hold both because the gap has its own channel: the steps in r stay far below its width.
//
// LEVEL 2 starts from the far terrain (L3), LEVEL 1 starts from the finished L2 map. LEVEL 1 also writes a second, coarser
// tile that leaves out every ridge nearer than `skip` rows: near the camera those are in the shadow cascades, as real
// geometry instead of a raster.
#include "shaders/world.wgsl"
#include "render/lighting/shadow_zero.wgsl"

struct Sweep {
  toSun: vec2f,      // horizontal unit vector towards the sun
  tanUpper: f32,     // slope of the rays to the upper and lower edge of the disc
  tanLower: f32,
  shift: f32,        // sideways texels per row
  stepLen: f32,      // horizontal metres per row
  firstLine: i32,
  lines: u32,
  size: i32,         // raster samples per side
  ratio: i32,        // raster samples per output texel
  axis: u32,         // 0 = rows follow x, 1 = rows follow z
  dir: i32,          // +1 or -1 along that axis
  row0: i32,         // this dispatch covers rows row0 .. row1 - 1
  row1: i32,
  outSize: i32,
  skip: i32,         // rows between a point and the first ridge that counts for the far tile
}
/** Per line: upper edge height, distance to its ridge, lower edge height, distance. a, b: all ridges; c, d: far ones only. */
struct Lines { a: vec4f, b: vec4f, c: vec4f, d: vec4f }

@group(1) @binding(0) var<uniform> sw: Sweep;
@group(1) @binding(1) var<storage, read_write> carry: array<Lines>;
@group(1) @binding(2) var outTex: texture_storage_2d<rg16float, write>;
#if FROM_L2
@group(1) @binding(3) var parentTex: texture_2d<f32>;
@group(1) @binding(4) var cliffTex: texture_2d<f32>;
#include "render/lighting/cliff_floor.wgsl"
#endif

const LEVEL = @{LEVEL}u;

fn coord(minor: i32, major: i32) -> vec2i { return select(vec2i(major, minor), vec2i(minor, major), sw.axis == 1u); }

fn heightAt(minor: i32, major: i32) -> f32 {
  let c = coord(clamp(minor, 0, sw.size - 1), major);
#if FROM_L2
  return underCurtain(c, frame.levels[1].hMin + textureLoad(heightL1, c, 0).r * frame.levels[1].hRange);
#else
  return frame.levels[2].hMin + textureLoad(heightL2, c, 0).r * frame.levels[2].hRange;
#endif
}

/** Shadow edges that arrive from outside the raster. */
fn seed(minor: f32, major: f32) -> vec4f {
  let c = select(vec2f(major, minor), vec2f(minor, major), sw.axis == 1u);
  let p = frame.levels[LEVEL].origin + (c + 0.5) * frame.levels[LEVEL].size / f32(sw.size);
  var s = vec4f(-1e4, 0.0, -1e4, 0.0);
#if FROM_L2
  if (frame.levels[2].valid > 0.5) {
    let e = textureSampleLevel(parentTex, sLinearClamp, levelUv(2u, p), 0.0).rg;
    s = vec4f(e.x + LT_SHADOW_ZERO, 0.0, e.x + e.y + LT_SHADOW_ZERO, 0.0);
  }
#else
  if (frame.levels[3].valid > 0.5) {
    let dim = vec2f(textureDimensions(heightL3));
    var t = 48.0;
    for (var i = 0; i < 160; i++) {
      let uv = levelUv(3u, p + sw.toSun * t);
      if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0))) { break; }
      let h = frame.levels[3].hMin + textureLoad(heightL3, vec2i(uv * dim), 0).r * frame.levels[3].hRange - t * t * CURVE;
      if (h - t * sw.tanUpper > s.x) { s.x = h - t * sw.tanUpper; s.y = t; }
      if (h - t * sw.tanLower > s.z) { s.z = h - t * sw.tanLower; s.w = t; }
      t += 48.0 + t * 0.02;
    }
  }
#endif
  return s;
}

/** Lets the edges sink by one row. The earth curves away under a long shadow. */
fn sink(s: vec4f) -> vec4f {
  let d = sw.stepLen;
  return vec4f(
    s.x - d * (sw.tanUpper + CURVE * (2.0 * s.y + d)), s.y + d,
    s.z - d * (sw.tanLower + CURVE * (2.0 * s.w + d)), s.w + d);
}
fn raise(s: vec4f, h: f32) -> vec4f {
  return vec4f(select(s.xy, vec2f(h, 0.0), h > s.x), select(s.zw, vec2f(h, 0.0), h > s.z));
}

/**
 * Stores the edges of a pair of lines in the output texel whose centre lies between them. With more than one raster sample per
 * texel the centre also sits half a row back.
 */
fn emit(a: vec4f, b: vec4f, x: f32, k: i32, major: i32, ratio: i32, size: i32, origin: vec2i) {
  if (k % ratio != ratio / 2) { return; }
  let back = select(0.0, 0.5, ratio > 1);
  let at = x - back * sw.shift;
  let first = 0.5 * f32(ratio - 1);
  let i = ceil((at - first) / f32(ratio));
  let centre = i * f32(ratio) + first;
  if (centre >= at + 1.0 || i < 0.0 || i >= f32(size)) { return; }
  let e = mix(a, b, centre - at);
  let up = back * sw.stepLen;
  textureStore(outTex, origin + coord(i32(i), major / ratio), vec4f(e.x + up * sw.tanUpper - LT_SHADOW_ZERO, e.z - e.x + up * (sw.tanLower - sw.tanUpper), 0.0, 0.0));
}

@compute @workgroup_size(64) fn sweep(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= sw.lines) { return; }
  let line = f32(sw.firstLine + i32(id.x));
  // Rows in which this pair of lines touches the raster.
  var enter = 0;
  var leave = sw.size;
  if (sw.shift > 1e-6) {
    enter = max(enter, i32(ceil((-1.0 - line) / sw.shift)));
    leave = min(leave, i32(floor((f32(sw.size) - line) / sw.shift)) + 1);
  } else if (sw.shift < -1e-6) {
    enter = max(enter, i32(ceil((f32(sw.size) - line) / sw.shift)));
    leave = min(leave, i32(floor((-1.0 - line) / sw.shift)) + 1);
  } else if (line < -1.0 || line > f32(sw.size)) { return; }
  let k0 = max(sw.row0, enter);
  let k1 = min(sw.row1, leave);
  if (k0 >= k1) { return; }

  var l: Lines;
  if (k0 == enter) {
    let major = f32(select(sw.size - 1 - k0, k0, sw.dir > 0));
    let x = line + sw.shift * f32(k0);
    l.a = seed(x, major);
    l.b = seed(x + 1.0, major);
    l.c = l.a;
    l.d = l.b;
  } else { l = carry[id.x]; }

  let gap = f32(sw.skip) * sw.stepLen;
  let drop = vec2f(sw.tanUpper, sw.tanLower) * gap + CURVE * gap * gap;
  for (var k = k0; k < k1; k++) {
    let major = select(sw.size - 1 - k, k, sw.dir > 0);
    let x = line + sw.shift * f32(k);
    let xi = floor(x);
#if FROM_L2
    let j = k - sw.skip;
    if (j >= enter) {
      let m = select(sw.size - 1 - j, j, sw.dir > 0);
      let y = line + sw.shift * f32(j);
      let yi = floor(y);
      let g0 = heightAt(i32(yi), m);
      let g1 = heightAt(i32(yi) + 1, m);
      let g2 = heightAt(i32(yi) + 2, m);
      let ga = mix(g0, g1, y - yi) - drop;
      let gb = mix(g1, g2, y - yi) - drop;
      l.c = vec4f(select(l.c.xy, vec2f(ga.x, gap), ga.x > l.c.x), select(l.c.zw, vec2f(ga.y, gap), ga.y > l.c.z));
      l.d = vec4f(select(l.d.xy, vec2f(gb.x, gap), gb.x > l.d.x), select(l.d.zw, vec2f(gb.y, gap), gb.y > l.d.z));
    }
    emit(l.c, l.d, x, k, major, sw.ratio * 2, sw.outSize / 2, vec2i(0, sw.outSize));
#endif
    emit(l.a, l.b, x, k, major, sw.ratio, sw.outSize, vec2i(0));

    let h0 = heightAt(i32(xi), major);
    let h1 = heightAt(i32(xi) + 1, major);
    let h2 = heightAt(i32(xi) + 2, major);
    l.a = sink(raise(l.a, mix(h0, h1, x - xi)));
    l.b = sink(raise(l.b, mix(h1, h2, x - xi)));
    l.c = sink(l.c);
    l.d = sink(l.d);
  }
  if (k1 < leave) { carry[id.x] = l; }
}
