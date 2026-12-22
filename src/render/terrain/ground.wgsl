#include "render/terrain/rock.wgsl"

// Everything that is not a wall: snow, ice, scree, meadow, forest floor, roads. The aerial photo gives the colour, the material
// layers everything below half a metre. Seen from above, on steep slopes from the side.

/** What covers the ground around p, averaged over the pixel: snow, ice, lake, loose stone. */
fn coverAt(p: vec2f, dx: vec2f, dy: vec2f) -> vec4f {
  var c = vec4f(0.0);
  let w0 = levelWeight(0u, p, LEVEL_MARGIN.x);
  if (w0 < 1.0) {
    let w1 = levelWeight(1u, p, LEVEL_MARGIN.y);
    if (w1 < 1.0) {
      let w2 = levelWeight(2u, p, LEVEL_MARGIN.z);
      if (w2 < 1.0) { let k = frame.levels[3].invSize; c = textureSampleGrad(cover3, sAnisoClamp, levelUvOf(3u, p), dx * k, dy * k); }
      if (w2 > 0.0) { let k = frame.levels[2].invSize; c = mix(c, textureSampleGrad(cover2, sAnisoClamp, levelUvOf(2u, p), dx * k, dy * k), w2); }
    }
    if (w1 > 0.0) { let k = frame.levels[1].invSize; c = mix(c, textureSampleGrad(cover1, sAnisoClamp, levelUvOf(1u, p), dx * k, dy * k), w1); }
  }
  if (w0 > 0.0) { let k = frame.levels[0].invSize; c = mix(c, textureSampleGrad(cover0, sAnisoClamp, levelUvOf(0u, p), dx * k, dy * k), w0); }
  return c;
}

/** The two strongest materials around p and the share of the second. Bilinear shares of the class raster, with a ragged edge. */
struct Layers { a: u32, b: u32, t: f32, water: f32 }
fn layersAt(p: vec3f, ny: f32) -> Layers {
  // Class rasters have 1 m (level 0) and 2 m (level 1) cells. Noise breaks their borders up, roads and houses stay straight.
  let n = noiseAt(p, 1.9);
  let l = select(1u, 0u, insideClassLevel0(p.xz));
  let dim = vec2f(select(textureDimensions(surfL1), textureDimensions(surfL0), l == 0u));
  let st = levelUvOf(l, p.xz) * dim + (n.xy - 0.5) * 1.1 - 0.5;
  let base = vec2i(floor(st));
  let f = fract(st);
  var share: Shares;
  var water = 0.0;
  let alpine = smoothstep(2350.0, 2900.0, p.y + (n.z - 0.5) * 500.0);
  for (var k = 0; k < 4; k++) {
    let o = vec2i(k & 1, k >> 1);
    let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
    let q = clamp(base + o, vec2i(0), vec2i(dim) - 1);
    var c = 0u;
    if (l == 0u) { c = textureLoad(surfL0, q, 0).r; } else { c = textureLoad(surfL1, q, 0).r; }
    var layer = GRAVEL;
    var other = GRAVEL;   // takes `part` of it
    var part = 0.0;
    switch (c) {
      case 0u: { layer = SCREE; other = GNEISS; part = alpine; }
      case 1u: { layer = SCREE; }
      case 2u: { layer = SNOW; }
      case 3u: { layer = ICE; }
      case 4u: { layer = MEADOW; other = LEDGES; part = smoothstep(0.76, 0.62, ny); }
      case 5u: { layer = FOREST; other = LEDGES; part = smoothstep(0.71, 0.53, ny); }
      case 7u: { layer = ASPHALT; }
      case 8u: { water += w; layer = RIVERBED; }
      case 10u: { layer = RIVERBED; }
      default: {}
    }
    addShare(&share, layer, w * (1.0 - part));
    addShare(&share, other, w * part);
  }
  let first = largest(share);
  addShare(&share, first.layer, -9.0);
  let second = largest(share);
  return Layers(first.layer, second.layer, second.share / max(first.share + second.share, 1e-3), water);
}

/** A share for each of the 12 layers. An array with a computed index would live in slow memory. */
struct Shares { a: vec4f, b: vec4f, c: vec4f }
fn addShare(s: ptr<function, Shares>, layer: u32, w: f32) {
  let at = vec4u(0u, 1u, 2u, 3u);
  (*s).a += select(vec4f(0.0), vec4f(w), at == vec4u(layer));
  (*s).b += select(vec4f(0.0), vec4f(w), at + 4u == vec4u(layer));
  (*s).c += select(vec4f(0.0), vec4f(w), at + 8u == vec4u(layer));
}
struct Share { layer: u32, share: f32 }
fn largest(s: Shares) -> Share {
  let m = max(max(s.a, s.b), s.c);
  let most = max(max(m.x, m.y), max(m.z, m.w));
  let four = select(select(s.c, s.b, any(s.b == vec4f(most))), s.a, any(s.a == vec4f(most))) == vec4f(most);
  let start = select(select(8u, 4u, any(s.b == vec4f(most))), 0u, any(s.a == vec4f(most)));
  return Share(start + select(select(select(3u, 2u, four.z), 1u, four.y), 0u, four.x), most);
}
fn insideClassLevel0(p: vec2f) -> bool {
  let q = p - frame.levels[0].origin;
  return textureDimensions(surfL0).x > 1u && all(q > vec2f(2.0)) && all(q < vec2f(frame.levels[0].size - 2.0));
}

struct Ground {
  height: f32,       // metres
  gradient: vec3f,   // of the height, world axes
  detail: vec3f,
  rough: f32,
  occlusion: f32,
}
fn mixGround(a: Ground, b: Ground, w: f32) -> Ground {
  return Ground(mix(a.height, b.height, w), mix(a.gradient, b.gradient, w), mix(a.detail, b.detail, w), mix(a.rough, b.rough, w), mix(a.occlusion, b.occlusion, w));
}

/** One layer lying on the ground, its image up (V) turned `angle` clockwise from north. */
fn groundTexel(p: vec2f, dx: vec2f, dy: vec2f, layer: u32, index: f32, angle: f32) -> Ground {
  let r = hash21(index, f32(layer) + 11.0);
  let size = materials.shape[layer].x;
  let c = cos(angle); let s = sin(angle);
  // East and south to right and down in the image.
  let m = mat2x2f(c, -s, s, c);
  let st = m * p / size + r.wx * 7.0;
  let k = finest(layer, m * dx / size, m * dy / size);
  let d = textureSampleGrad(detailTex, sLinearRepeat, st, layer, k[0], k[1]);
  let q = textureSampleGrad(surfaceTex, sLinearRepeat, st, layer, k[0], k[1]);
  let g = slopeOf(q.rg, 1.0) * vec2f(1.0, -1.0);   // along image right and down
  let w = g * m;                                   // back to east and south
  return Ground((d.a - materials.shape[layer].z) * materials.shape[layer].y, vec3f(w.x, 0.0, w.y), d.rgb * 2.0, q.b, q.a);
}

fn groundLayer(p: vec3f, dx: vec3f, dy: vec3f, layer: u32, facing: vec2f) -> Ground {
  let size = materials.shape[layer].x;
  let n = noiseAt(p, size * 1.7);
  var k = n.x * 5.0;
  var turn = vec2f(0.0);
  if (layer == ICE) {
    // Foliation follows the flow: 12 directions, blended where the glacier bends.
    k = atan2(facing.x, -facing.y) / 6.2831853 * 12.0 + (n.x - 0.5) * 0.7 + 12.0;
    turn = vec2f(floor(k), floor(k) + 1.0) * 6.2831853 / 12.0;
  } else if (layer == SNOW) {
    turn = vec2f(1.25);          // the wind comes over the ridges from the west-south-west
  } else if (layer != LEDGES && layer != GNEISS) {
    turn = vec2f(hash21(floor(k), 3.0).x, hash21(floor(k) + 1.0, 3.0).x) * 6.2831853;
  }
  let t = smoothstep(0.35, 0.65, fract(k));
  var g: Ground;
  for (var i = 0; i < 2; i++) {
    if (unused(i, t)) { continue; }
    let next = groundTexel(p.xz, dx.xz, dy.xz, layer, floor(k) + f32(i), turn[i]);
    if (i == 0 || t >= 1.0) { g = next; } else { g = mixGround(g, next, meet(t, g.height, next.height, materials.shape[layer].y)); }
  }
  return g;
}

/** The same layer on a steep face, seen horizontally. */
fn groundWall(p: vec3f, dx: vec3f, dy: vec3f, layer: u32, facing: vec2f, metres: f32) -> Ground {
  let x = abs(facing.x) > abs(facing.y);
  let f = Footprint(vec2f(select(dx.x, dx.z, x), dx.y), vec2f(select(dy.x, dy.z, x), dy.y), metres);
  let w = wallPatches(vec2f(select(p.x, p.z, x), p.y), f, layer, noiseAt(p, 23.0).y * 5.0, 8.0, 1.0);
  return Ground(w.height, select(vec3f(w.slope, 0.0), vec3f(0.0, w.slope.yx), x), w.detail, w.rough, w.occlusion);
}

/** The ground material at p and the share of the second layer in it. */
struct Material { ground: Ground, t: f32 }
fn groundMaterial(p: vec3f, dx: vec3f, dy: vec3f, l: Layers, ny: f32, facing: vec2f, metres: f32) -> Material {
  let side = smoothstep(0.66, 0.52, ny);
  var m: Material;
  for (var k = 0; k < 2; k++) {
    if (k == 1 && l.t <= 0.04) { break; }
    let layer = select(l.a, l.b, k == 1);
    var g: Ground;
    if (side < 1.0) { g = groundLayer(p, dx, dy, layer, facing); }
    if (side > 0.0) {
      let w = groundWall(p, dx, dy, layer, facing, metres);
      if (side >= 1.0) { g = w; } else { g = mixGround(g, w, side); }
    }
    if (k == 0) { m.ground = g; continue; }
    m.t = smoothstep(0.32, 0.68, l.t + (g.height - m.ground.height) * 1.6);
    m.ground = mixGround(m.ground, g, m.t);
  }
  return m;
}
