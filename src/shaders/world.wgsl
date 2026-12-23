#include "shaders/frame.wgsl"

// Terrain lookups for every module. `p` is abs (x, z). Levels: 0 inner 1 m, 1 outer 2 m, 2 region 16 m, 3 far 64 m.

fn levelUv(l: u32, p: vec2f) -> vec2f { return (p - frame.levels[l].origin) * frame.levels[l].invSize; }

fn insideLevel(l: u32, p: vec2f) -> bool {
  let uv = levelUv(l, p);
  let m = frame.levels[l].cell * frame.levels[l].invSize;
  return frame.levels[l].valid > 0.5 && all(uv > vec2f(m)) && all(uv < vec2f(1.0 - m));
}

/** Finest loaded level that covers p. */
fn levelAt(p: vec2f) -> u32 {
  if (insideLevel(0u, p)) { return 0u; }
  if (insideLevel(1u, p)) { return 1u; }
  if (insideLevel(2u, p)) { return 2u; }
  return 3u;
}

/**
 * Height rasters are r16unorm, which WebGPU cannot filter in hardware. Never use textureSample* on heightL0..L3,
 * use these functions. Exact weights, no 8-bit sub-texel steps.
 */
fn bilinearHeight(t: texture_2d<f32>, uv: vec2f, level: i32) -> f32 {
  let dim = vec2i(textureDimensions(t, level));
  let st = uv * vec2f(dim) - 0.5;
  let i = floor(st);
  let f = st - i;
  let a = clamp(vec2i(i), vec2i(0), dim - 1);
  let b = clamp(vec2i(i) + 1, vec2i(0), dim - 1);
  let top = mix(textureLoad(t, a, level).r, textureLoad(t, vec2i(b.x, a.y), level).r, f.x);
  let bottom = mix(textureLoad(t, vec2i(a.x, b.y), level).r, textureLoad(t, b, level).r, f.x);
  return mix(top, bottom, f.y);
}
fn mippedHeight(t: texture_2d<f32>, uv: vec2f, lod: f32) -> f32 {
  let top = f32(textureNumLevels(t)) - 1.0;
  let k = clamp(lod, 0.0, top);
  let k0 = floor(k);
  let h0 = bilinearHeight(t, uv, i32(k0));
  if (k - k0 < 0.004) { return h0; }
  return mix(h0, bilinearHeight(t, uv, i32(min(k0 + 1.0, top))), k - k0);
}
/** Metres, from one level, `lod` in mips of that level's raster. */
fn sampleHeight(l: u32, p: vec2f, lod: f32) -> f32 {
  let uv = levelUv(l, p);
  var h: f32;
  switch (l) {
    case 0u: { h = mippedHeight(heightL0, uv, lod); }
    case 1u: { h = mippedHeight(heightL1, uv, lod); }
    case 2u: { h = mippedHeight(heightL2, uv, lod); }
    default: { h = mippedHeight(heightL3, uv, lod); }
  }
  return frame.levels[l].hMin + h * frame.levels[l].hRange;
}

/** Bilinear ground elevation in metres. */
fn groundHeight(p: vec2f) -> f32 { return sampleHeight(levelAt(p), p, 0.0); }

/** Ground elevation averaged over roughly `footprint` metres. */
fn groundHeightLod(p: vec2f, footprint: f32) -> f32 {
  let l = levelAt(p);
  return sampleHeight(l, p, max(0.0, log2(footprint / frame.levels[l].cell)));
}

fn groundNormal(p: vec2f, step: f32) -> vec3f {
  let l = levelAt(p);
  let e = max(step, frame.levels[l].cell);
  let lod = max(0.0, log2(e / frame.levels[l].cell));
  let hx = sampleHeight(l, p + vec2f(e, 0.0), lod) - sampleHeight(l, p - vec2f(e, 0.0), lod);
  let hz = sampleHeight(l, p + vec2f(0.0, e), lod) - sampleHeight(l, p - vec2f(0.0, e), lod);
  return normalize(vec3f(-hx, 2.0 * e, -hz));
}

/**
 * Level 0: the tile of the 0.5 m photo when it is there, otherwise and from 2 m per pixel on the photo of level 1, which shows the same.
 */
fn photoColor(p: vec2f, footprint: f32) -> vec3f {
  let lod = log2(max(footprint, 1e-3) * 2.0);
  let q = levelUv(0u, p) * 8.0;
  let c = min(vec2u(max(q, vec2f(0.0))), vec2u(7u));
  let i = c.y * 8u + c.x;
  let tile = (frame.photo[i >> 3u][(i >> 1u) & 3u] >> ((i & 1u) * 16u)) & 0xffffu;
  let share = f32(tile >> 8u) / 255.0 * clamp((2.0 - lod) * 4.0, 0.0, 1.0);
  var far = vec3f(0.0);
  if (share < 1.0) { far = textureSampleLevel(colorL1, sLinearClamp, levelUv(1u, p), max(0.0, lod - 2.0)).rgb; }
  if (share <= 0.0) { return far; }
  let size = textureDimensions(photoTiles);
  let columns = size.x / 2064u;
  let slot = (tile & 255u) - 1u;
  let at = vec2f(f32(slot % columns), f32(slot / columns)) * 2064.0 + 8.0 + (q - vec2f(c)) * 2048.0;
  return mix(far, textureSampleLevel(photoTiles, sLinearClamp, at / vec2f(size), max(0.0, lod)).rgb, share);
}
fn sampleColor(l: u32, p: vec2f, footprint: f32) -> vec3f {
  let uv = levelUv(l, p);
  switch (l) {
    case 0u: { return photoColor(p, footprint); }
    case 1u: { return textureSampleLevel(colorL1, sLinearClamp, uv, lodFor(textureDimensions(colorL1).x, l, footprint)).rgb; }
    case 2u: { return textureSampleLevel(colorL2, sLinearClamp, uv, lodFor(textureDimensions(colorL2).x, l, footprint)).rgb; }
    default: { return textureSampleLevel(colorL3, sLinearClamp, uv, lodFor(textureDimensions(colorL3).x, l, footprint)).rgb; }
  }
}
fn lodFor(texels: u32, l: u32, footprint: f32) -> f32 {
  return max(0.0, log2(max(footprint, 1e-3) * f32(texels) * frame.levels[l].invSize));
}

/** De-lit linear albedo from the aerial photo, averaged over about `footprint` metres. */
fn groundColor(p: vec2f, footprint: f32) -> vec3f { return sampleColor(levelAt(p), p, footprint); }

/** Surface class id at p: 0 rock 1 scree 2 snow 3 ice 4 grass 5 forest floor 6 dirt 7 asphalt 8 water 9 building 10 riverbed. */
fn groundClass(p: vec2f) -> u32 {
  let l = levelAt(p);
  if (!insideLevel(l, p)) { return 0u; }
  return classTexel(l, vec2u(levelUv(l, p) * f32(classSamples(l))));
}

/** Samples per side of a class raster, 1 when it is not there. Its texture is only half as wide: two classes share a texel. */
fn classSamples(l: u32) -> u32 {
  switch (l) {
    case 0u: { return textureDimensions(surfL0).y; }
    case 1u: { return textureDimensions(surfL1).y; }
    case 2u: { return textureDimensions(surfL2).y; }
    default: { return textureDimensions(surfL3).y; }
  }
}
/** Class of sample q, which has to lie inside the raster. */
fn classTexel(l: u32, q: vec2u) -> u32 {
  let at = vec2u(q.x >> 1u, q.y);
  var two: u32;
  switch (l) {
    case 0u: { two = textureLoad(surfL0, at, 0).r; }
    case 1u: { two = textureLoad(surfL1, at, 0).r; }
    case 2u: { two = textureLoad(surfL2, at, 0).r; }
    default: { two = textureLoad(surfL3, at, 0).r; }
  }
  return (two >> ((q.x & 1u) * 4u)) & 15u;
}
