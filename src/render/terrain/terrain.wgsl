// The ground in the G-buffer, in two steps. Triangles are only a few pixels large, and at their edges a GPU shades every pixel several
// times. So the mesh (draw.wgsl) writes little more than its normal, and this pass gives every pixel its material exactly once.
#include "shaders/gbuffer.wgsl"
#include "shaders/world.wgsl"
#include "shaders/fullscreen.wgsl"
#include "render/terrain/raster.wgsl"
#include "render/terrain/resources.wgsl"
#include "render/terrain/ground.wgsl"

// What draw.wgsl wrote.
@group(2) @binding(0) var normalTex: texture_2d<f32>;
@group(2) @binding(1) var materialTex: texture_2d<f32>;
@group(2) @binding(2) var depthTex: texture_2d<f32>;

/** Normal of the smooth raster, filtered over the pixel. */
fn rasterNormal(p: vec2f, dx: vec2f, dy: vec2f) -> vec3f {
  var e = vec2f(0.0);
  let w0 = levelWeight(0u, p, LEVEL_MARGIN.x);
  if (w0 < 1.0) {
    let k1 = frame.levels[1].invSize;
    let far = frame.levels[3].valid > 0.5;
    var w1 = levelWeight(1u, p, LEVEL_MARGIN.y);
    if (!far) { w1 = 1.0; }
    if (w1 < 1.0) {
      let w2 = levelWeight(2u, p, LEVEL_MARGIN.z);
      if (w2 < 1.0) { e = textureSampleGrad(normals3, sAnisoClamp, levelUvOf(3u, p), dx * frame.levels[3].invSize, dy * frame.levels[3].invSize).rg; }
      if (w2 > 0.0) { e = mix(e, textureSampleGrad(normals2, sAnisoClamp, levelUvOf(2u, p), dx * frame.levels[2].invSize, dy * frame.levels[2].invSize).rg, w2); }
    }
    if (w1 > 0.0) { e = mix(e, textureSampleGrad(normals1, sAnisoClamp, levelUvOf(1u, p), dx * k1, dy * k1).rg, w1); }
  }
  if (w0 > 0.0) {
    let k0 = frame.levels[0].invSize;
    e = mix(e, textureSampleGrad(normals0, sAnisoClamp, levelUvOf(0u, p), dx * k0, dy * k0).rg, w0);
  }
  return hemiDecode(e);
}

/** Colour of bare rock around p without what grows next to it. */
fn rockTint(p: vec2f, footprint: f32) -> vec3f {
  let w0 = levelWeight(0u, p, LEVEL_MARGIN.x);
  var c = vec4f(0.0);
  if (w0 < 1.0) { c = textureSampleLevel(tint1, sLinearClamp, levelUvOf(1u, p), log2(max(footprint, 1.0) / 16.0)); }
  if (w0 > 0.0) { c = mix(c, textureSampleLevel(tint0, sLinearClamp, levelUvOf(0u, p), log2(max(footprint, 1.0) / 8.0)), w0); }
  // Brightness within what limestone and gneiss look like. The hue is the photo's, without the green that lichen and reflected
  // meadow light add. No tint of its own: paintRock() decides where a wall is cream and where it is blue-grey.
  let l = dot(c.rgb, vec3f(0.2126, 0.7152, 0.0722));
  let warm = clamp((c.r - c.b) / max(l, 0.02) * 0.5, -0.06, 0.07);
  let known = smoothstep(0.0, 0.05, c.a);
  return mix(0.236, clamp(l * 0.95, 0.07, 0.28), known) * (1.0 + warm * known * vec3f(1.0, 0.05, -1.0));
}

/** Everything that colours a wall at larger scales than the scans. */
fn paintRock(tint: vec3f, p: vec3f, n: vec3f, r: RockPlace) -> vec3f {
  // Water runs down from ledges and leaves black bands, a few metres wide and very long.
  let s = textureSampleLevel(noiseTex, sLinearRepeat, vec3f(p.x / 3.7, p.y / 70.0, p.z / 3.7) / 8.0, 0.0);
  let zone = smoothstep(0.42, 0.72, s.g * 0.45 + r.hue * 0.55);
  let run = smoothstep(0.52, 0.9, s.r) * zone * smoothstep(0.75, 0.3, n.y);
  var c = tint * mix(vec3f(1.0), vec3f(0.36, 0.355, 0.37), run * 0.85);
  // Sheltered, overhanging rock stays dry and turns ochre.
  let dry = smoothstep(0.05, -0.35, n.y) * 0.5 + smoothstep(0.58, 0.8, r.hue) * 0.6;
  c *= mix(vec3f(1.0), vec3f(1.13, 1.0, 0.82), saturate(dry) * (1.0 - run) * (1.0 - 0.6 * r.alpine));
  // Fields with sharp, mostly upright borders: about a third cream, a sixth blue-grey and darker, the rest neutral.
  let f = textureSampleLevel(noiseTex, sLinearRepeat, vec3f(p.x / 26.0, p.y / 75.0, p.z / 26.0) / 8.0 + 0.37, 0.0);
  let field = f.r * 0.7 + s.a * 0.3;
  let lime = 1.0 - r.alpine;
  c *= mix(vec3f(1.0), vec3f(1.10, 1.0, 0.84), smoothstep(0.53, 0.57, field) * lime);
  c *= mix(vec3f(1.0), vec3f(0.60, 0.645, 0.72), smoothstep(0.415, 0.375, field) * lime);
  // Every bed has its own shade.
  let bed = sin(r.strata * 0.9 + s.b * 3.0) * 0.5 + sin(r.strata * 0.23 + 1.7) * 0.5;
  return c * (1.0 + 0.09 * bed);
}

/** Rock, with everything that grows and runs on it. */
/** `snow`: how much of the photo's pixel is snow. */
fn shadeRock(s: ptr<function, Surface>, p: vec3f, dx: vec3f, dy: vec3f, metres: f32, guide: Guide, laser: vec2f, snow: f32) {
  var place = rockPlace(p, guide);
  place.wx = mix(place.wx, laser.y, laser.x);
  place.macro_ *= 1.0 - 0.6 * laser.x;
  let rock = rockAt(p, place, dx, dy, metres);
  var n = normalize((*s).normal - guide.rock * rock.gradient);
  var detail = rock.detail;
  var rough = rock.rough;
  var open = rock.occlusion;
  let skin = 1.0 - smoothstep(0.02, 0.05, metres);
  if (skin > 0.0) {
    let fine = rockSkin(p, n, place, dx, dy, metres);
    n = normalize(n - guide.rock * skin * fine.gradient);
    detail *= mix(vec3f(1.0), fine.detail, skin);
    open *= mix(1.0, fine.occlusion, skin);
    rough = mix(rough, fine.rough, skin * 0.5);
  }
  // The scans are more colourful than the walls of this valley.
  let light = dot(detail, vec3f(0.2126, 0.7152, 0.0722));
  detail = mix(vec3f(light), detail, 0.5);
  // The survey only knows the border of the rock to a few metres. The relief decides where exactly it runs.
  var share = smoothstep(0.28, 0.62, guide.rock + (light - 1.0) * 0.45 + (place.hue - 0.5) * 0.3 * (1.0 - guide.rock));
  var c = vec3f(0.0);
  if (share > 0.0) { c = paintRock(rockTint(p.xz, metres), p, n, place) * detail * wallStains(p, place, dx, dy); }
  // Grass and moss hold on where the photo is green and the rock leaves a ledge.
  let hold = smoothstep(0.34, 0.6, n.y + guide.green * 0.45 - 0.3 + (light - 1.0) * 0.5 + (place.hue - 0.5) * 0.35) * smoothstep(0.08, 0.4, guide.green) * smoothstep(2700.0, 2300.0, p.y);
  if (hold > 0.01) {
    var turf = clamp(groundColor(p.xz, 6.0), vec3f(0.028, 0.036, 0.012), vec3f(0.11, 0.13, 0.06)) * 0.85;
    if (metres < 0.5) {
      let g = groundLayer(p, dx, dy, MEADOW, vec2f(0.0));
      let fade = 1.0 - smoothstep(0.25, 0.5, metres);
      turf *= mix(vec3f(1.0), g.detail, fade);
      n = normalize(mix(n, normalize((*s).normal * 0.5 + n - g.gradient * fade), hold));
      open = mix(open, open * 0.4 + 0.6 * g.occlusion, hold * fade);
    }
    c = mix(c, turf, hold);
    rough = mix(rough, 0.9, hold);
  }
  // Snow keeps to gullies, cracks and ledges.
  let lies = smoothstep(0.35, 0.65, snow + (n.y - 0.45) * 0.55 - (open - 0.8) * 0.5 - (light - 1.0) * 0.3) * step(0.02, snow);
  share *= 1.0 - lies;
  let ground = (*s).normal;
  (*s).albedo = mix(mix((*s).albedo, vec3f(0.80, 0.82, 0.85), lies * guide.rock), c, share);
  (*s).normal = normalize(mix(normalize(ground + n * guide.rock * 0.8), n, share));
  (*s).roughness = mix(mix((*s).roughness, 0.6, lies), rough, share);
  (*s).occlusion = mix((*s).occlusion, open, max(share, 0.4 * guide.rock));
  if (share < 0.5 && lies > 0.5) { (*s).shade = SHADE_SNOW; (*s).translucency = 0.75; (*s).custom = 0.6; }
  else if (share >= 0.5) { (*s).shade = SHADE_DEFAULT; (*s).translucency = 0.0; (*s).custom = 0.5; }
}

fn isTerrain(q: vec2i) -> bool { return all(q < vec2i(frame.renderSize)) && shadeId(textureLoad(materialTex, q, 0)) == SHADE_TERRAIN; }

/** How far the visible point moves from one pixel to the next along `axis`. */
fn derivative(q: vec2i, axis: vec2i, depth: f32, rel: vec3f, n: vec3f) -> vec3f {
  // Depth is linear on the screen along a plane, so the neighbour on the same surface is the one whose depth differs less.
  let before = isTerrain(q - axis);
  let after = isTerrain(q + axis);
  if (before || after) {
    let a = depth - textureLoad(depthTex, q - axis, 0).r;
    let b = textureLoad(depthTex, q + axis, 0).r - depth;
    let step = select(b, a, before && (!after || abs(a) < abs(b)));
    return relFromDepth((vec2f(q + axis) + 0.5) * frame.invRenderSize, depth + step) - rel;
  }
  // Alone between blades of grass: along the plane of the ground.
  let r = select(-frame.camUp * frame.tanHalfFov.y, frame.camRight * frame.tanHalfFov.x, axis.x == 1) * 2.0 * select(frame.invRenderSize.y, frame.invRenderSize.x, axis.x == 1) * dot(rel, frame.camFwd);
  let next = rel + r;
  return next * clamp(dot(rel, n) / min(dot(next, n), -1e-6), 0.25, 4.0) - rel;
}

struct Out {
  @location(0) albedo: vec4f,
  @location(1) normal: vec2f,
  @location(2) material: vec4f,
}
@fragment fn fs(in: FsIn) -> Out {
  let q = vec2i(in.pos.xy);
  let drawn = textureLoad(materialTex, q, 0);
  if (shadeId(drawn) != SHADE_TERRAIN) { discard; }
  let depth = textureLoad(depthTex, q, 0).r;
  let rel = relFromDepth(in.uv, depth);
  let meshNormal = octDecode(textureLoad(normalTex, q, 0).rg);
  let laser = drawn.xz;   // share of the laser field, projection plane
  let abs_ = rel + frame.camPos;
  let p = abs_.xz;
  let metres = length(rel) * frame.pixelAngle;
  let bias = exp2(frame.mipBias);
  let dx = derivative(q, vec2i(1, 0), depth, rel, meshNormal) * bias;
  let dy = derivative(q, vec2i(0, 1), depth, rel, meshNormal) * bias;

  var s = defaultSurface();
  s.normal = rasterNormal(p, dx.xz, dy.xz);
  s.roughness = 0.88;
  // Measured walls have their own shape, the raster only knows them from above.
  if (laser.x > 0.002) { s.normal = normalize(mix(s.normal, meshNormal, laser.x)); }
  let base = s.normal;
  var guide = guideAt(p, metres);
  guide.rock = mix(guide.rock, steepShare(length(meshNormal.xz)), laser.x);
  let high = abs_.y > 2250.0;
  var photo = vec3f(0.0);
  if (guide.rock < 0.99 || high) { photo = groundColor(p, metres); }
  if (guide.rock < 0.99) {
    s.albedo = photo;
    // Materials, as long as a pixel is smaller than what they show.
    let near = 1.0 - smoothstep(0.35, 0.7, metres);
    let inside = max(abs(p.x), abs(p.y)) < 8190.0;
    var cover = vec4f(0.0);
    if (near < 1.0 || !inside) { cover = coverAt(p, dx.xz, dy.xz); }
    if (near > 0.0 && inside) {
      let l = layersAt(abs_, base.y);
      let m = groundMaterial(abs_, dx, dy, l, base.y, guide.facing, metres);
      let g = m.ground;
      s.albedo *= mix(vec3f(1.0), g.detail, near);
      s.normal = normalize(s.normal - g.gradient * near);
      s.roughness = mix(s.roughness, g.rough, near);
      s.occlusion = mix(1.0, g.occlusion, near);
      let exact = vec4f(f32(l.a == SNOW) * (1.0 - m.t) + f32(l.b == SNOW) * m.t, f32(l.a == ICE) * (1.0 - m.t) + f32(l.b == ICE) * m.t, l.water, 0.0);
      cover = mix(cover, exact, near);
    }
    // One shading model per pixel, by majority. No dither: it would flicker wherever temporal filtering drops its history.
    if (cover.b > 0.5) {
      s.shade = SHADE_WATER;
      s.albedo = min(s.albedo, vec3f(0.012, 0.024, 0.026));
      s.normal = normalize(vec3f(0.0, 1.0, 0.0) + (s.normal - base) * 0.15);
      s.roughness = 0.07;
      s.occlusion = 1.0;
    } else if (cover.r > 0.5) {
      s.shade = SHADE_SNOW;
      s.translucency = 0.75;
      s.custom = 0.6;
      s.roughness = mix(0.62, s.roughness, near);
    } else if (cover.g > 0.5) {
      s.shade = SHADE_ICE;
      s.translucency = 0.6;
      s.roughness = mix(0.5, s.roughness, near);
    }
  }
  if (guide.rock > 0.01) {
    var snow = 0.0;
    if (high) {
      if (metres < 0.7) { photo = groundColor(p, 0.7); }
      snow = smoothstep(0.36, 0.60, dot(photo, vec3f(0.2126, 0.7152, 0.0722))) * smoothstep(2250.0, 2500.0, abs_.y);
    }
    shadeRock(&s, abs_, dx, dy, metres, guide, laser, snow);
  }
  let g = packGBuffer(s);
  return Out(g.albedo, g.normal, g.material);
}
