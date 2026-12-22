#include "render/buildings/data.wgsl"
#include "render/buildings/boxshape.wgsl"

const M_BEAM = 0u; const M_TRIM = 1u; const M_RAIL = 2u; const M_SLAB = 3u; const M_GERANIUM = 4u; const M_PLANTER = 5u; const M_CHIMNEY = 6u; const M_CAP = 7u;
const M_GUTTER = 8u; const M_GUARD = 9u; const M_FIREWOOD = 10u; const M_STEEL = 11u; const M_CONCRETE = 12u; const M_BARS = 13u; const M_GLASS = 14u; const M_PAINT = 15u;
const M_POLE = 16u; const M_INSULATOR = 17u; const M_RIDGE = 18u; const M_MOUTH = 19u;

struct VOut {
  @builtin(position) clip: vec4f,
  @location(0) rel: vec3f,
  @location(1) p: vec3f,                              // local position, metres
  @location(2) n: vec3f,                              // local normal
  @location(3) @interpolate(flat) half: vec3f,
  @location(4) @interpolate(flat) quat: vec4f,
  @location(5) @interpolate(flat) ids: vec2u,         // building, material
  @location(6) @interpolate(flat) cover: f32,
}

@vertex fn vs(i: BoxIn, @builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var o: VOut;
#if CYLINDER
  let c = cylinderCorner(vi);
#else
  let c = cubeCorner(vi);
#endif
  let q = normalize(i.quat);
  let centre = i.pos + cells[i.ids.y].xyz;
  let half = vec3f(i.half.xyz) * 0.002;
  // Members thinner than a pixel are drawn one pixel wide and partly transparent (dithered, temporal AA averages it).
  let px = 0.55 * length(centre) * frame.pixelAngle;
  let wide = max(half, vec3f(min(px, 3.0)));
  o.cover = min(half.x / wide.x, 1.0) * min(half.y / wide.y, 1.0) * min(half.z / wide.z, 1.0);
  o.p = c.p * wide;
  o.rel = centre + turn(q, o.p);
  o.n = c.n;
  o.half = half; o.quat = q;
  o.ids = vec2u(i.ids.x, i.half.w & 255u);
  o.clip = frame.viewProj * vec4f(curve(o.rel), 1.0);
  return o;
}

fn metal(c: vec3f, rough: f32) -> Mat { var m = mat(c, rough); return m; }

@fragment fn fs(i: VOut) -> GBuffer {
  let dp = (abs(dpdx(i.p)) + abs(dpdy(i.p))) * exp2(frame.mipBias);
  let N = normalize(i.n);
  let a = abs(N);
  let pix = i.clip.xy;
  if (i.cover < 0.98 && ign(pix, frame.index) > i.cover) { discard; }
  var h = houses[min(i.ids.x, arrayLength(&houses) - 1u)];
  let seed = f32((h.seed >> 3u) & 255u) + floor(i.half.x * 37.0);
  let wood = linearColor(h.wood);
  // surface coordinates: q.x along the longer edge of this side
  var q: vec2f; var fw: vec2f; var ext: vec2f;
  if (a.z > 0.5) { q = i.p.xy; fw = dp.xy; ext = i.half.xy; } else if (a.x > 0.5) { q = i.p.zy; fw = dp.zy; ext = i.half.zy; } else { q = i.p.xz; fw = dp.xz; ext = i.half.xz; }
  var m: Mat;
  var n = N;
  switch (i.ids.y) {
    case M_BEAM, M_TRIM: {
      let along = ext.x >= ext.y;
      let p2 = select(q.yx, q, along) + seed; let f2 = select(fw.yx, fw, along);
      let tone = select(vec3f(0.92, 0.92, 0.92), vec3f(1.3, 1.25, 1.16), i.ids.y == M_TRIM);
      m = timber(p2, f2, 0.6, wood * tone, seed, select(0.55, 0.3, i.ids.y == M_TRIM), 0.002);
      if (max(ext.x, ext.y) < 0.2) { let r = length(q) / 0.02; m.albedo = wood * tone * (1.05 + 0.2 * sin(r * 3.0) * seen(0.02, fw.x)); }
    }
    case M_RAIL: {
      // balcony boards with sawn-out ornaments
      let bw = 0.145; let x = (q.x + ext.x) / bw; let id = floor(x); let fx = fract(x) - 0.5;
      let see = seen(0.05, max(fw.x, fw.y));
      let gap = pulse(abs(fx), 0.5, 0.05, fw.x / bw);
      let k = (h.seed >> 9u) & 3u;
      var hole = 0.0;
      let e = vec2f((abs(fx) - 0.5) * bw, q.y - 0.08);           // ornament sits on the joint between two boards
      if (k == 0u) { hole = step(abs(e.x) * 1.5 + abs(e.y), 0.075); }
      else if (k == 1u) { hole = step(length(e * vec2f(1.0, 0.6)), 0.04) + step(length(vec2f(e.x, abs(e.y) - 0.13)), 0.025); }
      else if (k == 2u) { let t = e + vec2f(0.0, 0.02); hole = step(length(vec2f(t.x, t.y - 0.035)) , 0.036) + step(abs(t.x) + abs(t.y) * 0.75, 0.05) * step(t.y, 0.03); }
      let open = saturate1(max(hole, gap * 0.7) * see);
      if (open > 0.5 && a.z > 0.5) { discard; }
      m = timber(q.yx + seed, fw.yx, bw, wood * vec3f(1.16, 1.12, 1.06), seed + id, 0.5, 0.004);
      m.albedo *= 1.0 - 0.18 * (1.0 - see) - 0.4 * gap * see;
      m.occ = 0.85;
    }
    case M_SLAB: {
      m = timber(q + seed, fw, 0.14, wood * select(vec3f(0.9), vec3f(1.35, 1.25, 1.12), N.y < -0.5), seed, 0.5, 0.012);
      if (N.y < -0.5) { m.occ = 0.6; }
    }
    case M_GERANIUM: {
      // a loose cushion: flowers in clusters over leaves, ragged outline
      let w = i.p + vec3f(seed, 0.0, seed * 1.7);
      let blob = vnoise3(w * 13.0); let fine = vnoise3(w * 41.0);
      let edge = min(i.half.x - abs(i.p.x), min(i.half.y - abs(i.p.y) + step(0.0, -i.p.y), i.half.z - abs(i.p.z) + 1.0));
      let see = seen(0.06, max(dp.x, max(dp.y, dp.z)));
      if ((blob * 0.6 + fine * 0.4) * see > edge * 14.0 + 0.12 - 0.5 * (1.0 - see) || (blob + 0.45 * fine < -0.42 && see > 0.4)) { discard; }
      let pick = (h.seed >> 14u) & 7u;
      let petal = select(select(vec3f(0.62, 0.02, 0.018), vec3f(0.62, 0.07, 0.17), pick == 1u), vec3f(0.72, 0.68, 0.66), pick == 2u);
      let bloom = smoothstep(-0.02, 0.16, vnoise3(w * 17.0 + 3.7) + 0.35 * i.p.y / i.half.y);
      let leaf = vec3f(0.035, 0.075, 0.018) * (1.0 + 0.5 * fine);
      m = mat(mix(leaf, petal * (0.75 + 0.4 * fine), mix(0.42, bloom, see)), 0.7);
      m.shade = SHADE_FOLIAGE; m.custom = 0.5;
      n = normalize(N + 0.9 * vec3f(blob, 0.5 + fine, vnoise3(w * 13.0 + 9.0)) * see);
      m.occ = 0.6 + 0.4 * saturate1(0.5 + i.p.y / i.half.y);
    }
    case M_PLANTER: { m = timber(q + seed, fw, 0.09, wood * 0.8, seed, 0.6, 0.006); }
    case M_CHIMNEY: {
      m = plasterMat(q, fw, linearColor(h.plaster) * 0.86, seed);
      if ((h.seed & 7u) < 3u) { m = stoneMat(q, fw, seed, vec3f(0.25, 0.235, 0.215)); }
      m.albedo *= mix(vec3f(0.42, 0.4, 0.38), vec3f(1.0), smoothstep(0.0, 0.5, i.half.y - i.p.y));   // soot
      let foot = smoothstep(0.0, 0.25, i.p.y + i.half.y - 0.45); m.albedo = mix(vec3f(0.14, 0.12, 0.11), m.albedo, foot);
    }
    case M_CAP: { m = stoneMat(q + seed, fw, seed, vec3f(0.17, 0.165, 0.16)); }
    case M_GUTTER: { m = metal(mix(vec3f(0.13, 0.085, 0.06), vec3f(0.24, 0.24, 0.235), f32((h.seed >> 6u) & 1u)), 0.42); }
    case M_GUARD: { m = metal(vec3f(0.12, 0.115, 0.11), 0.5); if (stripes(q.x / 1.2, 0.94, fw.x / 1.2) < 0.5 && abs(q.y) > 0.02) { discard; } }
    case M_FIREWOOD: {
      if (a.z > 0.5) {
        let g = q / 0.115; let row = floor(g.y); let x = g.x + 0.5 * (row - 2.0 * floor(row * 0.5)); let id = vec2f(floor(x), row); let r = hash22(id + seed);
        let c = vec2f(fract(x) - 0.5, fract(g.y) - 0.5) + (r - 0.5) * 0.16; let d = length(c * vec2f(1.0, 1.0 + 0.5 * (r.y - 0.5)));
        let cut = smoothstep(0.52, 0.44, d); let see = seen(0.1, fw.x);
        m = mat(mix(vec3f(0.02), vec3f(0.36, 0.25, 0.14) * (0.6 + 0.7 * r.x) * (1.0 - 0.18 * sin(d * 60.0) * seen(0.015, fw.x)), mix(0.72, cut, see)), 0.9);
        m.occ = mix(0.7, 0.4 + 0.6 * cut, see);
      } else { m = timber(q.yx + seed, fw.yx, 0.11, vec3f(0.17, 0.12, 0.075), seed, 0.6, 0.02); }
    }
    case M_STEEL: {
      m = metal(vec3f(0.36, 0.37, 0.375) * (0.92 + 0.14 * vnoise2(q * 3.0 + seed)), 0.48);
      m.albedo *= 1.0 - 0.3 * smoothstep(0.35, 0.8, vnoise2(vec2f(q.x * 2.0, q.y * 0.4) + seed));
    }
    case M_CONCRETE: { m = plasterMat(q, fw, vec3f(0.36, 0.35, 0.33), seed); }
    case M_BARS: {
      let bar = max(stripes((q.x + 60.0) / 0.12, 0.16, fw.x / 0.12), pulse(abs(q.y), ext.y - 0.02, 0.02, fw.y));
      if (a.y < 0.5 && bar < ign(pix, frame.index + 17u)) { discard; }
      m = metal(vec3f(0.14, 0.14, 0.145), 0.45);
    }
    case M_GLASS: { m = mat(vec3f(0.03), 0.05); m.shade = SHADE_GLASS; }
    case M_PAINT: { m = metal(vec3f(0.035, 0.05, 0.045), 0.5); }
    case M_POLE: { m = timber(vec2f(i.p.y, atan2(i.p.z, i.p.x) * 0.13), vec2f(dp.y, dp.x), 0.4, vec3f(0.15, 0.12, 0.09), seed, 0.8, 0.003); }
    case M_RIDGE: {
      let kind = (h.kind >> 16u) & 255u; let roof = linearColor((h.wood >> 24u) | ((h.plaster >> 24u) << 8u) | ((h.trim >> 24u) << 16u));
      let x = (q.x + ext.x) / 0.36; let see = seen(0.3, fw.x);
      m = mat(roof * (0.9 + 0.16 * hash11(floor(x) + seed) * see), 0.7);
      if (kind != 2u) { m.albedo *= 1.0 - 0.45 * stripes(x, 0.07, fw.x / 0.36) * see; }
    }
    case M_MOUTH: {
      // looking into the dark hall, a little light from the far side
      let e = min(ext.x - abs(q.x), ext.y - abs(q.y));
      m = mat(mix(vec3f(0.3, 0.3, 0.31), vec3f(0.012, 0.013, 0.015) + 0.02 * smoothstep(ext.y, -ext.y, q.y), smoothstep(0.12, 0.16, e)), 0.6);
      m.occ = mix(1.0, 0.35, smoothstep(0.1, 0.5, e));
    }
    default: { m = mat(vec3f(0.11, 0.045, 0.025), 0.15); }
  }
  // tangent normals of the pattern functions refer to the side that was hit
  if (i.ids.y != M_GERANIUM) {
    var tx = vec3f(1.0, 0.0, 0.0); var ty = vec3f(0.0, 1.0, 0.0);
    if (a.x > 0.5) { tx = vec3f(0.0, 0.0, 1.0); } else if (a.y > 0.5) { ty = vec3f(0.0, 0.0, 1.0); }
    n = normalize(N * m.normal.z + tx * m.normal.x + ty * m.normal.y);
  }
  var s = defaultSurface();
  s.albedo = clamp(m.albedo, vec3f(0.004), vec3f(0.85));
  s.normal = turn(i.quat, n);
  s.roughness = m.rough;
  s.occlusion = m.occ;
  s.shade = m.shade;
  s.translucency = select(0.0, 0.35, m.shade == SHADE_FOLIAGE);
  s.custom = m.custom;
  s.velocity = staticMotion(i.rel);
  return packGBuffer(s);
}
