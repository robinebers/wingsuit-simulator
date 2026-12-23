#include "render/buildings/data.wgsl"

// Roofs, soffits, fascia boards and bridge decks. `p.x` along the eave, `p.y` up the slope from the eave, metres.

const R_TILE = 0u; const R_SLATE = 1u; const R_METAL = 2u; const R_SHINGLE = 3u; const R_GRAVEL = 4u; const R_DOME = 5u; const R_DECK = 6u;

@group(2) @binding(3) var roofPhoto: texture_2d<f32>;     // photo relative to the face colour, sqrt(ratio / 4), 0.2 m per texel
@group(2) @binding(4) var photoSampler: sampler;

/** What the aerial photo shows on this spot of the roof, relative to the mean colour. 1 where there is no photo. */
fn photoRatio(f: Face, p: vec2f, grad: vec4f) -> vec3f {
  if (f.peak == 0u) { return vec3f(1.0); }
  let size = vec2f(4096.0, 8192.0);  // of the full image, phones have half of it
  let o = vec2f(f32(f.line & 0xffffu), f32(f.line >> 16u)); let e = vec2f(f32(f.peak & 0xffffu), f32(f.peak >> 16u));
  let uv = (o + clamp(p * 5.0, vec2f(0.5), e - 0.5)) / size;
  let t = textureSampleGrad(roofPhoto, photoSampler, uv, grad.xy * 5.0 / size, grad.zw * 5.0 / size).rgb;
  return 4.0 * t * t;
}

fn roofMat(f: Face, h: House, p: vec2f, fw0: vec2f, N: vec3f, photo: vec3f) -> Mat {
  let fw = min(fw0, vec2f(6.0));
  let seed = f32(h.seed & 1023u);
  let kind = (h.kind >> 16u) & 255u;
  let size = vec2f(cmLo(f.size), cmHi(f.size));
  var c = linearColor(f.color);
  // stains that run down with the rain, lichen in patches
  let run = vnoise2(vec2f(p.x * 1.1 + seed * 0.7, p.y * 0.12));
  let patch0 = vnoise2(p * 0.37 + seed * 3.1);
  let has = f.peak != 0u;
  c *= photo * (1.0 + select(0.16, 0.07, has) * run + select(0.14, 0.05, has) * patch0);
  var m = mat(c, 0.75);
  switch (kind) {
    case R_TILE: {
      let g = vec2f(0.215, 0.335);
      let row = floor(p.y / g.y); let x = p.x / g.x;
      let r = hash12(vec2f(floor(x), row + seed));
      let see = min(seen(g.x, fw.x), seen(g.y, fw.y));
      let fy = fract(p.y / g.y); let fx = fract(x) - 0.5;
      c *= mix(1.0, 0.82 + 0.36 * r, see) * mix(vec3f(1.0), vec3f(1.06, 0.98, 0.91), (hash11(r * 91.0) - 0.4) * see);
      // every row overlaps the one below: dark gap at its lower edge
      let gap = 1.0 - smoothstep(0.0, 0.11, fy) * 1.0;
      c *= 1.0 - 0.62 * mix(0.09, gap, see);
      c *= 1.0 - 0.35 * pulse(abs(fx), 0.5, 0.045, fw.x / g.x) * see;
      m = mat(c, 0.72);
      m.normal = normalize(vec3f(-0.95 * sin(fx * 6.2832) * see * 0.55, -0.13 * see, 1.0));
      m.occ = 1.0 - 0.4 * gap * see;
    }
    case R_SLATE: {
      let g = vec2f(0.3, 0.27);
      let row = floor(p.y / g.y); let x = p.x / g.x + 0.5 * (row - 2.0 * floor(row * 0.5));
      let r = hash12(vec2f(floor(x), row + seed)); let see = min(seen(g.x, fw.x), seen(g.y, fw.y));
      let fy = fract(p.y / g.y);
      c *= mix(1.0, 0.91 + 0.18 * r, see);
      let gap = 1.0 - smoothstep(0.0, 0.07, fy);
      c *= 1.0 - 0.5 * mix(0.05, gap, see);
      c *= 1.0 - 0.4 * pulse(abs(fract(x) - 0.5), 0.5, 0.02, fw.x / g.x) * see;
      m = mat(c, 0.62 + 0.12 * r);
      m.normal = normalize(vec3f((r - 0.5) * 0.07 * see, (-0.05 + 0.06 * (r - 0.5)) * see, 1.0));
    }
    case R_METAL, R_DOME: {
      let x = p.x / 0.56; let rib = pulse(fract(x + 0.5) - 0.5, 0.0, 0.035, fw.x / 0.56);
      let sheet = hash12(vec2f(floor(x + 0.5), floor(p.y / 6.0) + seed));
      c *= mix(1.0, 0.92 + 0.16 * sheet, seen(0.5, fw.x));
      m = mat(c * (1.0 - 0.25 * rib), 0.42 + 0.12 * patch0);
      if (kind == R_DOME || ((f.ids >> 20u) & 255u) == F_DOME) { m.shade = SHADE_METAL; m.albedo = vec3f(0.62, 0.63, 0.64) * (0.92 + 0.1 * sheet); m.rough = 0.34; }
      let side = clamp((fract(x + 0.5) - 0.5) / 0.05, -1.0, 1.0);
      m.normal = normalize(vec3f(side * rib * 0.8 + 0.018 * vnoise2(p * vec2f(3.0, 0.8) + seed), 0.012 * vnoise2(p * 1.3), 1.0));
      m.albedo *= 1.0 - 0.3 * pulse(fract(p.y / 6.0) * 6.0, 0.03, 0.02, fw.y);
    }
    case R_SHINGLE: {
      let g = vec2f(0.11, 0.17); let row = floor(p.y / g.y); let r0 = hash12(vec2f(row, seed)); let x = p.x / g.x + r0 * 7.0;
      let r = hash12(vec2f(floor(x), row)); let see = min(seen(g.x, fw.x), seen(g.y, fw.y)); let fy = fract(p.y / g.y);
      c = grey(c, 0.35) * mix(1.0, 0.62 + 0.76 * r, see);
      let gap = 1.0 - smoothstep(0.0, 0.16, fy + 0.12 * (r - 0.5));
      c *= (1.0 - 0.55 * mix(0.09, gap, see)) * (1.0 - 0.5 * stripes(x, 0.09, fw.x / g.x) * see);
      let moss = smoothstep(0.15, 0.7, patch0 + 0.35 * vnoise2(p * 2.1)) * step(N.z, 0.2);
      m = mat(mix(c, vec3f(0.07, 0.085, 0.03), 0.55 * moss), 0.9);
      m.normal = normalize(vec3f((r - 0.5) * 0.18 * see, -0.09 * see, 1.0));
    }
    default: {
      let g = vnoise2(p * 34.0) * seen(0.05, fw.y);
      m = mat(c * (1.0 + 0.25 * g), 0.93); m.normal = normalize(vec3f(0.2 * g, 0.2 * vnoise2(p * 34.0 + 7.0) * seen(0.05, fw.y), 1.0));
    }
  }
  if (((f.ids >> 16u) & 15u) == T_ROOF && (h.kind & 255u) <= 2u) {
    // photovoltaic panels on some south slopes
    let ok = size.x > 7.0 && size.y > 4.5 && N.z > 0.12 && hash3(h.seed & 0xffffu, 3u, 9u) < 0.055;
    if (ok) {
      let n = floor(vec2f(size.x * 0.55 / 1.05, size.y * 0.62 / 1.7));
      let o = vec2f((size.x - n.x * 1.05) * (0.3 + 0.4 * hash3(h.seed & 0xffffu, 4u, 1u)), size.y * 0.52 - n.y * 0.85);
      let q = (p - o) / vec2f(1.05, 1.7);
      if (all(q > vec2f(0.0)) && all(q < n)) {
        let e = abs(fract(q) - 0.5) * vec2f(1.05, 1.7);
        let rim = max(pulse(e.x, 0.525, 0.025, fw.x), pulse(e.y, 0.85, 0.025, fw.y));
        let grid = max(stripes(q.x * 6.0, 0.05, fw.x / 0.175), stripes(q.y * 10.0, 0.04, fw.y / 0.17));
        var g = mat(mix(vec3f(0.009, 0.012, 0.024), vec3f(0.05, 0.055, 0.07), 0.5 * grid), 0.09); g.shade = SHADE_GLASS;
        return mixMat(g, mat(vec3f(0.2), 0.4), rim);
      }
    }
    if (!has && hash3(h.seed & 0xffffu, 8u, 2u) < 0.45 && size.y > 4.0) {
      // roof window
      let q = p - vec2f(size.x * (0.25 + 0.5 * hash3(h.seed & 0xffffu, 6u, f.ids >> 28u)), size.y * 0.42);
      let a = abs(q);
      if (a.x < 0.52 && a.y < 0.7) {
        let rim = 1.0 - pulse(a.x, 0.0, 0.43, fw.x) * pulse(a.y, 0.0, 0.6, fw.y);
        var g = mat(vec3f(0.02, 0.022, 0.025), 0.05); g.shade = SHADE_GLASS;
        return mixMat(g, mat(vec3f(0.11, 0.1, 0.095), 0.45), rim);
      }
    }
  }
  return m;
}

fn deckMat(f: Face, h: House, p: vec2f, fw: vec2f) -> Mat {
  let finish = (f.ids >> 20u) & 255u;
  let width = cmLo(f.size);
  let c = linearColor(f.color);
  let g = vnoise2(p * 41.0) * seen(0.04, max(fw.x, fw.y));
  if (finish == F_RAIL) {
    // ballast, sleepers and rails
    let x = p.x - 0.5 * width; let gauge = 0.45;
    let stone = vnoise2(p * 19.0) * seen(0.08, max(fw.x, fw.y));
    var m = mat(c * (1.0 + 0.6 * stone), 0.95); m.normal = normalize(vec3f(0.5 * stone, 0.5 * vnoise2(p * 19.0 + 5.0) * seen(0.08, fw.y), 1.0));
    let sl = stripes(p.y / 0.62, 0.36, fw.y / 0.62) * pulse(x, 0.0, 0.8, fw.x);
    m = mixMat(m, mat(vec3f(0.085, 0.07, 0.055) * (1.0 + 0.3 * vnoise2(p * vec2f(3.0, 40.0))), 0.85), sl);
    var r = mat(vec3f(0.55, 0.53, 0.5), 0.3); r.shade = SHADE_METAL;
    return mixMat(m, r, pulse(abs(x), gauge, 0.034, fw.x));
  }
  if (finish == F_ROAD) {
    if (width < 2.7) { return timber(p, fw, 0.19, vec3f(0.17, 0.14, 0.11), f32(h.seed & 255u), 0.9, 0.02); }
    var m = mat(c * (1.0 + 0.22 * g + 0.1 * vnoise2(p * 0.6)), 0.9);
    m.normal = normalize(vec3f(0.12 * g, 0.1 * g, 1.0));
    return m;
  }
  if (finish == F_STEEL) {
    let e = max(stripes(p.x / 0.05, 0.2, fw.x / 0.05), stripes(p.y / 0.2, 0.12, fw.y / 0.2));
    return mat(mix(vec3f(0.05), vec3f(0.42), e), 0.5);
  }
  if (finish == F_DECK) {
    return mat(vec3f(0.27, 0.27, 0.265) * (1.0 + 0.15 * g) * (1.0 - 0.3 * max(stripes(p.x / 2.0, 0.015, fw.x / 2.0), stripes(p.y / 2.0, 0.015, fw.y / 2.0))), 0.8);
  }
  return mat(c * (1.0 + 0.25 * g), 0.93);
}

fn soffitMat(f: Face, h: House, p: vec2f, fw: vec2f) -> Mat {
  if (((f.ids >> 20u) & 255u) == F_CONCRETE) { return mat(vec3f(0.3, 0.29, 0.27), 0.9); }
  let wood = linearColor(h.wood);
  let t = timber(p, fw, 0.13, wood * vec3f(1.6, 1.5, 1.36), f32(h.seed & 511u), 0.12, 0.01);
  var m = t; m.occ = 0.62 * t.occ;
  return m;
}

fn fasciaMat(f: Face, h: House, p: vec2f, fw: vec2f) -> Mat {
  if (((f.ids >> 20u) & 255u) == F_CONCRETE) { return mat(vec3f(0.33, 0.32, 0.3) * (1.0 - 0.25 * smoothstep(0.1, 0.6, vnoise2(vec2f(p.x * 2.0, 0.3)))), 0.9); }
  let wood = linearColor(h.wood);
  let light = (h.seed & 48u) == 48u;
  var m = timber(p, fw, 0.15, select(wood * 0.95, mix(wood, vec3f(0.55, 0.52, 0.46), 0.8), light), f32(h.seed & 255u), 0.7, 0.012);
  // sheet metal edge of the covering
  let top = cmHi(f.size);
  m = mixMat(m, mat(vec3f(0.16, 0.15, 0.14), 0.5), pulse(p.y, top, 0.035, fw.y));
  return m;
}
