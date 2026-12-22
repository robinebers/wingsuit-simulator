#include "render/buildings/data.wgsl"

// Walls. The window grid comes with the face (tools/geo/vectors/pack_buildings.py uses the same rules to hang flower boxes).

struct Wall {
  L: f32, H: f32, hl: f32, hr: f32, ua: f32, bottom: f32, g0: f32, g1: f32,
  cols: u32, floors: u32, ww: f32, wh: f32, sill: f32, miss: f32,
  balc: u32, seed: u32, over: f32, gable: bool, front: bool, hidden: bool, finish: u32,
  fh: f32, pt: f32, b0: f32, b1: f32,   // storey height, plaster height, extent of the balconies along the wall
}

fn readWall(f: Face, h: House) -> Wall {
  return Wall(cmLo(f.size), cmHi(f.size), cmLo(f.line), cmHi(f.line), cmLo(f.peak), scmHi(f.peak), scmLo(f.ground), scmHi(f.ground),
    byteOf(f.grid, 0u), byteOf(f.grid, 1u), f32(byteOf(f.grid, 2u)) * 0.02, f32(byteOf(f.grid, 3u)) * 0.02, f32(byteOf(f.extra, 1u)) * 0.02, f32(byteOf(f.extra, 2u)) / 255.0,
    byteOf(f.extra, 0u), byteOf(f.extra, 3u), f32(f.color & 255u) * 0.02, ((f.ids >> 16u) & 15u) == T_GABLE, ((f.ids >> 28u) & 1u) == 1u, ((f.ids >> 29u) & 1u) == 1u, (f.ids >> 20u) & 255u,
    cmHi(h.storey), cmLo(h.storey), f32(byteOf(f.color, 1u)) / 255.0 * cmLo(f.size), f32(byteOf(f.color, 2u)) / 255.0 * cmLo(f.size));
}

fn roofline(w: Wall, u: f32) -> f32 {
  if (w.gable) {
    let a = clamp(w.ua, 0.01, w.L - 0.01);
    return select(mix(w.H, w.hr, (u - a) / (w.L - a)), mix(w.hl, w.H, u / a), u < a);
  }
  return mix(w.hl, w.hr, u / w.L);
}

fn windowExists(w: Wall, i: u32, k: u32) -> bool {
  let uc = (f32(i) + 0.5) * w.L / f32(w.cols);
  let sill = f32(k) * w.fh + w.sill;
  if (min(roofline(w, max(uc - w.ww * 0.5 - 0.1, 0.0)), roofline(w, min(uc + w.ww * 0.5 + 0.1, w.L))) < sill + w.wh + 0.45) { return false; }
  if (sill < mix(w.g0, w.g1, uc / w.L) + 0.25 || sill < w.bottom + 0.2) { return false; }
  return hash3(w.seed, i, k) >= w.miss;
}

fn hasShutters(h: House) -> bool { return (h.shutter >> 24u) > 100u; }

/** The bare wall without openings. */
fn wallSurface(w: Wall, h: House, p: vec2f, fw: vec2f, top: f32, hag: f32) -> Mat {
  let seed = f32(h.seed & 1023u);
  let wood = linearColor(h.wood);
  let plaster = linearColor(h.plaster);
  let rock = vec3f(0.21, 0.2, 0.185);
  // Rain and sun reach the wall below the shelter of the eaves.
  let open = smoothstep(0.0, 1.0, (top - p.y) / (1.5 * w.over + 0.7));
  let age = 0.25 + 0.75 * open;
  let burnt = wood * mix(1.35, 0.8, open) * mix(vec3f(1.07, 1.0, 0.93), vec3f(1.0), open);
  let upper = p.y > w.pt;
  var m: Mat;
  switch (w.finish) {
    case F_CHALET, F_TIMBER: {
      if (!upper) {
        if (w.finish == F_TIMBER) { m = stoneMat(p, fw, seed, rock); } else { m = plasterMat(p, fw, plaster, seed); }
      } else if (w.gable && p.y > max(w.hl, w.hr) + 0.1) {
        let t = timber(p.yx, fw.yx, 0.17, burnt, seed + 3.0, age, 0.014);
        m = t; m.normal = t.normal.yxz;
      } else {
        m = timber(p, fw, 0.185, burnt, seed, age, 0.016);
        // crossed log ends at the corners
        let e = min(p.x, w.L - p.x);
        if (w.finish == F_TIMBER || (h.seed & 4096u) != 0u) {
          let on = pulse(e, 0.09, 0.09, fw.x) * seen(0.18, fw.y);
          let alt = f32((u32(max(p.y, 0.0) / 0.185) + (w.seed & 1u)) & 1u);
          m.albedo *= mix(1.0, mix(0.35, 1.5, alt), on);
          m.normal = mix(m.normal, vec3f(0.0, 0.0, 1.0), on * alt);
        }
      }
      if (upper && w.finish == F_CHALET && (h.seed & 256u) != 0u) {
        // carved frieze at every floor
        let fv = p.y / w.fh; let k = floor(fv + 0.5);
        let band = pulse(p.y, k * w.fh, 0.11, fw.y) * step(0.5, k);
        let teeth = stripes(p.x / 0.16, 0.5, fw.x / 0.16);
        let line = pulse(p.y, k * w.fh - 0.045, 0.045, fw.y);
        m.albedo = mix(m.albedo, burnt * mix(1.75, 0.75, teeth * line), band * 0.85);
      }
    }
    case F_BOARDS, F_PLASTER_WOOD, F_BARN: {
      if (!upper) {
        if (w.finish == F_BARN) { m = stoneMat(p, fw, seed, rock * 0.95); } else { m = plasterMat(p, fw, plaster, seed); }
      } else if (w.finish == F_BARN && (h.seed & 3u) == 0u) {
        m = timber(p, fw, 0.21, wood * mix(1.1, 0.8, open), seed, 0.5 + 0.5 * open, 0.026);
      } else {
        let gap = select(0.012, 0.022, w.finish == F_BARN);
        let t = timber(p.yx, fw.yx, 0.165, select(burnt, wood * mix(1.15, 0.85, open), w.finish == F_BARN), seed, age, gap);
        m = t; m.normal = t.normal.yxz;
      }
    }
    case F_STONE: { m = stoneMat(p, fw, seed, vec3f(0.24, 0.22, 0.2)); }
    case F_SHINGLE: {
      if (!upper) { m = stoneMat(p, fw, seed, rock); } else {
        let row = floor(p.y / 0.13); let r = hash12(vec2f(row, seed)); let x = p.x / 0.085 + r * 3.0;
        let see = seen(0.13, fw.y);
        let c = hash12(vec2f(floor(x), row)); let fy = fract(p.y / 0.13);
        m = mat(grey(wood, 0.45) * mix(1.0, 0.7 + 0.6 * c, see) * mix(0.9, 1.0 - 0.55 * smoothstep(0.78, 1.0, fy), see), 0.88);
        m.albedo *= 1.0 - 0.5 * stripes(x, 0.1, fw.x / 0.085) * see;
        m.normal = normalize(vec3f((c - 0.5) * 0.1 * see, -0.16 * see, 1.0));
      }
    }
    case F_SHEET: {
      let x = p.x / 0.2; let s = sin(x * 6.2832) * seen(0.12, fw.x);
      m = mat(plaster * 0.62 * (0.95 + 0.06 * vnoise2(p * vec2f(0.7, 0.2) + seed)), 0.45);
      m.normal = normalize(vec3f(0.55 * s, 0.0, 1.0)); m.occ = 0.9 + 0.1 * s;
      m.albedo *= 1.0 - 0.12 * smoothstep(0.35, 0.6, vnoise2(vec2f(p.x * 3.0, p.y * 0.25)));
    }
    case F_GARAGE, F_CONCRETE: {
      m = plasterMat(p, fw, mix(plaster, vec3f(0.42, 0.41, 0.39), select(0.35, 0.85, w.finish == F_CONCRETE)), seed);
      let run = smoothstep(0.2, 0.75, vnoise2(vec2f(p.x * 2.3 + seed, p.y * 0.18)));
      m.albedo *= 1.0 - select(0.1, 0.24, w.finish == F_CONCRETE) * run;
    }
    case F_MODERN: {
      let slat = stripes(p.x / 0.12, 0.62, fw.x / 0.12);
      let c = hash11(floor(p.x / 0.12) + seed);
      m = mat(mix(vec3f(0.02), wood * mix(1.0, 0.8 + 0.4 * c, seen(0.12, fw.x)), slat), 0.7);
      m.occ = 0.55 + 0.45 * slat;
    }
    case F_STEEL, F_DECK, F_DOME: {
      m = mat(vec3f(0.42, 0.43, 0.44), 0.45);
      m.albedo *= 0.94 + 0.08 * vnoise2(p * 0.8);
      m.albedo *= 1.0 - 0.35 * stripes(p.x / 1.2, 0.02, fw.x / 1.2);
    }
    default: { m = plasterMat(p, fw, plaster, seed); }
  }
  if (w.finish == F_CHALET || w.finish == F_BOARDS || w.finish == F_PLASTER_WOOD) {
    // sill beam where the timber starts, with a shadow gap under it
    let beam = pulse(p.y, w.pt + 0.09, 0.1, fw.y);
    m.albedo = mix(m.albedo, burnt * 0.9, beam);
    m.albedo *= 1.0 - 0.45 * pulse(p.y, w.pt - 0.05, 0.04, fw.y);
  }
  if (w.finish != F_STEEL && w.finish != F_DOME && w.finish != F_MODERN && w.finish != F_DECK) {
    // splash water, moss and dust above the ground
    let n = 0.5 + 0.5 * vnoise2(vec2f(p.x * 1.7 + seed, p.y * 3.0));
    let wet = 1.0 - smoothstep(0.0, 0.28 + 0.4 * n, hag);
    m.albedo = mix(m.albedo, m.albedo * vec3f(0.5, 0.49, 0.42), 0.75 * wet);
    let streak = smoothstep(0.25, 0.8, vnoise2(vec2f(p.x * 5.0 + seed, p.y * 0.35))) * open;
    m.albedo *= 1.0 - 0.1 * streak;
  }
  return m;
}

struct Opening {
  uv: vec2f,        // position relative to the centre of the opening
  half: vec2f,
  id: vec2u,
  kind: u32,        // 0 none, 1 window, 2 balcony door, 3 door, 4 garage, 5 arched, 6 curtain wall
}

fn findOpening(w: Wall, h: House, p: vec2f) -> Opening {
  var o = Opening(vec2f(0.0), vec2f(0.0), vec2u(0u), 0u);
  if (w.cols == 0u || w.hidden || p.y < w.bottom) { return o; }
  let cw = w.L / f32(w.cols);
  let i = u32(clamp(floor(p.x / cw), 0.0, f32(w.cols) - 1.0));
  let uc = (f32(i) + 0.5) * cw;
  let ground = mix(w.g0, w.g1, uc / w.L);
  let cat = h.kind & 255u;
  // doors stand on the terrain, wherever that is on this wall
  let kd = u32(max(floor((ground + 0.35) / w.fh), 0.0));
  let doorCol = (w.seed * 7u + 3u) % w.cols;
  let level = abs(w.g0 - w.g1) * cw / w.L < 0.7;
  if (level && w.L > 3.0 && w.bottom < ground && roofline(w, uc) > ground + 2.7) {
    if (w.finish == F_GARAGE || (cat == 1u && w.L > 5.0)) {
      let gw = min(cw * 0.5 - 0.25, select(1.3, 1.5, cat == 1u));
      if (gw > 0.8 && (i == doorCol || (w.finish == F_GARAGE && hash3(w.seed, i, 99u) < 0.45)) && p.y < ground + 2.5) {
        return Opening(p - vec2f(uc, ground + 1.1), vec2f(gw, 1.12), vec2u(i, 0u), 4u);
      }
    } else if (i == doorCol && cat != 9u && p.y < ground + 2.3 && (w.front || hash3(w.seed, 5u, 77u) < 0.55)) {
      return Opening(p - vec2f(uc, ground + 1.05), vec2f(0.52, 1.05), vec2u(i, 0u), 3u);
    }
  }
  let k = u32(max(floor(p.y / w.fh), 0.0));
  if (k >= w.floors) { return o; }
  if (k == kd && i == doorCol && level && w.front) { return o; }
  if (!windowExists(w, i, k)) { return o; }
  var half = vec2f(w.ww, w.wh) * 0.5;
  var vc = f32(k) * w.fh + w.sill + half.y;
  o.kind = select(1u, 5u, w.finish == F_CHURCH);
  if (k < 8u && ((w.balc >> k) & 1u) == 1u && uc - half.x > w.b0 && uc + half.x < w.b1 && hash3(w.seed, i, k + 31u) < 0.6) {
    half = vec2f(half.x * 1.15, 1.04); vc = f32(k) * w.fh + 0.05 + half.y; o.kind = 2u;
  }
  o.uv = p - vec2f(uc, vc); o.half = half; o.id = vec2u(i, k);
  return o;
}

/** How many lamps are on: dusk, or a dark storm at any hour. */
fn lampLight() -> f32 {
  return max(1.0 - smoothstep(0.02, 0.13, frame.sunDir.y), 0.7 * smoothstep(0.55, 0.9, frame.weather.storm));
}

/** Casement seen through its reveal. `V` points to the camera in the wall frame. */
fn casement(o: Opening, h: House, w: Wall, V: vec3f, S: vec3f, fw: vec2f, wallAlbedo: vec3f, near: f32) -> Mat {
  let depth = 0.13;
  let slope = V.xy / max(V.z, 0.12);
  let q = o.uv - slope * depth * near;
  let trim = linearColor(h.trim);
  if (abs(q.x) > o.half.x || (q.y) > o.half.y || q.y < -o.half.y) {
    // the reveal: which side did the ray hit first?
    let d = (abs(q) - o.half) / max(abs(slope), vec2f(1e-3));
    var m = mat(wallAlbedo * 0.8, 0.85);
    if (d.x > d.y) { m.normal = vec3f(-sign(q.x), 0.0, 0.25); } else { m.normal = vec3f(0.0, -sign(q.y), 0.25); }
    m.occ = 0.55;
    return m;
  }
  let r = hash3(w.seed + 11u, o.id.x, o.id.y);
  let a = abs(q);
  let frame = 0.055;
  let cat = h.kind & 255u;
  // leaves of the casement and glazing bars
  let mull = pulse(q.x, 0.0, 0.045, fw.x) * step(0.35, o.half.x);
  var bars = 0.0;
  if (cat != 2u || (h.seed & 8u) != 0u) {
    let leaf = o.half.x - frame;
    let panes = select(3.0, 4.0, o.kind == 2u);
    bars = stripes((q.y + o.half.y) / (2.0 * o.half.y) * panes + 0.02, 0.04 * panes * 0.42, fw.y / (2.0 * o.half.y) * panes) * 0.9;
    if (o.half.x > 0.62) { bars = max(bars, pulse(a.x, leaf * 0.5, 0.013, fw.x)); }
  }
  let rim = 1.0 - pulse(a.x, 0.0, o.half.x - frame, fw.x) * pulse(a.y, 0.0, o.half.y - frame, fw.y);
  let wood = max(max(rim, mull), bars);
  // behind the glass: curtains with folds, else a dark room
  let c = o.uv - slope * (depth + 0.12) * near;
  let room = mix(vec3f(0.018, 0.016, 0.014), vec3f(0.05, 0.043, 0.035), saturate1(0.5 - c.y / o.half.y * 0.5) * r);
  var inside = room;
  if (r > 0.3) {
    let open = 0.35 + 0.5 * fract(r * 17.0);
    let side = smoothstep(open - 0.05, open + 0.05, abs(c.x) / o.half.x);
    let half = step(0.72, fract(r * 5.3)) * smoothstep(0.02, -0.02, c.y - 0.05);
    let fold = 0.82 + 0.18 * sin(c.x * 75.0 + 4.0 * r) * seen(0.08, fw.x);
    inside = mix(room, vec3f(0.42, 0.4, 0.36) * fold, max(side, half * 0.8) * 0.8);
  }
  var glass = mat(inside * 0.75, 0.05);
  glass.shade = SHADE_GLASS;
  // old panes are never flat
  glass.normal = normalize(vec3f((r - 0.5) * 0.035 + 0.012 * sin(q.x * 9.0 + r * 40.0) * near, (fract(r * 7.0) - 0.5) * 0.03, 1.0));
  var fr = mat(trim * 0.9, 0.55);
  fr.normal = normalize(vec3f(0.0, 0.0, 1.0));
  let lamp = lampLight();
  if (lamp > 0.02 && fract(r * 11.0) < 0.55 * lamp) {
    // a lit room: brighter towards the lamp near the ceiling, curtains glow
    let glow = 0.45 + 0.55 * smoothstep(-1.0, 1.0, c.y / o.half.y);
    glass.albedo = (vec3f(0.95, 0.56, 0.24) * glow + inside * 0.5) * mix(0.75, 1.0, fract(r * 23.0));
    glass.shade = SHADE_EMISSIVE; glass.rough = 0.15; glass.custom = 0.035;
  }
  var m = mixMat(glass, fr, wood);
  // shadow of the reveal on glass and frame while the sun is on this wall
  if (S.z > 0.05) {
    let s = q + S.xy / S.z * depth;
    let lit = pulse(s.x, 0.0, o.half.x, 0.03 + fw.x) * pulse(s.y, 0.0, o.half.y, 0.03 + fw.y);
    m.albedo *= mix(0.4, 1.0, lit);
  }
  let corner = min(o.half.x - a.x, o.half.y - a.y);
  m.occ = 0.55 + 0.45 * smoothstep(0.0, 0.16, corner);
  return m;
}

fn boardDoor(o: Opening, h: House, w: Wall, fw: vec2f, garage: bool) -> Mat {
  let wood = linearColor(h.wood);
  let r = hash3(w.seed + 3u, o.id.x, 4u);
  if (garage) {
    let cat = h.kind & 255u;
    if (cat == 1u) {
      // barn gate: two leaves of vertical boards with cross braces
      let t = timber(o.uv.yx, fw.yx, 0.19, wood * 1.15, f32(w.seed), 0.7, 0.02);
      var m = t; m.normal = t.normal.yxz;
      let x = abs(o.uv.x) - o.half.x * 0.5; let brace = max(pulse(abs(o.uv.y), o.half.y * 0.72, 0.07, fw.y), pulse(x * 1.35, o.uv.y * 0.62 * sign(1.0), 0.06, fw.x));
      m.albedo = mix(m.albedo, wood * 1.35, brace * 0.8);
      m.albedo *= 1.0 - 0.7 * pulse(o.uv.x, 0.0, 0.015, fw.x);
      return m;
    }
    let tone = mix(vec3f(0.62, 0.61, 0.58), wood * 1.4, step(0.55, r));
    var m = mat(tone, 0.5);
    let y = (o.uv.y + o.half.y) / 0.45;
    m.albedo *= 1.0 - 0.4 * stripes(y, 0.05, fw.y / 0.45);
    m.normal = normalize(vec3f(0.0, (fract(y) - 0.5) * 0.12 * seen(0.4, fw.y), 1.0));
    return m;
  }
  let c = mix(linearColor(h.shutter), wood * 1.5, step(0.4, r));
  var m = mat(c, 0.5);
  let a = abs(o.uv);
  let panel = pulse(a.x, 0.0, 0.33, fw.x) * max(pulse(o.uv.y, -0.55, 0.32, fw.y), pulse(o.uv.y, 0.4, 0.42, fw.y));
  let edge = pulse(a.x, 0.33, 0.02, fw.x);
  m.albedo *= mix(1.0, 0.8, panel) * (1.0 - 0.3 * edge);
  if (r > 0.35 && o.uv.y > 0.02 && o.uv.y < 0.78 && a.x < 0.29) { m = mat(vec3f(0.03), 0.06); m.shade = SHADE_GLASS; }
  let knob = smoothstep(0.035, 0.02, length(o.uv - vec2f(0.42, -0.02)));
  m = mixMat(m, mat(vec3f(0.5, 0.45, 0.35), 0.3), knob);
  return m;
}

/** `p` metres along the wall and above the ground, `V` to the camera and `S` to the sun in the wall frame. */
fn facade(w: Wall, h: House, p: vec2f, V: vec3f, S: vec3f, fw0: vec2f, dist: f32) -> Mat {
  let fw = min(fw0, vec2f(4.0));
  let top = roofline(w, clamp(p.x, 0.0, w.L));
  let hag = p.y - mix(w.g0, w.g1, p.x / w.L);
  let near = saturate1(2.2 - dist / 70.0);
  let cat = h.kind & 255u;

  if (w.finish == F_GLASS || (w.finish == F_MODERN && p.y < w.fh && w.L > 6.0)) {
    // curtain wall
    let mx = stripes(p.x / 1.45 + 0.02, 0.05, fw.x / 1.45); let my = max(stripes(p.y / w.fh + 0.02, 0.045, fw.y / w.fh), stripes(p.y / w.fh - 0.24, 0.02, fw.y / w.fh));
    let spandrel = stripes(p.y / w.fh, 0.24, fw.y / w.fh);
    let id = vec2u(u32(max(p.x / 1.45, 0.0)), u32(max(p.y / w.fh, 0.0)));
    let r = hash3(w.seed, id.x, id.y);
    var g = mat(mix(vec3f(0.02, 0.025, 0.03), vec3f(0.09, 0.085, 0.075), r * r), 0.04);
    g.shade = SHADE_GLASS; g.normal = normalize(vec3f((r - 0.5) * 0.02, (fract(r * 9.0) - 0.5) * 0.02, 1.0));
    var m = mixMat(g, mat(vec3f(0.33, 0.34, 0.35), 0.4), max(max(mx, my), spandrel));
    m.occ = 0.6 + 0.4 * smoothstep(0.0, 1.0, top - p.y);
    return m;
  }

  if (w.finish == F_PARKING) {
    // open parking decks: concrete parapets, dark storeys behind, columns
    let y = p.y / w.fh; let parapet = 1.0 - stripes(y - 0.4, 0.52, fw.y / w.fh);
    let column = stripes(p.x / 5.2 + 0.04, 0.08, fw.x / 5.2);
    let deep = p - V.xy / max(V.z, 0.2) * 1.6 * near;
    let car = smoothstep(0.35, 0.5, fract(deep.x / 2.5)) * step(hash3(w.seed, u32(max(deep.x / 2.5, 0.0)), u32(max(y, 0.0))), 0.6) * smoothstep(0.75, 0.6, fract(deep.y / w.fh));
    var open = mat(vec3f(0.02, 0.021, 0.023) + vec3f(0.05, 0.052, 0.056) * car, 0.6); open.occ = 0.3;
    var solid = plasterMat(p, fw, vec3f(0.33, 0.32, 0.3), f32(h.seed & 255u));
    solid.albedo *= 1.0 - 0.3 * smoothstep(0.2, 0.75, vnoise2(vec2f(p.x * 2.3, p.y * 0.3)));
    var m = mixMat(open, solid, max(parapet, column));
    m.occ *= mix(0.6, 1.0, smoothstep(-0.1, 0.9, hag));
    return m;
  }

  var m = wallSurface(w, h, p, fw, top, hag);
  let o = findOpening(w, h, p);
  if (o.kind != 0u) {
    // far away single windows melt into an average, otherwise a row of them shimmers
    let far = smoothstep(0.35, 1.1, max(fw.x, fw.y));
    let a = abs(o.uv);
    var cover = pulse(a.x, 0.0, o.half.x, fw.x) * pulse(a.y, 0.0, o.half.y, fw.y);
    if (o.kind == 5u) {
      let y = o.uv.y - (o.half.y - o.half.x);
      if (y > 0.0) { cover = saturate1((o.half.x - length(vec2f(o.uv.x, y))) / max(fw.x, 1e-3) + 0.5); }
    }
    let plasterWall = p.y < w.pt;
    let wood = linearColor(h.wood);
    if (o.kind == 1u || o.kind == 2u) {
      // painted or wooden casing
      let g = max(a.x - o.half.x, a.y - o.half.y);
      let casing = pulse(g, 0.045, 0.045, max(fw.x, fw.y));
      let tone = select(wood * 1.45, mix(linearColor(h.plaster) * 1.08, vec3f(0.36, 0.34, 0.31), f32((h.seed >> 5u) & 1u)), plasterWall);
      m.albedo = mix(m.albedo, tone, casing * 0.85);
      // sill board and the shadow under it
      let sy = o.uv.y + o.half.y;
      m.albedo = mix(m.albedo, linearColor(h.trim) * 0.8, pulse(sy, -0.035, 0.03, fw.y) * pulse(a.x, 0.0, o.half.x + 0.07, fw.x) * 0.9);
      m.albedo *= 1.0 - 0.35 * smoothstep(-0.3, -0.07, sy) * step(sy, -0.065) * pulse(a.x, 0.0, o.half.x + 0.05, fw.x);
      if (hasShutters(h) && o.kind == 1u) {
        let room = w.L / f32(w.cols) * 0.5 - o.half.x - 0.05;
        let sw = min(o.half.x * 0.98, room) * 0.5;
        let closed = hash3(w.seed + 5u, o.id.x, o.id.y) > 0.9;
        var s = vec2f(a.x - o.half.x - 0.05 - sw, o.uv.y);
        if (closed) { s.x = a.x - o.half.x * 0.5; }
        let hw = select(sw, o.half.x * 0.5, closed);
        if (hw > 0.14) {
          let on = pulse(s.x, 0.0, hw, fw.x) * pulse(s.y, 0.0, o.half.y + 0.03, fw.y);
          let slat = fract((s.y + 9.0) / 0.052);
          let inner = pulse(s.x, 0.0, hw - 0.055, fw.x) * (1.0 - pulse(s.y, 0.0, 0.04, fw.y)) * pulse(s.y, 0.0, o.half.y - 0.04, fw.y);
          let see = seen(0.05, fw.y);
          var c = linearColor(h.shutter) * (0.85 + 0.3 * hash3(w.seed + 9u, o.id.x, o.id.y));
          if (cat == 6u) { c = mix(c, vec3f(0.75), stripes((s.x + s.y) / 0.5, 0.5, fw.x / 0.5)); }
          var sm = mat(c * mix(1.0, mix(0.86, mix(0.45, 1.15, slat), see), inner), 0.55);
          sm.normal = normalize(vec3f(0.0, 0.5 * inner * see, 1.0));
          let drop = pulse(s.x, 0.0, hw + 0.05, 0.05) * pulse(s.y + 0.05, 0.0, o.half.y + 0.04, 0.05);
          m.albedo *= 1.0 - 0.4 * drop * (1.0 - on);
          m = mixMat(m, sm, on);
          if (closed) { cover = 0.0; }
        }
      }
    }
    if (cover > 0.0) {
      var win: Mat;
      if (o.kind == 3u || o.kind == 4u) { win = boardDoor(o, h, w, fw, o.kind == 4u); }
      else { win = casement(o, h, w, V, S, fw, m.albedo, near); }
      if (far > 0.0 && win.shade != SHADE_EMISSIVE) { win.albedo = mix(win.albedo, vec3f(0.1), far * 0.6); win.rough = mix(win.rough, 0.35, far); }
      m = mixMat(m, win, cover);
    }
  }
  if (cat == 5u && w.H > 13.0 && w.L < 8.5 && w.L > 2.5) {
    // clock on the church tower
    let c = p - vec2f(w.L * 0.5, w.H - 2.1); let r = length(c); let R = min(w.L * 0.27, 1.05);
    if (r < R + 0.1) {
      let ang = atan2(c.x, c.y) / 6.2832; let tick = pulse(fract(ang * 12.0 + 0.5), 0.5, 0.06, fw.x / max(r, 0.1) * 2.0) * step(R * 0.74, r) * step(r, R * 0.92);
      let hand = max(pulse(c.x * 0.8 + c.y * 0.6, 0.0, 0.035, fw.x) * step(0.0, c.y * 0.8 - c.x * 0.6) * step(r, R * 0.8), pulse(c.x * 0.2 - c.y * 0.98, 0.0, 0.045, fw.x) * step(0.0, -c.x * 0.98 - c.y * 0.2) * step(r, R * 0.55));
      let gold = max(max(tick, hand), pulse(r, R, 0.05, fw.x));
      var d = mat(mix(vec3f(0.02, 0.025, 0.04), vec3f(0.75, 0.55, 0.22), gold), 0.4);
      m = mixMat(m, d, saturate1((R + 0.05 - r) / max(fw.x, 1e-3) + 0.5));
    }
  }
  // soft contact shade below the eaves and at the ground
  let shelter = smoothstep(0.0, 1.5 * w.over + 0.35, top - p.y);
  m.occ *= mix(0.42, 1.0, shelter) * mix(0.6, 1.0, smoothstep(-0.1, 0.9, hag));
  if (w.hidden) { m.occ *= 0.4; }
  return m;
}
