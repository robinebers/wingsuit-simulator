// The moving surface of rivers and streams, shared by the layer that paints it and the waves near the camera.
// The including file declares `water` (WaterU) and `spray3` (the 3D noise).

fn noiseAt(p: vec3f, lod: f32) -> vec4f { return textureSampleLevel(spray3, sLinearRepeat, p, lod); }

/** A place on a stream. */
struct Spot {
  ok: bool,
  p: vec3f,          // rel
  s: f32, n: f32,    // metres along and across the stream, n = 0 in the middle
  phase: vec2f,      // distance along the stream in standing waves and in foam tiles
  width: f32, speed: f32, slope: f32,
  above: f32,        // height over the summer water level
  t: vec2f,          // flow direction xz
  river: bool, foot: f32,
}


/** Speed of the surface here in m/s: faster than the mean of the stream, slower at the banks. */
fn flowSpeed(q: Spot) -> f32 {
  let edge = smoothstep(0.0, 0.4, 1.0 - abs(q.n) / (q.width * 0.5 + 0.2));
  return q.speed * 1.75 * sqrt(water.swell) * mix(0.5, 1.0, edge);
}

struct Surf { h: f32, foam: f32, froth: f32 }

/** Share of a noise value's distribution below it, 0..1, from its mean and spread (tools/tests/water/noise_stats.mjs). */
fn rank(x: f32, mean: f32, spread: f32) -> f32 { return 1.0 / (1.0 + exp(-1.7 * (x - mean) / spread)); }
/** Mask that covers the share `amount` of the surface. blur 0..1: the pattern is too fine for the pixel, only its mean is left. */
fn covering(r: f32, amount: f32, soft: f32, blur: f32) -> f32 {
  let k = amount * (1.0 + 2.0 * soft) - soft;
  return mix(smoothstep(1.0 - k - soft, 1.0 - k + soft, r), amount, blur);
}

/**
 * Surface of running water, ds metres downstream and dn metres beside q: height in metres and foam 0..1. Waves of a fast stream stand still in space while the
 * water runs through them; foam and ripples travel with it. Two copies of the travelling pattern fade into each other so
 * that it never stretches however long the water has been running. seen: how white the aerial photo is
 * here, 0..1, 0.5 if unknown.
 */
fn runningWater(q: Spot, ds: f32, dn: f32, seen: f32) -> Surf {
  let v = q.speed * 1.75 * sqrt(water.swell);                                      // the surface is faster than the mean
  // Sizes must match tools/pack/hydro.ts, which integrates the phases.
  let wave = clamp(0.64 * (1.75 * q.speed) * (1.75 * q.speed), 0.4, 7.0);          // length of a standing wave, 2 pi v^2 / g
  let size = clamp(q.width * 0.5, 0.9, 3.4);                                       // one tile of foam
  let n = q.n + dn; let width = q.width; let slope = q.slope; let foot = q.foot;
  let sw = q.phase.x + ds / wave;                                                  // along the stream in waves
  let sf = q.phase.y + ds / size;                                                  // and in foam tiles
  let edge = smoothstep(0.0, 0.4, 1.0 - abs(n) / (width * 0.5 + 0.2));
  // White water: little on calm reaches, everywhere when the bed drops more than a few percent.
  let wild = 1.0 - exp(-slope * sqrt(water.swell) / 0.034);

  // Standing waves: crests lie across the flow, wander a little and boil slowly. The tile holds about six of them.
  let l1 = log2(max(foot * 96.0 / (wave * 6.0), 0.7));
  let bend = 0.10 * vnoise2(vec2f(sw, n / wave) / 2.2);
  let stand = noiseAt(vec3f(sw / 6.0 + bend, n / (wave * 11.0) + 0.07 * sw / 6.0, water.time / 95.0), l1);
  let crest = rank(stand.g, 0.354, 0.21);
  // Boulders under the surface: fixed places that always break.
  let rock = rank(noiseAt(vec3f(sw / 17.0 + 0.37, n / (wave * 13.0), 0.21), l1 - 1.3).a, 0.493, 0.13);

  let period = 1.6;
  let c0 = water.time / period; let c1 = c0 + 0.5;
  let far = flowSpeed(q) * period / size;                                          // tiles travelled in one period
  let l2 = log2(max(foot * 96.0 / size, 0.7));
  let r0 = noiseAt(vec3f((sf - far * (fract(c0) - 0.5)) / 1.9, n / size, floor(c0) * 0.37), l2);
  let r1 = noiseAt(vec3f((sf - far * (fract(c1) - 0.5)) / 1.9 + 0.5, n / size + 0.3, floor(c1) * 0.37 + 0.18), l2);
  let w = abs(2.0 * fract(c0) - 1.0);
  let run = mix(r0, r1, w);
  // Blending two patterns narrows their spread.
  let lace = rank(0.72 * run.a + 0.28 * run.b, 0.494, 0.118 * sqrt(w * w + (1.0 - w) * (1.0 - w)));

  // Chop and froth finer than that, only where a pixel can show it.
  var fine = vec4f(0.0, 0.0, 0.5, 0.5);
  if (l2 < 1.6) {
    let u = vec2f((sf - far * (fract(c0) - 0.5) * 0.9) * 2.1, n / size * 3.7);
    let u1 = vec2f((sf - far * (fract(c1) - 0.5) * 0.9) * 2.1 + 0.4, n / size * 3.7 + 0.7);
    fine = mix(noiseAt(vec3f(u, floor(c0) * 0.61 + water.time * 0.05), l2 + 1.5), noiseAt(vec3f(u1, floor(c1) * 0.61 + 0.3 + water.time * 0.05), l2 + 1.5), w);
  }
  let top = crest * (0.55 + 0.9 * rock * rock);
  // Waves break where the photo shows white water, and rarely elsewhere.
  let amount = clamp(wild * (0.06 + 1.10 * top * top) * mix(0.35, 1.65, seen) + 0.45 * wild * smoothstep(0.5, 1.0, seen) + 0.10 * (1.0 - edge) * wild, 0.0, 1.0);
  var o: Surf;
  o.foam = covering(lace + 0.22 * (fine.a - 0.5) + 0.10 * (fine.b - 0.5), amount, mix(0.30, 0.18, wild), smoothstep(1.2, 3.6, l2));
  o.froth = fine.b * 0.6 + fine.a * 0.4 + 0.25 * (crest - 0.5);
  let tall = min(0.026 * v * v + 0.35 * slope * wave, 0.38) * edge;
  o.h = tall * ((crest - 0.5) * 1.1 + (rock - 0.5) * 0.7) + (0.030 * (run.b - 0.5) + 0.011 * (fine.b - 0.5)) * (0.5 + edge) + 0.05 * o.foam * wild * edge * (0.6 + 0.8 * fine.b);
  return o;
}
