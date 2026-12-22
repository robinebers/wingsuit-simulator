// Fills cells of the turf clipmap (layout in common.wgsl). One dispatch covers a rectangle of cells.
#include "render/ground/classify.wgsl"

struct Job { origin: vec2i, size: vec2u, layer: u32, cell: f32, _pad: vec2f, exits: array<vec4f, 4> } // exits: abs x, z, 1 when used
@group(1) @binding(0) var<uniform> job: Job;
@group(1) @binding(1) var outHeight: texture_storage_2d_array<r32float, write>;
@group(1) @binding(2) var outColor: texture_storage_2d_array<rgba8unorm, write>;
@group(1) @binding(3) var outShape: texture_storage_2d_array<rgba8unorm, write>;
@group(1) @binding(4) var outMood: texture_storage_2d_array<rgba8unorm, write>;
@group(1) @binding(5) var outWoody: texture_storage_2d_array<rgba8unorm, write>;
@group(1) @binding(6) var outStone: texture_storage_2d_array<rgba8unorm, write>;

/** Looks uphill for a cliff that drops stones here. x: metres to its foot (999 when there is none), y: its height. */
fn cliffAbove(p: vec2f, h: f32) -> vec2f {
  let n = groundNormal(p, 16.0);
  let l = length(n.xz);
  if (l < 0.05) { return vec2f(999.0, 0.0); }
  let up = -n.xz / l;
  var last = h; var foot = 999.0; var tall = 0.0; var d = 0.0;
  for (var i = 0; i < 12; i++) {
    let step = 5.0 + f32(i) * 4.0;
    d += step;
    let y = groundHeightLod(p + up * d, 4.0);
    let steep = (y - last) / step;
    if (steep > 1.35) { if (foot > 900.0) { foot = d - step; } tall += y - last; } else if (foot < 900.0) { break; }
    last = y;
  }
  return vec2f(foot, tall);
}

fn bump(x: f32, a: f32, b: f32, c: f32, d: f32) -> f32 { return smoothstep(a, b, x) * (1.0 - smoothstep(c, d, x)); }

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= job.size)) { return; }
  let q = job.origin + vec2i(id.xy);
  let p = (vec2f(q) + 0.5) * job.cell;
  let at = vec2u(q & vec2i(255));

  let h = surfaceHeight(p);
  let n = surfaceNormal(p);
  let c = groundColor(p, max(job.cell, 0.7));
  let wide = groundColor(p, 14.0);
  let green = greenness(c);

  // Borders wander a little, nature draws no straight lines.
  let warp = vec2f(vnoise2(p * 0.83), vnoise2(p * 0.83 + 37.7)) * 0.7;
  let w = classMix(p + warp);
  let hard = w[PAVED] + w[BUILDING] + w[WATER];
  let n1 = vnoise2(p * 0.55 + 11.3);
  let n2 = vnoise2(p * 0.11 + 5.1);
  let n3 = vnoise2(p * 0.021);

  // How much of the ground carries grass.
  var cover = w[GRASS] * mix(0.62, 1.0, green) + w[FOREST] * (0.18 + 0.22 * green)
    + (w[ROCK] * 0.75 + w[SCREE] * 0.65 + w[RIVER] * 0.4 + w[DIRT] * 0.55) * green * green;
  cover = smoothstep(0.16, 0.66, cover + 0.16 * n1 * (1.0 - w[GRASS] * green));
  cover *= smoothstep(0.42, 0.62, n.y) * (1.0 - smoothstep(0.12, 0.42, hard)) * (1.0 - w[SNOW] - w[ICE]) * (1.0 - smoothstep(2450.0, 2850.0, h));

  // Mown on the flat valley floor, wild towards borders, slopes and height.
  var border = 0.0;
  if (h < 1300.0) { border = 1.0 - ring(p, 4.0, GRASS, GRASS); }
  let mown = (1.0 - smoothstep(1050.0, 1250.0, h)) * smoothstep(0.90, 0.965, n.y) * (1.0 - smoothstep(0.1, 0.45, border + 0.12 * n1));
  let alpine = smoothstep(1300.0, 2300.0, h);
  var tall = mix(0.30, 0.10, alpine) * (1.0 + 0.45 * n2 + 0.25 * n1);
  tall = mix(tall, 0.105 + 0.028 * n3 + 0.012 * n2, mown);
  tall *= mix(0.6, 1.0, green) * mix(1.0, 0.7, w[FOREST]);
  let wild = saturate1(1.0 - mown);

  let dry = smoothstep(0.78, 1.12, c.r / max(c.g, 1e-3));
  var water = 0.0;
  if (cover > 0.02) { water = ring(p, 9.0, WATER, RIVER); }
  let hollow = groundHeightLod(p, 40.0) - h;
  let wet = saturate1(water * 1.6 + smoothstep(0.5, 1.8, hollow) * smoothstep(0.93, 0.985, n.y) * smoothstep(1300.0, 1700.0, h));
  let flowers = cover * mix(0.16, 0.85, wild) * (1.0 - smoothstep(2250.0, 2650.0, h)) * (1.0 - 0.8 * w[FOREST]) * mix(1.0, 0.55, dry);

  // Dwarf shrubs around the tree line, ferns and dead wood where the forest begins.
  let slope = 1.0 - n.y;
  let line = bump(h, 1400.0, 1600.0, 2150.0, 2380.0);
  let heath = smoothstep(-0.05, 0.45, vnoise2(p / 23.0 + 3.3) + 0.6 * vnoise2(p / 7.0)) * smoothstep(0.03, 0.10, slope) * (1.0 - smoothstep(0.36, 0.5, slope));
  let darker = smoothstep(1.15, 0.65, luma(c) / max(luma(wide), 1e-3));
  let soil = saturate1(w[GRASS] * green + 0.6 * w[FOREST] + 0.35 * (w[SCREE] + w[ROCK]) * green);
  let shady = 0.6 + 0.5 * smoothstep(0.1, -0.35, n.z); // north faces
  let shrub = line * soil * heath * mix(0.35, 1.0, darker) * (1.0 - hard);
  var edge = w[FOREST];
  if (h < 1950.0 && w[FOREST] < 0.99) { edge = max(edge, ring(p, 5.0, FOREST, FOREST)); }
  let woods = edge * (1.0 - smoothstep(1750.0, 1950.0, h)) * (1.0 - hard);
  let ferny = woods * smoothstep(-0.1, 0.4, vnoise2(p / 9.0 + 21.0)) * smoothstep(0.55, 0.75, n.y);
  let woody = vec4f(shrub * shady * smoothstep(-0.25, 0.3, vnoise2(p / 15.0 + 8.0)), shrub * smoothstep(0.35, -0.2, vnoise2(p / 15.0 + 8.0)), ferny * 0.8, select(woods * 0.35, w[SNOW], h > 2200.0));

  // Loose rock. Talus is sorted by size: what falls far is big, so fine rubble lies at the foot of the cliff and blocks at the toe.
  let cliff = cliffAbove(p, h);
  let talus = smoothstep(4.0, 14.0, cliff.y) * (1.0 - smoothstep(110.0, 240.0, cliff.x)) * bump(slope, 0.02, 0.08, 0.36, 0.48);
  let run = saturate1(cliff.x / clamp(cliff.y * 1.6, 30.0, 170.0));
  let bare = 1.0 - green * 0.85;
  let ledge = w[ROCK] * smoothstep(0.62, 0.80, n.y);          // rock flat enough to hold debris
  let summit = smoothstep(2500.0, 3000.0, h);
  let streaks = 0.5 + 0.5 * vnoise2(vec2f(dot(p, normalize(n.xz + 1e-4).yx * vec2f(1.0, -1.0)) / 2.6, dot(p, normalize(n.xz + 1e-4)) / 19.0)); // rills run downhill
  var stones = w[SCREE] * bare * (0.55 + 0.45 * streaks) + w[RIVER] * bare * 0.85 + ledge * bare * mix(0.30, 0.42, summit) + w[ICE] * 0.10;
  stones += (w[GRASS] * 0.05 + w[FOREST] * 0.07) * talus * (0.4 + run) + w[SNOW] * 0.05 * summit;
  stones += (w[GRASS] + w[FOREST]) * 0.006 * smoothstep(0.35, 0.75, vnoise2(p / 31.0 + 71.0)); // erratics
  stones += w[SNOW] * 0.16 * smoothstep(0.1, 0.6, ring(p, 4.0, ROCK, SCREE));                // broken rock along snow edges
  stones *= (1.0 - smoothstep(0.02, 0.3, hard)) * smoothstep(0.52, 0.68, n.y);
  var typical = mix(0.30, 0.42, 0.5 + 0.5 * n2);                                             // 12 to 28 cm
  typical = mix(typical, mix(0.12, 0.66, run * run), talus * saturate1(w[SCREE] + 0.5));      // 7 cm to 85 cm down the slope
  typical = mix(typical, 0.34 + 0.12 * n1, w[RIVER]);
  typical = mix(typical, 0.62, (w[GRASS] + w[FOREST]) * (1.0 - talus));
  typical = mix(typical, 0.24, max(w[SNOW], ledge) * summit);
  // Around an exit: broken rock and snow blocks at the edge of the platform, room for two feet in the middle.
  var stage = 0.0; var clear = 0.0;
  for (var i = 0; i < 4; i++) {
    if (job.exits[i].z < 0.5) { continue; }
    let away = distance(p, job.exits[i].xy) + 0.8 * n1;
    stage = max(stage, smoothstep(1.5, 3.2, away) * (1.0 - smoothstep(9.0, 16.0, away)));
    clear = max(clear, 1.0 - smoothstep(1.0, 1.9, away));
  }
  let lumps = smoothstep(-0.15, 0.55, vnoise2(p / 2.3 + 9.0));
  stones = max(stones * (1.0 - clear), stage * (0.10 + 0.55 * lumps) * smoothstep(0.45, 0.62, n.y));
  typical = mix(typical, 0.26 + 0.16 * lumps, stage);
  let rounded = saturate1(w[RIVER] + 0.35 * w[ICE] + 0.4 * w[GRASS] * (1.0 - talus));
  let chunks = max(stage * w[SNOW] * (0.25 + 0.5 * lumps), w[SNOW] * (0.10 + 0.9 * smoothstep(0.06, 0.2, slope) * smoothstep(0.2, 0.7, vnoise2(p / 6.0 + 40.0))) * (1.0 - smoothstep(0.36, 0.5, slope))) * (1.0 - clear);

  textureStore(outWoody, at, job.layer, woody);
  textureStore(outStone, at, job.layer, vec4f(saturate1(stones), typical, rounded, chunks));
  textureStore(outHeight, at, job.layer, vec4f(h, 0.0, 0.0, 0.0));
  textureStore(outColor, at, job.layer, vec4f(sqrt(clamp(mix(c, wide * (luma(c) / max(luma(wide), 1e-3)), 0.35), vec3f(0.0), vec3f(1.0))), cover));
  textureStore(outShape, at, job.layer, vec4f(n.xz * 0.5 + 0.5, saturate1(tall / 0.64), wild));
  textureStore(outMood, at, job.layer, vec4f(flowers, wet, w[FOREST], dry));
}
