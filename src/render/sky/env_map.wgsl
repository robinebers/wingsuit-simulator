// Where clouds may stand: weather plus terrain, refreshed together with the light volume.
// Output: r noise threshold (1 = no cloud, 0 = always cloud), g base and b top elevation, a potential of torn low wisps.
#include "render/sky/common.wgsl"
#include "shaders/weather.wgsl"
@group(2) @binding(1) var featTex: texture_2d<f32>;
@group(2) @binding(2) var outTex: texture_storage_2d<rgba16float, write>;

/** Exit ledge on the Jungfrau. */
const EXIT = vec3f(2160.0, 4040.0, 2586.0);

/** 1 where the ground is the floor of a deep valley. */
fn trench(p: vec2f) -> f32 {
  let f = textureSampleLevel(featTex, sLinearClamp, warp(p), 0.0);
  return smoothstep(1500.0, 1050.0, f.r) * smoothstep(200.0, 550.0, f.g - f.r);
}

/**
 * Where the scripted flights and the natural straight line from the exit pass 3200, 2900, 2600, 2300 and 2000 m (x, z). A cloud
 * bank waits on each of them, a few seconds of white before the valley opens.
 */
const LINES = array<array<vec2f, 5>, 5>(
  array<vec2f, 5>(vec2f(1798.0, 1529.0), vec2f(1441.0, 1219.0), vec2f(1106.0, 882.0), vec2f(806.0, 563.0), vec2f(313.0, 84.0)),
  array<vec2f, 5>(vec2f(1556.0, 1136.0), vec2f(1106.0, 500.0), vec2f(649.0, -132.0), vec2f(172.0, -747.0), vec2f(-311.0, -1359.0)),
  array<vec2f, 5>(vec2f(1635.0, 1231.0), vec2f(1243.0, 557.0), vec2f(811.0, -92.0), vec2f(302.0, -680.0), vec2f(-308.0, -1164.0)),
  array<vec2f, 5>(vec2f(738.0, 2875.0), vec2f(131.0, 2806.0), vec2f(-168.0, 2722.0), vec2f(-734.0, 2525.0), vec2f(-1440.0, 2202.0)),
  array<vec2f, 5>(vec2f(860.0, 1700.0), vec2f(330.0, 1360.0), vec2f(-180.0, 1030.0), vec2f(-700.0, 700.0), vec2f(-1210.0, 370.0)));
fn bankAt(p: vec2f, y: f32) -> f32 {
  let k = clamp((3200.0 - y) / 300.0, 0.0, 3.999);
  let i = i32(k);
  var m = 0.0;
  for (var n = 0; n < 5; n++) {
    let d = p - mix(LINES[n][i], LINES[n][i + 1], fract(k));
    m = max(m, exp(-dot(d, d) / (225.0 * 225.0)));
  }
  return m;
}

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id0: vec3u) {
  let id = vec2u(id0.x, spreadRow(id0.y, 8u, skyU.turn.x, skyU.every.x));
  let size = vec2f(textureDimensions(outTex));
  let uv = (vec2f(id.xy) + 0.5) / size;
  let p = unwarp(uv);
  let f = textureSampleLevel(featTex, sLinearClamp, uv, 0.0);
  let w = frame.weather;
  let q = p - skyU.bakeDrift.xy;

  // Weather systems are patchy: fields of cloud and openings several kilometres wide.
  let meso = vnoise2(q / 7300.0) * 0.6 + vnoise2(q / 3100.0 + 17.0) * 0.4;
  let uneven = 4.0 * w.cloudCover * (1.0 - w.cloudCover);
  // Seen at a slant a layer looks fuller than its share of the ground plan.
  var cover = pow(w.cloudCover, 1.45) + 0.24 * meso * uneven;

  // Moist air is lifted at the slopes: cloud gathers where the ground rises through the base, and thins over open valleys
  // and over the high plateaus behind the ridge.
  let base0 = w.cloudBase;
  let cling = smoothstep(-250.0, 450.0, f.g - base0);
  let above = smoothstep(0.0, 500.0, f.r - (w.cloudTop - 150.0));
  let open = 1.0 - smoothstep(base0 - 1500.0, base0 - 500.0, f.g);
  cover += uneven * (0.34 * cling * (1.0 - above) - 0.16 * open - 0.30 * above);

  // The first jump needs a target: openings where the sight lines from the exit to the valley floor pass the cloud layer, and
  // thinner cloud where the sun shines through to it. A closed deck stays closed.
  let mid = 0.5 * (w.cloudBase + w.cloudTop);
  let broken = 1.0 - smoothstep(0.62, 0.92, w.cloudCover);
  let seen = trench(EXIT.xz + (p - EXIT.xz) * ((EXIT.y - 880.0) / max(EXIT.y - mid, 300.0)));
  let lit = trench(p - frame.sunDir.xz / max(frame.sunDir.y, 0.15) * (mid - 880.0));
  let inside = trench(p);
  cover *= 1.0 - broken * saturate(0.85 * seen + 0.62 * lit + 0.45 * inside);
  let bank = broken * smoothstep(0.25, 0.42, w.cloudCover) * bankAt(p, mix(w.cloudBase, w.cloudTop, 0.42));
  cover = max(cover, mix(cover, 0.98, bank));

  // Rain and snow fall out of cloud: it stands thick over every shower.
  let shower = showerAt(p, skyU.bakeDrift.xy);
  cover = max(cover, mix(cover, 0.94, smoothstep(0.02, 0.4, shower)));

  cover = saturate(cover) * smoothstep(0.0, 0.04, w.cloudCover);

  // Storm cells tower far above the layer.
  let cell = smoothstep(0.15, 0.75, vnoise2(q / 5200.0 + 40.0) + 0.35 * vnoise2(q / 1900.0 + 7.0));
  let tower = w.storm * w.storm * cell * 5200.0;
  let base = base0 + 55.0 * vnoise2(q / 1700.0 + 5.0) - 180.0 * w.storm * cell;
  let top = max(w.cloudTop, base + 150.0) + 90.0 * vnoise2(q / 2300.0 + 91.0) + tower;
  cover = max(cover, cover + 0.45 * w.storm * cell);
  // The field ends in the haze before the maps do.
  cover *= smoothstep(62000.0, 42000.0, length(p));

  // Never in the pilot's face at the exit: a pocket of clear air around the ledge.
  let exitGap = 1.0 - smoothstep(260.0, 520.0, distance(p, EXIT.xz));
  let top2 = mix(top, min(top, 3750.0), exitGap);

  // Low wisps hang along steep valley walls, more of them in damp weather.
  let wall = smoothstep(0.38, 0.80, f.a) * smoothstep(300.0, 700.0, f.g - f.b) * (1.0 - smoothstep(9000.0, 13000.0, length(p)));
  let damp = saturate(0.25 + 0.6 * w.cloudCover + 0.5 * w.wetness + 0.3 * w.fog) * smoothstep(0.08, 0.3, w.cloudCover);
  textureStore(outTex, id.xy, vec4f(1.0 - cover, base, top2, wall * damp));
}
