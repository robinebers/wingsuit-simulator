// Owner: weather. Include shaders/weather.wgsl, not this file. Bind group 0 only, works in every shader stage.
//
//   windAt(abs, time)            m/s, gusts travel with the wind, ridges, lee, valley and sunny slopes included
//   openWindAt(abs, time)        the same without the terrain, for points high in the air: half the price
//   showerAt(p, drift)           0..1 strength of the shower over a ground position. Clouds should be thick and dark there
//   precipitationAt(abs)         0..1 density of falling snow or rain, proportional to extinction, with slanted shafts
//   precipitationExtinction(abs) the same in 1/m. Snow and rain scatter all light, see precipitationPhase
//   lightningAt(abs)             light of a flash at a point: direction and klux
//   freshSnowAt, wetnessAt       0..1 on a surface
//   applyWeather                 new snow and water on any opaque surface, called once per pixel by the deferred resolve
//
// src/game/weather.ts and src/game/wind.ts hold the same formulas for the CPU. Change both together
// (tools/tests/weather/twins.mjs compares them). Names that start with `wx` are internal.
#include "shaders/world.wgsl"

// Noise ----------------------------------------------------------------------------------------------------------------

fn wxLattice(i: i32, j: i32) -> u32 {
  var v = (u32(i) * 0x27d4eb2du) ^ (u32(j) * 0x165667b1u);
  v = (v ^ (v >> 15u)) * 0x2c1b3c6du;
  return v ^ (v >> 13u);
}
/** Smooth noise on an integer lattice, -1..1. Integer hashing gives the CPU exactly the same numbers. */
fn wxNoise(p: vec2f) -> f32 {
  let i = floor(p);
  let c = vec2i(i);
  let f = p - i;
  let u = f * f * (3.0 - 2.0 * f);
  let h = vec4f(vec4u(wxLattice(c.x, c.y), wxLattice(c.x + 1, c.y), wxLattice(c.x, c.y + 1), wxLattice(c.x + 1, c.y + 1)) >> vec4u(8u));
  let k = mix(h.xz, h.yw, u.x);
  return mix(k.x, k.y, u.y) * (2.0 / 16777216.0) - 1.0;
}
fn wxTriple(h: u32) -> vec3f { return vec3f(vec3u(h, h >> 10u, h >> 20u) & vec3u(1023u)); }
/** Three independent values for the price of one. */
fn wxNoise3(p: vec2f) -> vec3f {
  let i = floor(p);
  let c = vec2i(i);
  let f = p - i;
  let u = f * f * (3.0 - 2.0 * f);
  let top = mix(wxTriple(wxLattice(c.x, c.y)), wxTriple(wxLattice(c.x + 1, c.y)), u.x);
  let low = mix(wxTriple(wxLattice(c.x, c.y + 1)), wxTriple(wxLattice(c.x + 1, c.y + 1)), u.x);
  return mix(top, low, u.y) * (2.0 / 1023.0) - 1.0;
}

// Wind -----------------------------------------------------------------------------------------------------------------

/** Down the Lauterbrunnen valley, x and z. */
const WX_VALLEY = vec2f(0.0905, -0.9959);
/** Metres between a point and the ground its air came over. */
const WX_FETCH = 230.0;

/** Shape of the ground on a 16 m grid: elevation, slope along x, slope along z. Four texels. */
fn wxGround(p: vec2f) -> vec3f {
  let st = p / 16.0 - 0.5;
  let i = floor(st);
  let f = st - i;
  var h: vec4f;
  if (frame.levels[2].valid > 0.5) {
    let c = clamp(vec2i(i) - vec2i(frame.levels[2].origin / 16.0), vec2i(0), vec2i(4094));
    h = frame.levels[2].hMin + frame.levels[2].hRange * vec4f(
      textureLoad(heightL2, c, 0).r, textureLoad(heightL2, c + vec2i(1, 0), 0).r,
      textureLoad(heightL2, c + vec2i(0, 1), 0).r, textureLoad(heightL2, c + vec2i(1, 1), 0).r);
  } else {
    // Until the region is loaded the outer level stands in.
    let k = 16.0 * frame.levels[1].invSize * vec2f(textureDimensions(heightL1));
    let c = (i + 0.5 - frame.levels[1].origin / 16.0) * k;
    h = frame.levels[1].hMin + frame.levels[1].hRange * vec4f(
      textureLoad(heightL1, vec2i(c), 0).r, textureLoad(heightL1, vec2i(c + vec2f(k.x, 0.0)), 0).r,
      textureLoad(heightL1, vec2i(c + vec2f(0.0, k.y)), 0).r, textureLoad(heightL1, vec2i(c + k), 0).r);
  }
  let row = mix(h.xz, h.yw, f.x);
  return vec3f(mix(row.x, row.y, f.y), mix(h.y - h.x, h.w - h.z, f.y) / 16.0, (row.y - row.x) / 16.0);
}

/** Where the air mass was at a moment close to this frame. Gusts ride on it, so they never jump when the wind changes. */
fn wxDrift(time: f32) -> vec2f {
  return frame.weather.drift - frame.weather.windDir * (frame.weather.windSpeed * (frame.time - time) * frame.timeScale);
}

/** Relative gusts: along the wind, turn in radians, up. `lift` leans the fronts forward: they arrive aloft first. */
fn wxGust(p: vec2f, lift: f32, time: f32) -> vec3f {
  let w = frame.weather;
  let drift = wxDrift(time);
  let q = p + w.windDir * lift;
  let a = wxNoise3((q - drift) / 61.0);
  let b = wxNoise3((q - 1.27 * drift) / 13.0 + 7.3);
  let front = a.x * (1.5 - 0.5 * a.x * a.x);   // steep flanks: a gust hits and then holds
  return w.gust * vec3f(0.78 * front + 0.3 * b.x, 0.34 * a.y + 0.3 * b.y, 0.12 * a.z + 0.18 * b.z);
}

/** Air velocity (m/s) high above the ground. */
fn openWindAt(abs_: vec3f, time: f32) -> vec3f {
  let w = frame.weather;
  let g = wxGust(abs_.xz, 0.0, time);
  let speed = w.windSpeed * max(0.05, 1.0 + g.x) * mix(0.42 + 0.33 * w.storm, 1.0, smoothstep(1200.0, 2700.0, abs_.y));
  let c = cos(g.y); let s = sin(g.y);
  return vec3f(w.windDir.x * c - w.windDir.y * s, g.z, w.windDir.x * s + w.windDir.y * c) * speed;
}

/** Air velocity (m/s) at a point: mean wind plus gusts that travel with it, bent by the terrain. */
fn windAt(abs_: vec3f, time: f32) -> vec3f {
  let w = frame.weather;
  let ground = wxGround(abs_.xz);
  let before = wxGround(abs_.xz - w.windDir * WX_FETCH).x;
  let agl = max(abs_.y - ground.x, 0.0);
  let near = exp(-agl / 160.0);

  // The valley shelters and steers the air along its axis, a storm reaches down into it.
  let rim = smoothstep(1200.0, 2700.0, abs_.y);
  let heading = mix(w.windDir, WX_VALLEY * dot(w.windDir, WX_VALLEY), 0.8 * (1.0 - rim));
  var speed = w.windSpeed * mix(0.42 + 0.33 * w.storm, 1.0, rim) * (0.5 + 0.5 * smoothstep(0.0, 45.0, agl));

  // Faster over crests, slow and unsteady behind them.
  let climb = dot(ground.yz, w.windDir);
  let lee = smoothstep(0.08, 0.75, (before - abs_.y) / WX_FETCH);
  let crest = smoothstep(0.08, 0.5, (ground.x - before) / WX_FETCH) * (1.0 - smoothstep(0.05, 0.45, climb)) * near;
  speed *= (1.0 + 0.5 * crest) * (1.0 - 0.7 * lee);

  let g = wxGust(abs_.xz, 0.5 * min(agl, 300.0), time);
  speed *= max(0.05, 1.0 + g.x);
  let turn = g.y * (1.0 + lee);
  let c = cos(turn); let s = sin(turn);
  let flat_ = vec2f(heading.x * c - heading.y * s, heading.x * s + heading.y * c) * speed;

  // Close to the ground the air follows it, up the windward side and half as much down the other.
  let level = 1.0 / sqrt(1.0 + climb * climb);
  let rise = climb * level * near * select(0.35, 0.6, climb > 0.0);
  var v = vec3f(flat_.x, 0.0, flat_.y) * mix(1.0, level, near);
  v.y = speed * (rise + g.z);

  // Sun: warm air climbs the slopes it shines on, and a breeze blows up the valley.
  let warm = saturate1(frame.sunDir.y * 3.0) * (1.0 - 0.85 * w.cloudCover);
  let steep = dot(ground.yz, ground.yz);
  let lit = max(dot(vec3f(-ground.y, 1.0, -ground.z), frame.sunDir), 0.0) / sqrt(1.0 + steep);
  v += vec3f(ground.y, steep, ground.z) * (1.9 * warm * lit * smoothstep(0.01, 0.35, steep) * exp(-agl / 60.0) / sqrt(steep * (1.0 + steep) + 1e-4));
  let breeze = 1.7 * warm * (1.0 - rim) * (0.4 + 0.6 * smoothstep(0.0, 45.0, agl));
  return v - vec3f(WX_VALLEY.x, 0.0, WX_VALLEY.y) * breeze;
}

// Precipitation --------------------------------------------------------------------------------------------------------

/**
 * 0..1 strength of the shower whose cloud is over a ground position. Cells are 1 to 3 km wide, stand in groups with gaps
 * between them and drift with the air. Pass frame.weather.drift, or another moment's drift for slowly updated maps.
 */
fn showerAt(p: vec2f, drift: vec2f) -> f32 {
  let amount = frame.weather.precipitation;
  if (amount <= 0.0) { return 0.0; }
  let q = p - drift;
  let n = 0.62 * wxNoise(vec2f(q.x + 0.35 * q.y, 1.2 * q.y - 0.2 * q.x) / 3300.0) + 0.38 * wxNoise(q / 1250.0 + vec2f(31.0, 17.0));
  let edge = 0.42 - 0.8 * amount;
  return smoothstep(edge, edge + 0.5, n) * min(1.0, 0.3 + 0.8 * amount) * min(1.0, amount * 12.0);
}

/** 0..1 density of falling snow or rain in the air at a point. */
fn precipitationAt(abs_: vec3f) -> f32 {
  let w = frame.weather;
  if (w.precipitation <= 0.0) { return 0.0; }
  // What falls below the base lags behind the cloud that drops it.
  let p = abs_.xz + w.windDir * (0.32 * clamp(w.cloudBase - abs_.y, -400.0, 2200.0));
  let s = showerAt(p, w.drift);
  if (s <= 0.0) { return 0.0; }
  let q = p - w.drift * 1.06;
  let shafts = 0.64 + 0.36 * wxNoise(q / 520.0) + 0.12 * wxNoise(q / 210.0 + vec2f(5.0, 9.0));
  // Storm cells tower far above the layer.
  let top = w.cloudTop + 2600.0 * w.storm * s;
  let high = 1.0 - 0.45 * smoothstep(w.cloudBase, top, abs_.y);
  let above = exp(-max(abs_.y - top, 0.0) / 260.0);
  // Weak showers dry up on their way down.
  let virga = 1.0 - (1.0 - smoothstep(0.1, 0.45, s)) * smoothstep(300.0, 1500.0, w.cloudBase - abs_.y);
  return min(1.0, 1.1 * s * s * max(shafts, 0.1) * high * above * virga);
}

/** 0 rain .. 1 snow. Between them lie about 350 m of sleet. */
fn frozenAt(y: f32) -> f32 { return smoothstep(-230.0, 120.0, y - frame.weather.freezingLevel); }

/** Extinction in 1/m: about 550 m of sight in a full snow squall, 3 km in a cloudburst. */
fn precipitationExtinction(abs_: vec3f) -> f32 { return precipitationAt(abs_) * mix(1.2e-3, 7.0e-3, frozenAt(abs_.y)); }

/**
 * Phase function (1/sr) of snow and rain, cosT = 1 looks into the light. Snow glows around the sun, and because light is
 * scattered many times in a shower it is also white from the sunny side. The bow of the rain is separate.
 */
fn precipitationPhase(cosT: f32, frozen: f32) -> f32 {
  let snow = 0.34 * wxLobe(cosT, 0.86) + 0.36 * wxLobe(cosT, 0.5) + 0.115;
  let rain = 0.5 * wxLobe(cosT, 0.93) + 0.32 * wxLobe(cosT, 0.6) + 0.045;
  return mix(rain, snow, frozen);
}
fn wxLobe(c: f32, g: f32) -> f32 { let k = 1.0 + g * g - 2.0 * g * c; return (1.0 - g * g) * 0.0795775 / (k * sqrt(k)); }

// Lightning ------------------------------------------------------------------------------------------------------------

struct Flash { dir: vec3f, klux: vec3f }
/** Light of the flash in this frame: direction towards it and illuminance. Zero most of the time, test frame.weather.lightning first. */
fn lightningAt(abs_: vec3f) -> Flash {
  let to = frame.weather.lightningPos - abs_;
  let d2 = dot(to, to);
  // The channel and the lit cloud around it are hundreds of metres long, and falling rain swallows the far end.
  let klux = 34.0 * frame.weather.lightning * exp(-sqrt(d2) / 9000.0) / (1.0 + d2 / 810000.0);
  return Flash(to / sqrt(d2 + 1.0), klux * vec3f(0.82, 0.90, 1.16));
}

// Surfaces -------------------------------------------------------------------------------------------------------------

/** Four independent smooth fields -1..1 for one texture sample. Only for looks: the CPU has no twin of it. */
fn wxField(p: vec2f) -> vec4f {
  let i = floor(p);
  let f = p - i;
  return textureSampleLevel(blueNoiseTex, sLinearRepeat, (i + f * f * (3.0 - 2.0 * f) + 0.5) / 128.0, 0.0) * 2.0 - 1.0;
}

/** 0..1 new snow that could lie here, before slope, wind and trees have their say. The line is ragged and lies lower in the shade. */
fn wxSnowfall(abs_: vec3f, n: vec3f) -> f32 {
  let up = abs_.y - frame.weather.snowLine - 110.0 * dot(n.xz, frame.sunDir.xz);
  if (up < -330.0) { return 0.0; }
  if (up > 420.0) { return frame.weather.freshSnow; }
  let ragged = 105.0 * wxField(abs_.xz / 430.0).x + 55.0 * wxField(abs_.xz / 97.0).y;
  return frame.weather.freshSnow * smoothstep(-150.0, 230.0, up + ragged);
}

/** 0..1 cover of new snow on a surface. For modules that draw their own snow, everything opaque gets it in applyWeather. */
fn freshSnowAt(abs_: vec3f, n: vec3f) -> f32 {
  if (frame.weather.freshSnow <= 0.0) { return 0.0; }
  return wxSnowfall(abs_, n) * smoothstep(0.4, 0.78, n.y);
}

/** 0..1 how wet a surface is. */
fn wetnessAt(abs_: vec3f, n: vec3f) -> f32 {
  let w = frame.weather;
  let rain = w.wetness * (1.0 - smoothstep(-80.0, 200.0, abs_.y - w.freezingLevel));
  // Around the snow line melting snow keeps the ground wet.
  let line = abs_.y - w.snowLine;
  let melt = 0.6 * w.freshSnow * smoothstep(-340.0, -60.0, line) * (1.0 - smoothstep(60.0, 420.0, line));
  // Overhangs stay dry.
  return max(rain, melt) * smoothstep(-0.55, 0.05, n.y);
}

/** Share of a pattern with this wavelength that a pixel can still show, 1 close up .. 0 when it is smaller than a pixel. */
fn wxSeen(wave: f32, foot: f32) -> f32 { return smoothstep(0.55 * wave, 0.14 * wave, foot); }

/** Puts new snow and water onto any opaque surface. Called once per pixel by the deferred resolve. */
fn applyWeather(s: ptr<function, Surface>, abs_: vec3f, dist: f32) {
  let w = frame.weather;
  if (max(w.wetness, w.freshSnow) < 0.004) { return; }
  let shade = (*s).shade;
  if (shade == SHADE_CLOTH || shade == SHADE_GLASS || shade == SHADE_WATER || shade == SHADE_EMISSIVE) { return; }
  let n = (*s).normal;
  let foot = dist * frame.pixelAngle;
  let wet = wetnessAt(abs_, n);
  if (wet > 0.01) { wxWater(s, abs_, foot, wet); }
  if (w.freshSnow < 0.004) { return; }

  // How steep may it be? Rock faces only keep a white line on their ledges.
  let leaves = shade == SHADE_FOLIAGE;
  var hold: f32;
  if (leaves) { hold = 0.9 * smoothstep(-0.25, 0.7, n.y); } else { hold = smoothstep(0.36, 0.74, n.y + 0.08); }
  let wall = !leaves && n.y < 0.55 && n.y > 0.0 && foot < 4.0;
  if (hold < 0.01 && !wall) { return; }
  let fallen = wxSnowfall(abs_, n);
  if (fallen < 0.01) { return; }
  if (wall) {
    let along = abs_.x * 0.083 + abs_.z * 0.071;
    let ledge = wxField(vec2f(along, abs_.y * 0.34 + 0.9 * sin(along * 1.3 + abs_.y * 0.05)));
    let line = smoothstep(0.35, 0.85, ledge.x + 0.35 * ledge.y) * smoothstep(0.55, 0.2, n.y) * smoothstep(0.0, 0.16, n.y);
    hold = max(hold, 0.5 * line * wxSeen(8.0, foot));
    if (hold < 0.01) { return; }
  }

  // Wind sweeps the crests and drops its load behind them.
  let g = wxGround(abs_.xz);
  let windy = smoothstep(4.0, 14.0, w.windSpeed);
  var depth = fallen * hold;
  if (windy > 0.0) {
    let rise = (g.x - wxGround(abs_.xz - w.windDir * 160.0).x) / 160.0;   // ground against the wind lies lower: a crest
    let crest = smoothstep(0.06, 0.42, rise) * (1.0 - smoothstep(0.0, 0.4, dot(g.yz, w.windDir)));
    depth *= 1.0 + windy * (0.45 * smoothstep(0.05, 0.5, -rise) - 0.72 * crest);
  }

  // Stones and tufts stick out until enough has fallen. Beyond the reach of a pixel only the average remains.
  var rough = 0.42;
  if (leaves) { rough = 0.3; } else if (shade == SHADE_SNOW) { rough = 0.02; } else if (shade == SHADE_ICE) { rough = 0.12; } else if (foot < 6.0) {
    let ground = groundClass(abs_.xz);
    if (ground == 5u) { depth *= 0.4; }                            // the canopy caught it
    if (ground == 4u) { rough = 0.3; }
    if (ground == 6u || ground == 7u || ground == 9u) { rough = 0.12; }
  }
  let mid = wxSeen(2.6, foot);
  let fine = wxSeen(0.45, foot);
  var small = vec4f(0.0);
  var bumps = 0.0;
  if (mid > 0.0) { bumps = 0.55 * mid * wxField(abs_.xz / 2.6 + abs_.y * 0.21).x; }
  if (fine > 0.0) { small = fine * wxField(abs_.xz / 0.45 + abs_.y * 0.9); bumps += 0.45 * small.x; }
  let soft = mix(0.5, 0.16, max(mid * 0.6, fine));
  let bar = rough * (0.5 + 0.5 * bumps);
  let cover = smoothstep(bar - 0.4 * soft, bar + 0.6 * soft, depth) * saturate1(depth * 9.0);
  if (cover < 0.004) { return; }

  // Close to melting it is grey and wet, in the cold it is white and glitters.
  let cold = smoothstep(-40.0, 420.0, abs_.y - w.freezingLevel);
  let white = mix(vec3f(0.74, 0.77, 0.81), vec3f(0.87, 0.89, 0.92), max(cold, saturate1(depth * 1.2)));
  (*s).albedo = mix((*s).albedo, white, cover);
  (*s).roughness = mix((*s).roughness, mix(0.5, 0.72, cold), cover);
  (*s).occlusion = mix((*s).occlusion, 1.0, 0.6 * cover);
  if (!leaves) {
    // It fills the small hollows and carries ripples of its own.
    let filled = mix(n, normalize(vec3f(-g.y, 1.0, -g.z)), 0.3 * cover * saturate1(depth));
    (*s).normal = normalize(filled + vec3f(small.y, 0.0, small.z) * (0.09 * cover));
  }
  if (cover > 0.5) {
    if (shade != SHADE_SNOW) { (*s).translucency = 0.45 * cover; }
    (*s).shade = SHADE_SNOW;
    (*s).custom = select(0.6, 0.25, leaves) * cold;
  }
}

/** A film of water: porous ground goes dark, everything shines, flat places collect puddles, walls run in streaks. */
fn wxWater(s: ptr<function, Surface>, abs_: vec3f, foot: f32, amount: f32) {
  let shade = (*s).shade;
  let n = (*s).normal;
  if (shade != SHADE_DEFAULT) {
    // Leaves and blades shine a little, but a meadow is no mirror. Snow and ice turn grey and smooth.
    let k = select(vec2f(0.93, 0.45), vec2f(0.8, 0.6), shade == SHADE_FOLIAGE);
    (*s).albedo *= mix(1.0, k.x, amount);
    (*s).roughness = mix((*s).roughness, k.y, 0.7 * amount);
    return;
  }
  let ground = groundClass(abs_.xz);
  if (ground == 4u || ground == 5u) {
    // Turf and needles soak it up. Between the blades nothing is smooth enough to mirror the sky.
    (*s).albedo *= mix(1.0, 0.7, amount);
    (*s).roughness = mix((*s).roughness, 0.62, 0.8 * amount);
    return;
  }
  var wet = amount;
  if (n.y < 0.62) {
    // Water finds the same ways down again and again. In a drying wall they stay dark longest.
    let u = select(abs_.x, abs_.z, abs(n.x) > abs(n.z));
    let run = 0.6 * wxField(vec2f(u / 2.3, abs_.y / 70.0)).x * wxSeen(2.3, foot) + 0.55 * wxField(vec2f(u / 11.0, abs_.y / 190.0)).y;
    let bar = 1.05 - 1.9 * amount;
    let streaks = saturate1(0.25 * amount + smoothstep(bar - 0.35, bar + 0.35, run)) * smoothstep(0.0, 0.12, amount);
    wet = mix(amount, streaks, smoothstep(0.62, 0.3, n.y));
  }
  // Water in the pores lets light in and not out again.
  let dry = (*s).albedo;
  let dark = dry * mix(0.5, 0.64, saturate1(dot(dry, vec3f(1.0)))) * (0.9 + 0.1 * dry / max(max(dry.x, max(dry.y, dry.z)), 1e-3));
  (*s).albedo = mix(dry, dark, 0.95 * wet);
  (*s).roughness = mix((*s).roughness, mix(0.42, 0.24, wet), 0.9 * wet);

  if (n.y > 0.982 && amount > 0.25 && foot < 0.5 && ground != 9u) { wxPuddles(s, abs_, foot, amount, dark, ground); }
}

/** Standing water on level ground, with rings where drops hit. */
fn wxPuddles(s: ptr<function, Surface>, abs_: vec3f, foot: f32, amount: f32, dark: vec3f, ground: u32) {
  let holds = select(select(0.3, 0.56, ground == 6u || ground == 10u), 0.62, ground == 7u);   // rock, gravel, asphalt
  let hollow = 0.62 * wxField(abs_.xz / 3.1).x + 0.38 * wxField(abs_.xz / 0.9).y;
  let bar = 1.0 - 1.25 * holds * amount;
  let pool = smoothstep(0.982, 0.997, (*s).normal.y) * smoothstep(bar, bar + 0.12, 0.5 + 0.5 * hollow) * wxSeen(3.1, foot);
  if (pool <= 0.0) { return; }
  var up = vec3f(0.0, 1.0, 0.0);
  let falls = frame.weather.precipHere * (1.0 - frozenAt(abs_.y));
  if (falls > 0.02 && foot < 0.02) {
    let beat = frame.time * 2.5;
    let h = hash22(floor(abs_.xz * 7.0) + floor(beat) * 17.0);
    let q = fract(abs_.xz * 7.0) - 0.3 - 0.4 * h;
    let age = fract(beat);
    let r = length(q);
    let off = r - age * 0.55;
    let ring = sin(off * 42.0) * smoothstep(0.13, 0.0, abs(off)) * (1.0 - age) * step(h.y, falls * 2.0);
    up = normalize(vec3f(q.x / max(r, 0.02) * ring * 0.28, 1.0, q.y / max(r, 0.02) * ring * 0.28));
  }
  (*s).albedo = mix((*s).albedo, dark * 0.45, pool);
  (*s).roughness = mix((*s).roughness, 0.05, pool);
  (*s).custom = mix((*s).custom, 0.25, pool);                      // F0 of water
  (*s).normal = normalize(mix((*s).normal, up, pool));
  (*s).occlusion = mix((*s).occlusion, 1.0, pool);
}
