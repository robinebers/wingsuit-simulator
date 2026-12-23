#include "render/water/common.wgsl"

// Once per frame and visible fall: where the water is at every height right now, blown about by the shared gust field,
// how much of it there is, and the light on it. Everything else that draws a fall reads this table.

@group(2) @binding(0) var<uniform> water: WaterU;
@group(2) @binding(1) var<storage, read> table: array<vec4f>;      // fall x row x 3, see hydro.ts
@group(2) @binding(2) var<storage, read> falls: array<FallInfo>;
@group(2) @binding(3) var<storage, read> visible: array<Visible>;
@group(2) @binding(4) var rows: texture_storage_2d<rgba32float, write>;
@group(2) @binding(5) var<storage, read_write> sway: array<vec4f>; // slot x row: spray offset xz, clump offset xz; then the wind at each fall

const STEP = 0.19;                              // seconds between two looks back at the wind
var<workgroup> gust: array<vec2f, FALL_ROWS>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) i: u32) {
  let slot = g.x;
  let id = visible[slot].id;
  let info = falls[id];

  // The wind this fall has felt during the last 24 seconds. Next to a wall half of it is lost.
  let mid = vec3f(info.lip.x, info.lip.y - 0.4 * info.drop, info.lip.z);
  let back = f32(i) * STEP;
  let wind = windAt(mid, frame.time - back / max(frame.timeScale, 0.05)) * 0.5;
  gust[i] = wind.xz;
  if (i == 0u) { sway[MAX_FALLS * FALL_ROWS + slot] = vec4f(wind, 0.0); }
  workgroupBarrier();

  let r0 = table[(id * FALL_ROWS + i) * 3u];        // x, z, radius, time
  let r1 = table[(id * FALL_ROWS + i) * 3u + 1u];   // fell, seconds in the air, standoff, speed
  let r2 = table[(id * FALL_ROWS + i) * 3u + 2u];   // outward normal xz, free, y

  // Drag pulls drops towards the speed of the air: fine spray within half a second, veils in two, clumps in four.
  // The offset now is the sum of the past wind, weighted by how much of it the water has picked up since.
  var mist = vec2f(0.0);
  var veil = vec2f(0.0);
  var clump = vec2f(0.0);
  for (var k = 0u; k < FALL_ROWS; k++) {
    let q = (f32(k) + 0.5) * STEP;
    let w = gust[k] * clamp((r1.y - f32(k) * STEP) / STEP, 0.0, 1.0) * STEP;
    mist += w * (1.0 - exp(-q / 0.5));
    veil += w * (1.0 - exp(-q / 2.0));
    clump += w * (1.0 - exp(-q / 4.2));
  }
  mist = offWall(mist * 1.25, r2.xy, r1.z);
  veil = offWall(veil, r2.xy, r1.z);
  clump = offWall(clump, r2.xy, r1.z);

  let flow = swollen(info.flow, water.swell);
  let grow = pow(flow / info.flow, 0.28);
  let blown = length(veil);
  let radius = (r0.z + 0.05 * blown) * grow;
  let fell = r1.x;
  // Extinction of drops: 1.5 * water content / (density * diameter). The stream breaks into finer drops as it falls.
  let size = mix(0.0055, 0.0042, smoothstep(0.0, 120.0, torn(fell, info.lip.y - r2.w))) * mix(1.0, 0.75, smoothstep(2.0, 20.0, blown));
  let sigma = min(1.5 * flow * 0.55 / (max(r1.w, 1.0) * PI * radius * radius * 0.5 * size), 45.0);

  let c = vec3f(r0.x + veil.x, r2.w, r0.y + veil.y);
  let lit = vec3f(c.x + r2.x * radius * 0.4, c.y, c.z + r2.y * radius * 0.4);
  let sun = sunLight(lit) * terrainSunVisibility(lit) * silt(water.turbid);
  let out = vec3f(r2.x, 0.0, r2.y);
  let around = (ambientLight(lit, vec3f(0.0, 1.0, 0.0)) + ambientLight(lit, out) + ambientLight(lit, vec3f(0.0, -1.0, 0.0))) / (3.0 * PI);

  textureStore(rows, vec2u(i, slot), vec4f(c.x - frame.camPos.x, c.z - frame.camPos.z, radius, r0.w));
  textureStore(rows, vec2u(i, MAX_FALLS + slot), vec4f(sigma, fell, mist - veil));
  textureStore(rows, vec2u(i, 2u * MAX_FALLS + slot), vec4f(sun, r2.z));
  textureStore(rows, vec2u(i, 3u * MAX_FALLS + slot), vec4f(around * silt(water.turbid), r1.w));
  sway[slot * FALL_ROWS + i] = vec4f(veil, clump);
}

/** Water cannot blow into the rock behind it: the last bit of space is used up more and more slowly. */
fn offWall(d: vec2f, out: vec2f, space: f32) -> vec2f {
  let n = dot(d, out);
  let room = max(space * 0.8, 0.15);
  return d + out * (select(n, -room * (1.0 - exp(n / room)), n < 0.0) - n);
}
