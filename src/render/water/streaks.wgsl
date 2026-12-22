#include "render/water/streak.wgsl"

// Drops in a fall --------------------------------------------------------------------------------------------------------

const DROPS = @{DROPS}u;                 // per fall
const WINDOW = 46.0;                     // metres of height around the camera that are filled

@vertex fn vsDrop(@builtin(vertex_index) vi: u32, @builtin(instance_index) i: u32) -> StreakIn {
  let near = i / DROPS;
  if (near >= water.falls) { return nothing(); }
  let slot = water.falls - 1u - near;    // sorted far to near
  let vis = visible[slot];
  if (vis.dist > 95.0) { return nothing(); }
  let info = falls[vis.id];
  let s = i * 5u + vis.id * 65537u;
  let h1 = hashUf(s); let h2 = hashUf(s + 1u); let h3 = hashUf(s + 2u); let h4 = hashUf(s + 3u); let h5 = hashUf(s + 4u);
  let speed = 14.0 + 9.0 * h2;
  // Falls through a window that follows the camera; the water itself stays where it is in the world.
  let y = (fract((h1 * WINDOW - speed * water.time - frame.camPos.y) / WINDOW) - 0.5) * WINDOW;
  let v = (info.lip.y - frame.camPos.y - y) / info.drop;
  if (v <= 0.0 || v >= 1.0) { return nothing(); }
  let a = fallRow(v, slot, 0u); let b = fallRow(v, slot, 1u); let c = fallRow(v, slot, 2u); let d = fallRow(v, slot, 3u);
  let ang = h3 * 6.2831853;
  let q = vec2f(cos(ang), sin(ang)) * sqrt(-1.1 * log(max(h4, 0.02))) * 0.78;
  let rel = vec3f(a.x + q.x * a.z, y, a.y + q.y * a.z);
  let dist = length(rel);
  if (dist > 75.0) { return nothing(); }
  // Most drops travel in the clumps of the body.
  let n = textureSampleLevel(spray3, sLinearRepeat, vec3f(q * 0.40 + info.seed * 7.31, (water.time - a.w) / 8.0), 0.0).r;
  let crowd = smoothstep(0.45, 0.98, n); // squared below: hardly any drops travel alone
  let edge = 1.0 - smoothstep(WINDOW * 0.36, WINDOW * 0.5, abs(y));
  let cover = (crowd * crowd + 0.05) * edge * smoothstep(2.0, 14.0, b.y) * mix(0.35, 1.0, c.w) * (1.0 - smoothstep(45.0, 75.0, dist)) * (0.35 + 0.65 * h5);
  if (cover < 0.02) { return nothing(); }
  let air = fallWind(slot);
  let vel = vec3f(air.x * 0.7 + (h4 - 0.5) * 2.2, -speed, air.z * 0.7 + (h5 - 0.5) * 2.2);
  // Far away a line stands for a shred of water, right in front of the lens for a single drop.
  let shred = smoothstep(2.0, 13.0, dist);
  let size = mix(0.0025, mix(0.008, 0.034, h5 * h5) * (1.0 + 0.5 * crowd), shred);
  let light = sprayRadiance(sprayPhase(rel / dist, 0.0), c.rgb, d.rgb, 0.4, 2.4);
  return streak(vi, rel, vel, size, size * mix(3.0, 8.0 + 40.0 * h2 * h2, shred), light, min(cover, 0.9), 0.0);
}

// Splashes where a fall hits rock ----------------------------------------------------------------------------------------

const SPLASH = @{SPLASH}u;               // per impact

@vertex fn vsSplash(@builtin(vertex_index) vi: u32, @builtin(instance_index) i: u32) -> StreakIn {
  let hit = i / SPLASH;
  let near = hit / 3u;
  if (near >= water.falls) { return nothing(); }
  let slot = water.falls - 1u - near;
  let vis = visible[slot];
  if (vis.dist > 160.0) { return nothing(); }
  let info = falls[vis.id];
  let b = info.burst[hit % 3u];
  if (b.y <= 4.0) { return nothing(); }
  let s = i * 7u + vis.id * 7919u;
  let life = 0.45 + 0.9 * hashUf(s);
  let clock = water.time / life + hashUf(s + 1u);
  let age = fract(clock) * life;
  let r = s + u32(floor(clock)) * 104729u;
  let h1 = hashUf(r + 2u); let h2 = hashUf(r + 3u); let h3 = hashUf(r + 4u); let h4 = hashUf(r + 5u);
  // Impacts come in the rhythm of the clumps above.
  let at = max(b.x - 0.01, 0.0);
  let a = fallRow(at, slot, 0u);
  let ang = h1 * 6.2831853;
  let ring = vec2f(cos(ang), sin(ang));
  let q = ring * sqrt(h2) * 0.8;
  let beat = textureSampleLevel(spray3, sLinearRepeat, vec3f(q * 0.40 + info.seed * 7.31, (water.time - age - a.w) / 8.0), 1.5).r;
  let power = b.y / 17.0;
  let up = (1.5 + 6.5 * h3 * h3) * power;
  let out_ = (0.8 + 5.5 * h4) * power;
  let air = fallWind(slot);
  let drag = 1.0 - exp(-age / 0.9);
  let v0 = vec3f(ring.x * out_, up, ring.y * out_);
  let p = vec3f(a.x + q.x * a.z, b.w - frame.camPos.y + 0.2, a.y + q.y * a.z) + v0 * (0.9 * drag) + vec3f(air.x, 0.0, air.z) * (age - 0.9 * drag) - vec3f(0.0, 4.905 * age * age, 0.0);
  let dist = length(p);
  let vel = v0 * (1.0 - drag) + vec3f(air.x, 0.0, air.z) * drag - vec3f(0.0, 9.81 * age, 0.0);
  let light = sprayRadiance(sprayPhase(p / dist, 0.0), fallRow(b.x, slot, 2u).rgb, fallRow(b.x, slot, 3u).rgb, 0.2, 2.0);
  let size = mix(0.0025, mix(0.012, 0.05, h3 * h4), smoothstep(2.0, 13.0, dist));
  let cover = smoothstep(0.35, 0.85, beat) * smoothstep(0.0, 0.05, age) * (1.0 - age / life) * (1.0 - smoothstep(90.0, 160.0, dist)) * min(sqrt(info.flow * water.swell) * 2.0, 1.0);
  if (cover < 0.02) { return nothing(); }
  return streak(vi, p, vel, size, size * 4.0, light, cover * 0.8, 0.0);
}
