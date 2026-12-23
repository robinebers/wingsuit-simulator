#include "render/water/draw.wgsl"

// Draws the clumps as sprites of simulated falling water, upright along their path and turned to the camera.

struct CometIn {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) rel: vec3f,
  @location(2) @interpolate(flat) id: u32,
  @location(3) @interpolate(flat) light: vec2f,      // direction to the sun in sprite texture space
  @location(4) @interpolate(flat) hazeAdd: vec3f,
  @location(5) @interpolate(flat) hazeMul: vec3f,
}

@vertex fn vsComet(@builtin(vertex_index) vi: u32, @builtin(instance_index) i: u32) -> CometIn {
  let c = comets[i];
  var o: CometIn;
  if (c.size <= 0.0) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  // A clump fills only a part of its 6 x 24 m sprite, less the younger it is.
  let grown = clamp(c.stage / 5.0, 0.0, 1.0);
  let uv = vec2f(0.5 + (f32(vi & 1u) - 0.5) * mix(0.46, 1.0, grown), f32(vi >> 1u) * mix(0.30, 0.95, pow(grown, 0.8)));
  let dist = length(c.head);
  let right = normalize(cross(c.axis, c.head));
  // Never thinner than a pixel or so; the light is spread accordingly in the fragment shader through the mips.
  let s = max(c.size, dist * frame.pixelAngle * 0.35);
  let slim = 1.0 - 0.75 * fract(abs(c.look));
  let rel = c.head + right * ((uv.x - 0.5) * 6.0 * s * slim) + c.axis * ((uv.y * 24.0 - 1.5) * s);
  o.pos = frame.viewProj * vec4f(curve(rel), 1.0);
  o.uv = vec2f(select(uv.x, 1.0 - uv.x, c.look < 0.0), uv.y);
  o.rel = rel;
  let haze = hazeAt(c.head);
  o.hazeAdd = haze.add; o.hazeMul = haze.mul;
  o.id = i;
  o.light = vec2f(dot(frame.sunDir, right) * select(1.0, -1.0, c.look < 0.0) / 6.0, dot(frame.sunDir, c.axis) / 24.0) / s;
  return o;
}

@fragment fn fsComet(in: CometIn) -> @location(0) vec4f {
  let c = comets[in.id];
  let base = u32(abs(c.look)) * 6u;
  let k = min(u32(c.stage), 4u);
  let f = clamp(c.stage - f32(k), 0.0, 1.0);
  // Metres from the head, across and along, for detail that is finer than the sprite.
  let m = vec2f((in.uv.x - 0.5) * 6.0, in.uv.y * 24.0 - 1.5) * c.size;
  let n = textureSample(spray3, sLinearRepeat, vec3f(m.x / 5.0 + c.look, c.look * 0.37, m.y / 26.0 - water.time * 0.05));
  let fray = smoothstep(0.8, 4.5, c.stage);
  // Ragged outline: push the sprite around by noise, more so at the head where the simulation is too tidy.
  let ragged = vec2f(n.a - 0.45, (n.r - 0.5) * 0.6) * vec2f(0.085, 0.042) * mix(0.35, 1.0, fray);
  let uv = in.uv + ragged;
  // While one age turns into the next the tail keeps streaming away from the head.
  let run = 0.055 * smoothstep(0.08, 0.6, in.uv.y);
  let u0 = uv - vec2f(0.0, run * f); let u1 = uv + vec2f(0.0, run * (1.0 - f));
  let s = mix(textureSample(cometTex, sLinearClamp, u0, base + k).r, textureSample(cometTex, sLinearClamp, u1, base + k + 1u).r, f);
  let lod = log2(max(length(fwidth(m)) / (c.size * 0.066), 1.0));
  if (s * s * c.gain < 0.0006) { discard; return vec4f(); }
  let l = textureSampleLevel(cometTex, sLinearClamp, in.uv + in.light * 0.55, base + k, lod + 2.0).r;
  let dist = length(in.rel);
  let dir = in.rel / dist;
  // Old clumps fray along the fall line. The height in the fall stands in for the time the water left the lip.
  var depth = 12.0 * s * s * c.gain * mix(1.0, 0.12 + 1.75 * n.r * (0.4 + 1.2 * n.b), fray);
  depth *= strands(vec2f(m.x, c.look * 1.7), -m.y / 17.0 + c.look, dist * frame.pixelAngle);
  depth *= smoothstep(0.0, 1.5, sceneDistance(in.pos.xy, dir) - dist) * smoothstep(0.3, 2.5, dist);
  let cover = 1.0 - exp(-depth);
  if (cover < 0.004) { discard; }
  let col = sprayRadiance(sprayPhase(dir, 0.0), c.sun, c.amb, 12.0 * l * l * c.gain * 0.8, depth * 1.6 + 1.0);
  return vec4f((col * in.hazeMul + in.hazeAdd) * cover, cover);
}
