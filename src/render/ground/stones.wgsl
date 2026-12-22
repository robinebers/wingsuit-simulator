// Scatters loose rock: talus, scree, river cobbles, erratics, summit debris and broken snow.
//
// Six octaves of size, each on its own world-anchored lattice: octave o holds stones of 5 cm * 2^o to twice that, one candidate
// per cell of 1.8 times the smaller size, and is drawn as far as its stones are a few pixels tall. So every octave costs
// the same, from gravel at your feet to blocks half a kilometre away.
#include "render/ground/common.wgsl"
#include "render/terrain/surface.wgsl"
#include "render/ground/rockinst.wgsl"

struct DrawArgs { indexCount: u32, instanceCount: atomic<u32>, firstIndex: u32, baseVertex: u32, firstInstance: u32 }
struct Tiles { count: atomic<u32>, y: u32, z: u32, _pad: u32, list: array<vec4i> }
struct TilesRead { count: u32, y: u32, z: u32, _pad: u32, list: array<vec4i> }

const OCTAVES = 6u;
const SMALLEST = 0.05;
const CELL = 1.8;        // times the smallest size of the octave
const SIDE = 8;
const REACH = 210.0;     // times the smallest size of the octave

fn octaveSize(o: u32) -> f32 { return SMALLEST * f32(1u << o); }

#if TILES
@group(3) @binding(0) var<storage, read_write> tiles: Tiles;

@compute @workgroup_size(11, 11) fn tilesMain(@builtin(global_invocation_id) id: vec3u) {
  let o = id.z;
  let s = octaveSize(o) * CELL * f32(SIDE);
  let far = octaveSize(o) * REACH * ground.reach;
  let c = vec2i(floor(frame.camPos.xz / s)) - 16 + vec2i(id.xy);
  let mid = (vec2f(c) + 0.5) * s;
  let off = abs(mid - frame.camPos.xz);
  if (length(max(off - 0.5 * s, vec2f(0.0))) > far) { return; }
  let l = turfLevel(max(off.x, off.y) + s, 0.5);
  if (l == 2u && max(off.x, off.y) > 500.0) { return; }
  let uv = mid / (TURF_SIZE * turfCell(l));
  let y = textureSampleLevel(turfHeight, sLinearRepeat, uv, l, 0.0).r;
  let n = textureSampleLevel(turfShape, sLinearRepeat, uv, l, 0.0).rg * 2.0 - 1.0;
  // Room for the slope inside the tile and for shadows that fall into the picture.
  let r = 0.72 * s / sqrt(max(1.0 - dot(n, n), 0.12)) + octaveSize(o) * 4.0;
  let rel = relOf(vec3f(mid.x, y, mid.y));
  if (length(rel) - r > far || !sphereVisible(rel, r)) { return; }
  var any0 = 0.0;
  for (var i = 0u; i < 5u; i++) {
    let d = array<vec2f, 5>(vec2f(0.0), vec2f(-0.36), vec2f(0.36, -0.36), vec2f(-0.36, 0.36), vec2f(0.36))[i] * s;
    let v = textureSampleLevel(turfStone, sLinearRepeat, uv + d / (TURF_SIZE * turfCell(l)), l, 0.0);
    any0 = max(any0, max(v.r, v.a));
  }
  if (any0 < 0.004) { return; }
  let i = atomicAdd(&tiles.count, 1u);
  if (i < arrayLength(&tiles.list)) { tiles.list[i] = vec4i(i32(o), c.x, c.y, i32(l)); }
}
#endif

#if STONES
const SHAPES = @{SHAPES}u;
const ANGULAR = @{ANGULAR}u;   // shapes 0..ANGULAR-1 are broken rock, then ROUND rounded ones, then snow
const ROUND = @{ROUND}u;
const LISTS = @{LISTS}u;       // per shape: four levels and the shadow list
const CAPS = array<u32, LISTS>(@{CAPS});
const STARTS = array<u32, LISTS>(@{STARTS});
const PER_SHAPE = @{PER_SHAPE}u;

@group(3) @binding(0) var<storage, read> tiles: TilesRead;
@group(3) @binding(1) var<storage, read_write> args: array<DrawArgs, SHAPES * LISTS>;
@group(3) @binding(2) var<storage, read_write> rocks: array<Rock>;

fn emit(shape: u32, list: u32, r: Rock) {
  let n = atomicAdd(&args[shape * LISTS + list].instanceCount, 1u);
  if (n < CAPS[list]) { rocks[shape * PER_SHAPE + STARTS[list] + n] = r; }
}

fn quatMul(a: vec4f, b: vec4f) -> vec4f { return vec4f(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }
fn axisAngle(axis: vec3f, a: f32) -> vec4f { return vec4f(axis * sin(a * 0.5), cos(a * 0.5)); }

@compute @workgroup_size(64) fn stonesMain(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) i: u32) {
  let tile = tiles.list[wg.x];
  let o = u32(tile.x);
  let small = octaveSize(o);
  let cell = tile.yz * SIDE + vec2i(i32(i) % SIDE, i32(i) / SIDE);
  let r = rand4(cell, o * 11u + 5u);
  let p = (vec2f(cell) + 0.5 + (r.xy - 0.5) * 1.3) * small * CELL;
  let l = u32(tile.w);
  let uv = p / (TURF_SIZE * turfCell(l));
  let v = textureSampleLevel(turfStone, sLinearRepeat, uv, l, 0.0);
  let q = rand4(cell, o * 11u + 6u);

  // Small stones are more common than big ones inside an octave, too.
  let size = small * exp2(q.x * q.x * 0.9 + 0.1 * q.x);
  // Share of this octave in the mix around the typical size. Rubble has a long tail of fines, single blocks do not.
  let away = log2(size / stoneSize(v.g));
  let spread = select(1.5, 3.4, away < 0.0);
  let share = exp(-(away * away) / (2.0 * spread * spread));
  let snowy = v.a * exp(-(away + 1.0) * (away + 1.0) / 3.0) * 0.5 * (1.0 - smoothstep(0.35, 0.7, size));
  let rocky = 1.0 - pow(1.0 - min(v.r, 0.985), 1.35 * share);
  if (r.z >= rocky + snowy || size > 3.2) { return; }
  let snow = r.z >= rocky;

  // It rests on the lowest ground under it, so that nothing hovers over an edge.
  var y = surfaceHeight(p);
  if (size > 0.18) {
    let e = size * 0.38;
    y = min(y, 0.35 * y + 0.65 * min(min(surfaceHeight(p + vec2f(e, 0.0)), surfaceHeight(p - vec2f(e, 0.0))), min(surfaceHeight(p + vec2f(0.0, e)), surfaceHeight(p - vec2f(0.0, e)))));
  }
  var rel = relOf(vec3f(p.x, y, p.y));
  let d = length(rel);
  let far = small * REACH * ground.reach * (0.88 + 0.12 * r.w);
  let fade = 1.0 - smoothstep(0.80, 1.0, d / far);
  if (fade <= 0.0) { return; }
  let t = turfAt(p, l);
  let n = t.normal;

  // Lie: big blocks rest on their broad side, small ones in any way they stopped.
  let loose = 1.0 - smoothstep(0.25, 1.2, size);
  let tilt = mix(0.24, 1.5, loose) * (q.y * 2.0 - 1.0) + 0.0;
  let a = 6.2831853 * q.z; let b = 6.2831853 * q.w;
  var rot = quatMul(axisAngle(vec3f(cos(b), 0.0, sin(b)), tilt), axisAngle(vec3f(0.0, 1.0, 0.0), a));
  let lean = vec3f(n.z, 0.0, -n.x); // turns up into the ground normal
  let ll = length(lean);
  if (ll > 1e-3) { rot = quatMul(axisAngle(lean / ll, asin(min(ll, 1.0)) * 0.85), rot); }

  var shape: u32;
  let pick = fract(r.w * 37.7 + q.y * 11.3);
  if (snow) { shape = ANGULAR + ROUND + u32(pick * f32(SHAPES - ANGULAR - ROUND)); }
  else if (fract(q.x * 91.7) < v.b) { shape = ANGULAR + u32(pick * f32(ROUND)); }
  else { shape = u32(pick * f32(ANGULAR)); }
  shape = min(shape, SHAPES - 1u);

  // How deep it sits: rubble lies on rubble, a boulder in a meadow has sunk in.
  let old = textureSampleLevel(turfWoody, sLinearRepeat, uv, l, 0.0).a * step(2200.0, y); // snow around it
  let sink = mix(mix(-0.02, 0.30, q.w), 0.30 + 0.22 * q.w, max(smoothstep(0.15, 0.6, t.cover), select(0.8, 0.2, snow) * old));
  let half = size * 0.5;
  rel += n * (half * (0.62 - 1.5 * sink));

  // Colour of the place, a little lighter because the photo includes the gaps. In grass: the local limestone or gneiss.
  let high = smoothstep(2650.0, 3100.0, y);
  let own = mix(vec3f(0.33, 0.315, 0.285), vec3f(0.185, 0.165, 0.145), high);
  let g = smoothstep(0.05, 0.24, (t.albedo.g - 0.5 * (t.albedo.r + t.albedo.b)) / max(t.albedo.g, 1e-3));
  var tint = mix(t.albedo * 1.18, own, max(g, smoothstep(0.1, 0.5, old)));
  tint *= (0.78 + 0.44 * q.y) * mix(vec3f(1.05, 1.0, 0.93), vec3f(0.96, 1.0, 1.05), r.w);
  if (snow) { tint = vec3f(0.80, 0.82, 0.85) * (0.94 + 0.08 * q.y); }
  let moss = saturate1((1.0 - smoothstep(1500.0, 2100.0, y)) * (0.35 * t.cover + 0.9 * t.shade + 0.4 * t.wet)) * (0.4 + 0.6 * q.z);

  var k: Rock;
  k.rel = rel;
  k.rot = vec2u(pack2x16snorm(rot.xy), pack2x16snorm(rot.zw));
  k.size = pack2x16float(vec2f(half, 0.0)) | (u32(255.0 * fract(q.z * 7.7)) << 16u) | (select(0u, 1u, snow) << 24u);
  k.tint = pack4x8unorm(vec4f(sqrt(clamp(tint, vec3f(0.0), vec3f(1.0))), moss));
  k.info = pack4x8unorm(vec4f(n.xz * 0.5 + 0.5, old * 0.8, fade));
  let px = size * ground.pixels / max(d, 0.05);
  if (sphereVisible(rel, half * 1.7)) {
    emit(shape, select(select(select(3u, 2u, px > 15.0), 1u, px > 52.0), 0u, px > 190.0), k);
  }
  if (px > 9.0) { emit(shape, 4u, k); }
}
#endif
