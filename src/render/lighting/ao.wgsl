// Ground-truth ambient occlusion (Jimenez et al. 2016) at half resolution. It covers what the horizon map cannot see:
// creases, trees, houses, rocks, the folds of the suit. History is reprojected and mixed in the same pass; the resolve
// upsamples with depth weights.
#include "shaders/frame.wgsl"

#if PREP
@group(1) @binding(0) var gDepth: texture_depth_2d;
@group(1) @binding(1) var gNormal: texture_2d<f32>;
@group(1) @binding(2) var gVelocity: texture_2d<f32>;
@group(1) @binding(3) var outZ: texture_storage_2d<r32float, write>;       // distance along the view axis, 1e6 = sky
@group(1) @binding(4) var outNv: texture_storage_2d<rgba16float, write>;   // octahedral normal, motion
@group(1) @binding(5) var outFar: texture_storage_2d<r32float, write>;     // the distance of the farthest pixel of a group

/** Its depth as inverted bits, so that the smallest becomes the largest number. */
var<workgroup> deepest: atomic<u32>;

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) li: u32) {
  // The nearest of the four pixels keeps thin things alive.
  let top = vec2u(frame.renderSize) - 1u;
  var best = vec2u(0u);
  var d = -1.0;
  var far = 1.0;
  for (var i = 0u; i < 4u; i++) {
    let c = min(id.xy * 2u + vec2u(i & 1u, i >> 1u), top);
    let e = textureLoad(gDepth, c, 0);
    if (e > d) { d = e; best = c; }
    far = min(far, e);
  }
  atomicMax(&deepest, ~bitcast<u32>(far));
  workgroupBarrier();
  if (li == 0u) {
    let e = bitcast<f32>(~atomicLoad(&deepest));
    textureStore(outFar, group.xy, vec4f(select(1e6, frame.near / e, e > 0.0)));
  }
  textureStore(outZ, id.xy, vec4f(select(1e6, frame.near / d, d > 0.0)));
  textureStore(outNv, id.xy, vec4f(textureLoad(gNormal, best, 0).rg, textureLoad(gVelocity, best, 0).rg));
}
#endif

#if GTAO
@group(1) @binding(0) var inZ: texture_2d<f32>;
@group(1) @binding(1) var inNv: texture_2d<f32>;
@group(1) @binding(2) var history: texture_2d<f32>;
@group(1) @binding(3) var outAo: texture_storage_2d<rgba16float, write>;   // visibility, view distance, frames collected
@group(1) @binding(4) var<uniform> before: vec4f;                          // xy: size of the picture in the history

const SLICES = 2;
const STEPS = 5;

fn octDecodeAo(e: vec2f) -> vec3f {
  var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}
fn fastAcos(x: f32) -> f32 {
  let a = abs(x);
  let r = (-0.156583 * a + 1.5707963) * sqrt(max(1.0 - a, 0.0));
  return select(PI - r, r, x >= 0.0);
}

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = ceil(frame.renderSize * 0.5);
  if (any(id.xy >= vec2u(size))) { return; }
  let z = textureLoad(inZ, id.xy, 0).r;
  if (z > 1e5) { textureStore(outAo, id.xy, vec4f(1.0, z, 0.0, 0.0)); return; }
  let nv = textureLoad(inNv, id.xy, 0);
  let uv = (vec2f(id.xy) + 0.5) / size;
  let scale = frame.tanHalfFov * 2.0;                      // view-space metres per uv at distance 1, y up
  let toView = vec2f(scale.x, -scale.y);
  let p = vec3f((uv - 0.5) * toView * z, -z);
  let n = (frame.view * vec4f(octDecodeAo(nv.xy), 0.0)).xyz;
  let v = normalize(-p);

  // Metre-sized neighbourhood close by, house- and tree-sized further out. Fades where it shrinks to a few pixels.
  let radius = clamp(0.35 + 0.05 * z, 0.4, 9.0);
  let radiusPx = radius / (z * scale.y) * size.y;
  var ao = 1.0;
  if (radiusPx > 1.5) {
    let noise = textureLoad(blueNoiseTex, id.xy & vec2u(127u), 0).rg;
    let r = fract(noise + f32(frame.index % 1024u) * vec2f(0.6180339887, 0.7548776662));
    let reach = min(radiusPx, 96.0);
    let limit = reach / radiusPx * radius;
    let falloff = 1.0 / (0.6 * limit);
    var sum = 0.0;
    for (var s = 0; s < SLICES; s++) {
      let phi = (f32(s) + r.x) * (PI / f32(SLICES));
      let om = vec2f(cos(phi), sin(phi));
      let dir = vec3f(om, 0.0);
      let ortho = dir - dot(dir, v) * v;
      let axis = normalize(cross(ortho, v));
      let pn = n - axis * dot(n, axis);
      let pl = max(length(pn), 1e-4);
      let g = sign(dot(ortho, pn)) * fastAcos(clamp(dot(pn, v) / pl, -1.0, 1.0));
      let lowA = cos(g - 0.5 * PI);   // the surface itself hides everything beyond these two angles
      let lowB = cos(g + 0.5 * PI);
      var hA = lowA;
      var hB = lowB;
      for (var k = 0; k < STEPS; k++) {
        let q = (f32(k) + r.y) / f32(STEPS);
        let off = vec2f(om.x, -om.y) * (q * q * reach + 1.0);
        for (var side = 0; side < 2; side++) {
          let c = vec2f(id.xy) + 0.5 + select(-off, off, side == 0);
          if (any(c < vec2f(0.0)) || any(c >= size)) { continue; }
          let sz = textureLoad(inZ, vec2u(c), 0).r;
          let cc = (floor(c) + 0.5) / size;
          let delta = vec3f((cc - 0.5) * toView * sz, -sz) - p;
          let len = length(delta);
          let w = clamp((limit - len) * falloff, 0.0, 1.0);
          let h = dot(delta, v) / max(len, 1e-4);
          if (side == 0) { hB = max(hB, mix(lowB, h, w)); } else { hA = max(hA, mix(lowA, h, w)); }
        }
      }
      let a0 = -fastAcos(clamp(hA, -1.0, 1.0));
      let a1 = fastAcos(clamp(hB, -1.0, 1.0));
      let sg = sin(g);
      let cg = cos(g);
      sum += pl * 0.25 * ((cg + 2.0 * a0 * sg - cos(2.0 * a0 - g)) + (cg + 2.0 * a1 * sg - cos(2.0 * a1 - g)));
    }
    ao = mix(1.0, clamp(sum / f32(SLICES), 0.0, 1.0), smoothstep(1.5, 5.0, radiusPx));
  }

  // Temporal accumulation: the same surface is recognised by its distance to last frame's camera.
  var count = 0.0;
  let prevUv = uv - nv.zw;
  if (frame.cut < 0.5 && all(prevUv > vec2f(0.0)) && all(prevUv < vec2f(1.0))) {
    let rel = frame.camFwd * z + frame.camRight * p.x + frame.camUp * p.y;
    let expected = (frame.prevViewProj * vec4f(rel + frame.camDelta, 1.0)).w;
    let st = prevUv * before.xy - 0.5;
    let b = floor(st);
    let f = st - b;
    var acc = vec2f(0.0);
    var wsum = 0.0;
    for (var i = 0; i < 4; i++) {
      let o = vec2f(f32(i & 1), f32(i >> 1));
      let h = textureLoad(history, vec2u(clamp(b + o, vec2f(0.0), before.xy - 1.0)), 0);
      let bw = mix(1.0 - f.x, f.x, o.x) * mix(1.0 - f.y, f.y, o.y);
      let w = bw * select(0.0, 1.0, abs(h.g - expected) < 0.06 * expected + 0.05);
      acc += vec2f(h.r, h.b) * w;
      wsum += w;
    }
    if (wsum > 0.05) {
      count = min(acc.y / wsum, 15.0);
      ao = mix(acc.x / wsum, ao, 1.0 / (count + 1.0));
    }
  }
  textureStore(outAo, id.xy, vec4f(ao, z, count + 1.0, 0.0));
}
#endif
