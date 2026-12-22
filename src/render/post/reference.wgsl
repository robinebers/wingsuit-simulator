#include "render/post/post.wgsl"

// Tests only (module.startReference): the picture an infinitely patient camera would take. Averages many jittered frames in
// linear light, without reprojection. When the camera moves along its path between the samples this is true motion blur.

@group(2) @binding(1) var<storage, read> exposure: Exposure;
@group(2) @binding(2) var hdr: texture_2d<f32>;
@group(2) @binding(3) var<storage, read_write> sums: array<vec4f>;
@group(2) @binding(4) var output: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(vec2f(id.xy) >= frame.displaySize)) { return; }
  let p = outputToSource((vec2f(id.xy) + 0.5) * frame.invDisplaySize) * frame.renderSize + jitterPx();
  let ip = vec2i(floor(p));
  let last = vec2i(frame.renderSize) - 1;
  var sum = vec4f(0.0);
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let q = ip + vec2i(x, y);
      let d = vec2f(q) + 0.5 - p;
      let c = clamp(textureLoad(hdr, clamp(q, vec2i(0), last), 0).rgb * exposure.now, vec3f(0.0), vec3f(4000.0));
      sum += vec4f(c, 1.0) * exp(-2.6 * post.ratio * post.ratio * dot(d, d));
    }
  }
  let i = id.y * u32(frame.displaySize.x) + id.x;
  sums[i] += sum;
  let c = sums[i].rgb / max(sums[i].a, 1e-6);
  textureStore(output, id.xy, vec4f(toYCoCg(compress(c)), 64.0));
}
