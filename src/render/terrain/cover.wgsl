// Runs once per level at load: what covers the ground, averaged, with mips. Distant pixels cannot read single class ids.
//   r snow, g glacier ice, b lake water, a loose stone (scree, gravel, river bed)
@group(0) @binding(1) var classes: texture_2d<u32>;  // two per texel, see classTexel() in world.wgsl
@group(0) @binding(2) var cover: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8) fn coverMain(@builtin(global_invocation_id) id: vec3u) {
  let n = textureDimensions(cover);
  if (any(id.xy >= n)) { return; }
  let k = max(textureDimensions(classes).y / n.y, 1u);
  var sum = vec4f(0.0);
  for (var j = 0u; j < k; j++) { for (var i = 0u; i < k; i++) {
    let s = id.xy * k + vec2u(i, j);
    switch ((textureLoad(classes, vec2u(s.x >> 1u, s.y), 0).r >> ((s.x & 1u) * 4u)) & 15u) {
      case 2u: { sum.r += 1.0; }
      case 3u: { sum.g += 1.0; }
      case 8u: { sum.b += 1.0; }
      case 1u, 6u, 10u: { sum.a += 1.0; }
      default: {}
    }
  } }
  textureStore(cover, id.xy, sum / f32(k * k));
}
