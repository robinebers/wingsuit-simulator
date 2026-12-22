// One triangle that covers the screen. uv is 0..1 with y down.
struct FsIn { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn vsFullscreen(@builtin(vertex_index) i: u32) -> FsIn {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return FsIn(vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
}
