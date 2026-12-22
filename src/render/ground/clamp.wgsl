// Keeps the instance counts of a list of indirect draws within their buffers.
@group(0) @binding(0) var<storage, read_write> args: array<array<u32, 5>, @{BINS}u>;
@compute @workgroup_size(1) fn main() {
  let caps = array<u32, @{BINS}u>(@{CAPS});
  for (var i = 0u; i < @{BINS}u; i++) { args[i][1] = min(args[i][1], caps[i]); }
#if DOTS
  // The last draw of the plants is the flower dots: six vertices each, not indexed.
  args[@{DOTS}u] = array<u32, 5>(args[@{DOTS}u][1] * 6u, 1u, 0u, 0u, 0u);
#endif
}
