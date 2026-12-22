// Turns the blade counts of a frame into draws and decides how much of the grass the next frame may keep.
struct DrawArgs { indexCount: u32, instanceCount: u32, firstIndex: u32, baseVertex: u32, firstInstance: u32 }
@group(0) @binding(0) var<storage, read_write> args: array<DrawArgs, 8>;
@group(0) @binding(1) var<storage, read_write> keep: f32;

@compute @workgroup_size(1) fn main() {
  let caps = array<u32, 4>(@{CAP0}u, @{CAP1}u, @{CAP2}u, @{CAP3}u);
  let indices = array<u32, 4>(33u, 21u, 9u, 3u);
  // Demand is what would have been drawn without thinning. Blades are thinned by rank, evenly everywhere, before a level of
  // detail runs out of room, otherwise whole tiles would go bald. This also caps the cost of the grass.
  var room = 1.0;
  for (var i = 0u; i < 4u; i++) {
    let n = args[i].instanceCount;
    room = min(room, 0.96 * f32(caps[i]) * max(keep, 0.05) / max(f32(n), 1.0));
    let m = min(n, caps[i]);
    args[4u + i].instanceCount = m / @{STEP}u;
    // The index (or, for the last level, vertex) buffer repeats one blade, so all blades are one instance.
    args[i].indexCount = m * indices[i];
    args[i].instanceCount = 1u;
  }
  keep = select(mix(keep, room, 0.12), room, room < keep * 0.97);
}
