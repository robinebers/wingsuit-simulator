// How thick the cloud is around the camera, read back by the CPU for state.inCloud (sound, turbulence, lens).
#include "render/sky/clouds.wgsl"
@group(2) @binding(1) var<storage, read_write> result: array<f32, 4>;
@compute @workgroup_size(1) fn main() {
  var sum = 0.0;
  var most = 0.0;
  for (var i = 0; i < 12; i++) {
    let a = f32(i) * 2.39996323;
    let o = frame.camFwd * (f32(i) * 1.6) + (frame.camRight * cos(a) + frame.camUp * sin(a)) * (1.0 + f32(i) * 0.35);
    let p = frame.camPos + o;
    let d = cloudAt(p, envAt(p.xz), 0.4).ext / EXT_MAX;
    sum += d / 12.0;
    most = max(most, d);
  }
  result[0] = saturate(sum * 1.6);
  result[1] = most;
  result[2] = frame.time;
  result[3] = 1.0;
}
