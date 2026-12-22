// Motion vectors for the sky and for pixels covered by cloud, so that motion blur and temporal AA follow them.
#include "shaders/frame.wgsl"
#include "shaders/fullscreen.wgsl"
@group(1) @binding(0) var cloudColor: texture_2d<f32>;
@group(1) @binding(1) var cloudDist: texture_2d<f32>;
@fragment fn fs(in: FsIn) -> @location(0) vec2f {
  let id = vec2u(in.pos.xy);
  let d = textureLoad(cloudDist, id, 0).rg;
  let covered = 1.0 - textureLoad(cloudColor, id, 0).a;
  if (d.g < 9e5 && covered < 0.5) { discard; }
  let far = select(d.r, 60000.0, covered < 0.02);
  let drift = vec3f(frame.weather.windDir.x, 0.0, frame.weather.windDir.y) * frame.weather.windSpeed * frame.dt;
  let rel = uncurve(rayDir(in.uv) * far);
  return motionVector(rel, rel + frame.camDelta - drift * select(0.0, 1.0, covered >= 0.02));
}
