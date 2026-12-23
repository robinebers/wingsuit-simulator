// Sky light for everything: 256 directions around the camera with coarse clouds, reduced to spherical harmonics.
//   DIRS  radiance of sky and clouds, without the ground        SUM  irradiance coefficients for skyIrradiance(), smoothed over time
#if DIRS
#include "shaders/light.wgsl"
#include "render/sky/cloud_light.wgsl"
struct Ray { light: vec4f, dir: vec4f } // a of light = cloud transmittance
@group(2) @binding(1) var<storage, read_write> rays: array<Ray, 256>;

@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = f32(id.x);
  // Fibonacci sphere, turned a little every frame so that the average over time is denser.
  let spin = fract(f32(frame.index % 1024u) * 0.61803398875);
  let y = 1.0 - 2.0 * (i + fract(spin * 7.0)) / 256.0;
  let a = (i + spin) * 2.39996323;
  let dir = vec3f(cos(a) * sqrt(max(0.0, 1.0 - y * y)), y, sin(a) * sqrt(max(0.0, 1.0 - y * y)));
  let c = dot(dir, frame.sunDir);
  var l: CloudSky;
  l.sun = skyClearSun(vec3f(0.0, 2950.0, 0.0));
  l.up = vec3f(skySH[0].w, skySH[1].w, skySH[2].w);
  l.down = vec3f(skySH[3].w, skySH[4].w, skySH[5].w);
  l.peak = min(phaseMie(multiScatterLut, sLinearClamp, c, 0.0), vec3f(1.5));
  l.broad = henyey(c, 0.62) * 0.75 + henyey(c, -0.12) * 0.25;
  var tr = 1.0;
  var lum = vec3f(0.0);
  var t = 0.0;
  var ds = 25.0;
  if (frame.weather.cloudCover > 0.0) {
    for (var k = 0; k < 26; k++) {
      let p = frame.camPos + dir * (t + ds * 0.5);
      if ((dir.y > 0.0 && p.y > skyU.volY.w) || (dir.y < 0.0 && p.y < skyU.volY.x) || tr < 0.01) { break; }
      let uvw = volumeUvw(p);
      let e = textureSampleLevel(lightB, sLinearClamp, uvw, 0.0);
      if (e.g > 0.002 && p.y < skyU.volY.w && p.y > skyU.volY.x) {
        let la = textureSampleLevel(lightA, sLinearClamp, uvw, 0.0);
        let seg = exp(-e.g * EXT_SCALE * ds);
        lum += tr * (1.0 - seg) * (cloudRadiance(l, decodeTau(la.rgb), -log(max(e.b, 0.0025)) / TAU_K, e.r, 0.6, 2.0) + flashRadiance(p));
        tr *= seg;
      }
      t += ds;
      ds *= 1.22;
    }
  }
  rays[id.x] = Ray(vec4f(lum, tr), vec4f(dir, 0.0));
  if (dir.y > -0.02) { rays[id.x].light = vec4f(lum + tr * skyRadiance(dir), tr); }
}
#endif

#if SUM
#include "render/sky/common.wgsl"
struct Ray { light: vec4f, dir: vec4f }
struct Clear { up: vec4f, down: vec4f }
@group(2) @binding(1) var<storage, read> rays: array<Ray, 256>;
@group(2) @binding(2) var<storage, read_write> sh: array<vec4f, 9>;
@group(2) @binding(3) var skyTex: texture_2d<f32>;
@group(2) @binding(4) var transTex: texture_2d<f32>;
#include "render/sky/atmosphere.wgsl"

/** Nine coefficients and the sky behind the clouds, of a few rays and of all. */
const SUMS = 10u;
var<workgroup> some: array<array<vec3f, SUMS>, 64>;
var<workgroup> all_: array<vec3f, SUMS>;

@compute @workgroup_size(64) fn main(@builtin(local_invocation_index) li: u32) {
  // Everything after this pass waits for it. One invocation alone would take 1.5 ms in Safari.
  var c = array<vec3f, SUMS>();
  for (var i = li; i < 256u; i += 64u) {
    let n = rays[i].dir.xyz;
    let r = rays[i].light.rgb;
    c[0] += r;
    c[1] += r * n.y; c[2] += r * n.z; c[3] += r * n.x;
    c[4] += r * (n.x * n.y); c[5] += r * (n.y * n.z); c[6] += r * (3.0 * n.z * n.z - 1.0); c[7] += r * (n.x * n.z); c[8] += r * (n.x * n.x - n.y * n.y);
    // The sky behind the clouds, which is what lights their tops.
    if (n.y > 0.0) {
      let uv = (skyViewUv(frame.camPos.y * 0.001, n, frame.sunDir) * (SKY_SIZE - 1.0) + 0.5) / vec2f(SKY_SIZE.x, SKY_SIZE.y * 2.0);
      c[9] += (textureSampleLevel(skyTex, sLinearClamp, uv, 0.0).rgb + textureSampleLevel(skyTex, sLinearClamp, uv + vec2f(0.0, 0.5), 0.0).rgb * phaseAerosol(dot(n, frame.sunDir))) * n.y;
    }
  }
  some[li] = c;
  workgroupBarrier();
  if (li < SUMS) {
    var s = vec3f(0.0);
    for (var i = 0u; i < 64u; i++) { s += some[i][li]; }
    all_[li] = s;
  }
  workgroupBarrier();
  if (li > 0u) { return; }
  // Solid angle of a sample, basis constants squared and the cosine lobe (pi, 2 pi / 3, pi / 4).
  let k = 4.0 * PI / 256.0;
  let b = array<f32, 9>(0.0795775 * PI, 0.2387324 * 2.0943951, 0.2387324 * 2.0943951, 0.2387324 * 2.0943951, 1.1936621 * 0.7853982, 1.1936621 * 0.7853982, 0.0994718 * 0.7853982, 1.1936621 * 0.7853982, 0.2984155 * 0.7853982);
  var up = all_[9] * k / PI;
  let sun = clearSun(transTex, sLinearClamp, 1.2, frame.sunDir.y) * max(frame.sunDir.y, 0.0);
  var down = ATM_ALBEDO * 0.85 / PI * (sun * (1.0 - 0.75 * frame.weather.cloudCover) + up * PI);
  // Flanks in the shade of a broken field face the sunlit flanks of other clouds.
  let field = clearSun(transTex, sLinearClamp, 2.7, frame.sunDir.y) * frame.weather.cloudCover * (1.0 - frame.weather.cloudCover);
  up += field * 0.045;
  down += field * 0.085;
  let extra = array<f32, 9>(up.r, up.g, up.b, down.r, down.g, down.b, 0.0, 0.0, 0.0);
  let here = clearSun(transTex, sLinearClamp, frame.camPos.y * 0.001, frame.sunDir.y);   // sunAtCamera() in api.wgsl
  let mixIn = select(0.06, 1.0, frame.cut > 0.5 || sh[0].r <= 0.0);
  for (var i = 0; i < 9; i++) { sh[i] = mix(sh[i], vec4f(all_[i] * k * b[i], extra[i]), mixIn); }
  for (var i = 0; i < 3; i++) { sh[6 + i].w = here[i]; }
}
#endif
