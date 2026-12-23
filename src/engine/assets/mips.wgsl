// Mip filters as fragment shaders, so any renderable format works and textures need no storage usage (which would
// switch off their lossless compression on Apple GPUs). Everything reads with textureLoad: 16 bit unorm cannot be filtered.

struct Region {
  offset: vec2f,  // source position = (output position - dst) * scale + offset, in texels
  scale: vec2f,   // source size / output size, 2 except next to odd sizes
  dst: vec2f,     // first output texel of the job
  wrap: f32,      // 1 for textures that repeat
  light: f32,     // colour to be stored sRGB encoded: 1 when the source gives linear light, 2 when it is encoded itself. 0 for anything else
  lo: vec2f,      // texels the kernel may read, inclusive
  hi: vec2f,
}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> U: Region;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, 1.0 - f32(i & 2u) * 2.0, 0.0, 1.0);
}

fn toLinear(c: vec3f) -> vec3f { return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)); }
fn toSrgb(c: vec3f) -> vec3f { return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308)); }

fn texel(p: vec2f) -> vec4f {
  let n = U.hi - U.lo + 1.0;
  let q = select(clamp(p, U.lo, U.hi), U.lo + (p - U.lo) - floor((p - U.lo) / n) * n, U.wrap == 1.0);
  let c = textureLoad(src, vec2i(q), 0);
  if (U.light == 2.0) { return vec4f(toLinear(c.rgb), c.a); }
  return c;
}

/** Lanczos kernel with two lobes, x in output texels. */
fn lanczos2(x: vec4f) -> vec4f {
  let a = max(abs(x) * 3.14159265, vec4f(1e-4));
  return select(vec4f(0), 2.0 * sin(a) * sin(a * 0.5) / (a * a), abs(x) < vec4f(2.0));
}

/** Sharp, low aliasing reduction: 8 x 8 texels at the usual 2 : 1. */
@fragment fn sharp(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let c = (pos.xy - U.dst) * U.scale + U.offset;
  let first = floor(c - 0.5) - 3.0;
  let i = vec4f(0, 1, 2, 3);
  let x0 = lanczos2((first.x + i + 0.5 - c.x) / U.scale.x);
  let x1 = lanczos2((first.x + i + 4.5 - c.x) / U.scale.x);
  let y0 = lanczos2((first.y + i + 0.5 - c.y) / U.scale.y);
  let y1 = lanczos2((first.y + i + 4.5 - c.y) / U.scale.y);
  var sum = vec4f(0);
  for (var j = 0; j < 8; j++) {
    var row = vec4f(0);
    for (var k = 0; k < 8; k++) {
      row += texel(first + vec2f(f32(k), f32(j))) * select(x1[k & 3], x0[k & 3], k < 4);
    }
    sum += row * select(y1[j & 3], y0[j & 3], j < 4);
  }
  sum = clamp(sum / (dot(x0 + x1, vec4f(1)) * dot(y0 + y1, vec4f(1))), vec4f(0), vec4f(1));
  if (U.light > 0.0) { return vec4f(toSrgb(sum.rgb), sum.a); }
  return sum;
}

/** Plain mean of the covered texels. The last row and column of odd sizes count towards their neighbour. */
@fragment fn average(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let p = floor(pos.xy - U.dst);
  let a = floor(p * U.scale);
  let b = max(floor((p + 1.0) * U.scale), a + 1.0);
  var sum = vec4f(0);
  for (var y = a.y; y < b.y; y += 1.0) { for (var x = a.x; x < b.x; x += 1.0) { sum += texel(U.lo + vec2f(x, y)); } }
  return sum / ((b.x - a.x) * (b.y - a.y));
}
