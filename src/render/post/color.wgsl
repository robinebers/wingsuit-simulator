// Everything between exposed linear light and display values, baked into a 3D table. Included by the baker (grade.wgsl), and
// by final.wgsl for the shaper and the output encodings.

const LUT = @{LUT}.0;
/** Mid grey. 1 is the light at which a camera sensor clips. */
const MID = 0.10;
/** The table covers these stops around mid grey. Keep in sync with look.ts. */
const LUT_LOW = -9.0;
const LUT_HIGH = 7.5;

/** Exposed linear colour to table coordinates 0..1. */
fn shaper(c: vec3f) -> vec3f { return (log2(max(c, vec3f(1e-6)) / MID) - LUT_LOW) / (LUT_HIGH - LUT_LOW); }
fn unshaper(t: vec3f) -> vec3f { return MID * exp2(t * (LUT_HIGH - LUT_LOW) + LUT_LOW); }

fn srgbEncode(c: vec3f) -> vec3f {
  let a = abs(c);
  return sign(c) * select(1.055 * pow(a, vec3f(1.0 / 2.4)) - 0.055, a * 12.92, a <= vec3f(0.0031308));
}
fn srgbDecode(c: vec3f) -> vec3f {
  let a = abs(c);
  return sign(c) * select(pow((a + 0.055) / 1.055, vec3f(2.4)), a / 12.92, a <= vec3f(0.04045));
}

const REC709_TO_P3 = mat3x3f(
  0.8224621, 0.0331941, 0.0170827,
  0.1775380, 0.9668058, 0.0723974,
  0.0000000, 0.0000000, 0.9105199);
const P3_TO_REC709 = mat3x3f(
  1.2249401, -0.0420569, -0.0196376,
  -0.2249404, 1.0420571, -0.0786361,
  0.0000000, 0.0000000, 1.0982735);

// OKLab (Ottosson 2020), linear Rec.709 in and out.
fn toOklab(c: vec3f) -> vec3f {
  let lms = mat3x3f(0.4122214708, 0.2119034982, 0.0883024619, 0.5363325363, 0.6806995451, 0.2817188376, 0.0514459929, 0.1073969566, 0.6299787005) * c;
  let l = sign(lms) * pow(abs(lms), vec3f(1.0 / 3.0));
  return mat3x3f(0.2104542553, 1.9779984951, 0.0259040371, 0.7936177850, -2.4285922050, 0.7827717662, -0.0040720468, 0.4505937099, -0.8086757660) * l;
}
fn fromOklab(c: vec3f) -> vec3f {
  let l = mat3x3f(1.0, 1.0, 1.0, 0.3963377774, -0.1055613458, -0.0894841775, 0.2158037573, -0.0638541728, -1.2914855480) * c;
  return mat3x3f(4.0767416621, -1.2684380046, -0.0041960863, -3.3077115913, 2.6097574011, -0.7034186147, 0.2309699292, -0.3413193965, 1.7076147010) * (l * l * l);
}
