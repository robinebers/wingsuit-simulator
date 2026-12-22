// Shading building blocks. No bindings.

const BRDF_PI = 3.14159265358979;

fn dGGX(nh: f32, a: f32) -> f32 { let a2 = a * a; let d = (nh * a2 - nh) * nh + 1.0; return a2 / (BRDF_PI * d * d); }
fn vSmith(nv: f32, nl: f32, a: f32) -> f32 {
  let a2 = a * a;
  return 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2) + 1e-5);
}
fn fSchlick(f0: vec3f, vh: f32) -> vec3f { let k = pow(1.0 - vh, 5.0); return f0 + (1.0 - f0) * k; }

/** GGX specular times N.L. Roughness is perceptual. */
fn specularGGX(n: vec3f, v: vec3f, l: vec3f, roughness: f32, f0: vec3f) -> vec3f {
  let h = normalize(v + l);
  let a = max(roughness * roughness, 0.002);
  let nl = max(dot(n, l), 0.0);
  let nv = max(dot(n, v), 1e-4);
  return fSchlick(f0, max(dot(v, h), 0.0)) * (dGGX(max(dot(n, h), 0.0), a) * vSmith(nv, nl, a) * nl);
}

/** Rough diffuse (Burley) including 1/pi, without N.L. */
fn diffuseBurley(nv: f32, nl: f32, vh: f32, roughness: f32) -> f32 {
  let f90 = 0.5 + 2.0 * roughness * vh * vh;
  return (1.0 + (f90 - 1.0) * pow(1.0 - nl, 5.0)) * (1.0 + (f90 - 1.0) * pow(1.0 - nv, 5.0)) / BRDF_PI;
}

/** Karis' analytic split-sum approximation. */
fn envBrdf(f0: vec3f, roughness: f32, nv: f32) -> vec3f {
  let r = roughness * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04);
  let a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
  let ab = vec2f(-1.04, 1.04) * a004 + r.zw;
  return f0 * ab.x + ab.y;
}
fn phaseHG(cosT: f32, g: f32) -> f32 { let g2 = g * g; return (1.0 - g2) / (4.0 * BRDF_PI * pow(1.0 + g2 - 2.0 * g * cosT, 1.5)); }
