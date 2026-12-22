#include "render/buildings/facade.wgsl"
#include "render/buildings/roof.wgsl"

struct VIn {
  @location(0) pos: vec3f,
  @location(1) oct: vec2f,
  @location(2) uv: vec2i,
  @location(3) id: u32,      // face 0..19, cell 20..31
}
struct VOut {
  @builtin(position) clip: vec4f,
  @location(0) rel: vec3f,
  @location(1) uv: vec2f,
  @location(2) normal: vec3f,
  @location(3) @interpolate(flat) face: u32,
}

@vertex fn vs(i: VIn) -> VOut {
  var o: VOut;
  o.rel = i.pos + cells[i.id >> 20u].xyz;
  o.clip = frame.viewProj * vec4f(curve(o.rel), 1.0);
  o.uv = vec2f(i.uv) * 0.01;
  o.normal = octDecode(i.oct);
  o.face = i.id & 0xfffffu;
  return o;
}

@fragment fn fs(i: VOut) -> GBuffer {
  let fw = (abs(dpdx(i.uv)) + abs(dpdy(i.uv))) * exp2(frame.mipBias);
  let f = faces[i.face];
  let grad = vec4f(dpdx(i.uv), dpdy(i.uv)) * exp2(frame.mipBias);
  let h = houses[f.ids & 0xffffu];
  let ty = (f.ids >> 16u) & 15u;
  let N = normalize(i.normal);
  let dist = length(i.rel);
  // face frame: x along, y up the slope, z out
  let T = select(N, -N, ty == T_SOFFIT);
  var up = vec3f(0.0, 1.0, 0.0) - T * T.y;
  up = select(vec3f(0.0, 0.0, -1.0), normalize(up), dot(up, up) > 1e-5);
  let U = cross(up, T);
  let view = -i.rel / dist;
  var m: Mat;
  switch (ty) {
    case T_WALL, T_GABLE: {
      m = facade(readWall(f, h), h, i.uv, vec3f(dot(view, U), dot(view, up), dot(view, N)), vec3f(dot(frame.sunDir, U), dot(frame.sunDir, up), dot(frame.sunDir, N)), fw, dist);
    }
    case T_ROOF: { m = roofMat(f, h, i.uv, fw, N, photoRatio(f, i.uv, grad)); }
    case T_FLAT: {
      let finish = (f.ids >> 20u) & 255u;
      if (finish == F_DECK || finish == F_STEEL || finish == F_ROAD || finish == F_RAIL) { m = deckMat(f, h, i.uv, fw); } else { m = roofMat(f, h, i.uv, fw, N, photoRatio(f, i.uv, grad)); }
    }
    case T_SOFFIT: { m = soffitMat(f, h, i.uv, fw); }
    case T_FASCIA: { m = fasciaMat(f, h, i.uv, fw); }
    default: { m = timber(i.uv.yx, fw.yx, 0.2, linearColor(h.wood), 3.0, 0.7, 0.01); m.normal = m.normal.yxz; }
  }
  var s = defaultSurface();
  s.albedo = clamp(m.albedo, vec3f(0.004), vec3f(0.85));
  s.normal = normalize(U * m.normal.x + up * m.normal.y + N * m.normal.z);
  s.roughness = clamp(m.rough, 0.03, 1.0);
  s.occlusion = m.occ;
  s.shade = m.shade;
  s.custom = m.custom;
  s.velocity = staticMotion(i.rel);
  return packGBuffer(s);
}
