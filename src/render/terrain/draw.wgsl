// The mesh of the ground in the G-buffer pass. Leaves what terrain.wgsl needs to know: the normal of the undisplaced ground and the
// share and projection plane of the laser field.
#include "shaders/gbuffer.wgsl"
#include "render/terrain/vertex.wgsl"

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) normal: vec3f,
  @location(2) rock: vec2f,
#if DEBUG_LOD
  @location(3) @interpolate(flat) level: u32,
#endif
}

@vertex fn vs(v: VertexIn) -> VertexOut {
  let c = chunkVertex(v);
  var out: VertexOut;
  out.pos = frame.viewProj * vec4f(curve(c.rel), 1.0);
  out.rel = c.rel;
  out.normal = mix(octDecode(v.normals.xy), octDecode(v.normals.zw), c.slide);
  out.rock = mix(v.rock.xy, v.rock.zw, c.slide);
#if DEBUG_LOD
  out.level = chunks[v.instance].level;
#endif
  return out;
}

@fragment fn fs(in: VertexOut) -> GBuffer {
#if DEBUG_LOD
  var s = defaultSurface();
  s.albedo = 0.1 + 0.35 * (0.5 + 0.5 * cos(6.2832 * (f32(in.level) * 0.381966 + vec3f(0.0, 0.33, 0.67))));
  s.normal = normalize(cross(dpdy(in.rel), dpdx(in.rel)));
  s.velocity = staticMotion(in.rel);
  return packGBuffer(s);
#else
  return GBuffer(vec4f(0.0), octEncode(normalize(in.normal)), vec4f(in.rock.x, f32(SHADE_TERRAIN) / 255.0, in.rock.y, 0.0), staticMotion(in.rel));
#endif
}
