// Lowest ground under the overhangs of the laser-scanned walls, on the L1 raster grid (cliffFloor.ts). The including file declares
// cliffTex. There the height raster hangs like a curtain in front of the real rock and must not keep sun and sky off it.
fn underCurtain(c: vec2i, h: f32) -> f32 {
  let q = c - vec2i(@{CLIFF_X}, @{CLIFF_Y});
  if (any(q < vec2i(0)) || any(q >= vec2i(textureDimensions(cliffTex)))) { return h; }
  let f = textureLoad(cliffTex, q, 0).r;
  return select(h, min(h, f), f > -1.0e4);
}
