/** One stone, 32 bytes. */
struct Rock {
  rel: vec3f,   // centre
  size: u32,    // f16 half of its largest extent in metres, 8 bits random, 8 bits kind (1 snow)
  rot: vec2u,   // quaternion, 4 x snorm16
  tint: u32,    // rgb sqrt(mean albedo), a moss
  info: u32,    // 2 x 8 bits ground normal xz, 8 bits snow on top, 8 bits fade
}
