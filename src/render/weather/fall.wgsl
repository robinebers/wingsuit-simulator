// Falling snow and rain near the camera: what the move and the draw pass share.
//
// Three boxes of particles are nested around the camera: fine and close, middle, wide and thin. Each particle lives in a box
// that repeats endlessly through the world, so it stays where it is in the air while the camera flies through.

const LAYERS = 3u;
const FIRST = array<u32, 4>(0u, @{N0}u, @{N1}u, @{N2}u);  // first particle of each layer, then the end

struct Layer {
  cam: vec3f,      // camera position inside the repeating box
  edge: f32,       // edge of the box in metres
  centre: vec3f,   // middle of the box relative to the camera, pushed ahead of the lens
  count: f32,      // particles in use
  near: vec2f,     // metres over which the layer fades in
  scale: f32,      // drawn size of a flake compared with a real one
  stands: f32,     // how many real flakes one particle stands for
}
struct Fall {
  layers: array<Layer, 3>,
  step: f32,       // simulated seconds since the last frame
  shutter: f32,    // exposure time / frame time, for flakes
  time: f32,       // simulated seconds, wrapped
  amount: f32,     // 0..1 what falls here
  eddy: vec4f,     // phases of the large (xy) and small (zw) eddies that drift with the wind
  epoch: f32,
  fresh: f32,      // 1: velocities are unknown (first frame, camera cut after a pause)
  boost: f32,      // for tests
  shutterRain: f32,
}

/** One particle on screen. Pixels are render pixels, y up. */
struct Drawn {
  centre: vec2f,   // NDC
  axis: vec2f,     // unit vector along the streak
  len: f32,        // length of the streak in pixels
  size: f32,       // diameter in pixels
  area: f32,       // how much of the picture it covers, in square pixels
  depth: f32,      // reverse-Z
  light: vec3f,    // radiance, kcd/m2
  kind: u32,       // picture in the atlas, 0xffff for rain and for everything too small to show one
  spanA: vec2f,    // the flake's own two axes on screen, for the picture
  spanB: vec2f,
}
