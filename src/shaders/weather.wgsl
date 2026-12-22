#include "shaders/frame.wgsl"
#include "shaders/noise.wgsl"
#include "shaders/gbuffer.wgsl"
// Shared weather effects: windAt, freshSnowAt, wetnessAt, precipitationAt, applyWeather. frame.weather has the raw values.
#include "render/weather/api.wgsl"
