/**
 * Plain, fixed lighting for judging the terrain on its own: sun with ray-marched shadows, sky and bounce light, haze, filmic
 * tone curve and a simple temporal filter. Independent of the lighting, sky and post modules, which change all the time.
 */
import type { Module } from '../../../src/engine/engine';
import { compose } from '../../../src/engine/wgsl';

const LIGHT = /* wgsl */ `
@group(1) @binding(0) var gAlbedo: texture_2d<f32>;
@group(1) @binding(1) var gNormal: texture_2d<f32>;
@group(1) @binding(2) var gMaterial: texture_2d<f32>;
@group(1) @binding(3) var gDepth: texture_depth_2d;
@group(1) @binding(4) var hdrOut: texture_storage_2d<rgba16float, write>;

fn octDecode(e: vec2f) -> vec3f {
  var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}
fn ign(p: vec2f) -> f32 { let q = p + 5.588238 * f32(frame.index % 64u); return fract(52.9829189 * fract(0.06711056 * q.x + 0.00583715 * q.y)); }

fn sky(dir: vec3f) -> vec3f {
  let h = max(dir.y, 0.0);
  let c = mix(vec3f(6.4, 7.4, 8.4), vec3f(0.95, 2.1, 5.0), pow(h, 0.42));
  let s = max(dot(dir, frame.sunDir), 0.0);
  return c + vec3f(9.0, 7.5, 5.5) * pow(s, 12.0) * 0.35;
}

/** Long shadows from the height rasters. */
fn terrainShadow(p: vec3f, n: vec3f, jitter: f32) -> f32 {
  let l = frame.sunDir;
  var t = 6.0;
  var vis = 1.0;
  let q = p + n * (2.0 + 0.004 * length(p - frame.camPos));  // distant meshes are coarse and dip below the raster
  for (var i = 0; i < 56; i++) {
    let r = q + l * t * (0.92 + 0.16 * jitter);
    if (r.y > 4200.0) { break; }
    let h = groundHeight(r.xz);
    vis = min(vis, 0.5 + (r.y - h) / (t * 0.0093));
    if (vis <= 0.0) { return 0.0; }
    t *= 1.115;
    t += 0.6;
  }
  return smoothstep(0.0, 1.0, vis);
}
/** Short shadows from the depth buffer. */
fn contactShadow(rel: vec3f, n: vec3f, jitter: f32) -> f32 {
  let d = length(rel);
  let far = min(d * 0.16, 26.0);
  let start = rel + n * d * 0.0012;
  for (var i = 0; i < 28; i++) {
    let k = (f32(i) + jitter) / 28.0;
    let r = start + frame.sunDir * far * k * k;
    let c = frame.viewProjNoJitter * vec4f(curve(r), 1.0);
    if (c.w <= 0.0) { return 1.0; }
    let uv = c.xy / c.w * vec2f(0.5, -0.5) + 0.5;
    if (any(uv < vec2f(0.0)) || any(uv >= vec2f(1.0))) { return 1.0; }
    let z = frame.near / max(textureLoad(gDepth, vec2u(uv * frame.renderSize), 0), 1e-9);
    let behind = c.w - z;
    if (behind > c.w * 0.0008 && behind < max(0.35, far * k * 0.6)) { return 0.0; }
  }
  return 1.0;
}

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= vec2u(frame.renderSize))) { return; }
  let uv = (vec2f(id.xy) + 0.5) * frame.invRenderSize;
  let depth = textureLoad(gDepth, id.xy, 0);
  let dir = rayDir(uv);
  if (depth == 0.0) { textureStore(hdrOut, id.xy, vec4f(sky(dir) + 5000.0 * smoothstep(0.99996, 0.99999, dot(dir, frame.sunDir)), 1.0)); return; }
  let rel = relFromDepth(uv, depth);
  let p = rel + frame.camPos;
  let a = textureLoad(gAlbedo, id.xy, 0);
  let m = textureLoad(gMaterial, id.xy, 0);
  let shade = u32(m.g * 255.0);
  let n = octDecode(textureLoad(gNormal, id.xy, 0).rg);
  let v = normalize(-rel);
  let l = frame.sunDir;
  let j = ign(vec2f(id.xy));
  var nl = max(dot(n, l), 0.0);
  let vis = terrainShadow(p, n, j) * contactShadow(rel, n, fract(j * 7.31));
  let sun = vec3f(108.0, 99.0, 88.0);
  let h = normalize(v + l);
  var c = vec3f(0.0);
  // Diffuse. Snow and ice wrap a little light around the terminator.
  let snow = select(0.0, m.b, shade == 1u || shade == 5u);
  let wrapped = mix(nl, saturate((dot(n, l) + 0.35) / 1.35), snow * 0.6);
  c += a.rgb * sun * wrapped * vis / PI;
  // Specular.
  let rough = max(m.r * m.r, 0.002);
  let nh = max(dot(n, h), 0.0); let nv = max(dot(n, v), 1e-3); let vh = max(dot(v, h), 0.0);
  let a2 = rough * rough; let dd = (nh * a2 - nh) * nh + 1.0;
  let f0 = 0.08 * m.a;
  let fres = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
  let vis2 = 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2) + 1e-4);
  c += sun * vis * nl * min(a2 / (PI * dd * dd) * vis2 * fres, 40.0);
  // Sky from above, sunlit ground from below and from the side.
  let up = n.y * 0.5 + 0.5;
  let ambient = mix(vec3f(7.0, 6.6, 5.8), vec3f(12.0, 15.5, 21.0), up) + vec3f(7.0, 6.6, 6.0) * (0.5 + 0.5 * dot(n, normalize(vec3f(-l.x, 0.15, -l.z)))) * 0.8;
  c += a.rgb * ambient / PI * a.a;
  c += sky(normalize(reflect(-v, n) + vec3f(0.0, 0.05, 0.0))) * (f0 + (max(1.0 - m.r, f0) - f0) * pow(1.0 - nv, 5.0)) * a.a * (1.0 - m.r * 0.6);
  // Haze.
  let d = length(rel);
  let density = exp(-max(p.y + frame.camPos.y, 0.0) * 0.5 / 2600.0);
  let t = exp(-d * vec3f(0.55, 0.95, 1.9) * 3.2e-5 * density);
  c = c * t + sky(normalize(vec3f(rel.x, abs(rel.y) * 0.3 + d * 0.03, rel.z))) * 0.85 * (1.0 - t);
  textureStore(hdrOut, id.xy, vec4f(c, 1.0));
}`;

const POST = /* wgsl */ `
@group(1) @binding(0) var hdr: texture_2d<f32>;
@group(1) @binding(1) var velocity: texture_2d<f32>;
@group(1) @binding(2) var history: texture_2d<f32>;
@group(1) @binding(3) var<uniform> mode: vec4f;
struct O { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> O { let u = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return O(vec4f(u.x * 2.0 - 1.0, 1.0 - u.y * 2.0, 0.0, 1.0), u); }
fn squash(c: vec3f) -> vec3f { return c / (1.0 + max(c.r, max(c.g, c.b)) * 0.05); }
fn unsquash(c: vec3f) -> vec3f { return c / max(1.0 - max(c.r, max(c.g, c.b)) * 0.05, 1e-3); }
@fragment fn resolve(in: O) -> @location(0) vec4f {
  let p = vec2i(in.pos.xy);
  let top = vec2i(textureDimensions(hdr)) - 1;
  var lo = vec3f(1e9); var hi = vec3f(-1e9); var sum = vec3f(0.0); var w = 0.0;
  for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
    let c = squash(textureLoad(hdr, clamp(p + vec2i(i, j), vec2i(0), top), 0).rgb);
    lo = min(lo, c); hi = max(hi, c);
    let o = vec2f(f32(i), f32(j)) + frame.jitter * vec2f(0.5, -0.5) * frame.renderSize;
    let k = exp(-2.3 * dot(o, o)); sum += c * k; w += k;
  } }
  let now = sum / w;
  let v = textureLoad(velocity, p, 0).rg;
  let uv = in.uv - v;
  if (frame.cut > 0.5 || mode.x > 0.5 || any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return vec4f(now, 1.0); }
  let old = clamp(textureSampleLevel(history, sLinearClamp, uv, 0.0).rgb, lo, hi);
  return vec4f(mix(old, now, 0.09), 1.0);
}
fn tone(x: vec3f) -> vec3f { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0)); }
@fragment fn show(in: O) -> @location(0) vec4f {
  let c = unsquash(textureLoad(history, vec2i(in.pos.xy), 0).rgb) * 0.050 * mode.y;
  let t = tone(c);
  let g = select(1.055 * pow(t, vec3f(1.0 / 2.4)) - 0.055, t * 12.92, t < vec3f(0.0031308));
  return vec4f(g, 1.0);
}`;

const G = GPUShaderStage;

export function createBenchLight(): Module {
  let light: GPUComputePipeline, resolve: GPURenderPipeline, show: GPURenderPipeline;
  let l1: GPUBindGroupLayout, l2: GPUBindGroupLayout;
  let b1: GPUBindGroup;
  let hist: GPUTexture[] = [], b2: GPUBindGroup[] = [], mode: GPUBuffer;
  let flip = 0;
  const params = new URLSearchParams(location.search);
  return {
    name: 'bench light',
    async init(eng) {
      const world = compose('shaders/world.wgsl').code;
      const d = eng.device;
      const lm = d.createShaderModule({ label: 'bench light', code: world + LIGHT });
      const pm = d.createShaderModule({ label: 'bench post', code: world + POST });
      const tex = (binding: number, sampleType: GPUTextureSampleType, visibility: number) => ({ binding, visibility, texture: { sampleType } });
      l1 = d.createBindGroupLayout({ entries: [tex(0, 'unfilterable-float', G.COMPUTE), tex(1, 'unfilterable-float', G.COMPUTE), tex(2, 'unfilterable-float', G.COMPUTE), tex(3, 'depth', G.COMPUTE), { binding: 4, visibility: G.COMPUTE, storageTexture: { format: 'rgba16float' } }] });
      l2 = d.createBindGroupLayout({ entries: [tex(0, 'float', G.FRAGMENT), tex(1, 'unfilterable-float', G.FRAGMENT), tex(2, 'float', G.FRAGMENT), { binding: 3, visibility: G.FRAGMENT, buffer: {} }] });
      const layout = eng.pipelineLayout(eng.layouts.frame, l2);
      light = await d.createComputePipelineAsync({ layout: eng.pipelineLayout(eng.layouts.frame, l1), compute: { module: lm } });
      resolve = await d.createRenderPipelineAsync({ layout, vertex: { module: pm }, fragment: { module: pm, entryPoint: 'resolve', targets: [{ format: 'rgba16float' }] } });
      show = await d.createRenderPipelineAsync({ layout, vertex: { module: pm }, fragment: { module: pm, entryPoint: 'show', targets: [{ format: eng.canvasFormat }] } });
      mode = eng.buffer('bench mode', new Float32Array([params.has('notaa') ? 1 : 0, Number(params.get('exposure') ?? 1), 0, 0]), GPUBufferUsage.UNIFORM);
    },
    resize(eng) {
      const t = eng.targets;
      b1 = eng.device.createBindGroup({ layout: l1, entries: [t.albedo, t.normal, t.material, t.depth, t.hdr].map((x, binding) => ({ binding, resource: x.createView() })) });
      hist.forEach((h) => h.destroy());
      hist = [0, 1].map(() => eng.texture('bench history', eng.renderSize, 'rgba16float', GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT));
      b2 = hist.map((h) => eng.device.createBindGroup({ layout: l2, entries: [{ binding: 0, resource: t.hdr.createView() }, { binding: 1, resource: t.velocity.createView() }, { binding: 2, resource: h.createView() }, { binding: 3, resource: { buffer: mode } }] }));
    },
    shade(eng, f) {
      const p = f.encoder.beginComputePass({ timestampWrites: eng.profiler.pass('bench light') });
      p.setPipeline(light);
      p.setBindGroup(0, eng.bind.frame);
      p.setBindGroup(1, b1);
      p.dispatchWorkgroups(Math.ceil(eng.renderSize[0] / 8), Math.ceil(eng.renderSize[1] / 8));
      p.end();
    },
    post(eng, f) {
      const draw = (view: GPUTextureView, pipe: GPURenderPipeline, bind: GPUBindGroup) => {
        const p = f.encoder.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store' }] });
        p.setPipeline(pipe);
        p.setBindGroup(0, eng.bind.frame);
        p.setBindGroup(1, bind);
        p.draw(3);
        p.end();
      };
      flip ^= 1;
      draw(hist[flip].createView(), resolve, b2[flip ^ 1]);
      draw(eng.canvasView(), show, b2[flip]);
    },
  };
}
