/** Parser for self-contained binary glTF 2.0 files. Typed arrays out, no rendering. Runs in the decoding workers. */

export interface GLBMorph { positions?: Float32Array; normals?: Float32Array; tangents?: Float32Array }

export interface GLBPrimitive {
  /** Index into `materials`, -1 without one. */
  material: number;
  /** glTF mode, 4 is a triangle list. */
  mode: number;
  /** xyz per vertex, like normals. */
  positions: Float32Array;
  normals?: Float32Array;
  /** xyz and the sign of the bitangent. */
  tangents?: Float32Array;
  uv0?: Float32Array;
  uv1?: Float32Array;
  /** Linear rgba. */
  colors?: Float32Array;
  /** Four indices into the skin's joints and their weights per vertex. */
  joints?: Uint16Array;
  weights?: Float32Array;
  indices?: Uint32Array;
  /** Offsets per morph target, in the order of the mesh's `targets`. */
  morphs: GLBMorph[];
  min: [number, number, number];
  max: [number, number, number];
}

export interface GLBMesh { name: string; primitives: GLBPrimitive[]; /** Names and default weights of the morph targets. */ targets: string[]; weights: number[]; extras?: unknown }

export interface GLBNode {
  name: string;
  /** Indices, -1 for none. */
  parent: number;
  children: number[];
  mesh: number;
  skin: number;
  translation: [number, number, number];
  /** x, y, z, w */
  rotation: [number, number, number, number];
  scale: [number, number, number];
  /** Column-major local matrix, only when the file gives one instead of the three parts above. */
  matrix?: number[];
  extras?: unknown;
}

export interface GLBSkin { name: string; /** Node indices. */ joints: number[]; /** Column-major, 16 per joint. */ inverseBind: Float32Array }

export interface GLBChannel {
  node: number;
  path: 'translation' | 'rotation' | 'scale' | 'weights';
  interpolation: 'LINEAR' | 'STEP' | 'CUBICSPLINE';
  /** Seconds. */
  times: Float32Array;
  /** One value per time, for CUBICSPLINE in-tangent, value and out-tangent. */
  values: Float32Array;
}
export interface GLBAnimation { name: string; duration: number; channels: GLBChannel[] }

export interface GLBMaterial {
  name: string;
  baseColor: number[];
  metallic: number;
  roughness: number;
  emissive: number[];
  alphaMode: 'OPAQUE' | 'MASK' | 'BLEND';
  alphaCutoff: number;
  doubleSided: boolean;
  /** Indices into `images`, -1 for none. */
  images: { baseColor: number; metallicRoughness: number; normal: number; occlusion: number; emissive: number };
  extras?: unknown;
}

/** Still encoded, for example `new Blob([data], { type: mime })` for createImageBitmap. */
export interface GLBImage { name: string; mime: string; data: Uint8Array<ArrayBuffer> }

export interface GLB {
  meshes: GLBMesh[];
  nodes: GLBNode[];
  /** Root nodes of the default scene. */
  roots: number[];
  skins: GLBSkin[];
  animations: GLBAnimation[];
  materials: GLBMaterial[];
  images: GLBImage[];
}

const ARRAYS = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array } as const;
type Component = keyof typeof ARRAYS;
const WIDTH: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT2: 4, MAT3: 9, MAT4: 16 };
/** Extensions that change nothing about how the data has to be read here. */
const HARMLESS = /^(KHR_mesh_quantization|KHR_texture_transform|KHR_materials_\w+|KHR_lights_punctual|EXT_mesh_gpu_instancing)$/;

export function parseGLB(file: ArrayBuffer): GLB {
  const head = new DataView(file);
  if (file.byteLength < 20 || head.getUint32(0, true) !== 0x46546c67) throw new Error('not a binary glTF file');
  if (head.getUint32(4, true) !== 2) throw new Error(`glTF version ${head.getUint32(4, true)} instead of 2`);
  if (head.getUint32(8, true) > file.byteLength) throw new Error(`the file is cut off after ${file.byteLength} of ${head.getUint32(8, true)} bytes`);
  let json: any;
  let bin = new Uint8Array(0) as Uint8Array<ArrayBuffer>;
  for (let at = 12; at + 8 <= head.getUint32(8, true);) {
    const size = head.getUint32(at, true);
    const type = head.getUint32(at + 4, true);
    const data = new Uint8Array(file, at + 8, size);
    if (type === 0x4e4f534a) json = JSON.parse(new TextDecoder().decode(data));
    else if (type === 0x004e4942 && !bin.length) bin = data;
    at += 8 + size;
  }
  if (!json) throw new Error('no JSON chunk');
  const strange = (json.extensionsRequired ?? []).filter((x: string) => !HARMLESS.test(x));
  if (strange.length) throw new Error(`needs ${strange.join(', ')}, export it without that`);
  if ((json.buffers ?? []).some((b: any, i: number) => b.uri || i > 0)) throw new Error('has external buffers, export it as one self-contained .glb');

  const bytes = (view: number) => {
    const v = json.bufferViews[view];
    if ((v.byteOffset ?? 0) + v.byteLength > bin.length) throw new Error(`buffer view ${view} reaches beyond the data`);
    return { offset: bin.byteOffset + (v.byteOffset ?? 0), length: v.byteLength as number, stride: v.byteStride as number | undefined };
  };

  /** Copies `count` items of `width` numbers out of a buffer view, whatever their alignment and stride. */
  const read = (view: number, offset: number, type: Component, count: number, width: number, square = 0) => {
    const T = ARRAYS[type];
    const v = bytes(view);
    // Matrix columns of 1 and 2 byte numbers start at multiples of 4 bytes.
    const column = square ? Math.ceil((square * T.BYTES_PER_ELEMENT) / 4) * 4 : 0;
    const item = square ? column * square : width * T.BYTES_PER_ELEMENT;
    const stride = v.stride ?? item;
    const start = v.offset + offset;
    if (count && offset + stride * (count - 1) + item > v.length) throw new Error(`an accessor reaches beyond buffer view ${view}`);
    if (stride === width * T.BYTES_PER_ELEMENT) return new T(file.slice(start, start + count * stride));
    const out = new T(count * width);
    const from = new Uint8Array(file);
    const to = new Uint8Array(out.buffer);
    const b = T.BYTES_PER_ELEMENT;
    for (let i = 0; i < count; i++) for (let k = 0; k < width; k++) {
      const p = start + i * stride + (square ? Math.floor(k / square) * column + (k % square) * b : k * b);
      for (let c = 0; c < b; c++) to[(i * width + k) * b + c] = from[p + c];
    }
    return out;
  };

  /** The raw numbers of an accessor, with its sparse replacements. */
  const raw = (index: number) => {
    const a = json.accessors[index];
    const width = WIDTH[a.type];
    const type = a.componentType as Component;
    const square = a.type.startsWith('MAT') && ARRAYS[type].BYTES_PER_ELEMENT < 4 ? Math.sqrt(width) : 0;
    const data = a.bufferView === undefined ? new ARRAYS[type](a.count * width) : read(a.bufferView, a.byteOffset ?? 0, type, a.count, width, square);
    if (a.sparse) {
      const s = a.sparse;
      const where = read(s.indices.bufferView, s.indices.byteOffset ?? 0, s.indices.componentType, s.count, 1);
      const what = read(s.values.bufferView, s.values.byteOffset ?? 0, type, s.count, width, square);
      for (let i = 0; i < s.count; i++) for (let k = 0; k < width; k++) data[where[i] * width + k] = what[i * width + k];
    }
    return { data, type, width, count: a.count as number, normalized: !!a.normalized };
  };

  /** As floats. Normalised integers become 0..1 or -1..1. */
  const floats = (index: number | undefined): Float32Array | undefined => {
    if (index === undefined) return undefined;
    const { data, type, normalized } = raw(index);
    if (data instanceof Float32Array) return data;
    const out = Float32Array.from(data);
    if (!normalized) return out;
    const scale = { 5120: 127, 5121: 255, 5122: 32767, 5123: 65535, 5125: 4294967295, 5126: 1 }[type];
    for (let i = 0; i < out.length; i++) out[i] = Math.max(out[i] / scale, -1);
    return out;
  };

  const colors = (index: number | undefined) => {
    const c = floats(index);
    if (!c || json.accessors[index!].type === 'VEC4') return c;
    const out = new Float32Array((c.length / 3) * 4).fill(1);
    for (let i = 0; i < c.length / 3; i++) out.set(c.subarray(i * 3, i * 3 + 3), i * 4);
    return out;
  };

  const bounds = (p: Float32Array) => {
    const min: [number, number, number] = [Infinity, Infinity, Infinity];
    const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < p.length; i++) { const k = i % 3; if (p[i] < min[k]) min[k] = p[i]; if (p[i] > max[k]) max[k] = p[i]; }
    return { min, max };
  };

  const meshes: GLBMesh[] = (json.meshes ?? []).map((m: any, i: number) => ({
    name: m.name ?? `mesh ${i}`,
    weights: m.weights ?? [],
    targets: m.extras?.targetNames ?? (m.primitives[0].targets ?? []).map((_: unknown, k: number) => `target ${k}`),
    extras: m.extras,
    primitives: m.primitives.map((p: any): GLBPrimitive => {
      const a = p.attributes;
      const positions = floats(a.POSITION) ?? new Float32Array(0);
      return {
        material: p.material ?? -1,
        mode: p.mode ?? 4,
        positions,
        normals: floats(a.NORMAL),
        tangents: floats(a.TANGENT),
        uv0: floats(a.TEXCOORD_0),
        uv1: floats(a.TEXCOORD_1),
        colors: colors(a.COLOR_0),
        joints: a.JOINTS_0 === undefined ? undefined : Uint16Array.from(raw(a.JOINTS_0).data),
        weights: floats(a.WEIGHTS_0),
        indices: p.indices === undefined ? undefined : Uint32Array.from(raw(p.indices).data),
        morphs: (p.targets ?? []).map((t: any): GLBMorph => ({ positions: floats(t.POSITION), normals: floats(t.NORMAL), tangents: floats(t.TANGENT) })),
        ...bounds(positions),
      };
    }),
  }));

  const nodes: GLBNode[] = (json.nodes ?? []).map((n: any, i: number) => ({
    name: n.name ?? `node ${i}`, parent: -1, children: n.children ?? [], mesh: n.mesh ?? -1, skin: n.skin ?? -1,
    translation: n.translation ?? [0, 0, 0], rotation: n.rotation ?? [0, 0, 0, 1], scale: n.scale ?? [1, 1, 1], matrix: n.matrix, extras: n.extras,
  }));
  nodes.forEach((n, i) => { for (const c of n.children) nodes[c].parent = i; });

  const skins: GLBSkin[] = (json.skins ?? []).map((s: any, i: number) => {
    let inverseBind = floats(s.inverseBindMatrices);
    if (!inverseBind) {
      inverseBind = new Float32Array(s.joints.length * 16);
      for (let k = 0; k < inverseBind.length; k++) if (k % 16 % 5 === 0) inverseBind[k] = 1;
    }
    return { name: s.name ?? `skin ${i}`, joints: s.joints, inverseBind };
  });

  const animations: GLBAnimation[] = (json.animations ?? []).map((a: any, i: number) => {
    const channels: GLBChannel[] = a.channels.filter((c: any) => c.target.node !== undefined).map((c: any) => {
      const s = a.samplers[c.sampler];
      return { node: c.target.node, path: c.target.path, interpolation: s.interpolation ?? 'LINEAR', times: floats(s.input)!, values: floats(s.output)! };
    });
    return { name: a.name ?? `animation ${i}`, duration: Math.max(0, ...channels.map((c) => c.times.at(-1) ?? 0)), channels };
  });

  const image = (t: any) => {
    const x = json.textures?.[t?.index];
    return x ? (x.extensions?.EXT_texture_webp?.source ?? x.source ?? -1) : -1;
  };
  const materials: GLBMaterial[] = (json.materials ?? []).map((m: any, i: number) => {
    const p = m.pbrMetallicRoughness ?? {};
    return {
      name: m.name ?? `material ${i}`, baseColor: p.baseColorFactor ?? [1, 1, 1, 1], metallic: p.metallicFactor ?? 1, roughness: p.roughnessFactor ?? 1,
      emissive: m.emissiveFactor ?? [0, 0, 0], alphaMode: m.alphaMode ?? 'OPAQUE', alphaCutoff: m.alphaCutoff ?? 0.5, doubleSided: !!m.doubleSided,
      images: { baseColor: image(p.baseColorTexture), metallicRoughness: image(p.metallicRoughnessTexture), normal: image(m.normalTexture), occlusion: image(m.occlusionTexture), emissive: image(m.emissiveTexture) },
      extras: m.extras,
    };
  });

  const images: GLBImage[] = (json.images ?? []).map((x: any, i: number) => {
    if (x.bufferView === undefined) throw new Error(`image ${x.name ?? i} is not embedded`);
    const v = bytes(x.bufferView);
    return { name: x.name ?? `image ${i}`, mime: x.mimeType ?? '', data: new Uint8Array(file.slice(v.offset, v.offset + v.length)) };
  });

  return { meshes, nodes, roots: json.scenes?.[json.scene ?? 0]?.nodes ?? nodes.flatMap((n, i) => (n.parent < 0 ? [i] : [])), skins, animations, materials, images };
}

/** Every buffer in the result once, for postMessage. */
export function transferables(g: GLB): ArrayBuffer[] {
  const found = new Set<ArrayBuffer>();
  const visit = (x: unknown) => {
    if (ArrayBuffer.isView(x)) found.add(x.buffer as ArrayBuffer);
    else if (Array.isArray(x)) { if (typeof x[0] === 'object') x.forEach(visit); }
    else if (x && typeof x === 'object') Object.values(x).forEach(visit);
  };
  visit([g.meshes, g.skins, g.animations, g.images]);
  return [...found];
}
