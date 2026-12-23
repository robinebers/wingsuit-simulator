// pilot.bin.gz and canopy.bin.gz from the glTF files of tools/blender/pilot. docs/assets/pilot.md.
import { Writer } from './columns.mjs';
import { HIPS, NORMAL, POSITION, TEXTURE, TURN, VERTEX_WORDS, WEIGHT, guides } from '../../src/engine/assets/packed/figure.ts';

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const snorm = (v) => Math.round(clamp(v, -1, 1) * 32767), un8 = (v) => Math.round(clamp(v, 0, 1) * 255);

function octahedral(x, y, z) {
  const l = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1;
  let a = x / l, b = y / l;
  if (z < 0) { const c = (1 - Math.abs(b)) * (a >= 0 ? 1 : -1), d = (1 - Math.abs(a)) * (b >= 0 ? 1 : -1); a = c; b = d; }
  return [snorm(a), snorm(b)];
}

/** `cloth`: name of the mesh that comes first, whose frames follow from its links. `range`: metres that a shape moves a vertex at most. */
export function packFigure(glb, { cloth, parts, range, about, bones = [] }) {
  const find = (n) => glb.meshes.find((m) => m.name === n)?.primitives[0];
  const list = parts.map(([, n]) => [n, find(n)]).filter(([, p]) => p);
  const first = find(cloth), n = first.positions.length / 3, link = find(`${cloth}_links`), start = new Map();
  const total = list.reduce((s, [, p]) => s + p.positions.length / 3, 0), soft = list.filter(([, p]) => p.morphs.length).reduce((s, [, p]) => s + p.positions.length / 3, 0), shapes = first.morphs.length;

  const col = (count = total) => new Int32Array(count), c = {};
  const names = ['x', 'y', 'z', 'flutter', 'phase', 'thin', 'look', 'bone0', 'bone1', 'bone2', 'bone3', 'weight0', 'weight1', 'weight2', 'weight3', 'normalX', 'normalY', 'tangentX', 'tangentY', 'u', 'v'];
  for (const x of names) c[x] = col();
  let o = 0;
  for (const [name, p] of list) {
    start.set(name, o);
    const layer = name === cloth ? 0 : 1, C = p.colors, N = p.normals, T = p.tangents;
    for (let i = 0; i < p.positions.length / 3; i++, o++) {
      ['x', 'y', 'z'].forEach((q, k) => { c[q][o] = Math.round(p.positions[i * 3 + k] * POSITION); });
      ['flutter', 'phase', 'thin'].forEach((q, k) => { c[q][o] = un8(C[i * 4 + k]); });
      c.look[o] = (Math.round(C[i * 4 + 3] * 255) & 15) | (T[i * 4 + 3] < 0 ? 16 : 0) | (layer << 5);
      for (let k = 0; k < 4; k++) { c[`bone${k}`][o] = p.joints?.[i * 4 + k] ?? 0; c[`weight${k}`][o] = p.weights ? un8(p.weights[i * 4 + k]) : 0; }
      // The cloth gets its frames from the links; only its ripples follow this normal, and nothing reads its tangent.
      const coarse = name === cloth ? 16 : 1, oct = (v) => octahedral(...v).map((q) => Math.round(q / NORMAL / coarse) * coarse);
      [c.normalX[o], c.normalY[o]] = oct(N.subarray(i * 3, i * 3 + 3));
      if (name !== cloth) [c.tangentX[o], c.tangentY[o]] = oct(T.subarray(i * 4, i * 4 + 3));
      c.u[o] = Math.round(p.uv0[i * 2] * TEXTURE); c.v[o] = Math.round(p.uv0[i * 2 + 1] * TEXTURE);
    }
  }
  const near = Int32Array.from(link.joints), guide = guides(near, n, total);
  const follow = (v, from, count) => {
    const out = v.subarray(from, from + count), src = out.slice();
    for (let i = 1; i < count; i++) out[i] = src[i] - src[guide[i * 3]] - src[guide[i * 3 + 1]] + src[guide[i * 3 + 2]];
    return v;
  };
  const shape = [0, 1, 2].map((k) => {
    const v = col(shapes * soft);
    for (let t = 0; t < shapes; t++) {
      let at = t * soft;
      for (const [, p] of list) if (p.morphs.length) { const q = p.morphs[t].positions; for (let i = k; i < q.length; i += 3) v[at++] = snorm(q[i] / range); }
      follow(v, t * soft, soft);
    }
    return v;
  });

  const { indices, ranges } = triangles(find, parts, start);
  const w = new Writer().ints('near', near, { lag: 4 });
  for (const x of names) w.ints(x, 'xyzuv'.includes(x) ? follow(c[x], 0, total) : c[x], 'xyzuv'.includes(x) ? { orders: [0] } : {});
  ['shapeX', 'shapeY', 'shapeZ'].forEach((x, k) => w.ints(x, shape[k], { orders: [0] }));
  w.ints('across', Array.from({ length: n }, (_, i) => snorm(link.positions[i * 3]))).ints('along', Array.from({ length: n }, (_, i) => snorm(link.positions[i * 3 + 1])));
  w.bytes('side', Array.from({ length: n }, (_, i) => (link.positions[i * 3 + 2] > 0 ? 1 : 0))).ints('indices', indices, { lag: 3 });

  const skin = glb.skins[0], clips = [], turns = [], hips = [], weights = [];
  const suit = glb.nodes.findIndex((x) => x.name === cloth);
  for (const a of glb.animations) {
    const frames = a.channels[0].times.length, add = (out, width, value) => {
      const v = Array.from({ length: frames * width }, (_, i) => value(Math.floor(i / width), i % width));
      for (let i = 0; i < v.length; i++) out.push(v[i] - (i < width ? 0 : i < 2 * width ? v[i - width] : 2 * v[i - width] - v[i - 2 * width]));
    };
    const channel = (node, path) => a.channels.find((q) => q.node === node && q.path === path);
    for (const q of a.channels) if (q.interpolation !== 'LINEAR' || q.times.length !== frames || q.times.some((t, i) => Math.abs(t - (i * a.duration) / (frames - 1)) > 1e-4)) throw new Error(`${a.name}: not one straight step per frame`);
    const turn = skin.joints.map((j) => channel(j, 'rotation').values), hip = channel(skin.joints[0], 'translation').values, weight = channel(suit, 'weights').values;
    clips.push([a.name, frames, a.duration]);
    add(turns, turn.length * 4, (f, i) => Math.round(turn[i >> 2][f * 4 + (i & 3)] * TURN));
    add(hips, 3, (f, i) => Math.round(hip[f * 3 + i] * HIPS));
    add(weights, shapes, (f, i) => Math.round(weight[f * shapes + i] * WEIGHT));
  }
  w.ints('turns', turns, { orders: [0] }).ints('hips', hips, { orders: [0] }).ints('weights', weights, { orders: [0] });
  const head = { shape: 'figure', vertices: total, cloth: n, soft, shapes, bones: bones.length, clips, about: { ...about, ranges } };
  return { file: w.finish(head), report: w.report };
}

/** Level by level, and in each the groups in the order of `parts`, so that neighbours can be drawn with one call. */
function triangles(find, parts, start) {
  const indices = [], ranges = {};
  for (const lod of [0, 1, 2]) for (const group of new Set(parts.map(([g]) => g))) {
    const first = indices.length;
    for (const [g, name] of parts) {
      const full = g === group && find(name), src = full && (lod ? find(`${name}_lod${lod}`) : full);
      if (!src) continue;
      // Coarse meshes name their vertices by number in the exporter's list (TEXCOORD_1). The full mesh knows which are its own.
      const own = full.uv1 && new Map(Array.from({ length: full.uv1.length / 2 }, (_, i) => [full.uv1[i * 2], i]));
      const at = (i) => { if (!lod) return i; const v = src.uv1[i * 2]; return own ? own.get(v) ?? -1 : v; };
      for (let t = 0; t < src.indices.length; t += 3) {
        const q = Array.from(src.indices.subarray(t, t + 3), at);
        if (q.every((v) => v >= 0)) indices.push(...q.map((v) => start.get(name) + v));
      }
    }
    (ranges[group] ??= []).push({ first, count: indices.length - first });
  }
  return { indices, ranges };
}

export function packPilot(glb) {
  const skin = glb.skins[0], nodes = skin.joints.map((j) => glb.nodes[j]);
  return packFigure(glb, {
    cloth: 'suit', range: 1, parts: [['body', 'suit'], ['body', 'harness'], ['body', 'gear'], ['head', 'head'], ['visor', 'visor']], bones: nodes,
    about: {
      bones: nodes.map((x) => x.name), parents: nodes.map((x) => skin.joints.indexOf(x.parent)), offsets: nodes.flatMap((x) => x.translation), inverseBind: [...skin.inverseBind],
      shapes: glb.meshes.find((m) => m.name === 'suit').targets,
    },
  });
}

export const packCanopy = (glb) => packFigure(glb, { cloth: 'canopy', range: 8, parts: [['canopy', 'canopy']], about: glb.meshes.find((m) => m.name === 'canopy').extras });

/** Largest differences between the glTF file and what the game unpacks. */
export function checkFigure(glb, names, range, got) {
  const f = new Float32Array(got.verts.buffer), m = new Int16Array(got.morphs.buffer), worst = { position: 0, texture: 0, shape: 0, turn: 0, hips: 0, weight: 0 };
  let o = 0;
  const most = (k, d) => { if (!(d <= worst[k])) worst[k] = d; };
  for (const name of names) {
    const p = glb.meshes.find((q) => q.name === name).primitives[0];
    for (let i = 0; i < p.positions.length / 3; i++, o++) {
      for (let k = 0; k < 3; k++) most('position', Math.abs(f[o * VERTEX_WORDS + k] - p.positions[i * 3 + k]));
      for (let k = 0; k < 2; k++) most('texture', Math.abs(f[o * VERTEX_WORDS + 8 + k] - p.uv0[i * 2 + k]));
      p.morphs.forEach((q, t) => { for (let k = 0; k < 3; k++) most('shape', Math.abs((m[(t * got.soft + o) * 4 + k] / 32767) * range - q.positions[i * 3 + k])); });
    }
  }
  for (const a of glb.animations) {
    const clip = got.clips[a.name];
    for (const ch of a.channels) {
      const j = glb.skins[0].joints.indexOf(ch.node);
      ch.values.forEach((v, i) => {
        if (ch.path === 'rotation') most('turn', Math.abs(v - clip.rot[(Math.floor(i / 4) * got.bones + j) * 4 + (i % 4)]));
        else if (ch.path === 'translation' && j === 0) most('hips', Math.abs(v - clip.hips[i]));
        else if (ch.path === 'weights' && glb.nodes[ch.node].name === 'suit') most('weight', Math.abs(v - clip.morph[i]));
      });
    }
  }
  if (!Object.values(worst).every((v) => v < 0.0003)) throw new Error(JSON.stringify(worst));
  return worst;
}
