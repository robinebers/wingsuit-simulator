// buildings.bin.gz and buildings_detail.bin.gz from what tools/geo/vectors/pack_buildings.py writes. docs/assets/vectors.md.
import { Writer } from './columns.mjs';
import {
  ALONE, FASCIA, GROUPS, HOUSE_STEPS, SOFFIT, STANDING, STORED, TURN, UPWARD, faceNormal, faceSize, faceTexture, fromOctahedral, isRoof, isWall, octahedral,
} from '../../src/engine/assets/packed/houses.ts';

const mm = (v) => Math.round(v * 1000);
const signed = (v) => (v << 16) >> 16;

/** Writer's side of Recent: 0 for a new value, else how far back it was last used. */
class Recent {
  list = [];
  clear() { this.list.length = 0; }
  find(value) {
    const i = this.list.lastIndexOf(value);
    if (i >= 0) this.list.splice(i, 1);
    const back = i < 0 ? 0 : this.list.length + 1 - i;
    this.list.push(value);
    return back;
  }
}

/** Columns that are filled number by number. */
class Lists {
  all = new Map();
  add(name, ...values) { if (!this.all.has(name)) this.all.set(name, []); this.all.get(name).push(...values); }
  write(w, names, how) { for (const n of names) w[how](n, this.all.get(n) ?? []); }
}

export function openHouses(data, manifest) {
  const part = (name, Type) => { const s = manifest.sections[name]; return new Type(data.buffer, s.offset, s.bytes / Type.BYTES_PER_ELEMENT); };
  return {
    positions: part('positions', Float32Array), normals: part('normals', Int16Array), uvs: part('uvs', Int16Array), ids: part('faceIds', Uint32Array),
    indices: part('indices', Uint32Array), indicesFar: part('indicesFar', Uint32Array), faces: part('faces', Uint32Array), houses: part('buildings', Uint32Array),
    boxes: part('boxes', Uint32Array), cells: part('cells', Uint32Array), cellsF: part('cells', Float32Array),
  };
}

export function packHouses(b) {
  const cells = b.cells.length / 28, count = b.houses.length / 16, faces = b.faces.length / 8, vertices = b.ids.length;
  const w = new Writer(), c = new Lists();
  const hf = new Float32Array(b.houses.buffer, b.houses.byteOffset, b.houses.length);

  // Houses. What follows works with their stored numbers, not with the original ones.
  const table = b.houses.slice(), tf = new Float32Array(table.buffer);
  const perHouse = new Int32Array(count), inCell = new Int32Array(cells), first = new Int32Array(faces + 1).fill(-1);
  for (let i = 0; i < vertices; i++) { const f = b.ids[i] & 0xfffff; if (first[f] < 0) { first[f] = i; perHouse[b.faces[f * 8] & 0xffff]++; } }
  first[faces] = vertices;
  for (let f = 0, last = -1; f < faces; f++) { const h = b.faces[f * 8] & 0xffff; if (h !== last) inCell[b.ids[first[f]] >>> 20]++; last = h; }
  w.ints('houses', inCell).ints('faces', perHouse);
  const place = [], floors = [], bounds = [], counts = [];
  for (let i = 0; i < cells; i++) {
    const o = i * 28, at = b.cellsF.subarray(o, o + 12);
    place.push(((at[2] + 8192) / 256) * 64 + (at[0] + 8192) / 256); floors.push(at[1]);
    for (let k = 0; k < 3; k++) bounds.push(Math.floor((at[4 + k] - at[k]) * 10));
    for (let k = 0; k < 3; k++) bounds.push(Math.ceil((at[8 + k] - at[k]) * 10));
    for (let g = 0; g < GROUPS; g++) counts.push(b.cells[o + 17 + g * 2]);
  }
  w.ints('cellPlace', place).ints('cellFloor', floors).ints('cellBounds', bounds, { lag: 6 }).ints('cellBoxes', counts, { lag: 6 });
  for (let k = 0; k < 16; k++) {
    const steps = HOUSE_STEPS[k];
    if (steps) {
      const v = Array.from({ length: count }, (_, i) => Math.round(hf[i * 16 + k] * steps));
      v.forEach((x, i) => { tf[i * 16 + k] = x / steps; });
      w.ints(`house${k}`, v);
    } else for (let s = 0; s < 4; s++) w.bytes(`house${k}_${s}`, Array.from({ length: count }, (_, i) => (b.houses[i * 16 + k] >>> (8 * s)) & 255));
  }

  // Triangles of every face, relative to its first vertex.
  const triangles = Array.from({ length: faces }, () => []);
  for (let i = 0; i < b.indices.length; i++) { const f = b.ids[b.indices[i]] & 0xfffff; triangles[f].push(b.indices[i] - first[f]); }

  const kinds = new Uint8Array(faces), flat = new Recent(), up = new Recent(), stats = { derived: 0, stored: 0, tilted: 0, painted: 0 };
  const n = new Float64Array(3), m = new Float64Array(3), size = new Int32Array(6), oct = new Int16Array(2);
  let parent = -1, depth = -1, edge = 0, last = -1;
  const word = (f, k) => b.faces[f * 8 + k];
  const X = (v) => mm(b.positions[v * 3]), Y = (v) => mm(b.positions[v * 3 + 1]), Z = (v) => mm(b.positions[v * 3 + 2]);
  const plain = (f) => [2, 3, 4, 5, 6, 7].every((k) => !word(f, k)) && (word(f, 0) & ~(15 << 16)) === (word(parent, 0) & ~(15 << 16));

  const underside = (f) => {
    const a = first[parent], o = first[f], k = first[parent + 1] - a;
    if (first[f + 1] - o !== k || !plain(f) || word(f, 1) !== word(parent, 1)) return -1;
    const t = triangles[parent], u = triangles[f];
    if (t.length !== u.length || t.some((x, i) => u[i - (i % 3) + 2 - (i % 3)] !== x)) return -1;
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < k; i++) {
      if (X(a + i) !== X(o + i) || Z(a + i) !== Z(o + i) || b.uvs[(a + i) * 2] !== b.uvs[(o + i) * 2] || b.uvs[(a + i) * 2 + 1] !== b.uvs[(o + i) * 2 + 1]) return -1;
      const d = Y(a + i) - Y(o + i);
      lo = Math.min(lo, d); hi = Math.max(hi, d);
    }
    return hi - lo > 1 ? -1 : Math.round((lo + hi) / 2);
  };
  const board = (f) => {
    const a = first[parent], o = first[f], k = first[parent + 1] - a;
    if (first[f + 1] - o !== 4 || !plain(f) || String(triangles[f]) !== '0,2,1,0,3,2') return null;
    const on = (v) => { for (let i = 0; i < k; i++) if (X(a + i) === X(v) && Z(a + i) === Z(v) && Math.abs(Y(a + i) - Y(v)) <= 1) return i; return -1; };
    const A = on(o + 3), B = on(o + 2);
    if (A < 0 || B < 0 || X(o) !== X(o + 3) || Z(o) !== Z(o + 3) || X(o + 1) !== X(o + 2) || Z(o + 1) !== Z(o + 2)) return null;
    if (Math.abs(Y(o + 3) - Y(o) - depth) > 1 || Math.abs(Y(o + 2) - Y(o + 1) - depth) > 1) return null;
    const length = Math.round(Math.hypot(b.positions[(a + B) * 3] - b.positions[(a + A) * 3], b.positions[(a + B) * 3 + 2] - b.positions[(a + A) * 3 + 2]) * 100), high = Math.round(depth / 10);
    const want = [length, 0, 0, 0, 0, high, length, high];
    if (want.some((x, i) => Math.abs(b.uvs[o * 2 + i] - x) > 1) || Math.abs((word(f, 1) & 0xffff) - length) > 1 || Math.abs((word(f, 1) >>> 16) - high) > 1) return null;
    return [A, B];
  };

  for (let f = 0; f < faces; f++) {
    const o = first[f], k = first[f + 1] - o, w0 = word(f, 0), house = w0 & 0xffff, type = (w0 >>> 16) & 15;
    if (house !== last) { flat.clear(); up.clear(); parent = -1; last = house; }
    if (parent >= 0 && type === SOFFIT) {
      const d = underside(f);
      if (d >= 0) { depth = d; kinds[f] = SOFFIT; c.add('thick', d); stats.derived++; continue; }
    }
    if (parent >= 0 && type === FASCIA && depth >= 0) {
      const e = board(f);
      if (e) { kinds[f] = FASCIA; c.add('edgeFrom', e[0] - edge); c.add('edgeTo', e[1] - e[0]); edge = e[1]; stats.derived++; continue; }
    }
    kinds[f] = type === SOFFIT || type === FASCIA ? type + ALONE : type;
    parent = f; depth = -1; edge = 0; stats.stored++;
    const cell = b.ids[o] >>> 20, [ox, oy, oz] = b.cellsF.subarray(cell * 28, cell * 28 + 3), p = new Float64Array(k * 3);
    c.add('corners', k); c.add('triangles', triangles[f].length / 3); c.add('triangle', ...triangles[f]); c.add('finish', (w0 >>> 20) & 255); c.add('flags', w0 >>> 28);
    for (let i = 0; i < k; i++) {
      const x = mm(ox) + X(o + i), y = mm(oy) + Y(o + i), z = mm(oz) + Z(o + i), xz = flat.find(x * 2 ** 26 + z), h = up.find(y);
      c.add('xzBack', xz); c.add('yBack', h);
      if (!xz) { c.add('x', x); c.add('z', z); }
      if (!h) c.add('y', y);
      p[i * 3] = x / 1000 - ox; p[i * 3 + 1] = y / 1000 - oy; p[i * 3 + 2] = z / 1000 - oz;
    }
    faceNormal(p, triangles[f], 0, triangles[f].length, !isRoof(type), n);
    fromOctahedral(b.normals[o * 2], b.normals[o * 2 + 1], m);
    // Domes are smooth: a normal for every corner.
    const smooth = b.normals.subarray(o * 2, (o + k) * 2).some((x, i, all) => x !== all[i & 1]);
    const tilted = smooth || Math.hypot(n[0] - m[0], n[1] - m[1], n[2] - m[2]) > 0.002;
    c.add('tilt', smooth ? 2 : tilted ? 1 : 0);
    if (tilted) { for (let i = o; i < (smooth ? o + k : o + 1); i++) { c.add('nx', b.normals[i * 2]); c.add('ny', b.normals[i * 2 + 1]); } n.set(m); stats.tilted++; }
    else octahedral(n, oct, 0);
    const uv = new Int16Array(k * 2), ground = tf[house * 16 + 1] - oy, given = b.uvs.subarray(o * 2, (o + k) * 2);
    let mode = isWall(type) || type === 7 ? STANDING : UPWARD;
    faceTexture(mode, p, k, n, ground, uv, 0);
    if (uv.some((x, i) => Math.abs(x - given[i]) > 1)) {
      mode = STORED; stats.painted++;
      uv.set(given);
      for (let i = 0; i < k; i++) { c.add('u', given[i * 2]); c.add('v', given[i * 2 + 1]); }
    }
    c.add('texture', mode);
    faceSize(uv, 0, k, size);
    c.add('length', (word(f, 1) & 0xffff) - size[0]); c.add('top', (word(f, 1) >>> 16) - size[1]);
    const half = (i) => [word(f, i) & 0xffff, word(f, i) >>> 16], bytes = (i) => [0, 8, 16, 24].map((s) => (word(f, i) >>> s) & 255);
    if (isWall(type)) {
      const [left, right] = half(2), [peak, bottom] = half(3), [g0, g1] = half(4);
      c.add('left', left - size[2]); c.add('right', right - size[3]); c.add('peak', peak - size[4]); c.add('bottom', signed(bottom) - size[5]);
      c.add('terrain', signed(g0)); c.add('slope', signed(g1) - signed(g0));
      ['columns', 'storeys', 'width', 'height'].forEach((x, i) => c.add(x, bytes(5)[i]));
      ['balconies', 'sill', 'missing', 'seed'].forEach((x, i) => c.add(x, bytes(6)[i]));
      ['roof', 'start', 'end'].forEach((x, i) => c.add(x, bytes(7)[i]));
    } else if (isRoof(type)) {
      ['photoX', 'photoY'].forEach((x, i) => c.add(x, half(2)[i])); ['photoW', 'photoH'].forEach((x, i) => c.add(x, half(3)[i]));
      ['red', 'green', 'blue', 'alpha'].forEach((x, i) => c.add(x, bytes(7)[i]));
    } else if ([2, 3, 4, 5, 6, 7].some((i) => word(f, i))) throw new Error(`face ${f} of type ${type} has words that are not stored`);
  }
  console.log(' ', JSON.stringify(stats));
  w.bytes('kind', kinds);
  c.write(w, ['corners', 'triangles', 'triangle', 'xzBack', 'yBack', 'x', 'z', 'y', 'nx', 'ny', 'u', 'v', 'thick', 'edgeFrom', 'edgeTo', 'length', 'top', 'left', 'right', 'peak', 'bottom', 'terrain', 'slope', 'photoX', 'photoY', 'photoW', 'photoH'], 'ints');
  c.write(w, ['finish', 'flags', 'tilt', 'texture', 'columns', 'storeys', 'width', 'height', 'balconies', 'sill', 'missing', 'seed', 'roof', 'start', 'end', 'red', 'green', 'blue', 'alpha'], 'bytes');

  let structure = 0;
  for (let i = 0; i < counts.length; i += GROUPS) structure += counts[i] + counts[i + 1];
  const list = b.boxes;
  packBoxes(w, list.subarray(0, structure * 8), table, place, floors);
  const w2 = new Writer();
  packBoxes(w2, list.subarray(structure * 8), table, place, floors);
  return {
    main: { file: w.finish({ shape: 'houses', vertices, corners: b.indices.length, farCorners: b.indicesFar.length }), report: w.report },
    detail: { file: w2.finish({ shape: 'boxes' }), report: w2.report }, table,
  };
}

function packBoxes(w, boxes, table, place, floors) {
  const f = new Float32Array(boxes.buffer, boxes.byteOffset, boxes.length), s = new Int16Array(boxes.buffer, boxes.byteOffset, boxes.length * 2), tf = new Float32Array(table.buffer);
  const n = boxes.length / 8, none = table.length / 16, c = new Lists();
  const at = new Float64Array(n * 3), turn = [];
  for (let i = 0; i < n; i++) {
    const o = i * 8, h = boxes[o + 7] & 0xffff, cell = boxes[o + 7] >>> 16;
    const [x0, y0, z0, , ax, az] = h === 0xffff ? [0, 0, 0, 0, 1, 0] : tf.subarray(h * 16, h * 16 + 6);
    const x = f[o] + (place[cell] % 64) * 256 - 8192 - x0, z = f[o + 2] + Math.floor(place[cell] / 64) * 256 - 8192 - z0, l2 = ax * ax + az * az;
    at[i * 3] = ((x * ax + z * az) / l2) * 1000; at[i * 3 + 1] = (f[o + 1] + floors[cell] - y0) * 1000; at[i * 3 + 2] = ((z * ax - x * az) / l2) * 1000;
    const yaw = Math.atan2(-az, ax) / 2, y = -Math.sin(yaw), v = Math.cos(yaw), q = [0, 1, 2, 3].map((k) => s[o * 2 + 10 + k]);
    const own = [v * q[0] + y * q[2], v * q[1] + y * q[3], v * q[2] - y * q[0], v * q[3] - y * q[1]], long = Math.hypot(...own);
    let top = 0;
    for (let k = 1; k < 4; k++) if (Math.abs(own[k]) > Math.abs(own[top]) * 1.0001) top = k;
    turn.push([top, ...own.filter((_, k) => k !== top).map((x) => Math.round((x / long) * Math.sign(own[top]) * TURN) || 0)]);
  }
  const same = (i, j) => boxes[i * 8 + 3] === boxes[j * 8 + 3] && boxes[i * 8 + 4] === boxes[j * 8 + 4] && boxes[i * 8 + 7] === boxes[j * 8 + 7] && String(turn[i]) === String(turn[j]);
  const even = (a, e) => {
    for (let j = a + 1; j < e; j++) for (let k = 0; k < 3; k++) {
      const p = Math.round(at[a * 3 + k]), q = Math.round(at[e * 3 + k]);
      if (Math.abs(p + ((q - p) * (j - a)) / (e - a) - at[j * 3 + k]) > 1.5) return false;
    }
    return true;
  };
  const turns = new Recent(), sizes = [new Recent(), new Recent(), new Recent()];
  let last = -1;
  for (let a = 0; a < n;) {
    let e = a + 1;
    while (e < n && same(a, e) && even(a, e)) e++;
    const o = a * 8, house = boxes[o + 7] & 0xffff, half = [boxes[o + 3] & 0xffff, boxes[o + 3] >>> 16, boxes[o + 4] & 0xffff];
    if (house !== last) { turns.clear(); for (const r of sizes) r.clear(); last = house; }
    c.add('row', e - a); c.add('boxHouse', house === 0xffff ? none : house); c.add('boxCell', boxes[o + 7] >>> 16);
    c.add('boxKind', (boxes[o + 4] >>> 16) & 255); c.add('cylinder', boxes[o + 4] >>> 24);
    ['X', 'Y', 'Z'].forEach((x, k) => {
      const p = Math.round(at[a * 3 + k]);
      c.add(`box${x}`, p);
      if (e - a > 1) c.add(`span${x}`, Math.round(at[(e - 1) * 3 + k]) - p);
      const back = sizes[k].find(half[k]);
      c.add(`half${k}Back`, back);
      if (!back) c.add(`half${k}`, half[k]);
    });
    const back = turns.find(String(turn[a]));
    c.add('turnBack', back);
    if (!back) { c.add('turnAxis', turn[a][0]); [0, 1, 2].forEach((k) => c.add(`turn${k}`, turn[a][k + 1])); }
    a = e;
  }
  w.ints('boxFloor', place.flatMap((p, i) => [p, floors[i]]), { lag: 2 });
  c.write(w, ['row', 'boxHouse', 'boxCell', 'boxX', 'boxY', 'boxZ', 'spanX', 'spanY', 'spanZ', 'turnBack', 'turn0', 'turn1', 'turn2', ...[0, 1, 2].flatMap((k) => [`half${k}Back`, `half${k}`])], 'ints');
  c.write(w, ['boxKind', 'cylinder', 'turnAxis'], 'bytes');
}

/** Largest differences between the original and what the game unpacks. Throws where nothing may differ. */
export function checkHouses(b, got, detail) {
  const worst = {};
  const most = (name, d, limit) => { worst[name] = Math.max(worst[name] ?? 0, d); if (!(d <= limit)) throw new Error(`${name} differs by ${d}`); };
  const count = (name, x, y) => { if (x !== y) throw new Error(`${name}: ${y} instead of ${x}`); };
  count('vertices', b.ids.length, got.ids.length);
  for (let i = 0; i < b.positions.length; i++) most('corner m', Math.abs(b.positions[i] - got.positions[i]), 0.0021);
  for (let i = 0; i < b.uvs.length; i++) most('texture cm', Math.abs(b.uvs[i] - got.uvs[i]), 1);
  const n = new Float64Array(3), m = new Float64Array(3);
  let bent = 0;
  for (let i = 0; i < b.ids.length; i++) {
    if (b.ids[i] !== got.ids[i]) throw new Error(`vertex ${i} belongs to ${got.ids[i]} instead of ${b.ids[i]}`);
    fromOctahedral(b.normals[i * 2], b.normals[i * 2 + 1], n); fromOctahedral(got.normals[i * 2], got.normals[i * 2 + 1], m);
    const d = Math.hypot(n[0] - m[0], n[1] - m[1], n[2] - m[2]);
    if (d > 0.01) bent++;
    most('normal', d, 0.05);
  }
  worst['normals off by more than 0.6 degrees'] = bent;
  for (let i = 0; i < b.indices.length; i++) if (b.indices[i] !== got.indices[i]) throw new Error(`index ${i}`);
  worst['far triangles'] = [b.indicesFar.length / 3, (got.indices.length - b.indices.length) / 3];
  for (let i = 0; i < b.faces.length; i++) if (b.faces[i] !== got.faces[i]) {
    const k = i % 8;
    if (k !== 1) throw new Error(`face ${i >> 3} word ${k}: ${got.faces[i].toString(16)} instead of ${b.faces[i].toString(16)}`);
    most('face size cm', Math.max(Math.abs((b.faces[i] & 0xffff) - (got.faces[i] & 0xffff)), Math.abs((b.faces[i] >>> 16) - (got.faces[i] >>> 16))), 1);
  }
  const all = new Uint32Array(b.boxes.length), F = new Float32Array(b.boxes.buffer, b.boxes.byteOffset, b.boxes.length), G = new Float32Array(all.buffer);
  count('boxes', b.boxes.length, got.boxes.length + detail.length);
  all.set(got.boxes); all.set(detail, got.boxes.length);
  const s = new Int16Array(b.boxes.buffer, b.boxes.byteOffset, all.length * 2), t = new Int16Array(all.buffer);
  for (let i = 0; i < all.length; i += 8) {
    for (let k = 0; k < 3; k++) most('box place m', Math.abs(F[i + k] - G[i + k]), 0.0035);
    if (b.boxes[i + 3] !== all[i + 3] || b.boxes[i + 4] !== all[i + 4] || b.boxes[i + 7] !== all[i + 7]) throw new Error(`box ${i / 8}`);
    let dot = 0, a = 0, c = 0;
    for (let k = 10; k < 14; k++) { dot += s[i * 2 + k] * t[i * 2 + k]; a += s[i * 2 + k] ** 2; c += t[i * 2 + k] ** 2; }
    const angle = 2 * Math.acos(Math.min(1, Math.abs(dot) / Math.sqrt(a * c))), long = Math.max(b.boxes[i + 3] & 0xffff, b.boxes[i + 3] >>> 16, b.boxes[i + 4] & 0xffff) / 500;
    most('box end m', angle * long, 0.02);
  }
  got.cells.forEach((cell, i) => {
    const o = i * 28;
    cell.near.concat(...cell.boxes).forEach((x, k) => { const want = k < 2 ? b.cells[o + 12 + k] : b.cells[o + 14 + k]; if (x !== want && !(k > 1 && k % 2 === 0 && !cell.boxes[(k - 2) / 2][1])) throw new Error(`cell ${i} range ${k}: ${x} instead of ${want}`); });
    cell.origin.forEach((x, k) => count('origin', b.cellsF[o + k], x));
  });
  return worst;
}
