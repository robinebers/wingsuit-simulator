// life.bin.gz: models, clips, paths and places from tools/blender/life/pack.py. docs/assets/life.md.
import { tidyMesh, packRecords } from './records.mjs';

const axes = (name, at, type, steps, o) => ['x', 'y', 'z', 'w'].map((a, i) => [`${name}.${a}`, at + i * 2, type, steps, o]);
const bytes = (name, at) => [0, 1, 2, 3].map((i) => [`${name}.${i}`, at + i, 'u8']);

export function packLife(data, json) {
  const solid = Object.values(json.meshes).flatMap((m) => m.lods), wings = json.canopy.lods, tables = [];
  for (const [lods, stride] of [[solid, 28], [wings, 24]]) for (const l of lods) tidyMesh(data.subarray(l.vertices, l.vertices + l.vertexCount * stride), stride, new Uint16Array(data.buffer, l.indices, l.indexCount));
  const signed = { signed: true };
  const mesh = (name, lods, stride, fields) => tables.push(
    { stride, runs: lods.map((l) => [l.vertices, l.vertexCount]), fields: [...axes(name, 0, 'u16', 1, signed).slice(0, 3), [`${name}.n`, 8, 'u16', 1, signed], [`${name}.m`, 10, 'u16', 1, signed], ...fields] },
    { stride: 2, runs: lods.map((l) => [l.indices, l.indexCount]), fields: [[`${name}.corner`, 0, 'corner']] });
  mesh('body', solid, 28, [...bytes('colour', 12), ...bytes('look', 16), ...bytes('joint', 20), ...bytes('weight', 24)]);
  mesh('wing', wings, 24, [['span', 12, 'u16'], ['chord', 14, 'u16'], ['cell', 16, 'f32', 1024], ['layer', 20, 'f32', 1024]]);
  tables.push({ stride: 64, runs: [[json.canopy.lines, json.canopy.lineCount]], fields: Array.from({ length: 16 }, (_, i) => [`line.${i}`, i * 4, 'f32', 65536]) });
  for (const [name, m] of Object.entries(json.meshes)) if (m.frames) {
    const frames = 1 + Math.max(...Object.values(m.clips).map((c) => c.start + c.frames)) - 1;
    tables.push({ stride: 16, runs: [[m.frames, frames * m.bones]], fields: [...axes(`${name}.turn`, 0, 'u16', 1, { signed: true, lag: m.bones }), ...axes(`${name}.move`, 8, 'u16', 1, { signed: true, lag: m.bones }).slice(0, 3)] });
  }
  const path = (name, at, count, lag = 1, steps = 1024) => tables.push({ stride: 12, runs: [[at, count]], fields: ['x', 'y', 'z'].map((a, i) => [`${name}.${a}`, i * 4, 'f32', steps, { lag }]) });
  json.gliders.list.forEach((g, i) => path(`glider${i}`, g.path, g.n));
  json.birds.list.forEach((b, i) => {
    path(`flock${i}`, b.path, b.n * b.samples, b.n);
    tables.push({ stride: 2, runs: [[b.state, b.n * b.samples]], fields: [[`beat${i}`, 0, 'u8', 1, { lag: b.n }], [`fold${i}`, 1, 'u8', 1, { lag: b.n }]] });
  });
  json.ground.paths.forEach((p, i) => path(`path${i}`, p.points, p.count));
  json.lines.list.forEach((l, i) => path(`track${i}`, l.points, l.count));
  tables.push({ stride: 4, runs: [[json.lines.roadClock, json.lines.list.find((l) => l.kind === 'road').count]], fields: [['clock', 0, 'f32', 1024]] });
  return { ...packRecords(data, tables, json), tables, plain: data };
}
