// plants.bin.gz and rocks.bin.gz: small meshes from tools/blender/ground. docs/assets/ground.md.
import { packRecords, tidyMesh } from './records.mjs';

const signed = { signed: true };
const half = (names) => names.map((n, i) => [n, i * 2, 'u16', 1, signed]);
const bytes = (names, at, o) => names.map((n, i) => [n, at + i, 'u8', 1, o]);

function packMeshes(data, file, meshes, stride, fields) {
  const lods = meshes.flatMap((m) => m.lods), corner = (l) => file.indexOffset + l.first * 2;
  for (const l of lods) tidyMesh(data.subarray(l.base * stride, (l.base + l.vertices) * stride), stride, new Uint16Array(data.buffer, corner(l), l.count));
  const tables = [{ stride, runs: lods.map((l) => [l.base * stride, l.vertices]), fields }, { stride: 2, runs: lods.map((l) => [corner(l), l.count]), fields: [['corner', 0, 'corner']] }];
  return { ...packRecords(data, tables, file), tables, plain: data };
}

export const packPlants = (data, file) => packMeshes(data, file, file.meshes, 16, [...half(['x', 'y', 'z', 'tint']), ...bytes(['nx', 'ny', 'nz', 'open'], 8, signed), ...bytes(['r', 'g', 'b', 'through'], 12)]);
export const packRocks = (data, file) => packMeshes(data, file, file.shapes, 8, half(['x', 'y', 'z', 'w']));
