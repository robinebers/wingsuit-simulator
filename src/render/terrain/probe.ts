/**
 * Elevation of the ground as it is drawn, for the few points somebody stands on. Only the GPU knows the displaced rock, so the meshes
 * around the points are read back, once each, and the answer comes from their triangles.
 */
import type { Engine } from '../../engine/engine';
import type { Vec3 } from '../../game/state';
import { State, voxelSize, type Chunk, type ChunkTree } from './lod';
import { QUAD_BYTES, VERTEX_BYTES, type Mesher } from './mesher';

/** How far above and below a point the ground may be, metres. */
const ABOVE = 0.6;
const BELOW = 3;

/** Three corners per triangle, metres above the chunk's corner. Null until they arrive. */
interface Triangles { corners: Float32Array | null }

export class GroundProbe {
  /** Meshes read so far. A chunk that was given up and made again has another place in the pool. */
  private meshes = new Map<Chunk, Triangles & { vertex: number }>();

  constructor(private eng: Engine, private tree: ChunkTree, private mesher: Mesher) {}

  /** Elevations below the points, or null as long as something is missing. `encoder` already holds the copies into the pools. */
  heights(points: readonly Vec3[], encoder: GPUCommandEncoder): number[] | null {
    let ready = true;
    const near = new Set<Chunk>();
    const heights = points.map((p) => {
      let top = -Infinity;
      for (const c of this.tree.column(p[0], p[2], p[1] - BELOW, p[1] + ABOVE)) {
        near.add(c);
        const mesh = this.mesh(c, encoder);
        if (mesh) top = Math.max(top, highest(mesh, p[0] - c.x, p[2] - c.z, p[1] + ABOVE - c.y) + c.y);
        else ready = false;
      }
      return top;
    });
    for (const c of this.meshes.keys()) if (!near.has(c)) this.meshes.delete(c);
    return ready && heights.every((h) => h > -Infinity) ? heights : null;
  }

  private mesh(c: Chunk, encoder: GPUCommandEncoder): Float32Array | null {
    if (c.state !== State.Stored) return null;
    const known = this.meshes.get(c);
    if (known?.vertex === c.vertex) return known.corners;
    const mesh = { vertex: c.vertex, corners: null as Float32Array | null };
    this.meshes.set(c, mesh);
    const vertexBytes = c.vertices * VERTEX_BYTES;
    const read = this.eng.device.createBuffer({ label: 'terrain probe', size: vertexBytes + c.quads * QUAD_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    encoder.copyBufferToBuffer(this.mesher.vertexBuffer, c.vertex * VERTEX_BYTES, read, 0, vertexBytes);
    encoder.copyBufferToBuffer(this.mesher.indexBuffer, c.quad * QUAD_BYTES, read, vertexBytes, c.quads * QUAD_BYTES);
    // The engine submits in this same task, so a microtask runs after the submit.
    void Promise.resolve().then(() => read.mapAsync(GPUMapMode.READ)).then(() => {
      const data = new Uint16Array(read.getMappedRange());
      const unit = voxelSize(c.level) / 1024;
      const corners = new Float32Array(c.quads * 18);
      for (let i = 0; i < c.quads * 6; i++) {
        const v = (data[vertexBytes / 2 + i] * VERTEX_BYTES) / 2;
        for (let a = 0; a < 3; a++) corners[i * 3 + a] = (data[v + a] - 1024) * unit;
      }
      mesh.corners = corners;
      read.destroy();
    }, () => this.meshes.delete(c));
    return null;
  }
}

/** Highest point of the triangles above (x, z), not higher than `limit`. */
function highest(t: Float32Array, x: number, z: number, limit: number): number {
  let top = -Infinity;
  for (let i = 0; i < t.length; i += 9) {
    const ax = t[i] - x, az = t[i + 2] - z, bx = t[i + 3] - x, bz = t[i + 5] - z, cx = t[i + 6] - x, cz = t[i + 8] - z;
    const u = bx * cz - bz * cx, v = cx * az - cz * ax, w = ax * bz - az * bx, area = u + v + w;
    if (area === 0 || u * area < 0 || v * area < 0 || w * area < 0) continue;
    const y = (u * t[i + 1] + v * t[i + 4] + w * t[i + 7]) / area;
    if (y > top && y <= limit) top = y;
  }
  return top;
}
