"""Collects everything the life module needs into public/life/life.bin and life.json (format: docs/assets/life.md).

usage: python -I pack.py <dir with the .npz files> <public/life> [name]
Writes <name>.json and <name>.bin (default: the name the game loads). Use another name while working and open the game with ?life=<name>.
Parts that are not there yet are left out, so the module can be tried at any time.
"""
import json
import sys
from pathlib import Path

import numpy as np

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
name_ = sys.argv[3] if len(sys.argv) > 3 else 'life-2'              # same name as in src/render/life/data.ts
blob, size = [], 0


def put(a, align=16):
    """Appends an array and returns its byte offset."""
    global size
    pad = -size % align
    blob.append(b'\0' * pad); size += pad
    at = size; b = np.ascontiguousarray(a).tobytes()
    blob.append(b); size += len(b)
    return at


def oct16(n):
    n = np.asarray(n, float); n = n / np.maximum(np.abs(n).sum(1, keepdims=True), 1e-9)
    s = np.where(n[:, :2] >= 0, 1.0, -1.0)
    e = np.where(n[:, 2:3] >= 0, n[:, :2], (1 - np.abs(n[:, 1::-1])) * s)
    return np.round(np.clip(e, -1, 1) * 32767).astype(np.int16)


def snorm16(p, scale):
    q = np.round(p / scale * 32767); assert np.abs(q).max() <= 32767, np.abs(p).max()
    return q.astype(np.int16)


def load(name):
    f = src / f'{name}.npz'
    return np.load(f, allow_pickle=False) if f.exists() else None


def indices(f):
    assert f.max() < 65536
    f = f.astype(np.uint16).ravel()
    return np.r_[f, np.zeros(len(f) % 2, np.uint16)]


def canopy(d):
    """16-bit position and w unused, octahedral normal, span and chord, cell and layer: 24 bytes."""
    lods = []; scale = 10.0
    for i in range(4):
        p, n, a, f = d[f'p{i}'], d[f'n{i}'], d[f'a{i}'], d[f'f{i}']
        v = np.zeros(len(p), np.dtype([('p', np.int16, 4), ('n', np.int16, 2), ('uv', np.float16, 2), ('c', np.float32), ('l', np.float32)]))
        v['p'][:, :3] = snorm16(p, scale); v['n'] = oct16(n); v['uv'] = a[:, :2]; v['c'] = a[:, 2]; v['l'] = a[:, 3]
        assert v.itemsize == 24
        lods.append(dict(vertices=put(v), vertexCount=len(p), indices=put(indices(f)), indexCount=int(f.size)))
    L = d['lines']
    rec = np.zeros((len(L), 16), np.float32)
    rec[:, 0:3] = L[:, 0:3]; rec[:, 3] = L[:, 12]                     # a, radius
    rec[:, 4:7] = L[:, 3:6]; rec[:, 7] = L[:, 13]                     # b, colour index
    rec[:, 8:11] = L[:, 6:9]; rec[:, 12:15] = L[:, 9:12]              # span, chord and weight of both ends
    return dict(scale=scale, lods=lods, lines=put(rec), lineCount=len(L))


def solid(name, d):
    """Rigid or skinned mesh, 28 bytes per vertex: position (snorm16x4), normal (oct snorm16x2), colour and occlusion
    (unorm8x4), tint slot, surface, pattern, parameter (uint8x4), joints (uint8x4), weights (unorm8x4)."""
    n_lod = int(d['lods']); scale = float(max(np.abs(d[f'p{i}']).max() for i in range(n_lod)) * 1.0001)
    lods = []; lo = np.full(3, 1e9); hi = -lo
    for i in range(n_lod):
        p, n, c, m, f = (d[f'{k}{i}'] for k in 'pncmf')
        lo = np.minimum(lo, p.min(0)); hi = np.maximum(hi, p.max(0))
        v = np.zeros(len(p), np.dtype([('p', np.int16, 4), ('n', np.int16, 2), ('c', np.uint8, 4), ('m', np.uint8, 4), ('j', np.uint8, 4), ('w', np.uint8, 4)]))
        v['p'][:, :3] = snorm16(p, scale); v['n'] = oct16(n)
        v['c'] = np.round(np.clip(c, 0, 1) * 255); v['m'] = m
        if f'j{i}' in d:
            j, w = d[f'j{i}'], d[f'w{i}']
            q = np.floor(w * 255 + 0.5).astype(int); q[:, 0] += 255 - q.sum(1)
            assert q.min() >= 0
            v['j'] = j; v['w'] = q
        else:
            v['w'][:, 0] = 255
        lods.append(dict(vertices=put(v), vertexCount=len(p), indices=put(indices(f)), indexCount=int(f.size)))
    c = (lo + hi) / 2
    out = dict(scale=scale, lods=lods, center=[round(float(x), 3) for x in c], radius=round(float(np.linalg.norm(hi - lo) / 2), 3))
    if 'clips' in d:
        # Bone-frames: rotation (snorm16x4) and translation (f32x3 would be wasteful: 3 x snorm16 over tscale), 16 bytes.
        # Frame 0 is the bind pose: identity and the joint itself. All others hold the rotation and where the joint has gone,
        # so that poses blend around their joints and limbs keep their length.
        clips = json.loads(str(d['clips'])); q, t, rest = d['q'].astype(float), d['t'].astype(float), d['rest'].astype(float)   # (frames, bones, 4), (.., 3), (bones, 3)
        r = np.broadcast_to(rest, t.shape); u = q[..., :3]; t = t + r + 2 * np.cross(u, np.cross(u, r) + q[..., 3:] * r)
        q = np.concatenate([np.tile([0, 0, 0, 1.0], (1, q.shape[1], 1)), q]); t = np.concatenate([rest[None], t])
        for c in clips.values(): c['start'] += 1
        ts = float(np.abs(t).max() * 1.0001)
        a = np.zeros(q.shape[:2] + (8,), np.int16)
        a[..., :4] = np.round(q * 32767); a[..., 4:7] = np.round(t / ts * 32767)
        out.update(bones=int(q.shape[1]), frames=put(a), tscale=ts, clips=clips)
    for k in ('extra',):
        if k in d: out[k] = json.loads(str(d[k]))
    return out


out = dict(version=2)
if (d := load('canopy')) is not None: out['canopy'] = canopy(d)
out['meshes'] = {}
for f in sorted(src.glob('mesh_*.npz')):
    out['meshes'][f.stem[5:]] = solid(f.stem, np.load(f))
if (d := load('gliders')) is not None:
    info = json.loads(str(d['info']))
    for i, g in enumerate(info): g['path'] = put(d[f'p{i}'].astype(np.float32))
    out['gliders'] = dict(rate=float(d['rate']), list=info)
if (d := load('birds')) is not None:
    info = json.loads(str(d['info']))
    for i, g in enumerate(info):
        g['path'] = put(d[f'p{i}'].astype(np.float32))                # samples x birds x 3
        s = np.stack([d[f'b{i}'], d[f'f{i}']], -1)                     # samples x birds x (beat, fold)
        g['state'] = put(np.round(s * 255).astype(np.uint8))
        q = d[f'p{i}'].reshape(-1, 3); g['center'] = [round(float(x), 1) for x in (q.min(0) + q.max(0)) / 2]
        g['radius'] = round(float(np.linalg.norm(q - np.array(g['center']), axis=1).max()), 1)
    out['birds'] = dict(rate=float(d['rate']), list=info)
if (d := load('ground')) is not None:
    out['ground'] = json.loads(str(d['info']))
    for g in out['ground']['paths']: g['points'] = put(d[f"p{g.pop('index')}"].astype(np.float32))
if (d := load('lines')) is not None:
    info = json.loads(str(d['info']))
    for k, g in enumerate(info['list']): g['points'] = put(d[f'p{k}'].astype(np.float32)); g['count'] = len(d[f'p{k}'])
    info['roadClock'] = put(d['road_clock'].astype(np.float32))
    out['lines'] = info

dst.mkdir(parents=True, exist_ok=True)
data = b''.join(blob) + b'\0' * (-size % 4)
for ext, content in (('bin', data), ('json', json.dumps(out, separators=(',', ':')).encode())):
    t = dst / f'.{name_}.{ext}.tmp'; t.write_bytes(content); t.rename(dst / f'{name_}.{ext}')      # never half a file
print(f"{name_}.bin {len(data) / 1e6:.2f} MB, {name_}.json {(dst / f'{name_}.json').stat().st_size / 1e3:.1f} kB, meshes: {', '.join(out['meshes']) or '-'}")
