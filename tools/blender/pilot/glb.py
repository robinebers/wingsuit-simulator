"""Minimal glTF 2.0 binary writer for skinned, morphed meshes."""
import json, struct
import numpy as np


class Writer:
    def __init__(self):
        self.j = dict(asset=dict(version='2.0', generator='wingsuit pilot tools'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], accessors=[], bufferViews=[],
                      buffers=[{}], materials=[], skins=[], animations=[])
        self.b = bytearray()

    def acc(self, a, typ, target=None, norm=False, minmax=False):
        a = np.ascontiguousarray(a); ct = {np.dtype('float32'): 5126, np.dtype('uint32'): 5125, np.dtype('uint16'): 5123, np.dtype('uint8'): 5121, np.dtype('int16'): 5122, np.dtype('int8'): 5120}[a.dtype]
        while len(self.b) % 4: self.b.append(0)
        v = dict(buffer=0, byteOffset=len(self.b), byteLength=a.nbytes)
        if target: v['target'] = target
        if a.ndim > 1 and a.dtype.itemsize * a.shape[1] % 4 and target == 34962: raise ValueError('vertex stride must be a multiple of 4')
        self.b += a.tobytes(); self.j['bufferViews'].append(v)
        x = dict(bufferView=len(self.j['bufferViews']) - 1, componentType=ct, count=len(a), type=typ)
        if norm: x['normalized'] = True
        if minmax: x['min'] = [float(q) for q in np.atleast_1d(a.min(0))]; x['max'] = [float(q) for q in np.atleast_1d(a.max(0))]
        self.j['accessors'].append(x); return len(self.j['accessors']) - 1

    def material(self, **k): self.j['materials'].append(k); return len(self.j['materials']) - 1

    def mesh(self, name, v, f, n=None, t=None, uv=None, uv1=None, color=None, joints=None, weights=None, morphs=None, morph_names=None, morph_weights=None, material=None, extras=None):
        A = dict(POSITION=self.acc(v.astype(np.float32), 'VEC3', 34962, minmax=True))
        if n is not None: A['NORMAL'] = self.acc(n.astype(np.float32), 'VEC3', 34962)
        if t is not None: A['TANGENT'] = self.acc(t.astype(np.float32), 'VEC4', 34962)
        if uv is not None: A['TEXCOORD_0'] = self.acc(uv.astype(np.float32), 'VEC2', 34962)
        if uv1 is not None: A['TEXCOORD_1'] = self.acc(uv1.astype(np.float32), 'VEC2', 34962)
        if color is not None: A['COLOR_0'] = self.acc((np.clip(color, 0, 1) * 255 + .5).astype(np.uint8), 'VEC4', 34962, True)
        if joints is not None: A['JOINTS_0'] = self.acc(joints.astype(np.uint8), 'VEC4', 34962); A['WEIGHTS_0'] = self.acc(weights.astype(np.float32), 'VEC4', 34962)
        p = dict(attributes=A, indices=self.acc(f.astype(np.uint32).ravel(), 'SCALAR', 34963), mode=4)
        if material is not None: p['material'] = material
        m = dict(name=name, primitives=[p])
        if morphs is not None:
            p['targets'] = [dict(POSITION=self.acc(d.astype(np.float32), 'VEC3', 34962, minmax=True)) for d in morphs]
            m['weights'] = [float(x) for x in morph_weights]; m['extras'] = dict(targetNames=list(morph_names), **(extras or {}))
        elif extras: m['extras'] = extras
        self.j['meshes'].append(m); return len(self.j['meshes']) - 1

    def node(self, **k): self.j['nodes'].append(k); return len(self.j['nodes']) - 1

    def save(self, path):
        while len(self.b) % 4: self.b.append(0)
        self.j['buffers'][0]['byteLength'] = len(self.b)
        for k in ('materials', 'skins', 'animations'):
            if not self.j[k]: del self.j[k]
        js = json.dumps(self.j, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
        with open(path, 'wb') as f:
            f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(self.b))); f.write(struct.pack('<II', len(js), 0x4E4F534A)); f.write(js)
            f.write(struct.pack('<II', len(self.b), 0x004E4942)); f.write(self.b)
        return 28 + len(js) + len(self.b)


def quat(R):
    """Rotation matrix to x, y, z, w."""
    m = R; t = np.trace(m)
    if t > 0: s = np.sqrt(t + 1) * 2; q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, .25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]: s = np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2; q = [.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]: s = np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2; q = [(m[0, 1] + m[1, 0]) / s, .25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else: s = np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2; q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, .25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q); return q / np.linalg.norm(q)
