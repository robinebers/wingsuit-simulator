"""Lowest ground of every raster cell inside the cliff mask, for shadows, occlusion and anything else that needs one height
per place but must not treat the space under an overhang as rock.

usage: python -I cliff_floor.py <raw_heights_dir> <public_world_dir> <zone> [<zone> ...]
Writes cliffs_floor_L0_<tx>_<ty>.hz: u16 on the L0 grid in the encoding of the height tiles,
floor = raster - value / 50 metres. 0 = same as the raster. Tiles without a difference are not written.
Adds the entry "floor" to cliffs.json.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cliff_common as C  # noqa: E402
import cliff_view as V  # noqa: E402
import hz  # noqa: E402
from cliff_common import nb  # noqa: E402


@nb.njit(cache=True)
def lowest(ci, ck, start, cj, val, h, mask, x0, z0, out):
    """ci, ck: brick columns; start: first brick of each column, bricks sorted from the top down."""
    v = np.zeros(5)
    for c in range(ci.size):
        for z in range(4):
            for x in range(4):
                i, j = ci[c] * 4 + x - x0, ck[c] * 4 + z - z0
                if i < 0 or j < 0 or i >= out.shape[1] or j >= out.shape[0] or mask[j, i] == 0:
                    continue
                best, found = 0.0, False
                for b in range(start[c], start[c + 1]):
                    for y in range(5):  # field at the centre of the raster cell
                        v[y] = 0.25 * (val[b, z, y, x] + val[b, z, y, x + 1] + val[b, z + 1, y, x] + val[b, z + 1, y, x + 1])
                    for y in range(4):
                        if v[y] < 0 <= v[y + 1]:  # rock below, air above
                            q = cj[b] * 4 + y + v[y] / (v[y] - v[y + 1])
                            if not found or q < best:
                                best, found = q, True
                if found:
                    out[j, i] = min(h[j, i], best)
    return out


def main():
    raw, pub, zones = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3:]
    H = np.asarray(C.raster(raw))
    ijk, val, _, _ = V.composite(raw, zones)
    m = V.full_mask(raw, zones)
    o = np.lexsort((-ijk[:, 1], ijk[:, 0], ijk[:, 2]))
    ijk, val = ijk[o], val[o]
    new = np.r_[True, (np.diff(ijk[:, 0]) != 0) | (np.diff(ijk[:, 2]) != 0)]
    s = np.flatnonzero(new)
    out = lowest(ijk[s, 0], ijk[s, 2], np.r_[s, len(ijk)], ijk[:, 1], val, H, m, C.X0, C.Z0, H.copy())
    d = np.rint((H - out) * 50).clip(0, 65535).astype(np.uint16)
    d[d < 25] = 0  # half a metre is noise between the two surfaces
    tiles = []
    for ty in range(4):
        for tx in range(4):
            a = d[ty * 2048:ty * 2048 + 2048, tx * 2048:tx * 2048 + 2048]
            f = pub / f"cliffs_floor_L0_{tx}_{ty}.hz"
            if not a.any():
                if f.exists():
                    f.unlink()
                continue
            b = hz.encode(a)
            assert np.array_equal(hz.decode(b), a)
            tmp = f.with_name("." + f.name + ".part")
            tmp.write_bytes(b)
            os.replace(tmp, f)
            tiles.append({"tx": tx, "ty": ty, "file": f.name, "bytes": len(b)})
    man = json.loads((pub / "cliffs.json").read_text())
    man["floor"] = {"level": "L0", "tile": 2048, "unit": 0.02, "tiles": tiles}
    tmp = pub / ".cliffs.json.part"
    tmp.write_text(json.dumps(man, indent=1))
    os.replace(tmp, pub / "cliffs.json")
    print(f"floor: {(d > 0).sum() / 1e4:.1f} ha lie lower than the raster, deepest {d.max() / 50:.0f} m, {sum(t['bytes'] for t in tiles) / 1e3:.0f} kB in {len(tiles)} tiles")


if __name__ == "__main__":
    main()
