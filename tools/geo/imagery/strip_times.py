"""Refine the exposure time of every flight strip over the project to about half a minute.

usage: python -I strip_times.py <imagery_dir> <shared_dir> <year> [<year> ...]
Uses fit_sun.py output to pick the blocks a strip dominates, then scans its time in 1 min steps for the best
correlation of shading and shadows with the photo. Writes <imagery_dir>/times_<year>.json:
  [{id, minute, az, el, blocks, corr, geo_min}, ...]   geo_min = minutes after the strip start
"""
import json, os, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import numba
sys.path.insert(0, str(Path(__file__).resolve().parent))
numba.set_num_threads(int(os.environ.get("NT", "3")))
import relief as R  # noqa: E402
from fit_sun import block_stats, corr, half, smooth  # noqa: E402
from sunpos import sun, to_wgs  # noqa: E402

SPEED = 140.0


def main():
    src, shared = Path(sys.argv[1]), Path(sys.argv[2])
    strips = json.loads((src / "index" / "strips.json").read_text())
    dsm = half(np.load(shared / "dsm_L1_2m.npy")); rel = R.Relief(dsm, 4.0); nrm = R.normals(dsm, 4.0)
    lon, lat = to_wgs(2638000, 1157000)
    for year in sys.argv[3:]:
        t0 = time.time()
        z = np.load(src / f"sun_{year}.npz"); cand, best, score = z["cand"], z["best"], z["score"]
        a = np.load(src / f"m2_{year}.npy", mmap_mode="r")
        img = half(np.asarray(a[..., 0]) * 0.3 + np.asarray(a[..., 1]) * 0.6 + np.asarray(a[..., 2]) * 0.1)
        valid = half((np.asarray(a[..., 1]) > 0)) > 0.99
        img = np.sqrt(img / 255); st = np.zeros((1024, 1024, 6))
        out = []
        for s in strips:
            if s["date"][:4] != year or s["start"][0] is None:
                continue
            x0, y0, x1, y1 = s["bbox"]
            if x1 < 2629808 or x0 > 2646192 or y1 < 1148808 or y0 > 1165192:
                continue
            geo = abs(2638000 - s["start"][0]) / SPEED / 60 if (x1 - x0) > (y1 - y0) else abs(1157000 - s["start"][1]) / SPEED / 60
            m0 = int(s["utc"][:2]) * 60 + int(s["utc"][2:])
            c = cand[best]
            jj, ii = np.meshgrid(np.arange(1024), np.arange(1024))
            e, n = 2629808 + jj * 16 + 8, 1165192 - ii * 16 - 8
            # blocks whose fitted time is close to this strip and that it covers
            w = (c[..., 0] == int(s["date"])) & (np.abs(c[..., 1] - m0 - geo) < 7) & (score > 0.6) & valid[::4, ::4] \
                & (e > x0) & (e < x1) & (n > y0) & (n < y1)
            if w.sum() < 400:
                continue
            off = np.arange(max(round(geo) - 6, 0), round(geo) + 7); v = []
            for k in off:
                az, el = sun(datetime.strptime(s["date"], "%Y%m%d").replace(tzinfo=timezone.utc) + timedelta(minutes=float(m0 + k)), lon, lat)
                block_stats(img, rel.sun(az, el) * R.ndotl(nrm, R.sun_vec(az, el)), valid, 4, st)
                v.append(float(corr(smooth(st, 8.0))[w].mean()))
            v = np.array(v); p = int(v.argmax()); d = 0.0
            if 0 < p < len(v) - 1:
                d = 0.5 * (v[p - 1] - v[p + 1]) / (v[p - 1] - 2 * v[p] + v[p + 1])
            g = float(off[p] + d)
            az, el = sun(datetime.strptime(s["date"], "%Y%m%d").replace(tzinfo=timezone.utc) + timedelta(minutes=m0 + g), lon, lat)
            out.append({"id": s["id"], "minute": round(m0 + g, 2), "az": round(az, 3), "el": round(el, 3), "blocks": int(w.sum()),
                        "corr": round(float(v.max()), 4), "geo_min": round(g, 2), "expected_min": round(geo, 2),
                        "speed": round(geo * SPEED / max(g, .1), 1)})
            print(out[-1], flush=True)
        (src / f"times_{year}.json").write_text(json.dumps(out, indent=1))
        print(year, round(time.time() - t0, 1), "s", flush=True)


main()
