"""Read the 0.2 m overview of the SWISSIMAGE COGs of one epoch and area-average it to the 0.5 m L0 grid.

usage: python -I fetch_l0.py <index_dir> <out_dir> <epoch: 2018|2021|2024> [threads]
Writes <out_dir>/l0_<epoch>/<key>.npy (uint8 2000x2000x3, one km square at 0.5 m), resumable.
East of the project the epochs were flown a year earlier (2017, 2020, 2023); those fill in where the main year is missing.
"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                  GDAL_HTTP_USERAGENT="geodata-client/1.0", GDAL_HTTP_MAX_RETRY="6", GDAL_HTTP_RETRY_DELAY="1",
                  GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_HTTP_MULTIPLEX="YES", GDAL_HTTP_VERSION="2",
                  VSI_CACHE="TRUE", CPL_VSIL_CURL_CHUNK_SIZE="524288", GDAL_CACHEMAX="1024")
import rasterio  # noqa: E402
from rasterio.windows import Window  # noqa: E402

ALT = {"2018": ["2018", "2017"], "2021": ["2021", "2020"], "2024": ["2024", "2023"]}


def area_down(a):
    """5000 -> 2000 per axis (ratio 2.5) with exact area weights."""
    def ax(v):
        v = v.reshape((v.shape[0] // 5, 5) + v.shape[1:])
        p = (v[:, 0] + v[:, 1] + 0.5 * v[:, 2]) / 2.5
        q = (0.5 * v[:, 2] + v[:, 3] + v[:, 4]) / 2.5
        return np.stack([p, q], 1).reshape((-1,) + v.shape[2:])
    a = ax(a.astype(np.float32))
    return ax(a.transpose(1, 0, 2)).transpose(1, 0, 2)


def job(a):
    url, dst = a
    if dst.exists():
        return 0
    for i in range(5):
        try:
            with rasterio.open("/vsicurl/" + url, overview_level=0) as s:   # 0.2 m
                assert s.width == 5000, s.width
                v = s.read().transpose(1, 2, 0)
            break
        except Exception as e:
            if i == 4:
                print("FAILED", url, e, flush=True); return 0
            time.sleep(1 + i)
    # average in linear-ish light so dark and bright texels mix correctly
    out = np.sqrt(area_down(np.square(v.astype(np.float32))))
    tmp = dst.with_suffix(".tmp.npy"); np.save(tmp, np.clip(out + 0.5, 0, 255).astype(np.uint8)); tmp.rename(dst)
    return 1


def main():
    idx, out, ep = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    nt = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    years = json.loads((idx / "years.json").read_text())
    d = out / f"l0_{ep}"; d.mkdir(parents=True, exist_ok=True)
    jobs = []
    for e in range(2633, 2642):
        for n in range(1152, 1162):
            k = f"{e}-{n}"
            y = next((y for y in ALT[ep] if y in years[k]), None)
            if y:
                jobs.append((years[k][y]["cm10"], d / f"{k}.npy"))
    # tiles nearest the flight line first
    jobs.sort(key=lambda j: abs(int(j[1].stem[:4]) - 2636.5) + abs(int(j[1].stem[5:]) - 1156.5))
    t = time.time()
    with ThreadPoolExecutor(nt) as ex:
        for i, _ in enumerate(ex.map(job, jobs)):
            if i % 10 == 9:
                print(ep, i + 1, "of", len(jobs), round(time.time() - t), "s", flush=True)
    print(ep, "done", len(list(d.glob('*-*.npy'))), round(time.time() - t), "s", flush=True)


main()
