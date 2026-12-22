"""Read small native 10 cm windows of the open swisstopo SWISSIMAGE for calibration (never shipped).

usage: python -I ortho_ref.py <swissimage-dop10.json> <out_dir> name:x:z:size_m [...]      x,z in the project's world frame
"""
import concurrent.futures as cf
import json
import os
import sys

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window

os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                  GDAL_HTTP_MULTIPLEX="YES", GDAL_HTTP_TIMEOUT="40")
idx = json.load(open(sys.argv[1]))
out = sys.argv[2]
os.makedirs(out, exist_ok=True)


def one(spec):
    name, x, z, size = spec.split(":")
    x, z, size = float(x), float(z), float(size)
    e, n = 2638000 + x, 1157000 - z
    key = f"{int(e//1000)}-{int(n//1000)}"
    url = idx[key]["assets"][0]
    with rasterio.open("/vsicurl/" + url) as ds:
        r, c = ds.index(e - size / 2, n + size / 2)
        px = int(round(size / ds.res[0]))
        r = min(max(r, 0), ds.height - px)
        c = min(max(c, 0), ds.width - px)
        a = np.moveaxis(ds.read([1, 2, 3], window=Window(c, r, px, px)), 0, -1)
    np.save(os.path.join(out, name + ".npy"), a)
    Image.fromarray(a).save(os.path.join(out, name + ".png"))
    return f"{name} {key} {a.shape} res {ds.res[0]} mean {a.reshape(-1,3).mean(0).round(1)}"


with cf.ThreadPoolExecutor(8) as ex:
    for m in ex.map(lambda s: (lambda: one(s))() if True else None, sys.argv[3:]):
        print(m, flush=True)
