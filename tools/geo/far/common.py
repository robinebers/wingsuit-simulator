"""Shared constants and helpers for the far terrain (L2 65 km, L3 262 km).

World frame: x = E - 2638000, z = 1157000 - N (LV95). Row 0 is north, column 0 is west, pixel-is-area.
"""
import gzip
import os

# GDAL reads these from the process environment, so worker threads see them too.
for _k, _v in dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    GDAL_HTTP_USERAGENT="geodata-client/1.0",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
    GDAL_HTTP_MULTIPLEX="YES",
    GDAL_HTTP_VERSION="2",
    GDAL_HTTP_MAX_RETRY="6",
    GDAL_HTTP_RETRY_DELAY="1",
    GDAL_INGESTED_BYTES_AT_OPEN="1000000",
    GDAL_CACHEMAX="1024",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
    NUMBA_NUM_THREADS="3",
    OMP_NUM_THREADS="3",
).items():
    os.environ.setdefault(_k, _v)

import numpy as np

E0, N0 = 2638000.0, 1157000.0
TILE = 2048
HALF = {"L1": 8192, "L2": 32768, "L3": 131072}
#: samples along one side
N_HEIGHT = {"L1": 8192, "L2": 4096, "L3": 4096}
N_COLOR = {"L1": 8192, "L2": 8192, "L3": 4096}

ROCK, SCREE, SNOW, ICE, GRASS, FOREST, DIRT, ASPHALT, WATER, BUILDING, RIVERBED = range(11)


def cell(level, kind="height"):
    n = (N_HEIGHT if kind == "height" else N_COLOR)[level]
    return 2 * HALF[level] / n


def bounds_lv95(level, margin=0.0):
    """left, bottom, right, top in LV95."""
    h = HALF[level] + margin
    return E0 - h, N0 - h, E0 + h, N0 + h


def transform_lv95(level, n):
    from rasterio.transform import Affine

    c = 2 * HALF[level] / n
    return Affine(c, 0, E0 - HALF[level], 0, -c, N0 + HALF[level])


def srgb_encode(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def srgb_decode(x):
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


# ---- shipped formats -------------------------------------------------------------------------------------------------

def hz_encode(v):
    """u16 tile -> gzip bytes. Residual against left + up - upleft, zigzag, low bytes then high bytes."""
    v = v.astype(np.int32)
    p = np.zeros((v.shape[0] + 1, v.shape[1] + 1), np.int32)
    p[1:, 1:] = v
    r = (p[1:, 1:] - (p[1:, :-1] + p[:-1, 1:] - p[:-1, :-1])) & 0xFFFF
    s = r.astype(np.uint16).view(np.int16).astype(np.int32)
    z = ((s << 1) ^ (s >> 15)) & 0xFFFF
    return gzip.compress((z & 255).astype(np.uint8).tobytes() + (z >> 8).astype(np.uint8).tobytes(), 9, mtime=0)


def hz_decode(b, n=TILE):
    a = np.frombuffer(gzip.decompress(b), np.uint8)
    z = a[: n * n].astype(np.int32) | (a[n * n:].astype(np.int32) << 8)
    r = (z >> 1) ^ -(z & 1)
    # inverse of the 2D difference is a 2D running sum modulo 65536
    return (np.cumsum(np.cumsum(r.reshape(n, n).astype(np.int64), 0), 1) & 0xFFFF).astype(np.uint16)
