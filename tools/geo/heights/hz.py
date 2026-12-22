"""Reference encoder and decoder for .hz height tiles (format in docs/assets/heights.md)."""
import gzip

import numpy as np


def quantise(h, lo, hi):
    return np.clip(np.rint((h.astype(np.float64) - lo) * 65535.0 / (hi - lo)), 0, 65535).astype(np.uint16)


def encode(v):
    """u16 tile -> bytes. Gradient predictor, zigzag, low byte plane then high byte plane, gzip."""
    v = v.astype(np.uint16)
    p = np.zeros((v.shape[0] + 1, v.shape[1] + 1), np.uint16)
    p[1:, 1:] = v
    r = v - (p[1:, :-1] + p[:-1, 1:] - p[:-1, :-1])  # wraps modulo 65536
    s = r.view(np.int16).astype(np.int32)
    z = ((s << 1) ^ (s >> 15)).astype(np.uint32)
    raw = (z & 255).astype(np.uint8).tobytes() + (z >> 8 & 255).astype(np.uint8).tobytes()
    try:
        import imagecodecs  # libdeflate, a few percent smaller than zlib level 9
        return imagecodecs.gzip_encode(raw, level=12)
    except Exception:
        return gzip.compress(raw, 9, mtime=0)


def decode(data, n=2048):
    """bytes -> u16 tile, exactly what the browser has to do."""
    raw = np.frombuffer(gzip.decompress(data), np.uint8)
    z = raw[: n * n].astype(np.uint16) | raw[n * n:].astype(np.uint16) << 8
    r = (z >> 1) ^ (0 - (z & 1)).astype(np.uint16)
    # the inverse of the gradient predictor is a running sum along rows, then along columns
    r = np.cumsum(r.reshape(n, n), axis=1, dtype=np.uint16)
    return np.cumsum(r, axis=0, dtype=np.uint16)


def checksum(v):
    """Two sums the browser can recompute: plain, and weighted by (index mod 65521) + 1, both modulo 2^32."""
    f = v.ravel().astype(np.uint64)
    w = (np.arange(f.size, dtype=np.uint64) % 65521) + 1
    return int(f.sum() & 0xFFFFFFFF), int((f * w).sum() & 0xFFFFFFFF)
