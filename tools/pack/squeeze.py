"""Packs finished .gz files once more, as tightly as gzip allows. Slow, saves 1 to 6 percent, the content stays the same.

usage: python -I squeeze.py <file.gz> ...     needs zopfli (pip install zopfli)
"""
import gzip, os, sys
from concurrent.futures import ProcessPoolExecutor
import zopfli.gzip


def squeeze(path):
    with open(path, "rb") as f:
        old = f.read()
    data = gzip.decompress(old)
    new = zopfli.gzip.compress(data, numiterations=15)
    assert gzip.decompress(new) == data, path
    if len(new) < len(old):
        with open(path + ".part", "wb") as f:
            f.write(new)
        os.replace(path + ".part", path)
    return path, len(old), min(len(old), len(new))


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        for path, old, new in pool.map(squeeze, sys.argv[1:]):
            print(f"{path}: {old / 1e6:.2f} -> {new / 1e6:.2f} MB")
