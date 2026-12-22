"""Download CC0 texture scans.

usage: python -I fetch.py ph  <raw_dir> <res> id [id ...]      Poly Haven maps  -> <raw_dir>/src/<id>/<map>.<ext>
       python -I fetch.py acg <raw_dir> <variant> id [id ...]  ambientCG zips   -> <raw_dir>/src/<id>/*.png|jpg

Every asset gets its own new directory. Files that already exist are kept. Only image members of a zip are extracted,
by basename, so an archive cannot write outside its directory.
"""
import concurrent.futures as cf
import io
import json
import os
import sys
import time
import urllib.request
import zipfile

UA = {"User-Agent": "Mozilla/5.0 (texture-fetch)"}
# map name -> preferred formats. 16 bit PNG for displacement, float EXR for normals, high quality JPG for the rest.
PH_MAPS = {"Diffuse": ("jpg",), "Displacement": ("png",), "nor_gl": ("exr",), "Rough": ("jpg",), "AO": ("jpg",)}


def fetch(url, timeout=300):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{url}: {err}")


def save(url, path):
    if os.path.exists(path):
        return 0
    data = fetch(url)
    with open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)
    return len(data)


def ph(raw, res, ids):
    jobs = []
    for i in ids:
        d = os.path.join(raw, "src", i)
        os.makedirs(d, exist_ok=True)
        idx = os.path.join(raw, "index", "files", i + ".json")
        if not os.path.exists(idx):
            save(f"https://api.polyhaven.com/files/{i}", idx)
        files = json.load(open(idx))
        for m, fmts in PH_MAPS.items():
            if m not in files:
                continue
            r = files[m].get(res) or files[m][sorted(files[m])[-1]]
            f = next((k for k in fmts if k in r), next(iter(r)))
            jobs.append((r[f]["url"], os.path.join(d, f"{m}.{f}")))
    with cf.ThreadPoolExecutor(10) as ex:
        n = sum(ex.map(lambda j: save(*j), jobs))
    print(f"polyhaven: {len(jobs)} files, {n/1e6:.0f} MB new")


def acg_one(raw, variant, i):
    d = os.path.join(raw, "src", i)
    if os.path.isdir(d) and os.listdir(d):
        return 0
    data = fetch(f"https://ambientcg.com/get?file={i}_{variant}.zip")
    os.makedirs(d, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            b = os.path.basename(info.filename)
            if b.lower().endswith((".png", ".jpg", ".exr")) and "NormalDX" not in b and info.file_size < 1 << 30:
                with open(os.path.join(d, b), "wb") as f:
                    f.write(z.read(info))
    return len(data)


def acg(raw, variant, ids):
    def run(i):
        try:
            return acg_one(raw, variant, i)
        except Exception as e:  # noqa: BLE001
            print("FAILED", i, e)
            return 0
    with cf.ThreadPoolExecutor(6) as ex:
        n = sum(ex.map(run, ids))
    print(f"ambientcg: {len(ids)} assets, {n/1e6:.0f} MB new")


if __name__ == "__main__":
    t = time.time()
    {"ph": ph, "acg": acg}[sys.argv[1]](sys.argv[2], sys.argv[3], sys.argv[4:])
    print(f"{time.time()-t:.0f} s")
