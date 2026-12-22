"""Download the static sources: DEM windows, water masks, land cover, border and names.
usage: python -I fetch_static.py <raw/far dir> <dem|wbm|wc|vec|peaks>   ("peaks" extracts summits from the names file)
"""
import sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from fetch_cog import fetch_window

raw, what = Path(sys.argv[1]), sys.argv[2]
UA = {"User-Agent": "geodata-client/1.0"}


def get(url, out):
    out = Path(out)
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r, open(tmp, "wb") as f:
        while b := r.read(1 << 20):
            f.write(b)
    tmp.rename(out)
    print("got", out.name, round(out.stat().st_size / 1e6, 1), "MB", flush=True)


ALTI = "https://data.geo.admin.ch/ch.swisstopo.swissaltiregio/swissaltiregio/swissaltiregio_2056_5728.tif"
COP = "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N{:02d}_00_E{:03d}_00_DEM/"
WC = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{}_Map.tif"

if what == "dem":
    with ThreadPoolExecutor(2) as ex:
        a = ex.submit(fetch_window, ALTI, raw / "dem/alti_L2_10m", C.bounds_lv95("L2", 400), None, None, 6)
        b = ex.submit(fetch_window, ALTI, raw / "dem/alti_L3_40m", C.bounds_lv95("L3", 1600), 0, None, 6)
        print(a.result(), b.result())
elif what == "wbm":
    def one(t):
        la, lo = t
        n = f"Copernicus_DSM_COG_10_N{la:02d}_00_E{lo:03d}_00_WBM.tif"
        get(COP.format(la, lo) + "AUXFILES/" + n, raw / "wbm" / n)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, [(a, o) for a in (45, 46, 47) for o in (6, 7, 8, 9)]))
elif what == "wc":
    jobs = [("N45E006", "L2", (7.49, 46.25, 8.39, 46.88), None), ("N45E006", "L3", (6.15, 45.33, 9.0, 47.78), 0),
            ("N45E009", "L3b", (9.0, 45.33, 9.74, 47.78), 0)]
    with ThreadPoolExecutor(3) as ex:
        for r in ex.map(lambda j: fetch_window(WC.format(j[0]), raw / f"wc/wc_{j[1]}", j[2], j[3], None, 4), jobs):
            print(r, flush=True)
elif what == "vec":
    base = "https://data.geo.admin.ch/"
    (raw / "vec").mkdir(parents=True, exist_ok=True)
    jobs = [("ch.swisstopo.swissnames3d/swissnames3d_2026/swissnames3d_2026_2056.csv.zip", "vec/names/swissnames3d.csv.zip"),
            ("ch.swisstopo.swissboundaries3d/swissboundaries3d_2027-01/swissboundaries3d_2027-01_2056_5728.gdb.zip", "vec/boundaries/swissboundaries3d.gdb.zip")]
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(lambda j: get(base + j[0], raw / j[1]), jobs))
elif what == "peaks":
    import csv, io, json, zipfile

    rows = []
    with zipfile.ZipFile(raw / "vec/names/swissnames3d.csv.zip") as z, z.open("swissNAMES3D_PKT.csv") as f:
        for r in csv.DictReader(io.TextIOWrapper(f, "utf-8-sig"), delimiter=";"):
            if "ipfel" in r["OBJEKTART"]:
                rows.append((r["NAME"], r["OBJEKTART"], float(r["E"]), float(r["N"]), float(r["Z"] or 0)))
    (raw / "vec/peaks.json").write_text(json.dumps(rows))
    print(len(rows), "summits")
