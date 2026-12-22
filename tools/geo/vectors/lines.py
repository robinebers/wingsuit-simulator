"""Cable cars, gondolas, chairlifts, goods lifts and power lines as 3D ropes, pylons and cabins.

Pylons are filtered out of the public surface model, so heights start from typical values per system and are raised until
every rope clears the ground with its real sag. Writes public/world/lines.json.
usage: python -I lines.py <osm_dir> <shared_dir> <public_world_dir> <work_dir>
"""
import json, math, pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import Osm, Terrain

# C = rope tension / weight per metre: the catenary parameter. sag at mid-span = L^2 / (8 C cos(slope))
KIND = {
    "tram":    dict(C=4300, haulC=3500, station=8.5, pylon=32, clear=8,  gauge=8.4, r=.027, track=2, pr=1.6, maxh=55),
    "3s":      dict(C=4600, haulC=3700, station=8.0, pylon=45, clear=12, gauge=13., r=.028, track=2, pr=1.9, maxh=80),
    "gondola": dict(C=1450, haulC=0,    station=5.6, pylon=15, clear=6,  gauge=6.1, r=.026, track=1, pr=.55, maxh=38),
    "chair":   dict(C=1150, haulC=0,    station=4.6, pylon=10.5, clear=5.2, gauge=5.4, r=.023, track=1, pr=.42, maxh=34),
    "tbar":    dict(C=850,  haulC=0,    station=4.0, pylon=8,  clear=3.6, gauge=2.6, r=.011, track=1, pr=.25, maxh=16),
    "goods":   dict(C=1700, haulC=0,    station=3.5, pylon=9,  clear=3.0, gauge=1.6, r=.012, track=1, pr=.3, maxh=40),
    "power":   dict(C=1350, haulC=0,    station=17., pylon=19, clear=7,  gauge=6.4, r=.012, track=1, pr=1.1, maxh=62),
    "minor":   dict(C=750,  haulC=0,    station=9.,  pylon=9.5, clear=5, gauge=1.7, r=.008, track=1, pr=.16, maxh=24),
}
OSMK = {"cable_car": "tram", "gondola": "gondola", "chair_lift": "chair", "t-bar": "tbar", "platter": "tbar", "goods": "goods"}


def num(v, d):
    try:
        return float(str(v).replace(",", ".").split(":")[0])
    except (TypeError, ValueError):
        return d


def minutes(v, d):
    if not v:
        return d
    if ":" in str(v):
        a, b = str(v).split(":")[:2]
        return float(a) + float(b) / 60
    return num(v, d)


def span(a, b, C, n):
    """Points of a sagging rope between two supports (parabola with slope correction)."""
    L = math.hypot(b[0] - a[0], b[2] - a[2]); dy = b[1] - a[1]
    cosp = L / max(math.hypot(L, dy), 1e-6)
    t = np.linspace(0, 1, n)
    y = a[1] + dy * t - L * L / (2 * C * max(cosp, .3)) * t * (1 - t)
    return np.column_stack([a[0] + (b[0] - a[0]) * t, y, a[2] + (b[2] - a[2]) * t])


def solve_heights(ter, S, h, movable, K, pad):
    """Raise pylons until the lowest rope clears the terrain below the whole corridor."""
    base = ter.h(S[:, 0], S[:, 1])
    C = K["haulC"] or K["C"]
    g = K["gauge"] / 2
    # on a cross slope the uphill rope needs room too
    d = np.gradient(S, axis=0) if len(S) > 2 else np.repeat(S[1:2] - S[0:1], 2, 0)
    d = d / np.maximum(np.linalg.norm(d, axis=1), 1e-6)[:, None]
    side = np.max([ter.h(S[:, 0] - d[:, 1] * o, S[:, 1] + d[:, 0] * o) for o in (-g, g)], axis=0) - base
    h = np.maximum(h, side + 2.8)
    bad = 0.; at = None
    for it in range(60):
        worst = 0.; at = None
        lift = np.zeros(len(S))
        for i in range(len(S) - 1):
            a = (S[i, 0], base[i] + h[i], S[i, 1]); b = (S[i + 1, 0], base[i + 1] + h[i + 1], S[i + 1, 1])
            L = math.hypot(b[0] - a[0], b[2] - a[2])
            p = span(a, b, C, max(int(L / 6), 3) + 1)
            d = np.array([b[0] - a[0], b[2] - a[2]]) / max(L, 1e-6); nr = np.array([-d[1], d[0]])
            th = np.max([ter.h(p[:, 0] + nr[0] * o, p[:, 2] + nr[1] * o) for o in (-g, 0, g)], axis=0)
            s = np.linspace(0, L, len(p))
            want = K["clear"] * np.clip(np.minimum(s if not movable[i] else s + 1e3, L - s if not movable[i + 1] else 1e3) / pad, 0, 1)
            m = th + want - p[:, 1]
            k = int(m.argmax())
            if m[k] > .05:
                if m[k] > worst:
                    worst = float(m[k]); at = (i, s[k] / max(L, 1e-6))
                f = s[k] / max(L, 1e-6)
                wa, wb = (1 - f) * movable[i], f * movable[i + 1]
                den = wa * (1 - f) + wb * f
                if den > 1e-4:
                    lift[i] = max(lift[i], m[k] * wa / den); lift[i + 1] = max(lift[i + 1], m[k] * wb / den)
        bad = worst
        if worst < .05:
            break
        h = np.minimum(h + lift * 1.02, np.where(movable, K["maxh"], h))
    return base, h, bad, at


def main():
    o = Osm(sys.argv[1]); ter = Terrain(sys.argv[2]); pub = Path(sys.argv[3]); work = Path(sys.argv[4])
    lines, ropes, seg = [], [], []

    def tag(i, k):
        return o.nodes.get(i, {}).get("tags", {}).get(k)

    src = []
    for e, tg, g, ids in o.ways("infra", "aerialway", set(OSMK)):
        if tg.get("planned") == "yes" or not (np.abs(g) < 8180).all(1).any():
            continue
        k = OSMK[tg["aerialway"]]
        if tg.get("name") == "Eiger Express":
            k = "3s"
        src.append((k, tg, g, ids, e["id"]))
    for e, tg, g, ids in o.ways("infra", "power", ("line", "minor_line")):
        if (np.abs(g) < 8180).all(1).any():
            src.append(("power" if tg["power"] == "line" else "minor", tg, g, ids, e["id"]))
    for k, tg, g, ids, wid in src:
        if k == "power" and np.linalg.norm(np.diff(g, axis=0), axis=1).sum() / max(len(g) - 1, 1) < 70:
            k = "minor"  # supports this close together are poles, not lattice towers
        K = dict(KIND[k])
        m = (np.abs(g) < 8185).all(1)
        i0, i1 = int(np.argmax(m)), len(m) - int(np.argmax(m[::-1]))
        g, ids = g[i0:i1], ids[i0:i1]
        if len(g) < 2:
            continue
        electric = k in ("power", "minor")
        key = "power" if electric else "aerialway"
        keep = [i for i in range(len(g)) if i in (0, len(g) - 1) or tag(ids[i], key) in ("pylon", "tower", "pole", "portal")]
        S = g[keep]; sid = [ids[i] for i in keep]
        # merge supports closer than 6 m (station node plus platform node)
        sel = [0]
        for i in range(1, len(S)):
            if np.hypot(*(S[i] - S[sel[-1]])) > 6 or i == len(S) - 1:
                if i == len(S) - 1 and np.hypot(*(S[i] - S[sel[-1]])) <= 6 and len(sel) > 1:
                    sel[-1] = i
                else:
                    sel.append(i)
        S = S[sel]; sid = [sid[i] for i in sel]
        n = len(S)
        if n < 2:
            continue
        occ = int(num(tg.get("aerialway:occupancy"), 0))
        if k == "tram" and 0 < occ <= 12:
            K.update(gauge=3.2, station=5., pylon=14, r=.018, C=2600, haulC=2200, pr=.6, clear=6)
        L = float(np.linalg.norm(np.diff(S, axis=0), axis=1).sum())
        movable = np.array([(0 < i < n - 1) or electric for i in range(n)])
        h0 = np.array([num(tag(sid[i], "height"), K["pylon"] if (0 < i < n - 1) else K["station"]) for i in range(n)])
        real = np.ones(n, bool)
        for _ in range(24):
            base, h, bad, at = solve_heights(ter, S, h0.copy(), movable, K, 90 if k in ("tram", "3s") else 14)
            if bad < 1.5 or at is None or k in ("3s", "gondola"):
                break
            # nobody mapped the pylon that must stand here: add one where the rope would touch the ground
            i, f = at
            if k == "tram" and (f < .06 or f > .94):
                break
            q = S[i] + (S[i + 1] - S[i]) * min(max(f, .05), .95)
            S = np.insert(S, i + 1, q, axis=0); h0 = np.insert(h0, i + 1, K["pylon"]); movable = np.insert(movable, i + 1, True); real = np.insert(real, i + 1, False)
        n = len(S)
        d = np.gradient(S, axis=0) if n > 2 else np.repeat(S[1:2] - S[0:1], 2, 0)
        d /= np.maximum(np.linalg.norm(d, axis=1), 1e-6)[:, None]
        nr = np.stack([-d[:, 1], d[:, 0]], 1)
        name = tg.get("name")
        single = name == "Mürrenbahn" or (k == "tram" and occ <= 12) or k == "goods"
        # rope cross-section: lateral offset, vertical offset, catenary parameter, radius, role
        gz = K["gauge"] / 2
        lanes = [0.] if single else [-gz, gz]
        X = []
        if k == "power":
            X = [(-gz, 0, K["C"], K["r"], "phase"), (0, 1.6, K["C"], K["r"], "phase"), (gz, 0, K["C"], K["r"], "phase"), (0, 5.2, K["C"] * 1.15, .008, "earth")]
        elif k == "minor":
            X = [(-gz / 2, 0, K["C"], K["r"], "phase"), (0, .55, K["C"], K["r"], "phase"), (gz / 2, 0, K["C"], K["r"], "phase")]
        else:
            for q, a in enumerate(lanes):
                if K["track"] == 2:
                    w = .55 if k == "3s" else .45
                    X += [(a - w, 0, K["C"], K["r"], "track"), (a + w, 0, K["C"], K["r"], "track"), (a, -.35, K["haulC"], .019, "haul")]
                else:
                    X += [(a, 0, K["C"], K["r"], "carry")]
        li = len(lines)
        top = np.column_stack([S[:, 0], base + h, S[:, 1]])
        rec = dict(id=li, osm=wid, kind=k, name=name, length=round(L, 1), gauge=K["gauge"], ropes=[], lanes=[])

        def rope(off, up, C, r, role):
            A = np.column_stack([S[:, 0] + nr[:, 0] * off, base + h + up, S[:, 1] + nr[:, 1] * off])
            pts = []
            for i in range(n - 1):
                Ls = math.hypot(A[i + 1, 0] - A[i, 0], A[i + 1, 2] - A[i, 2])
                sag = Ls * Ls / (8 * C)
                q = max(1, int(math.ceil(math.sqrt(sag / .06))), int(math.ceil(Ls / 60)))  # chord error below 6 cm
                p = span(A[i], A[i + 1], C, q + 1)
                pts.append(p if i == 0 else p[1:])
            return np.concatenate(pts)
        for off, up, C, r, role in X:
            P = rope(off, up, C, r, role)
            rec["ropes"].append(len(ropes))
            ropes.append(dict(line=li, role=role, r=r, p=np.round(P, 2).ravel().tolist()))
            seg += [[*np.round(P[i], 2).tolist(), *np.round(P[i + 1], 2).tolist(), max(r, .03)] for i in range(len(P) - 1)]
        yaw = np.arctan2(d[:, 0], -d[:, 1])
        rec["supports"] = [dict(type="station" if (i in (0, n - 1) and not electric) else "pylon", x=round(float(S[i, 0]), 2), y=round(float(base[i]), 2), z=round(float(S[i, 1]), 2),
                                h=round(float(h[i]), 2), yaw=round(float(yaw[i]), 4), mapped=bool(real[i])) for i in range(n)]
        for i, s in enumerate(rec["supports"]):
            if s["type"] == "pylon":
                extra = 5.5 if k == "power" else 1.2 if k in ("tram", "3s") else .5
                seg.append([s["x"], s["y"], s["z"], s["x"], round(s["y"] + s["h"] + extra, 2), s["z"], K["pr"]])
                w = K["gauge"] / 2 + (.6 if not electric else .3)
                seg.append([round(s["x"] - nr[i, 0] * w, 2), round(s["y"] + s["h"], 2), round(s["z"] - nr[i, 1] * w, 2), round(s["x"] + nr[i, 0] * w, 2), round(s["y"] + s["h"], 2), round(s["z"] + nr[i, 1] * w, 2), .35 if K["pr"] > 1 else .2])
        # moving cars
        if not electric:
            for a in lanes:
                P = rope(a, 0, K["C"], K["r"], "path")
                rec["lanes"].append(dict(offset=a, length=round(float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()), 1), p=np.round(P, 2).ravel().tolist()))
            Lp = rec["lanes"][0]["length"]
            dur = minutes(tg.get("aerialway:duration") or tg.get("duration"), Lp / 60 / {"tram": 7, "3s": 8, "gondola": 5.5, "chair": 2.4, "tbar": 2.6, "goods": 3}[k])
            speed = float(np.clip(Lp / (dur * 60), .8, 12))
            cap = num(tg.get("aerialway:capacity"), {"3s": 2200, "gondola": 1800, "chair": 1500, "tbar": 900}.get(k, 600))
            if k == "tram" or k == "goods":
                rec["cars"] = dict(mode="shuttle", type="tram" if occ > 12 else ("cabin8" if k == "tram" else "crate"), capacity=occ or (80 if k == "tram" else 0), count=len(lanes), speed=round(max(speed, 6 if occ > 12 else 3), 2), dwell=75)
            else:
                occ = occ or {"3s": 26, "gondola": 10, "chair": 4, "tbar": 2}[k]
                sp = {"3s": 8., "gondola": 6., "chair": max(speed, 2.3), "tbar": max(speed, 2.)}[k]
                spacing = float(np.clip(sp * 3600 * occ / max(cap, 200), 12, 420))
                if k == "3s":
                    spacing = 2 * Lp / 44  # 44 cabins on the loop
                cnt = max(int(round(2 * Lp / spacing)), 2)
                rec["cars"] = dict(mode="loop", type=k, capacity=occ, count=cnt, spacing=round(2 * Lp / cnt, 2), speed=round(sp, 2), bubble=tg.get("aerialway:bubble") == "yes", winter=k == "tbar" or tg.get("seasonal") == "winter")
        lines.append(rec)
        ph = [round(s["h"]) for s in rec["supports"]]
        print(f"{k:8s} {str(name)[:30]:30s} L {L:6.0f} supports {n:3d} heights {ph if len(ph) < 14 else ph[:12] + ['..']} short of clearance {bad:.1f} m" + (f" cars {rec['cars']['count']}" if "cars" in rec else ""))
    js = dict(version=1, source="OpenStreetMap contributors (ODbL), swissALTI3D (swisstopo)", about="Ropes, pylons and cabins. See docs/assets/vectors.md",
              lines=lines, ropes=ropes, collision=dict(fields=["x0", "y0", "z0", "x1", "y1", "z1", "radius"], count=len(seg), data=[v for s in seg for v in s]))
    (pub / "lines.json").write_text(json.dumps(js, ensure_ascii=False, separators=(",", ":")))
    print("lines", len(lines), "ropes", len(ropes), "collision segments", len(seg), "bytes", (pub / "lines.json").stat().st_size)


main()
