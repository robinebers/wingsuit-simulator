"""Checks the written score: wrong notes, voice leading, range, leaps, repetition, and the withheld pitch.

  python -I score_check.py <wav-dir> [song ...] [--roll out.png]
"""
import csv
import itertools
import sys
from collections import Counter, defaultdict

N = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
STEP = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def midi(t):
    p, i = STEP[t[0]], 1
    while i < len(t) and t[i] in "#b":
        p += 1 if t[i] == "#" else -1
        i += 1
    return p + 12 * (int(t[i:]) + 1)


def name(m):
    return f"{N[int(round(m)) % 12]}{int(round(m)) // 12 - 1}"


def load(d, song):
    ch = [dict(t=float(r[1]), d=float(r[2]), name=r[3], bass=midi(r[4]), pad=[midi(x) for x in r[5].split()]) for r in csv.reader(open(f"{d}/chords_{song}.csv"), delimiter=";") if r[0] != "song"]
    nt = [dict(tr=r[1], t=float(r[2]), d=float(r[3]), p=float(r[4]), v=float(r[5])) for r in csv.reader(open(f"{d}/score_{song}.csv")) if r[0] != "song"]
    return sorted(ch, key=lambda c: c["t"]), nt


# Tensions a melody may rest on, by chord quality (semitones above the root).
def scale_for(c):
    """Chord tones plus consonant tensions as pitch classes."""
    pcs = {p % 12 for p in c["pad"]} | {c["bass"] % 12}
    n = c["name"].split("/")[0]
    r = STEP[n[0]] + (1 if n[1:2] == "#" else -1 if n[1:2] == "b" else 0)
    q = n[2:] if n[1:2] in ("#", "b") else n[1:]
    minor = q.startswith("m") and not q.startswith("maj")
    if "m7b5" in q:
        t = [0, 3, 6, 10, 5, 8]
    elif minor:
        t = [0, 2, 3, 5, 7, 10, 9]
    elif "7sus4" in q or "6sus4" in q or q.startswith("sus4"):
        t = [0, 2, 5, 7, 9, 10]
    elif q.startswith("7") or q == "7":
        t = [0, 4, 7, 10, 8, 2, 5]
    else:
        t = [0, 2, 4, 6, 7, 9, 11]
    return pcs, {(r + x) % 12 for x in t} | pcs


def check(d, song):
    ch, nt = load(d, song)
    print(f"\n=== {song}: {len(ch)} chords, {len(nt)} notes")
    bad = []
    tonal = defaultdict(list)
    for n in nt:
        tonal[n["tr"]].append(n)
    for tr, ns in tonal.items():
        ns.sort(key=lambda n: (n["t"], n["p"]))
        for i, n in enumerate(ns):
            for c in ch:
                a, b = max(n["t"], c["t"]), min(n["t"] + n["d"], c["t"] + c["d"])
                if b - a < min(0.3, 0.6 * n["d"]):
                    continue
                pcs, ok = scale_for(c)
                pc = int(round(n["p"])) % 12
                if pc in ok:
                    # a minor ninth above a sounding chord tone is harsh even when the scale allows it
                    clash = [q for q in c["pad"] if round(n["p"]) - q in (13, 1)] if b - a >= 1.5 and pc not in pcs else []
                    if clash:
                        bad.append((n["t"], tr, name(n["p"]), b - a, c["name"], "m9/m2 over " + name(clash[0])))
                    continue
                prev = ns[i - 1]["p"] if i else None
                nxt = ns[i + 1]["p"] if i + 1 < len(ns) else None
                step = prev is not None and nxt is not None and abs(n["p"] - prev) <= 2 and abs(nxt - n["p"]) <= 2
                if b - a <= 1.01 and step:
                    continue
                bad.append((n["t"], tr, name(n["p"]), b - a, c["name"], "outside the chord scale"))
    seen = Counter((x[1], x[2], x[4], x[5]) for x in bad)
    print("flagged notes:", len(bad))
    for (tr, p, c, why), k in seen.most_common(40):
        first = next(x for x in bad if (x[1], x[2], x[4], x[5]) == (tr, p, c, why))
        print(f"  {k:3d}x {tr:12s} {p:4s} over {c:14s} {why}  first at bar {first[0]/4:.2f}, {first[3]:.1f} beats")

    print("voice leading (pads): mean semitones per voice, common tones, outer parallels")
    tot = []
    for a, b in zip(ch, ch[1:]):
        if abs(a["t"] + a["d"] - b["t"]) > 0.01:
            continue
        x, y = sorted(a["pad"]), sorted(b["pad"])
        k = min(len(x), len(y))
        mv = min(sum(abs(p - q) for p, q in zip(u, w)) for u in itertools.combinations(x, k) for w in itertools.combinations(y, k)) / k
        com = len(set(x) & set(y))
        i1, i2 = (x[-1] - a["bass"]) % 12, (y[-1] - b["bass"]) % 12
        par = i1 == i2 and i1 in (0, 7) and x[-1] != y[-1]
        cl = [f"{name(p)}-{name(q)}" for p, q in zip(y, y[1:]) if q - p == 1]
        tot.append(mv)
        if par or mv > 3.2 or cl:
            print(f"  bar {b['t']/4:7.2f} {a['name']:>12s} -> {b['name']:12s} move {mv:.1f} common {com}" + ("  PARALLEL " + ("octaves" if i1 == 0 else "fifths") if par else "") + (f"  semitone cluster {cl}" if cl else ""))
    if tot:
        print(f"  mean movement {sum(tot)/len(tot):.2f} semitones per voice")

    for tr in [t for t in tonal if t.startswith(("lead", "soft", "melody", "piano", "glass")) and not t.endswith(".l")]:
        ns = tonal[tr]
        p = [n["p"] for n in ns]
        iv = [abs(b - a) for a, b in zip(p, p[1:])]
        bars = defaultdict(list)
        for n in ns:
            bars[int(n["t"] // 8)].append((round(n["t"] % 8, 2), round(n["d"], 1), n["p"]))
        rep = Counter(tuple(v) for v in bars.values())
        top = max(ns, key=lambda n: n["p"])
        print(f"  {tr:10s} {len(ns):3d} notes, range {name(min(p))}..{name(max(p))}, top at bar {top['t']/4:.1f}, steps {sum(i <= 2 for i in iv)*100//max(1,len(iv))}%, leaps over an octave {sum(i > 12 for i in iv)}, two-bar cells {len(bars)} of which distinct {len(rep)}")
    return ch, nt


def withheld(d):
    for s in ("title", "countdown"):
        try:
            ch, nt = load(d, s)
        except FileNotFoundError:
            continue
        g = [n for n in nt if int(round(n["p"])) % 12 == 7]
        print(f"{s}: notes with pitch class G: {len(g)}, chords containing it: {sum(any(p % 12 == 7 for p in c['pad'] + [c['bass']]) for c in ch)}")


def roll(d, song, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ch, nt = load(d, song)
    col = dict(lead="#d62728", soft="#ff7f0e", glass="#17becf", piano="#2ca02c", sub="#1f3b70", reese="#5276b5", growl="#8a5fbf", arp="#bcbd22", pad="#bbbbbb", saws="#cccccc", choir="#dddddd", melody="#d62728")
    fig, ax = plt.subplots(3, 1, figsize=(24, 21), constrained_layout=True)
    end = max(c["t"] + c["d"] for c in ch)
    for k, q in enumerate(ax):
        a, b = end * k / 3, end * (k + 1) / 3
        for n in nt:
            if n["t"] + n["d"] < a or n["t"] > b or n["tr"].startswith(("int", "stabs", "arp16")):
                continue
            key = next((x for x in col if n["tr"].startswith(x)), None)
            q.barh(n["p"], n["d"], left=n["t"], height=0.8, color=col.get(key, "#999"), alpha=0.9 if key in ("lead", "soft", "melody", "piano") else 0.55, lw=0)
        for c in ch:
            if a <= c["t"] < b:
                q.axvline(c["t"], color="k", lw=0.3)
                q.text(c["t"], 101, c["name"], fontsize=6, rotation=45)
        q.set_xlim(a, b), q.set_ylim(24, 104)
        q.set_yticks(range(24, 104, 12), [name(m) for m in range(24, 104, 12)])
    fig.savefig(out)


if __name__ == "__main__":
    a = sys.argv[1:]
    out = None
    if "--roll" in a:
        i = a.index("--roll")
        out = a[i + 1]
        a = a[:i] + a[i + 2 :]
    d, songs = a[0], a[1:] or ["flight", "title", "countdown", "canopy"]
    for s in songs:
        check(d, s)
    print()
    withheld(d)
    if out:
        roll(d, songs[0], out)
