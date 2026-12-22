"""Objective checks for the soundtrack: loudness, true peak, spectral balance, stereo, crest, sub, clicks, masking.

  python -I analyze.py report  <wav-dir>                 numbers for every song and flight section
  python -I analyze.py cues    <wav-dir>                 numbers for the title, countdown, canopy and the other cues
  python -I analyze.py plot    <wav> <out.png> [t0 t1]   waveform, loudness, log spectrogram
  python -I analyze.py balance <wav-dir> <out.png>       third-octave balance per section against a target band
  python -I analyze.py stems   <wav-dir> <out.png>       level of each stem over time
  python -I analyze.py sheet   <out.png> <wav>...        contact sheet of one-shots
  python -I analyze.py mask    <wav-dir>                 audibility of each stem, kick against bass
  python -I analyze.py clicks  <wav>...                  isolated jumps in the waveform
  python -I analyze.py ringing <wav>...                  tones that ring on for most of a cue
  python -I analyze.py mono    <wav-dir>                 what survives a mono sum
  python -I analyze.py bassline <wav-dir>                evenness of the sub, note by note
  python -I analyze.py punch   <wav-dir>                 peak to loudness, onset contrast, width
  python -I analyze.py zoom    <wav> <out.png> t0 t1     short window: waveform and fine spectrogram
"""
import sys
import numpy as np
from scipy import signal

SR = 48000
BAR = 64000
SECTIONS = [("drop", 0, 16), ("A", 16, 48), ("B", 48, 80), ("breakdown", 80, 112), ("drop2", 112, 144), ("C", 144, 176)]
STEMS = ["drums", "bass", "harmony", "lead", "atmos", "intensity"]


def read(path, t0=None, t1=None):
    """32-bit float stereo WAV written by the renderer."""
    raw = np.memmap(path, np.uint8, "r")
    assert bytes(raw[:4]) == b"RIFF" and bytes(raw[36:40]) == b"data", path
    x = np.frombuffer(raw[44:], np.float32).reshape(-1, 2)
    a = 0 if t0 is None else int(t0 * SR)
    b = len(x) if t1 is None else int(t1 * SR)
    return np.array(x[a:b])


# An excerpt rendered with "--bars a b --tag t" is read with "--tag t --from a". Sections outside of it are skipped.
TAG, FROM = "", 0


def flight(d, stem, a, b):
    """Bars a..b of the flight mix (stem "") or of one stem, None if the excerpt does not contain them."""
    f = f"{d}/flight{'_' + stem if stem else ''}{'_' + TAG if TAG else ''}.wav"
    x = read(f, (a - FROM) * BAR / SR, (b - FROM) * BAR / SR) if a >= FROM else np.zeros((0, 2))
    return x if len(x) >= (b - a) * BAR else None


def sections(d):
    for n, a, b in SECTIONS:
        for q in ((a, b), (a, a + 16), (b - 16, b)) if TAG else ((a, b),):
            if flight(d, "", *q) is not None:
                yield (n, *q)
                break


def kweight(x):
    y = signal.lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, 0.73248077421585], x, axis=0)
    return signal.lfilter([1, -2, 1], [1, -1.99004745483398, 0.99007225036621], y, axis=0)


def blocks(x, win, hop):
    p = np.concatenate([[0], np.cumsum((kweight(x) ** 2).sum(1))])
    s = np.arange(0, max(1, len(x) - win + 1), hop)
    return s, (p[np.minimum(s + win, len(x))] - p[s]) / win


def lufs(x):
    _, z = blocks(x, int(0.4 * SR), int(0.1 * SR))
    l = -0.691 + 10 * np.log10(z + 1e-15)
    z1 = z[l > -70]
    if not len(z1):
        return -120.0
    g = -0.691 + 10 * np.log10(z1.mean()) - 10
    return -0.691 + 10 * np.log10(z[l > g].mean())


def true_peak(x):
    m = 0.0
    for i in range(0, len(x), SR * 20):
        seg = x[max(0, i - 64) : i + SR * 20 + 64]
        m = max(m, np.abs(signal.resample_poly(seg, 4, 1, axis=0)).max())
    return 20 * np.log10(m + 1e-12)


def third_octaves(x):
    f, p = signal.welch(x, SR, nperseg=16384, noverlap=8192, axis=0)
    p = p.sum(1)
    c = 1000 * 2 ** (np.arange(-15, 14) / 3)
    return c, np.array([10 * np.log10(p[(f >= k * 2 ** (-1 / 6)) & (f < k * 2 ** (1 / 6))].sum() * (f[1]) + 1e-16) for k in c])


# Typical third-octave balance of loud modern electronic masters relative to the 200 Hz..2 kHz average.
TARGET_F = np.array([31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000])
TARGET_D = np.array([0, 6, 9, 9.5, 8.5, 7.5, 5, 3.5, 3, 2.5, 1.5, 1, 0.5, 0, -0.5, -0.5, -1, -1.5, -2, -2.5, -3, -3.5, -4.5, -5.5, -6.5, -8, -10.5, -15])


def corr(x, lo=None, hi=None):
    if lo or hi:
        sos = signal.butter(4, [lo, hi] if lo and hi else (lo or hi), "band" if lo and hi else ("high" if lo else "low"), fs=SR, output="sos")
        x = signal.sosfilt(sos, x, axis=0)
    l, r = x[:, 0], x[:, 1]
    return float((l * r).mean() / np.sqrt((l**2).mean() * (r**2).mean() + 1e-20))


def band_db(x, lo, hi):
    sos = signal.butter(4, [lo, hi], "band", fs=SR, output="sos")
    return 10 * np.log10((signal.sosfilt(sos, x, axis=0) ** 2).mean() * 2 + 1e-15)


def line(name, x):
    pk = 20 * np.log10(np.abs(x).max() + 1e-12)
    rms = 10 * np.log10((x**2).mean() + 1e-15)
    s, z = blocks(x, 3 * SR, SR // 2)
    st = -0.691 + 10 * np.log10(z.max() + 1e-15)
    print(f"{name:16s} {len(x)/SR:6.1f}s  LUFS-I {lufs(x):6.1f}  ST-max {st:6.1f}  TP {true_peak(x):5.2f}  crest {pk-rms:5.1f}  corr {corr(x):5.2f}  <120Hz {corr(x, hi=120):5.2f}  sub {band_db(x,25,60):6.1f}  bass {band_db(x,60,150):6.1f}  clip {int((np.abs(x)>=0.999).sum())}")


def report(d):
    sec = list(sections(d))
    err, levels = 0.0, {s: [] for s in STEMS}
    for n, a, b in sec:
        m, stems = flight(d, "", a, b), [flight(d, s, a, b) for s in STEMS]
        err = max(err, np.abs(sum(stems) - m).max())
        line(n, m)
        line("  no intensity", m - stems[5])
        for s, x in zip(STEMS, stems):
            levels[s].append(lufs(x))
    print(f"stem sum error: {20*np.log10(err+1e-12):.1f} dBFS peak\nstem loudness by section (LUFS):")
    print(" " * 12 + "".join(f"{n:>11s}" for n, _, _ in sec))
    for s in STEMS:
        print(f"{s:12s}" + "".join(f"{v:11.1f}" for v in levels[s]))


def cues(d):
    import os

    for w in ["title", "countdown", "bloom", "canopy", "landed", "crash"]:
        if os.path.exists(f"{d}/{w}.wav"):
            line(w, read(f"{d}/{w}.wav"))


BARK = np.array([20, 100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 1720, 2000, 2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700, 9500, 12000, 15500])


def bark_levels(x, nper=2048, hop=1024):
    f, _, a = signal.stft(x, SR, nperseg=nper, noverlap=nper - hop, axis=0, boundary=None)
    p = (np.abs(a) ** 2).sum(1)  # freq, time
    i = np.clip(np.searchsorted(BARK, f, "right") - 1, 0, 23)
    out = np.zeros((24, p.shape[1]))
    np.add.at(out, i, p)
    return 10 * np.log10(out + 1e-14)


def mask(d):
    """Audibility: share of frames where a stem is within 4 dB of everything else in at least two critical bands."""
    print("audible frames %, and the median margin in dB against the rest of the mix per region")
    regions = [("<100", 0, 1), ("100-400", 1, 4), ("400-1k", 4, 9), ("1-3k", 9, 16), ("3-8k", 16, 22), (">8k", 22, 24)]
    print(f"{'':20s}{'audible':>9s}" + "".join(f"{r[0]:>9s}" for r in regions))
    for n, a, b in sections(d):
        lev = [flight(d, s, a, b) for s in STEMS]
        tot = sum(lev)
        for s, x in zip(STEMS, lev):
            q, r = bark_levels(x), bark_levels(tot - x)
            act = q.max(0) > -75
            if act.mean() < 0.05:
                continue
            aud = ((q - r) > -4).sum(0) >= 2
            row = [np.median((q - r)[i:j][:, act].max(0)) for _, i, j in regions]
            print(f"{n:10s}{s:10s}{100*aud[act].mean():8.0f}%" + "".join(f"{v:9.1f}" for v in row))
    # kick against bass: energy between 40 and 130 Hz in the 70 ms after each strong low drum onset
    for n, a, b in sections(d):
        if n in ("breakdown", "C"):
            continue
        dr, bs = flight(d, "drums", a, b), flight(d, "bass", a, b)
        sos = signal.butter(4, [40, 130], "band", fs=SR, output="sos")
        dr, bs = signal.sosfilt(sos, dr.mean(1)), signal.sosfilt(sos, bs.mean(1))
        w = int(0.07 * SR)
        beats = np.arange(0, len(dr) - w, BAR // 4 * (8 if n == "drop" else 4))
        k = [10 * np.log10((dr[i : i + w] ** 2).mean() / ((bs[i : i + w] ** 2).mean() + 1e-12)) for i in beats]
        late = [10 * np.log10((bs[i + 3 * w : i + 5 * w] ** 2).mean() / ((dr[i + 3 * w : i + 5 * w] ** 2).mean() + 1e-12)) for i in beats if i + 5 * w < len(dr)]
        print(f"kick vs bass, 40-130 Hz, {n:6s}: kick leads by {np.median(k):5.1f} dB at the hit; 210-350 ms later the bass leads by {np.median(late):5.1f} dB")


def punch(d):
    """Peak to loudness ratio, how far kick and snare stand out of the mix, limiter work on the hits, width."""
    import csv

    lim = np.fromfile(f"{d}/limiter{'_' + TAG if TAG else ''}.f32", np.float32)
    hits = [(r[0], float(r[1]), float(r[2])) for r in csv.reader(open(f"{d}/hits_flight{'_' + TAG if TAG else ''}.csv")) if r[0] != "kind"]
    print("hit contrast: loudness of the 45 ms after a hit against the 60 ms before it (K-weighted)")
    for n, a, b in sections(d):
        x = flight(d, "", a, b)
        p = np.concatenate([[0], np.cumsum((kweight(x) ** 2).sum(1))])
        ms = lambda i, u, v: 10 * np.log10((p[i + int(v * 48)] - p[i + int(u * 48)]) / ((v - u) * 48) + 1e-12)
        o = (a - FROM) * BAR // 48
        row = f"{n:10s}"
        for kind in ("kick", "snare"):
            t = [int((q[1] - a * 4) * 16000) for q in hits if q[0] == kind and a * 4 + 1 <= q[1] < b * 4 - 1 and q[2] > 0.7]
            if len(t) > 3:
                row += f"  {kind} {np.median([ms(i, 0, 45) - ms(i, -65, -5) for i in t]):+5.1f} dB, limiter {20*np.log10(np.median([lim[o + i//48 : o + i//48+20].min() for i in t])):5.1f} dB"
        print(row)
    for n, a, b in sections(d):
        x = flight(d, "", a, b)
        e = 10 * np.log10(np.convolve((x**2).sum(1), np.ones(480) / 480, "same")[::240] + 1e-12)
        med = np.percentile(e, 50)
        ms = 10 * np.log10(((x[:, 0] - x[:, 1]) ** 2).mean() / ((x[:, 0] + x[:, 1]) ** 2).mean() + 1e-9)
        print(f"{n:10s} PLR {true_peak(x)-lufs(x):5.1f}  p95-p50 {np.percentile(e,95)-med:4.1f} dB  p50-p10 {med-np.percentile(e,10):4.1f} dB  side/mid {ms:5.1f} dB  width corr 200-2k {corr(x,200,2000):.2f}  2k-12k {corr(x,2000,12000):.2f}")


def clicks(paths):
    """Isolated jumps in the waveform: curvature far above what the 6 ms around it contain."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    for p in paths:
        x = read(p)
        found = []
        for c in (0, 1):
            d = np.abs(np.diff(x[:, c].astype(np.float64), 3))
            e = np.sqrt(uniform_filter1d(d**2, 289)) + 3e-6
            q = d / e
            i = np.nonzero((q > 12.5) & (d > 0.004) & (d == maximum_filter1d(d, 2400)))[0]
            found += [(k / SR, q[k], d[k]) for k in i]
        found.sort(key=lambda f: -f[2])
        print(f"{p.split('/')[-1]:26s} {len(found):3d} suspicious points" + "".join(f"  {t:.3f}s (x{q:.0f}, {a:.3f})" for t, q, a in found[:6]))


def ringing(paths):
    """Narrow tones that stand out for most of a cue: tiring on headphones. In brackets their level against everything."""
    from scipy.ndimage import median_filter

    for p in paths:
        x = read(p)
        parts = [(p.split("/")[-1][:-4], x)] if "flight" not in p else [(n, x[a * BAR : b * BAR]) for n, a, b in SECTIONS]
        for name, y in parts:
            f, _, s = signal.stft(y.mean(1), SR, nperseg=8192, noverlap=4096, boundary=None)
            l = 20 * np.log10(np.abs(s) + 1e-9)
            k = (f > 500) & (f < 14000)
            base = median_filter(l, size=(61, 1))  # about a third of an octave at 1 kHz
            over = l - base
            _, _, w = signal.stft(kweight(y).mean(1), SR, nperseg=8192, noverlap=4096, boundary=None)
            w = (np.abs(w) ** 2).mean(1)
            part = lambda c: 10 * np.log10(w[np.abs(f / c - 1) < 0.012].sum() / w.sum())  # how loud the tone is in the whole
            share = (over > 9).mean(1)  # share of the time a bin rises 9 dB out of its surroundings
            loud = l.mean(1) + 0  # average level
            top = [i for i in np.argsort(-share * (loud > loud[k].max() - 45) * k)[:40] if share[i] > 0.55]
            seen = []
            for i in top:
                if all(abs(np.log2(f[i] / f[j])) > 0.04 for j in seen):
                    seen.append(i)
            print(f"{name:10s} " + ("  ".join(f"{f[i]:.0f} Hz {100*share[i]:.0f}% +{np.median(over[i]):.0f} dB ({part(f[i]):.0f})" for i in seen[:7]) or "nothing persistent"))


def mono(d):
    """What is left of every stem when left and right are added, in LU, and per region in dB."""
    regions = [(60, 250), (250, 1000), (1000, 4000), (4000, 12000)]
    print(f"{'':20s}{'LU':>6s}" + "".join(f"{lo:>8d}+" for lo, _ in regions))
    for n, a, b in sections(d):
        for s in STEMS + [""]:
            x = flight(d, s, a, b)
            if lufs(x) < -45:
                continue
            m = np.repeat(x.mean(1, keepdims=True), 2, 1)
            print(f"{n:10s}{s or 'mix':10s}{lufs(m)-lufs(x):6.1f}" + "".join(f"{band_db(m,*r)-band_db(x,*r):9.1f}" for r in regions))


def bassline(d):
    """Level of every sub note at its fundamental against what the score asks for."""
    import csv

    x = flight(d, "bass", 0, 176).mean(1)
    kicks = np.array([float(r[1]) for r in csv.reader(open(f"{d}/hits_flight.csv")) if r[0] == "kick"])
    rows = []
    for r in csv.reader(open(f"{d}/score_flight.csv")):
        if r[1] != "sub" or float(r[3]) < 0.6 or float(r[2]) >= 704:
            continue
        t, dur, p, v = map(float, r[2:6])
        f = 440 * 2 ** ((p - 69) / 12)
        # the clean end of the note, away from the sidechain of the last kick
        last = kicks[kicks <= t + dur - 0.1].max(initial=-9)
        a, b = max(t + 0.15, last + 0.45), t + dur - 0.08
        if b - a < 0.25 or np.any((kicks > a) & (kicks < b)):
            continue
        seg = x[int(a * 16000) : int(b * 16000)]
        k = np.exp(-2j * np.pi * f * np.arange(len(seg)) / SR) * np.hanning(len(seg))
        amp = 2 * np.abs((seg * k).sum()) / np.hanning(len(seg)).sum()
        rows.append((t / 4, p, 20 * np.log10(amp / (v * (55 / f) ** 0.7) + 1e-9)))
    rows = np.array(rows)
    for n, a, b in SECTIONS:
        q = rows[(rows[:, 0] >= a) & (rows[:, 0] < b)]
        if len(q) > 3:
            m = np.median(q[:, 2])
            bad = q[np.abs(q[:, 2] - m) > 4]
            print(f"{n:10s} {len(q):3d} notes, spread (p90-p10) {np.percentile(q[:,2],90)-np.percentile(q[:,2],10):4.1f} dB, {len(bad)} off by more than 4 dB" + "".join(f"  bar {t:.2f} {int(p)}: {l-m:+.1f}" for t, p, l in bad[:8]))


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 110})
    return plt


def logspec(x, ax, nper=4096, t0=0.0, lo=25, hi=20000, db=78, hop=None):
    mono = x.mean(1)
    hop = hop or max(256, len(mono) // 2200)
    f, t, s = signal.stft(mono, SR, nperseg=nper, noverlap=nper - min(hop, nper), boundary=None, padded=False)
    s = 20 * np.log10(np.abs(s) + 1e-9) + 3.0 * np.log2(np.maximum(f, 20) / 1000)[:, None]  # +3 dB/oct tilt
    g = np.geomspace(lo, hi, 420)
    idx = np.clip(np.searchsorted(f, g), 1, len(f) - 1)
    img = s[idx]
    top = np.percentile(img, 99.8)
    ax.imshow(img, origin="lower", aspect="auto", extent=[t0, t0 + len(mono) / SR, 0, 1], vmin=top - db, vmax=top, cmap="magma", interpolation="nearest")
    ticks = [k for k in [30, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000] if lo <= k <= hi]
    ax.set_yticks([np.log(k / lo) / np.log(hi / lo) for k in ticks], [str(k) for k in ticks])
    ax.grid(False)


def plot(path, out, t0=None, t1=None):
    plt = style()
    x = read(path, t0, t1)
    o = t0 or 0
    fig, ax = plt.subplots(3, 1, figsize=(16, 9), height_ratios=[1, 1, 3], sharex=True, constrained_layout=True)
    n = max(1, len(x) // 4000)
    e = np.abs(x[: len(x) // n * n]).max(1).reshape(-1, n).max(1)
    tt = o + np.arange(len(e)) * n / SR
    ax[0].fill_between(tt, -e, e, lw=0, color="#3b6ea8")
    ax[0].set_ylim(-1, 1)
    for w, c in ((0.4, "#c98"), (3.0, "#a22")):
        s, z = blocks(x, int(w * SR), SR // 10)
        ax[1].plot(o + (s + w * SR / 2) / SR, -0.691 + 10 * np.log10(z + 1e-12), color=c, lw=1, label=f"{w:g} s")
    ax[1].set_ylim(-45, -4), ax[1].legend(loc="lower right"), ax[1].set_ylabel("LUFS")
    logspec(x, ax[2], t0=o)
    if len(x) / SR > 60:
        for nme, a, b in SECTIONS:
            for q in ax:
                q.axvline(a * BAR / SR, color="w" if q is ax[2] else "k", lw=0.8, alpha=0.7)
            ax[0].text(a * BAR / SR + 0.5, 0.85, nme)
    fig.savefig(out)


def balance(d, out):
    plt = style()
    fig, ax = plt.subplots(2, 1, figsize=(14, 11), constrained_layout=True)
    ax[0].fill_between(TARGET_F, TARGET_D - 3, TARGET_D + 3, color="#bbb", alpha=0.6, label="typical modern electronic master, +-3 dB")
    for n, a, b in sections(d):
        c, v = third_octaves(flight(d, "", a, b))
        ref = v[(c >= 200) & (c <= 2000)].mean()
        ax[0].semilogx(c, v - ref, label=n, lw=1.4)
        if n != "breakdown":
            dv = np.interp(np.log(TARGET_F), np.log(c), v - ref) - TARGET_D
            print(n, " ".join(f"{int(f)}:{q:+.1f}" for f, q in zip(TARGET_F, dv)))
    ax[0].legend(ncol=3), ax[0].set_ylim(-30, 18), ax[0].set_xlim(25, 20000), ax[0].set_title("third-octave balance")
    n, a, b = max(sections(d), key=lambda q: (q[0] == "drop2", q[1]))
    for s in STEMS:
        c, v = third_octaves(flight(d, s, a, b))
        ax[1].semilogx(c, v, label=s)
    ax[1].legend(ncol=3), ax[1].set_ylim(-70, -8), ax[1].set_xlim(25, 20000), ax[1].set_title(f"stems, {n}")
    fig.savefig(out)


def stems(d, out):
    plt = style()
    fig, ax = plt.subplots(figsize=(16, 5), constrained_layout=True)
    for s in STEMS + [""]:
        x = read(f"{d}/flight{'_' + s if s else ''}.wav")
        p, z = blocks(x, 2 * SR, SR // 2)
        ax.plot((p + SR) / SR, -0.691 + 10 * np.log10(z + 1e-12), label=s or "mix", lw=2 if not s else 1.1, color=None if s else "k")
    for n, a, b in SECTIONS:
        ax.axvline(a * BAR / SR, color="k", lw=0.6), ax.text(a * BAR / SR + 0.5, -7, n)
    ax.set_ylim(-45, -5), ax.legend(ncol=7, loc="lower center"), ax.set_ylabel("LUFS, 2 s")
    fig.savefig(out)


def zoom(path, out, t0, t1):
    plt = style()
    x = read(path, t0, t1)
    fig, ax = plt.subplots(2, 1, figsize=(16, 9), height_ratios=[1, 2.4], sharex=True, constrained_layout=True)
    t = t0 + np.arange(len(x)) / SR
    ax[0].plot(t, x[:, 0], lw=0.4), ax[0].plot(t, x[:, 1] , lw=0.4, alpha=0.6)
    logspec(x, ax[1], nper=2048, t0=t0, hop=max(32, len(x) // 1800))
    fig.savefig(out)


def sheet(out, paths):
    """Contact sheet of one-shots: waveform, decay in dB and spectrogram, plus a few numbers."""
    plt = style()
    n = len(paths)
    fig, ax = plt.subplots(3, n, figsize=(3.1 * n, 8.5), constrained_layout=True, squeeze=False, height_ratios=[1, 1, 2])
    for i, p in enumerate(paths):
        x = read(p)
        m = x.mean(1)
        t = np.arange(len(m)) / SR * 1000
        e = np.sqrt(signal.fftconvolve((x**2).mean(1), np.ones(96) / 96, "same").clip(1e-14))
        ed = 20 * np.log10(e / e.max() + 1e-7)
        last = lambda d: t[np.nonzero(ed > d)[0][-1]]
        end = min(len(m), int(last(-45) * 48) + 800)
        ax[0, i].plot(t[:end], m[:end], lw=0.6)
        ax[1, i].plot(t[:end], ed[:end], lw=0.8), ax[1, i].set_ylim(-60, 2)
        f, pw = signal.welch(np.pad(m, (0, 8192)), SR, nperseg=8192)
        cen = (f * pw).sum() / pw.sum()
        ax[0, i].set_title(p.split("/")[-1][:-4] + f"\n-20dB {last(-20):.0f} ms  -40dB {last(-40):.0f} ms\npeak {f[pw.argmax()]:.0f} Hz  centroid {cen:.0f}")
        logspec(np.pad(x[: max(end, 4800)], ((512, 512), (0, 0))), ax[2, i], nper=1024, hop=48, db=70)
    fig.savefig(out)


if __name__ == "__main__":
    a = sys.argv[1:]
    for opt in ("--tag", "--from"):
        if opt in a:
            i = a.index(opt)
            TAG, FROM = (a[i + 1], FROM) if opt == "--tag" else (TAG, int(a[i + 1]))
            a = a[:i] + a[i + 2 :]
    cmd, a = a[0], a[1:]
    if cmd == "report":
        report(a[0])
    elif cmd == "plot":
        plot(a[0], a[1], *(float(v) for v in a[2:4]))
    elif cmd == "balance":
        balance(a[0], a[1])
    elif cmd == "stems":
        stems(a[0], a[1])
    elif cmd == "cues":
        cues(a[0])
    elif cmd == "clicks":
        clicks(a)
    elif cmd == "ringing":
        ringing(a)
    elif cmd == "mono":
        mono(a[0])
    elif cmd == "bassline":
        bassline(a[0])
    elif cmd == "mask":
        mask(a[0])
    elif cmd == "punch":
        punch(a[0])
    elif cmd == "sheet":
        sheet(a[0], a[1:])
    elif cmd == "zoom":
        zoom(a[0], a[1], float(a[2]), float(a[3]))
