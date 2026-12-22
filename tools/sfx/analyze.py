"""Draws and measures what render.mjs recorded.

    python -I analyze.py <dir> <name> [<name> ...]     name@11.4,27 or name.weather@3 zooms into these seconds

Exit code 1 when a flight breaks one of the LIMITS.

Per flight: one picture with the spectrogram of the left and right ear, loudness of the mix and of every stem, and the
speed and distance that drove it. Per flight in text: loudness, peaks, spectrum, clicks, tones, movement, width.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy import ndimage, signal

RATE = 48000
COLORS = {
    "wind": "#4aa3ff", "suit": "#ff9f43", "near": "#ff5e6c", "body": "#c77dff",
    "world": "#4cd07d", "events": "#ffe066", "space": "#8d99ae", "weather": "#5ef2e0", "master": "#ffffff",
}
# What must hold for every flight, whatever happens in it.
LIMITS = {
    "true peak above -0.5 dBTP": lambda m: m["peak"] > -0.5,
    "momentary loudness above -7.5 LUFS": lambda m: m["momentary"] > -7.5,
    "short-term loudness above -11.5 LUFS": lambda m: m["short"] > -11.5,
    "offset above 0.001": lambda m: m["offset"] > 1e-3,
    "broken samples": lambda m: m["broken"],
    "more than 6 dB above 2 kHz over the band below it: harsh": lambda m: m["harsh"] > 6,
    "nothing to hear": lambda m: m["momentary"] < -45,
}
BUSES = ["music", "wind", "suit", "near", "body", "world", "events", "space", "weather"]
OCTAVES = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
K1 = np.array([[1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585]])
K2 = np.array([[1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621]])


def loudness(x, window):
    """Short-time loudness in LUFS after ITU-R BS.1770, 20 values a second."""
    y = signal.sosfilt(np.vstack([K1, K2]), x, axis=0)
    p = np.cumsum(np.concatenate([[0], (y**2).sum(1)]))
    hop, w = RATE // 20, int(window * RATE)
    ends = np.arange(hop, len(x) + 1, hop)
    starts = np.maximum(ends - w, 0)
    return ends / RATE, -0.691 + 10 * np.log10((p[ends] - p[starts]) / w + 1e-9)


def spectrogram(x):
    n = 4096
    f, t, z = signal.stft(x, RATE, nperseg=n, noverlap=n - 512, boundary=None)
    return f, t, 20 * np.log10(np.abs(z) + 1e-7)


def log_image(f, s, rows=360):
    """Spectrogram on a logarithmic frequency axis, 20 Hz to 20 kHz."""
    edges = np.geomspace(20, 20000, rows + 1)
    out = np.empty((rows, s.shape[1]))
    for i in range(rows):
        a, b = np.searchsorted(f, edges[i : i + 2])
        out[i] = s[a:b].max(0) if b > a else s[min(a, len(f) - 1)]
    return out


def clicks(x):
    """Samples whose jump sticks out of their own neighbourhood: the signature of a click, not of a loud noise."""
    hp = signal.sosfilt(signal.butter(4, 9000, "high", fs=RATE, output="sos"), x)
    a = np.abs(hp)
    local = np.sqrt(np.maximum(ndimage.uniform_filter1d(hp**2, 960), 0)) + 2e-6
    hot = np.flatnonzero((a > 11 * local) & (a > 6e-4))
    if len(hot) == 0:
        return []
    return [round(float(g[0]) / RATE, 3) for g in np.split(hot, np.flatnonzero(np.diff(hot) > 480) + 1)]


def tones(x, seconds=1.5):
    """Lines that stand more than 9 dB over the spectrum around them for over a second."""
    n = 8192
    f, t, z = signal.stft(x, RATE, nperseg=n, noverlap=n // 2, boundary=None)
    p = np.abs(z) ** 2
    k = max(int(seconds * RATE / (n // 2)), 1)
    if p.shape[1] < k:
        return []
    mean = ndimage.uniform_filter1d(p, k, axis=1)[:, k // 2 :: max(k // 2, 1)]
    level = 10 * np.log10(mean + 1e-14)
    around = ndimage.median_filter(level, (61, 1))
    band = (f > 60) & (f < 14000)
    hits = np.argwhere((level - around > 9) & band[:, None] & (level > -88))
    found = {}
    for i, j in hits:
        key = round(np.log2(f[i]) * 6)
        if level[i, j] - around[i, j] > found.get(key, (0, 0, 0))[2]:
            found[key] = (round(float(f[i])), round(float(t[min(j * max(k // 2, 1), len(t) - 1)]), 1), round(float(level[i, j] - around[i, j]), 1))
    return sorted(found.values(), key=lambda v: -v[2])[:6]


def octave_levels(x):
    f, p = signal.welch(x, RATE, nperseg=8192, axis=0)
    p = p.sum(1) if p.ndim > 1 else p
    return [10 * np.log10(p[(f >= c / 2**0.5) & (f < c * 2**0.5)].sum() * (f[1] - f[0]) + 1e-14) for c in OCTAVES]


def movement(x):
    """How restless a sound is: spread in dB of 30 ms levels after the slow trend is taken out, per band."""
    out = []
    for lo, hi in ((60, 200), (300, 1200), (2000, 6000)):
        y = signal.sosfilt(signal.butter(3, [lo, hi], "band", fs=RATE, output="sos"), x)
        e = 10 * np.log10(np.maximum(ndimage.uniform_filter1d(y**2, 1440)[::480], 0) + 1e-12)
        trend = signal.savgol_filter(e, min(301, len(e) // 2 * 2 - 1), 2)
        out.append(float(np.std(e - trend)))
    return out


def zoom(folder, name, centres):
    """Two seconds around each given time with fine time resolution: this is where texture shows."""
    stem = name if "." in name else f"{name}.master"
    x, _ = sf.read(folder / f"{stem}.wav", always_2d=True)
    plt.style.use("dark_background")
    fig, ax = plt.subplots(len(centres), 1, figsize=(17, 5 * len(centres)), squeeze=False, constrained_layout=True)
    for a, c in zip(ax[:, 0], centres):
        part = x[max(int((c - 1) * RATE), 0) : int((c + 1) * RATE), 0]
        f, t, z = signal.stft(part, RATE, nperseg=1024, noverlap=1024 - 96, boundary=None)
        image = log_image(f, 20 * np.log10(np.abs(z) + 1e-7), 260)
        level = np.percentile(image, 99.8)
        a.imshow(image, origin="lower", aspect="auto", extent=[c - 1, c + 1, 0, 1], cmap="magma", vmin=level - 62, vmax=level + 1)
        ticks = [63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
        a.set_yticks([np.log(v / 20) / np.log(1000) for v in ticks], [str(v) for v in ticks])
    fig.savefig(folder / f"{name}.zoom.png", dpi=62)
    plt.close(fig)
    return f"== {name}: zoomed at {centres}"


def flight(folder, name):
    meta = json.loads((folder / f"{name}.json").read_text())
    stems = {c: sf.read(folder / f"{name}.{c}.wav", always_2d=True)[0] for c in meta["channels"]}
    mix = stems["master"]
    track = meta["track"]
    end = len(mix) / RATE

    plt.style.use("dark_background")
    fig, ax = plt.subplots(5, 1, figsize=(17, 17), sharex=True, height_ratios=[3, 3, 2, 2.2, 1.2], constrained_layout=True)
    for i, side in enumerate(("left ear", "right ear")):
        f, t, s = spectrogram(mix[:, i])
        img = log_image(f, s)
        ax[i].imshow(img, origin="lower", aspect="auto", extent=[t[0], t[-1], 0, 1], cmap="magma", vmin=-95, vmax=-20, interpolation="nearest")
        ticks = [31, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
        ax[i].set_yticks([np.log(v / 20) / np.log(1000) for v in ticks], [str(v) for v in ticks])
        ax[i].set_ylabel(f"{side}, Hz")
    t, short = loudness(mix, 3)
    _, moment = loudness(mix, 0.4)
    ax[2].plot(t, moment, color="#ffffff", lw=1, label="momentary")
    ax[2].plot(t, short, color="#ffb703", lw=2, label="short-term")
    ax[2].set_ylim(-60, -5)
    ax[2].set_ylabel("mix, LUFS")
    ax[2].legend(loc="lower right")
    for c, x in stems.items():
        if c != "master":
            tt, v = loudness(x, 0.4)
            ax[3].plot(tt, v, color=COLORS[c], lw=1.2, label=c)
    if len(stems) == 1 and track["buses"]:
        # Long flights come without stems, but the desk wrote down its meters.
        m = 20 * np.log10(np.array(track["buses"]) + 1e-6)
        for c, v in zip(BUSES, m.T):
            if v.max() > -80:
                ax[3].plot(np.arange(len(v)) * 12 * 128 / RATE, ndimage.uniform_filter1d(v, 9), color=COLORS.get(c, "#888888"), lw=1, label=c)
    ax[3].set_ylim(-70, -5)
    ax[3].set_ylabel("stems before the desk, LUFS")
    ax[3].legend(loc="lower right", ncol=7)
    ax[4].plot(track["time"], track["speed"], color="#4aa3ff", label="air speed, m/s")
    ax[4].plot(track["time"], np.minimum(track["proximity"], 90), color="#ff5e6c", label="distance, m")
    ax[4].legend(loc="upper right")
    for a in ax[2:]:
        a.grid(alpha=0.2)
    ax[4].set_xlim(0, end)
    ax[0].set_title(name)
    fig.savefig(folder / f"{name}.png", dpi=70)
    plt.close(fig)

    hot = np.argsort(np.abs(mix).max(1))[-40:]
    peak = max(np.abs(signal.resample_poly(mix[max(i - 64, 0) : i + 64], 4, 1, axis=0)).max() for i in hot)
    lines = [f"== {name}: {end:.0f} s, cpu {meta['cpu']:.1f} %"]
    lines.append(f"   loudness max momentary {moment.max():.1f}, short-term {short.max():.1f}, median {np.median(moment):.1f} LUFS, true peak {20 * np.log10(peak):.2f} dBTP, dc {np.abs(mix.mean(0)).max():.1e}")
    gated = moment[moment > -45]
    lines.append(f"   programme {-0.691 + 10 * np.log10(np.mean(10 ** ((gated + 0.691) / 10))):.1f} LUFS over {len(gated) / 20:.0f} s, range {np.percentile(gated, 95) - np.percentile(gated, 10):.1f} LU") if len(gated) else None
    lines.append("   octaves " + "  ".join(f"{c:g}:{v:.0f}" for c, v in zip(OCTAVES, octave_levels(mix))))
    m = movement(mix[:, 0])
    both = np.corrcoef(mix.T)[0, 1]
    lines.append(f"   movement low {m[0]:.1f} mid {m[1]:.1f} high {m[2]:.1f} dB, ear correlation {both:.2f}")
    for c, x in stems.items():
        got = clicks(x[:, 0]) + clicks(x[:, 1])
        if got:
            lines.append(f"   sharp edges in {c}: {len(got)} at {sorted(set(got))[:14]}")
    levels = dict(zip(OCTAVES, octave_levels(mix)))
    measured = {
        "peak": 20 * np.log10(peak), "momentary": moment.max(), "short": short.max(), "offset": np.abs(mix.mean(0)).max(),
        "broken": not np.isfinite(mix).all(), "harsh": max(levels[4000], levels[8000]) - max(levels[250], levels[500], levels[1000]),
    }
    broken = [name for name, test in LIMITS.items() if test(measured)]
    lines += [f"   FAILED: {b}" for b in broken]
    found = tones(mix[:, 0])
    if found:
        lines.append("   steady tones (Hz, s, dB over surroundings): " + ", ".join(map(str, found)))
    return "\n".join(lines), not broken


def sheet(folder, names):
    """All baked sounds on one page: waveform above spectrogram."""
    plt.style.use("dark_background")
    columns = 7
    rows = -(-len(names) // columns)
    fig, axes = plt.subplots(rows * 2, columns, figsize=(columns * 3.3, rows * 3.3), height_ratios=[1, 2.6] * rows, constrained_layout=True)
    for a in axes.flat:
        a.axis("off")
    for i, name in enumerate(names):
        x, _ = sf.read(folder / f"{name}.wav", always_2d=True)
        top, low = axes[i // columns * 2, i % columns], axes[i // columns * 2 + 1, i % columns]
        step = max(len(x) // 1200, 1)
        cut = x[: len(x) // step * step, 0].reshape(-1, step)
        top.fill_between(np.arange(len(cut)), cut.min(1), cut.max(1), color="#4aa3ff")
        top.set_ylim(-1, 1)
        top.set_title(f"{name.removeprefix('bank-')}  {len(x) / RATE:.2f} s", fontsize=9)
        n = 512 if len(x) < 40000 else 2048
        f, t, z = signal.stft(x[:, 0], RATE, nperseg=n, noverlap=n * 7 // 8, boundary=None)
        s = 20 * np.log10(np.abs(z) + 1e-7)
        low.imshow(log_image(f, s, 200), origin="lower", aspect="auto", cmap="magma", vmin=-95, vmax=-20)
    fig.savefig(folder / "bank.png", dpi=62)
    plt.close(fig)
    return f"== bank: {len(names)} sounds, painted in {json.loads((folder / (names[0] + '.json')).read_text())['cpu']:.0f} ms"


if __name__ == "__main__":
    folder, names = Path(sys.argv[1]), sys.argv[2:]
    baked = [n for n in names if n.startswith("bank-")]
    flights = [n for n in names if n not in baked]
    good = True
    for n in flights:
        # "wall@11.4,27" zooms into these seconds instead.
        name, _, at = n.partition("@")
        if at:
            print(zoom(folder, name, [float(v) for v in at.split(",")]), flush=True)
            continue
        text, passed = flight(folder, name)
        print(text, flush=True)
        good &= passed
    if baked:
        print(sheet(folder, baked), flush=True)
    sys.exit(0 if good else 1)
