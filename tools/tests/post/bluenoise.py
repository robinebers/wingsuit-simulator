"""Generates public/noise/blue128.png: 128x128 RGBA, four independent tiling blue noise channels (void-and-cluster, Ulichney 1993).

python -I bluenoise.py <out.png> [--check]
Every channel has a perfectly flat histogram: each 8-bit value occurs exactly 64 times.
"""
import sys
import numpy as np
from numba import njit, prange
from PIL import Image

N = 128
SIGMA = 1.9


def kernel():
    """Toroidal Gaussian, centred on (0, 0)."""
    d = np.minimum(np.arange(N), N - np.arange(N)).astype(np.float64)
    r2 = d[:, None] ** 2 + d[None, :] ** 2
    return np.exp(-r2 / (2 * SIGMA * SIGMA))


@njit(cache=False, fastmath=True)
def splat(energy, k, p, sign):
    y0, x0 = p // N, p % N
    for y in range(N):
        ky = (y - y0) % N
        for x in range(N):
            energy[y * N + x] += sign * k[ky, (x - x0) % N]


@njit(cache=False)
def tightest(energy, mask, value):
    """Index of the pixel with mask == value that has the highest energy."""
    best, at = -1e30, -1
    for i in range(N * N):
        if mask[i] == value and energy[i] > best:
            best, at = energy[i], i
    return at


@njit(cache=False)
def largest_void(energy, mask, value):
    best, at = 1e30, -1
    for i in range(N * N):
        if mask[i] == value and energy[i] < best:
            best, at = energy[i], i
    return at


@njit(cache=False)
def rank_channel(k, order, noise):
    n = N * N
    ones = n // 10
    mask = np.zeros(n, np.uint8)
    energy = noise.copy()  # a tiny random offset breaks ties without visible patterns
    for i in range(ones):
        mask[order[i]] = 1
        splat(energy, k, order[i], 1.0)
    # Move points from the tightest cluster to the largest void until nothing changes.
    for _ in range(100000):
        a = tightest(energy, mask, 1)
        mask[a] = 0
        splat(energy, k, a, -1.0)
        b = largest_void(energy, mask, 0)
        mask[b] = 1
        splat(energy, k, b, 1.0)
        if a == b:
            break
    start_mask, start_energy = mask.copy(), energy.copy()
    rank = np.zeros(n, np.int64)
    # Phase 1: remove the prototype's points, tightest first.
    for r in range(ones - 1, -1, -1):
        a = tightest(energy, mask, 1)
        mask[a] = 0
        splat(energy, k, a, -1.0)
        rank[a] = r
    # Phases 2 and 3: keep filling the largest void. With an exact toroidal kernel the minority/majority swap of the
    # original paper is the same criterion, because the energy of the full pattern is constant.
    mask, energy = start_mask, start_energy
    for r in range(ones, n):
        b = largest_void(energy, mask, 0)
        mask[b] = 1
        splat(energy, k, b, 1.0)
        rank[b] = r
    return rank


@njit(parallel=True, cache=False)
def all_channels(k, orders, noises):
    out = np.zeros((4, N * N), np.int64)
    for c in prange(4):
        out[c] = rank_channel(k, orders[c], noises[c])
    return out


def spectrum(img):
    f = np.abs(np.fft.fft2(img - img.mean())) ** 2 / img.size
    fy, fx = np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing="ij")
    r = np.hypot(fx, fy)
    bins = np.linspace(0, 0.5, 17)
    return bins, np.array([f[(r >= a) & (r < b)].mean() for a, b in zip(bins[:-1], bins[1:])]) / img.var()


def check(px):
    for c in range(4):
        v = px[..., c].astype(np.float64)
        hist = np.bincount(px[..., c].ravel(), minlength=256)
        _, s = spectrum(v)
        print(f"channel {c}: histogram {hist.min()}..{hist.max()} per value, power low/high frequency {s[:4].mean():.4f} / {s[10:].mean():.3f}")
    x = px.reshape(-1, 4).astype(np.float64)
    print("cross-correlation between channels (max off-diagonal):", np.abs(np.corrcoef(x.T) - np.eye(4)).max().round(4))


if __name__ == "__main__":
    out = sys.argv[1]
    if "--check" not in sys.argv:
        rng = np.random.default_rng(20260101)
        orders = np.stack([rng.permutation(N * N) for _ in range(4)])
        noises = rng.random((4, N * N)) * 1e-9
        rank = all_channels(kernel(), orders, noises)
        px = (rank * 256 // (N * N)).astype(np.uint8).T.reshape(N, N, 4)
        Image.fromarray(px, "RGBA").save(out, optimize=True)
    check(np.asarray(Image.open(out)))
