"""Drainage of L1: depression-filled D8 routing on an 8 m grid, giving the upstream catchment of every cell.

usage: python -I flow.py <shared_dir> <out.npz>
"""
import sys, time
from pathlib import Path
import numpy as np
from numba import njit
import heapq


@njit(cache=True)
def fill_and_route(h):
    """Priority flood from the border. Returns the flow direction (index of the downstream cell) and visiting order."""
    n, m = h.shape
    down = np.full(n * m, -1, np.int64)
    order = np.empty(n * m, np.int64)
    done = np.zeros(n * m, np.bool_)
    heap = [(0.0, 0, 0)]
    heap.pop()
    seq = 0
    for i in range(n):
        for j in range(m):
            if i == 0 or j == 0 or i == n - 1 or j == m - 1:
                heapq.heappush(heap, (float(h[i, j]), seq, i * m + j)); seq += 1
                done[i * m + j] = True
    k = 0
    while heap:
        e, _, c = heapq.heappop(heap)
        order[k] = c; k += 1
        i = c // m; j = c - i * m
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                a = i + di; b = j + dj
                if a < 0 or b < 0 or a >= n or b >= m:
                    continue
                q = a * m + b
                if done[q]:
                    continue
                done[q] = True
                down[q] = c
                heapq.heappush(heap, (max(e, float(h[a, b])) + 1e-4 * (1.4 if di and dj else 1.0), seq, q)); seq += 1
    return down, order[:k]


@njit(cache=True)
def steepest(h, down):
    """Use the true steepest neighbour where the terrain really drops; keep the flood route inside depressions."""
    n, m = h.shape
    for i in range(1, n - 1):
        for j in range(1, m - 1):
            best = 0.0; bq = -1
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di or dj:
                        s = (h[i, j] - h[i + di, j + dj]) / (1.41421356 if di and dj else 1.0)
                        if s > best:
                            best = s; bq = (i + di) * m + j + dj
            if bq >= 0:
                down[i * m + j] = bq
    return down


@njit(cache=True)
def accumulate(down, w):
    n = down.size
    deg = np.zeros(n, np.int32)
    for q in range(n):
        if down[q] >= 0:
            deg[down[q]] += 1
    acc = w.copy()
    st = [q for q in range(n) if deg[q] == 0]
    cnt = 0
    while st:
        q = st.pop(); cnt += 1
        d = down[q]
        if d >= 0:
            acc[d] += acc[q]
            deg[d] -= 1
            if deg[d] == 0:
                st.append(d)
    return acc, cnt


def main():
    t0 = time.time()
    h = np.load(Path(sys.argv[1]) / "dtm_L1_2m.npy", mmap_mode="r")
    a = np.asarray(h, np.float32).reshape(2048, 4, 2048, 4)
    g = np.sort(a.transpose(0, 2, 1, 3).reshape(2048, 2048, 16), axis=2)[..., 3].astype(np.float64)  # low quantile keeps gullies open
    down, order = fill_and_route(g)
    acc, cnt = accumulate(down, np.full(down.size, 64.0))
    np.savez(sys.argv[2], acc=(acc / 1e6).reshape(2048, 2048).astype(np.float32), down=down.reshape(2048, 2048).astype(np.int32), cell=8.0, x0=-8192.0, z0=-8192.0)
    print("cells", down.size, "routed", cnt, "largest catchment km2", round(acc.max() / 1e6, 1), round(time.time() - t0, 1), "s")


main()
