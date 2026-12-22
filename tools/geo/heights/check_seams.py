"""Look for steps along the km-square borders of a mosaic.

For every border the second difference across it is compared with the second
differences 3 to 12 samples away on both sides. A clean mosaic gives ratios near 1.
usage: python -I check_seams.py <array.npy> <L0|L1> [flag_ratio]
"""
import sys

import numpy as np

E0, N0 = 2638000, 1157000
GRID = {"L0": (-4608, -4096, 1), "L1": (-8192, -8192, 2)}


def main():
    a = np.load(sys.argv[1], mmap_mode="r")
    x0, z0, cell = GRID[sys.argv[2]]
    flag = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
    n = a.shape[0]
    worst = []
    for axis, start in ((1, E0 + x0), (0, N0 - z0)):
        # sample index of the first cell after each border
        first = (1000 - start % 1000) if axis == 1 else start % 1000
        for i in range(first // cell, n - 13, 1000 // cell):
            if i < 13:
                continue
            s = np.asarray(a[:, i - 13:i + 13] if axis == 1 else a[i - 13:i + 13, :].T, np.float64)
            # step at the border beyond what the slopes on both sides predict
            j = np.arange(3, 23)
            d2 = np.abs((s[:, j] - s[:, j - 1]) - 0.5 * ((s[:, j - 1] - s[:, j - 2]) + (s[:, j + 1] - s[:, j])))
            at = np.where(j == 13)[0][0]
            ref = np.delete(d2, [at - 1, at, at + 1], axis=1).mean(1)
            km = 1000 // cell
            for k in range(0, n, km):
                r = d2[k:k + km, at].mean() / max(ref[k:k + km].mean(), 1e-3)
                worst.append((r, "x" if axis == 1 else "z", (x0 if axis == 1 else z0) + i * cell, (z0 if axis == 1 else x0) + k * cell,
                              float(d2[k:k + km, at].mean()), float(ref[k:k + km].mean())))
    worst.sort(reverse=True)
    r = np.array([w[0] for w in worst])
    print("border pieces", len(r), "ratio median", round(float(np.median(r)), 3), "p95", round(float(np.percentile(r, 95)), 3), "max", round(float(r.max()), 3), "above", flag, ":", int((r > flag).sum()))
    for w in worst[:12]:
        print("ratio %.2f border %s=%d from %d  step %.3f m reference %.3f m" % w)


main()
