"""Derive the matrix that turns Sentinel-2 bands 4, 3, 2 into the linear sRGB a camera or eye would record.
Band 4 sits on the chlorophyll absorption line at 665 nm, so vegetation looks too blue-green when the bands are shown as they are.
The matrix is fitted on reflectance curves of the ground covers found here and leaves grey exactly grey.
usage: python -I bands_to_srgb.py      (prints the matrix used in build_color.py)
"""
import numpy as np

L = np.arange(400, 721, 5.0)


def g(m, a, b):
    s = np.where(L < m, a, b)
    return np.exp(-0.5 * ((L - m) / s) ** 2)


# CIE 1931 colour matching functions, analytic fit of Wyman, Sloan and Shirley (2013)
X = 1.056 * g(599.8, 37.9, 31.0) + 0.362 * g(442.0, 16.0, 26.7) - 0.065 * g(501.1, 20.4, 26.2)
Y = 0.821 * g(568.8, 46.9, 40.5) + 0.286 * g(530.9, 16.3, 31.1)
Z = 1.217 * g(437.0, 11.8, 36.0) + 0.681 * g(459.0, 26.0, 13.8)
D65 = np.interp(L, [400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640, 660, 680, 700, 720],
                [82.8, 93.4, 104.9, 117.8, 115.9, 109.4, 104.8, 104.4, 100, 95.8, 90, 87.7, 83.7, 80.2, 78.3, 71.6, 61.6])
XYZ2RGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
W = np.stack([X, Y, Z]) * D65
W /= W[1].sum()
WHITE = XYZ2RGB @ W.sum(1)
BANDS = [(L >= 650) & (L <= 680), (L >= 543) & (L <= 578), (L >= 459) & (L <= 524)]  # 4, 3, 2

# wavelength -> reflectance, typical field and airborne spectra
SPECTRA = {
    "meadow": ([400, 450, 500, 520, 550, 570, 600, 630, 650, 675, 690, 700, 720], [.025, .030, .040, .062, .098, .088, .066, .058, .050, .042, .055, .105, .26]),
    "lush grass": ([400, 450, 500, 520, 550, 570, 600, 630, 650, 675, 690, 700, 720], [.018, .022, .030, .055, .092, .078, .050, .042, .036, .028, .040, .10, .30]),
    "dry grass": ([400, 450, 500, 550, 600, 650, 675, 700, 720], [.050, .065, .090, .130, .155, .165, .160, .21, .27]),
    "spruce": ([400, 450, 500, 520, 550, 570, 600, 630, 650, 675, 690, 700, 720], [.012, .014, .018, .026, .040, .036, .026, .023, .020, .017, .022, .045, .10]),
    "beech": ([400, 450, 500, 520, 550, 570, 600, 630, 650, 675, 690, 700, 720], [.015, .018, .024, .042, .072, .062, .042, .035, .030, .024, .034, .085, .25]),
    "soil": ([400, 450, 500, 550, 600, 650, 700, 720], [.05, .065, .085, .115, .15, .175, .195, .20]),
    "limestone": ([400, 450, 500, 550, 600, 650, 700, 720], [.19, .23, .265, .295, .315, .33, .34, .345]),
    "gneiss": ([400, 450, 500, 550, 600, 650, 700, 720], [.11, .13, .147, .16, .17, .175, .18, .18]),
    "snow": ([400, 500, 600, 720], [.95, .95, .93, .89]),
    "ice": ([400, 450, 500, 550, 600, 650, 700, 720], [.52, .54, .55, .53, .49, .43, .37, .34]),
    "clear lake": ([400, 450, 500, 550, 580, 600, 650, 700, 720], [.030, .040, .046, .036, .020, .009, .004, .002, .001]),
    "glacial lake": ([400, 450, 500, 550, 580, 600, 650, 700, 720], [.050, .070, .095, .105, .088, .050, .030, .016, .010]),
}


def main():
    A, B, wt = [], [], []
    for name, (l, r) in SPECTRA.items():
        s = np.interp(L, l, r)
        rgb = XYZ2RGB @ (W @ s) / WHITE
        b = np.array([s[k].mean() for k in BANDS])
        A.append(b), B.append(rgb), wt.append(1 / (0.02 + b.mean()))
    A, B, wt = np.array(A), np.array(B), np.array(wt)
    # rows sum to 1: solve for the differences against the row's own band
    M = np.zeros((3, 3))
    for i in range(3):
        o = [k for k in range(3) if k != i]
        x = np.linalg.lstsq((A[:, o] - A[:, [i]]) * wt[:, None], (B[:, i] - A[:, i]) * wt, rcond=None)[0]
        M[i, o], M[i, i] = x, 1 - x.sum()
    print("M =", np.round(M, 3).tolist())
    for n, a, b in zip(SPECTRA, A, B):
        print(f"{n:12s} bands {np.round(a, 3)}  true sRGB {np.round(b, 3)}  matrix {np.round(M @ a, 3)}")


if __name__ == "__main__":
    main()
