"""Quick shaded previews with the rasteriser. Uses the same light model as the runtime shader, so what looks right here
looks right there: a soft normal, an occlusion cone for the sun and a hemisphere sky."""
import math
import numpy as np
from PIL import Image
from core import raster_views, resolve, view_basis
import mesh as M


def sun_dir(az, el):
    az, el = math.radians(az), math.radians(el)
    return np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)], np.float32)


SUN = np.array([1.0, .93, .82])
SKY_UP = np.array([.42, .60, .95]) * 0.20
SKY_DN = np.array([.16, .17, .10]) * 0.20
TAU = 0.30          # share of the leaf albedo that is transmitted


def leaf_phase(cos_a, tau=TAU):
    """Mean radiance of randomly oriented lambertian leaves per unit albedo and irradiance / pi.
    cos_a is the cosine between the directions to the viewer and to the sun."""
    a = np.arccos(np.clip(cos_a, -1, 1))
    k = 2 / (3 * math.pi)
    same = k * (np.sin(a) + (math.pi - a) * np.cos(a))
    opp = k * (np.sin(a) - a * np.cos(a))
    return (1 - tau) * same + tau * opp


def sun_open(nl, ao, w=0.70):
    """Sun visibility from the occlusion cone: ao is the open fraction of the sphere around the normal."""
    x = np.clip((nl - (1.1 - 2 * ao)) / (2 * w) + 0.5, 0, 1)
    return x * x * (3 - 2 * x)


def shade_pixels(alb, N, ao, sky, K, view, sun, vis=None, w=0.70, gain=1.0):
    """alb, N, ao, sky, K are per pixel. A white diffuse surface facing the sun has radiance about 1."""
    nl = (N * sun).sum(-1)
    fol = (K < 0.5) | (K > 1.5)
    T = sun_open(nl, ao, w) if vis is None else vis
    ph = leaf_phase(float((view * sun).sum()))
    direct = np.where(fol, ph * gain * T, np.clip(nl, 0, 1) * T)
    up = N[..., 1] * 0.5 + 0.5
    amb = SKY_UP * (sky * (0.35 + 0.65 * up))[..., None] + SKY_DN * (sky * (0.65 - 0.65 * up + 0.1))[..., None]
    return alb * (direct[..., None] * SUN + amb)


def tone(x):
    x = np.maximum(x, 0) * 2.6
    a = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    a = np.clip(a, 0, 1)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


def render(m, alb, az, el, H, ppm, ss=3, sun=(215, 38), bg=(.20, .27, .38), sunvis=None):
    """Orthographic picture of one tree. ppm is pixels per metre. az in degrees."""
    P = m['P']
    R = view_basis(math.radians(az), math.radians(el))
    c = np.array([0, H * 0.5, 0], np.float32)
    q = (P - c) @ R.T
    hx = float(np.abs(q[:, 0]).max()) * 1.04
    hy = float(np.abs(q[:, 1]).max()) * 1.03
    W, Hh = int(2 * hx * ppm), int(2 * hy * ppm)
    ids, b1, b2, zb = raster_views(P, m['T'], R[None], c, np.array([[hx, hy]], np.float32), W * ss, Hh * ss)
    sd = sun_dir(*sun)
    attr = [alb, m['N'], m['A'][:, None], m['Y'][:, None], m['K'][:, None].astype(np.float32)]
    if sunvis is not None:
        attr.append(sunvis[:, None])
    at = resolve(ids, b1, b2, m['T'], np.concatenate(attr, 1).astype(np.float32))[0]
    N = M.unit(at[..., 3:6])
    col = shade_pixels(at[..., :3], N, at[..., 6], at[..., 7], at[..., 8], R[2], sd, at[..., 9] if sunvis is not None else None)
    cov = (ids[0] >= 0)[..., None]
    col = np.where(cov, col, np.array(bg))
    h, w = Hh, W
    col = col[:h * ss, :w * ss].reshape(h, ss, w, ss, 3).mean((1, 3))
    a = cov[:h * ss, :w * ss].reshape(h, ss, w, ss).mean((1, 3))
    return col, a


def save(path, cols, pad=10):
    h = max(c.shape[0] for c in cols)
    out = []
    for c in cols:
        f = np.full((h, c.shape[1], 3), np.array([.20, .27, .38]))
        f[h - c.shape[0]:] = c
        out.append(f)
        out.append(np.full((h, pad, 3), np.array([.20, .27, .38])))
    im = tone(np.concatenate(out, 1))
    Image.fromarray((im * 255 + 0.5).astype(np.uint8)).save(path)
