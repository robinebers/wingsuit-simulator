"""Encoder and reference decoder of the packed height and class tiles (format in docs/assets/heights.md). Integers only.

The browser's decoder is src/engine/assets/decode.ts. Change both together, verify.mjs compares them.
"""
import numpy as np
from numba import njit

# Heights ------------------------------------------------------------------------------------------------------------------
STEPS = np.array([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512], np.int64)
BLOCK = 16       # samples per side that share a step
BITS = 11        # frequencies of a table add up to 1 << BITS
DIRECT = 20      # residuals beyond this many symbols carry extra bits
TAPS = 7         # W WW WWW NW NWW NWWW NE, each minus N
LIMITS = [1, 2, 3, 5, 8, 12, 18, 28, 48, 100]
CONTEXT = np.searchsorted(LIMITS, np.arange(1024), side='right').astype(np.int64)
CONTEXTS = len(LIMITS) + 1
TABLES = CONTEXTS + len(STEPS)


@njit(cache=True)
def _predict(v, step, weights, fit):
    """Runs the decoder's loop over the samples. Gives symbols, contexts, the decoded tile and the equations for better weights."""
    n = v.shape[0]
    P = 4
    r = np.zeros((n + 1, n + 2 * P), np.int64)
    err = np.zeros((n + 1, n + 2 * P), np.int64)
    k = np.empty((n, n), np.int64)
    ctx = np.empty((n, n), np.int64)
    A = np.zeros((TAPS, TAPS))
    b = np.zeros(TAPS)
    x = np.zeros(TAPS, np.int64)
    r[0, :] = v[0, 0]
    for j in range(n):
        up, row, eu, er = r[j], r[j + 1], err[j], err[j + 1]
        up[:P] = up[P]
        row[:P] = up[P]
        eu[:P] = 0
        for i in range(P, n + P):
            N = up[i]
            Q = STEPS[step[j // BLOCK, (i - P) // BLOCK]]
            e = 2 * (er[i - 1] + eu[i]) + eu[i - 1] + eu[i + 1] + er[i - 2]
            x[0] = row[i - 1] - N
            x[1] = row[i - 2] - N
            x[2] = row[i - 3] - N
            x[3] = up[i - 1] - N
            x[4] = up[i - 2] - N
            x[5] = up[i - 3] - N
            x[6] = up[i + 1] - N
            s = 2048
            for a in range(TAPS):
                s += x[a] * weights[a]
            p = N + (s >> 12)
            d = v[j, i - P] - p
            u = (5 * abs(d) + 2 * Q) // (5 * Q)   # rounds towards 0 a little, which costs less than a coarser step
            if d < 0:
                u = -u
            while p + u * Q < 0:
                u += 1
            while p + u * Q > 65535:
                u -= 1
            row[i] = p + u * Q
            er[i] = min(abs(u), 127)
            k[j, i - P] = u
            ctx[j, i - P] = CONTEXT[e]
            if fit and abs(d) < 40 * Q:
                w = 1.0 / (Q * Q * (1 + e * e / 64.0))
                y = v[j, i - P] - N
                for a in range(TAPS):
                    b[a] += w * x[a] * y
                    for h in range(TAPS):
                        A[a, h] += w * x[a] * x[h]
        row[n + P:] = row[n + P - 1]
        er[n + P:] = er[n + P - 1]
    return k, ctx, r[1:, P:P + n].copy(), A, b


def _tokens(u):
    """Signed residual -> symbol, number of extra bits, extra bits."""
    z = np.where(u > 0, 2 * u - 1, -2 * u)
    t = np.maximum(z - DIRECT + 4, 1)
    n = np.floor(np.log2(t)).astype(np.int64)
    big = z >= DIRECT
    return np.where(big, DIRECT + n - 2, z), np.where(big, n, 0), np.where(big, t - (1 << n), 0)


def _frequencies(count):
    """Counts -> frequencies that add up to 1 << BITS. Every symbol that occurs gets at least 1."""
    total = 1 << BITS
    if not count.any():
        count = np.eye(1, len(count), 0, np.int64)[0]
    f = np.where(count > 0, np.maximum(1, np.round(count / count.sum() * total)), 0).astype(np.int64)
    while f.sum() != total:
        d = 1 if f.sum() < total else -1
        can = (count > 0) & (f + d >= 1)
        gain = np.where(can, count * np.log2(np.maximum(f + d, 1) / np.maximum(f, 1)), -np.inf)
        f[np.argmax(gain)] += d
    return f


@njit(cache=True)
def _rans(ctx, sym, extra, value, F, C):
    """Entropy coder. The decoder reads the words forwards, so this runs backwards."""
    out = np.empty(len(sym) * 2 + 4, np.uint16)
    w = len(out)
    x = 1 << 15
    for i in range(len(sym) - 1, -1, -1):
        n = extra[i]
        if n:
            while x >= 1 << (31 - n):
                w -= 1
                out[w] = x & 65535
                x >>= 16
            x = (x << n) | value[i]
        f = F[ctx[i], sym[i]]
        while x >= f << (31 - BITS):
            w -= 1
            out[w] = x & 65535
            x >>= 16
        x = ((x // f) << BITS) + x % f + C[ctx[i], sym[i]]
    out[w - 1] = x & 65535
    out[w - 2] = x >> 16
    return out[w - 2:].copy()


def encode_heights(v, step, passes=3):
    """u16 tile and the index into STEPS of every block -> bytes, decoded tile."""
    v = v.astype(np.int64)
    step = step.astype(np.int64)
    weights = np.array([4096, 0, 0, -4096, 0, 0, 0], np.int64)
    for t in range(passes):
        k, ctx, r, A, b = _predict(v, step, weights, t < passes - 1)
        if t < passes - 1 and np.trace(A) > 0:
            weights = np.clip(np.round(4096 * np.linalg.solve(A + np.eye(TAPS) * np.trace(A) * 1e-7, b)), -16383, 16383).astype(np.int64)
    sym, extra, value = _tokens(k)
    n = v.shape[0]
    m = n // BLOCK
    up = np.vstack([np.zeros((1, m), np.int64), step[:-1]])
    left = np.hstack([np.zeros((m, 1), np.int64), step[:, :-1]])
    # The steps of a row of blocks come before its samples.
    join = lambda a, b: np.hstack([a, b.reshape(m, BLOCK * n)]).ravel()
    none = np.zeros((m, m), np.int64)
    C, S, E, V = join(CONTEXTS + ((up + left + 1) >> 1), ctx), join(step, sym), join(none, extra), join(none, value)
    if E.max() > 15:
        raise ValueError('a residual is too large')
    F = np.empty((TABLES, 64), np.int64)
    head = bytearray(np.concatenate([[v[0, 0]], weights]).astype(np.int64).astype(np.uint16).tobytes())
    for c in range(TABLES):
        F[c] = f = _frequencies(np.bincount(S[C == c], minlength=64))
        used = int(np.nonzero(f)[0].max()) + 1
        head.append(used)
        for g in f[:used]:
            head += bytes([g]) if g < 128 else bytes([128 | (g & 127), g >> 7])
    if len(head) & 1:
        head.append(0)
    return bytes(head) + _rans(C, S, E, V, F, np.cumsum(F, 1) - F).tobytes(), r.astype(np.uint16)


@njit(cache=True)
def _decode_heights(words, w, weights, start, F, C, symbol, n):
    x = (np.int64(words[w]) << 16) | words[w + 1]
    w += 2
    P = 4
    r = np.zeros((n + 1, n + 2 * P), np.int64)
    err = np.zeros((n + 1, n + 2 * P), np.int64)
    step = np.zeros(n // BLOCK, np.int64)
    r[0, :] = start
    mask = (1 << BITS) - 1
    for j in range(n):
        up, row, eu, er = r[j], r[j + 1], err[j], err[j + 1]
        up[:P] = up[P]
        row[:P] = up[P]
        eu[:P] = 0
        if j % BLOCK == 0:
            left = 0
            for b in range(len(step)):
                c = CONTEXTS + ((left + step[b] + 1) >> 1)
                s = symbol[c, x & mask]
                x = F[c, s] * (x >> BITS) + (x & mask) - C[c, s]
                if x < 32768:
                    x = (x << 16) | words[w]
                    w += 1
                step[b] = left = s
        for i in range(P, n + P):
            c = CONTEXT[2 * (er[i - 1] + eu[i]) + eu[i - 1] + eu[i + 1] + er[i - 2]]
            s = symbol[c, x & mask]
            x = F[c, s] * (x >> BITS) + (x & mask) - C[c, s]
            if x < 32768:
                x = (x << 16) | words[w]
                w += 1
            z = np.int64(s)
            if z >= DIRECT:
                k = z - DIRECT + 2
                z = (x & ((1 << k) - 1)) + (1 << k) + DIRECT - 4
                x >>= k
                if x < 32768:
                    x = (x << 16) | words[w]
                    w += 1
            N = up[i]
            p = 2048
            for a, q in enumerate((row[i - 1], row[i - 2], row[i - 3], up[i - 1], up[i - 2], up[i - 3], up[i + 1])):
                p += (q - N) * weights[a]
            u = (z + 1) >> 1 if z & 1 else -(z >> 1)
            row[i] = N + (p >> 12) + u * STEPS[step[(i - P) // BLOCK]]
            er[i] = min(abs(u), 127)
        row[n + P:] = row[n + P - 1]
        er[n + P:] = er[n + P - 1]
    return r[1:, P:P + n].astype(np.uint16)


def decode_heights(data, n):
    """bytes -> u16 tile of n x n samples."""
    head = np.frombuffer(data, np.int16, 8)
    at = 16
    F = np.zeros((TABLES, 64), np.int64)
    symbol = np.empty((TABLES, 1 << BITS), np.uint8)
    for c in range(TABLES):
        used = data[at]
        at += 1
        for s in range(used):
            F[c, s] = data[at]
            at += 1
            if F[c, s] & 128:
                F[c, s] += (data[at] << 7) - 128
                at += 1
        symbol[c] = np.repeat(np.arange(64), F[c])
    words = np.frombuffer(data, np.uint16)
    return _decode_heights(words, (at + 1) // 2, head[1:].astype(np.int64), int(words[0]), F, np.cumsum(F, 1) - F, symbol, n)


# Classes ------------------------------------------------------------------------------------------------------------------
# A block of 8 x 8 is of one class, usually the one above its first sample, or it is coded sample by sample. A sample is
# nearly always like one of its neighbours, so the questions are: like the left one? the upper? the upper right?
CLASS_BLOCK = 8
CLASS_BITS = 12
BLOCKS_AT = 8 * 12 * 12 * 4             # contexts of the questions about samples, then those about blocks, then plain class numbers
NUMBERS = BLOCKS_AT + 32
MODELS = NUMBERS + 16


@njit(cache=True)
def _model_classes(a, care):
    """Classes -> yes and no answers with the probability the decoder will expect, and the tile it will get."""
    n = a.shape[0]
    B = CLASS_BLOCK
    m = n // B
    # Two estimates per question: one learns quickly, one precisely.
    quick = np.full(MODELS, 32768, np.int64)
    slow = np.full(MODELS, 32768, np.int64)
    bits = np.empty(n * n * 3 + 64, np.uint8)
    probs = np.empty(n * n * 3 + 64, np.uint16)
    out = np.zeros((n + 1, n + 2), np.uint8)
    flat = np.zeros((m + 1, m + 1), np.int64)
    k = 0

    def ask(k, c, bit):
        probs[k] = max(1, min(4095, (quick[c] + slow[c]) >> 5))
        bits[k] = bit
        t = 65535 if bit else 0
        quick[c] += (t - quick[c]) >> 4
        slow[c] += (t - slow[c]) >> 7
        return k + 1

    def number(k, v):
        c = 1
        for b in (8, 4, 2, 1):
            bit = 1 if v & b else 0
            k = ask(k, NUMBERS + c, bit)
            c = c * 2 + bit
        return k

    for y in range(m):
        for x in range(m):
            one = -1
            mixed = False
            for j in range(y * B, y * B + B):
                for i in range(x * B, x * B + B):
                    if care[j, i]:
                        if one < 0:
                            one = a[j, i]
                        elif one != a[j, i]:
                            mixed = True
            above = out[y * B, x * B + 1]
            c = BLOCKS_AT + 8 * flat[y, x + 1] + 4 * flat[y + 1, x]
            k = ask(k, c, 0 if mixed else 1)
            flat[y + 1, x + 1] = 0 if mixed else 1
            if not mixed:
                same = one < 0 or one == above
                k = ask(k, c + 1, 1 if same else 0)
                if same:
                    one = above
                else:
                    k = number(k, one)
                out[y * B + 1:y * B + B + 1, x * B + 1:x * B + B + 1] = one
        for j in range(y * B, y * B + B):
            up, row = out[j], out[j + 1]
            for x in range(m):
                if flat[y + 1, x + 1]:
                    continue
                for i in range(x * B + 1, x * B + B + 1):
                    W, N, NE, NW = row[i - 1], up[i], up[i + 1], up[i - 1]
                    v = a[j, i - 1] if care[j, i - 1] else W
                    c = (((W == N) + 2 * (N == NE) + 4 * (NW == N)) * 144 + W * 12 + N) * 4
                    row[i] = v
                    k = ask(k, c, v == W)
                    if v == W:
                        continue
                    if N != W:
                        k = ask(k, c + 1, v == N)
                        if v == N:
                            continue
                    if NE != W and NE != N:
                        k = ask(k, c + 2, v == NE)
                        if v == NE:
                            continue
                    k = number(k, v)
    return bits[:k], probs[:k], out[1:, 1:-1].copy()


@njit(cache=True)
def _rans_bits(bits, probs):
    out = np.empty(len(bits) + 4, np.uint16)
    w = len(out)
    x = 1 << 15
    for i in range(len(bits) - 1, -1, -1):
        p = np.int64(probs[i])
        f, c = (p, 0) if bits[i] else ((1 << CLASS_BITS) - p, p)
        while x >= f << (31 - CLASS_BITS):
            w -= 1
            out[w] = x & 65535
            x >>= 16
        x = ((x // f) << CLASS_BITS) + x % f + c
    out[w - 1] = x & 65535
    out[w - 2] = x >> 16
    return out[w - 2:].copy()


def encode_classes(a, care):
    """u8 tile and where it matters -> bytes, decoded tile. Elsewhere the encoder takes what costs nothing."""
    bits, probs, out = _model_classes(a, care)
    return _rans_bits(bits, probs).tobytes(), out


@njit(cache=True)
def _decode_classes(words, n):
    B = CLASS_BLOCK
    m = n // B
    quick = np.full(MODELS, 32768, np.int64)
    slow = np.full(MODELS, 32768, np.int64)
    out = np.zeros((n + 1, n + 2), np.uint8)
    flat = np.zeros(m + 1, np.int64)
    mask = (1 << CLASS_BITS) - 1
    x = np.array([(np.int64(words[0]) << 16) | words[1], 2])   # state, next word

    def ask(c):
        p = max(1, min(mask, (quick[c] + slow[c]) >> 5))
        r = x[0] & mask
        yes = r < p
        x[0] = p * (x[0] >> CLASS_BITS) + r if yes else (mask + 1 - p) * (x[0] >> CLASS_BITS) + r - p
        t = 65535 if yes else 0
        quick[c] += (t - quick[c]) >> 4
        slow[c] += (t - slow[c]) >> 7
        if x[0] < 32768:
            x[0] = (x[0] << 16) | words[x[1]]
            x[1] += 1
        return yes

    def number():
        c = 1
        while c < 16:
            c = c * 2 + (1 if ask(NUMBERS + c) else 0)
        return c - 16

    for y in range(0, n, B):
        for b in range(m):
            i = b * B + 1
            c = BLOCKS_AT + 8 * flat[b + 1] + 4 * flat[b]
            flat[b + 1] = 1 if ask(c) else 0
            if flat[b + 1]:
                out[y + 1:y + B + 1, i:i + B] = out[y, i] if ask(c + 1) else number()
        for j in range(y, y + B):
            for b in range(m):
                if flat[b + 1]:
                    continue
                for i in range(b * B + 1, b * B + B + 1):
                    W, N, NE, NW = out[j + 1, i - 1], out[j, i], out[j, i + 1], out[j, i - 1]
                    c = (((W == N) + 2 * (N == NE) + 4 * (NW == N)) * 144 + W * 12 + N) * 4
                    if ask(c):
                        v = W
                    elif N != W and ask(c + 1):
                        v = N
                    elif NE != W and NE != N and ask(c + 2):
                        v = NE
                    else:
                        v = number()
                    out[j + 1, i] = v
    return out[1:, 1:-1].copy()


def decode_classes(data, n):
    """bytes -> u8 tile of n x n classes."""
    return _decode_classes(np.frombuffer(data, np.uint16), n)
