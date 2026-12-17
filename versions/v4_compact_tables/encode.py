#!/usr/bin/env python3
# Encoder matching submission/decompress.py (see that file for the format).
#
# Usage: python encode.py STEP [sun.wav] [out_path] [nordo]
#
# Pipeline: MDCT (sine window, N=512) per channel -> per (block, band) stereo
# rotation onto the principal axis (angle quantized to KA levels) -> uniform
# quantizer -> bucket / raw-bit split -> context-modelled interleaved rANS,
# encoded in exact reverse of the decoder's order, vectorised over streams.
import struct, sys, wave
import numpy as np
from scipy.fft import dct

N, SB, NC, KA = 512, 15, 32, 32
M, L = 1 << SB, 1 << 16
E = [0, 4, 8, 16, 32, 64, 128, 256, 512]
NB = len(E) - 1
NCT = 9 * NC + NB


def mdct(x):
    # orthonormal MDCT: block t covers samples [(t-1)N, (t+1)N)
    n = len(x); T = -(-n // N) + 1
    xp = np.zeros(((T + 1) * N, 2)); xp[N:N + n] = x
    idx = np.arange(T)[:, None] * N + np.arange(2 * N)[None, :]
    z = xp[idx] * np.sin(np.pi * (np.arange(2 * N) + 0.5) / (2 * N))[None, :, None]
    h = N // 2
    a, b, c, d = z[:, :h], z[:, h:N], z[:, N:N + h], z[:, N + h:]
    u = np.concatenate([-c[:, ::-1] - d, a - b[:, ::-1]], 1)
    return dct(u, 4, norm='ortho', axis=1)              # (T, N, 2)


def rotate(C):
    # per (block, band) principal-axis rotation; returns (T,2,N) and angles
    T = C.shape[0]
    out = np.empty((T, 2, N)); ang = np.zeros((T, NB), np.int64)
    for j in range(NB):
        s = slice(E[j], E[j + 1])
        Lc, Rc = C[:, s, 0], C[:, s, 1]
        th = 0.5 * np.arctan2(2 * (Lc * Rc).sum(1), (Lc * Lc).sum(1) - (Rc * Rc).sum(1))
        a = np.round(th / np.pi * KA).astype(np.int64) % KA
        ang[:, j] = a
        t = (a * np.pi / KA)[:, None]
        out[:, 0, s] = np.cos(t) * Lc + np.sin(t) * Rc
        out[:, 1, s] = -np.sin(t) * Lc + np.cos(t) * Rc
    return out, ang


P16 = np.array([1024, 1069, 1117, 1166, 1218, 1272, 1328, 1387,
                1448, 1512, 1579, 1649, 1722, 1798, 1878, 1961])   # 1024*2^(j/16)


def table_codes(cnt):
    # one byte per symbol: 0 = unused, else 255 + round(16 log2(cnt / max))
    if cnt.sum() == 0:
        return np.zeros(0, np.int64)
    k = np.where(cnt > 0, np.clip(255 + np.round(16 * np.log2(np.maximum(cnt, 1) / cnt.max())), 1, 255), 0)
    return k[:np.flatnonzero(k)[-1] + 1].astype(np.int64)


def codes_to_freqs(k, A):
    # integer-exact rebuild of a frequency table (sum M) from its byte codes
    f = np.zeros(A, np.int64)
    if len(k) == 0:
        f[0] = M
        return f
    raw = np.where(k > 0, P16[k & 15] << (k >> 4), 0)
    g = np.maximum(raw * M // raw.sum(), k > 0)
    g[np.argmax(g)] += M - g.sum()
    f[:len(k)] = g
    return f


def nbr(pb):
    nb = 2 * pb
    nb[..., 1:] += pb[..., :-1]
    nb[..., :-1] += pb[..., 1:]
    return np.minimum(nb, NC - 1)


def bucket(m):
    # log-scale bucket b and number of raw low bits nl for magnitudes m
    e = np.floor(np.log2(np.maximum(m, 1))).astype(np.int64)
    nl = np.where(m < 4, 0, e - 1)
    b = np.where(m < 4, m, 2 * e + ((m >> np.maximum(nl, 0)) & 1))
    return b, nl


def coef_ctx(b):
    # context index of every coefficient bucket, shape (T, 2, N)
    pb = np.zeros_like(b); pb[1:] = b[:-1]
    return np.stack([nbr(pb[:, 0]), NC + 8 * nbr(pb[:, 1]) + np.minimum(b[:, 0], 7)], 1)


def recon(m, dl):
    # decoder's reconstructed magnitude (in steps): m - dl[ch, min(m,4)-1]
    i = np.minimum(np.maximum(m, 1), 4) - 1
    return np.where(m > 0, m - dl[np.arange(2)[None, :, None], i], 0.0)


def quantize(C, step, rdo, iters=4):
    # Rate-distortion optimised rounding.  Each coefficient is either rounded
    # to nearest (m0) or one step toward zero (m0-1), whichever minimises
    #   err^2 + mu * bits,   mu = 12 D ln2 / 8   (FoM trade-off, D per frame)
    # with bits from the current context model.  Reconstruction offsets dl
    # (per channel and level 1, 2, 3, >=4) are re-estimated as centroids.
    n_frames = C.shape[0] * N          # close enough to n for mu
    a = np.abs(C) / step
    m0 = np.round(a).astype(np.int64)
    m = m0.copy()
    dl = np.zeros((2, 4))
    for it in range(iters):
        if rdo:
            D = np.sum((a - recon(m, dl)) ** 2) * step ** 2 / n_frames
            mu = 12 * D * np.log(2) / 8 / step ** 2      # in units of step^2
            b, _ = bucket(m)
            ctx = coef_ctx(b)
            A = int(b.max()) + 2
            cnt = np.bincount((ctx * A + b).ravel(), minlength=NCT * A).reshape(NCT, A)
            with np.errstate(divide='ignore'):
                cost = np.minimum(-np.log2(cnt / np.maximum(cnt.sum(1, keepdims=True), 1)), 20)
            J = []
            for mc in (m0, np.maximum(m0 - 1, 0)):
                bc, nlc = bucket(mc)
                bits = cost[ctx, np.minimum(bc, A - 1)] + nlc + (mc > 0)
                J.append((a - recon(mc, dl)) ** 2 + mu * bits)
            m = np.where(J[1] < J[0], np.maximum(m0 - 1, 0), m0)
        # centroid reconstruction offsets: dl = mean(m - a) per (ch, level)
        lvl = np.minimum(m, 4)
        for ch in range(2):
            for k in range(1, 5):
                s = lvl[:, ch] == k
                dl[ch, k - 1] = (m[:, ch][s] - a[:, ch][s]).mean() if s.any() else 0
    return np.where(C < 0, -m, m), np.float32(dl)


def encode(x, step, rdo=True):
    n = x.shape[0]
    C, ang = rotate(mdct(x))
    T = C.shape[0]
    q, dl = quantize(C, step, rdo)

    # bucket / low bits / sign
    m = np.abs(q)
    b, nl = bucket(m)
    low = m - np.where(m < 4, m, (2 + (b & 1)) << nl)
    A = max(int(b.max()) + 1, KA)

    # symbols and contexts, in decoder order: angles, U, V
    pb = np.zeros_like(b); pb[1:] = b[:-1]
    cU = nbr(pb[:, 0])
    cV = NC + 8 * nbr(pb[:, 1]) + np.minimum(b[:, 0], 7)
    da = (ang - np.vstack([np.zeros((1, NB), np.int64), ang[:-1]])) % KA
    cA = np.broadcast_to(9 * NC + np.arange(NB), (T, NB))
    segs = [(0, NB, da, cA), (NB, NB + N, b[:, 0], cU), (NB + N, NB + 2 * N, b[:, 1], cV)]

    cnt = np.zeros((NCT, A), np.int64)
    for _, _, s, c in segs:
        np.add.at(cnt, (c.ravel(), s.ravel()), 1)
    codes = [table_codes(r) for r in cnt]
    f = np.array([codes_to_freqs(k, A) for k in codes])
    cum = np.cumsum(f, 1) - f

    # interleaved rANS in exact reverse of decoding order
    S = NB + 2 * N
    xs_all = np.full(S, L, np.int64)
    words = []
    for t in range(T - 1, -1, -1):
        for lo, hi, sym, ctx in segs[::-1]:
            cx, s = ctx[t], sym[t]
            fs, cs = f[cx, s], cum[cx, s]
            xs = xs_all[lo:hi]
            need = xs >= ((L >> SB) << 16) * fs
            words.append(xs[np.flatnonzero(need)[::-1]] & 0xffff)
            xs[need] >>= 16
            xs_all[lo:hi] = ((xs // fs) << SB) + xs % fs + cs
    words = np.concatenate(words)[::-1]

    # raw bit stream: low bits (MSB first) then sign, coefficient order (t,c,k)
    r = (nl + (m > 0)).ravel()
    v = ((low << 1) | (q < 0)).ravel()
    st = np.cumsum(r) - r
    bits = np.zeros(int(r.sum()), np.uint8)
    for j in range(int(r.max())):
        sel = r > j
        bits[st[sel] + j] = (v[sel] >> (r[sel] - 1 - j)) & 1

    out = struct.pack('<IfII', n, step, A, len(words)) + dl.astype('<f4').tobytes()
    out += np.array([len(k) for k in codes], np.uint8).tobytes()
    out += np.concatenate(codes).astype(np.uint8).tobytes() + xs_all.astype('<u4').tobytes()
    out += words.astype('<u2').tobytes() + np.packbits(bits).tobytes()
    D = np.sum((np.abs(C) - recon(m, dl.astype(np.float64)) * step) ** 2) / n   # coefficient-domain MSE
    return out, D


if __name__ == '__main__':
    step = float(sys.argv[1])
    wav = sys.argv[2] if len(sys.argv) > 2 else 'sun.wav'
    dst = sys.argv[3] if len(sys.argv) > 3 else 'submission/compressed'
    w = wave.open(wav, 'rb'); n = w.getnframes()
    x = np.frombuffer(w.readframes(n), '<i2').reshape(n, 2) / 32768.0
    P = np.sum(x ** 2) / n
    data, D = encode(x, np.float32(step), rdo=len(sys.argv) <= 4 or sys.argv[4] != 'nordo')
    open(dst, 'wb').write(data)
    print(f'step={step} bytes={len(data)} rate={len(data)/n:.4f} B/frame '
          f'SNR={10*np.log10(P/D):.2f} dB  est. FoM (excl. pyc)={len(data)/n - np.log2(P/D)/12:.4f}')
