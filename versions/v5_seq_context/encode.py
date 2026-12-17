#!/usr/bin/env python3
# Encoder matching submission/decompress.py (see that file for the format).
#
# Usage: python encode.py STEP [sun.wav] [out_path] [nordo]
#
# Pipeline: MDCT (sine window, N=512) per channel -> per (block, band) stereo
# rotation onto the principal axis (angle quantized to KA levels) -> uniform
# quantizer with rate-distortion optimised rounding and centroid
# reconstruction offsets -> bucket / raw-bit split -> context-modelled rANS.
#
# rANS layout: the T blocks are split into S consecutive time segments of
# TS blocks, one rANS stream per segment.  The decoder walks every segment in
# lockstep: block j, then angle bands, then U bins 0..N-1, then V bins
# 0..N-1, each step decoding one symbol from all S streams at once.  Because
# bins are decoded in order, contexts can use lower bins of the same block.
import struct, sys, wave
import numpy as np
from scipy.fft import dct

N, SB, KA, S = 512, 15, 32, 128
M, L = 1 << SB, 1 << 16
E = [0, 4, 8, 16, 32, 64, 128, 256, 512]
NB = len(E) - 1
KP, KC = 24, 10                       # classes: previous-block / current-block activity
NU = KP * KC                          # contexts for U; V has NU*8; angles NB
NCT = NU * 9 + NB
P16 = np.array([1024, 1069, 1117, 1166, 1218, 1272, 1328, 1387,
                1448, 1512, 1579, 1649, 1722, 1798, 1878, 1961])   # 1024*2^(j/16)
CLS = np.round(2 * np.log2(1 + np.arange(256))).astype(np.int64)
CP, CC = np.minimum(CLS, KP - 1) * KC, np.minimum(CLS, KC - 1)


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


def sh(a, d):
    # shift along bins: out[..., k] = a[..., k - d], zero outside
    out = np.zeros_like(a)
    if d > 0:
        out[..., d:] = a[..., :-d]
    else:
        out[..., :d] = a[..., -d:]
    return out


def bucket(m):
    # log-scale bucket b and number of raw low bits nl for magnitudes m
    e = np.floor(np.log2(np.maximum(m, 1))).astype(np.int64)
    nl = np.where(m < 4, 0, e - 1)
    b = np.where(m < 4, m, 2 * e + ((m >> np.maximum(nl, 0)) & 1))
    return b, nl


def coef_ctx(b, TS):
    # context of every bucket, b shape (Tp, 2, N); previous block is reset to
    # zero at the start of each segment (first block of a stream)
    pb = np.zeros_like(b); pb[1:] = b[:-1]; pb[::TS] = 0
    base = CP[2 * pb + sh(pb, 1) + sh(pb, -1)] + CC[2 * sh(b, 1) + sh(b, 2)]
    return np.stack([base[:, 0], NU + base[:, 1] * 8 + np.minimum(b[:, 0], 7)], 1)


def recon(m, dl):
    # decoder's reconstructed magnitude (in steps): m - dl[ch, min(m,4)-1]
    i = np.minimum(np.maximum(m, 1), 4) - 1
    return np.where(m > 0, m - dl[np.arange(2)[None, :, None], i], 0.0)


def quantize(C, step, rdo, TS, iters=4):
    # Rate-distortion optimised rounding.  Each coefficient is either rounded
    # to nearest (m0) or one step toward zero (m0-1), whichever minimises
    #   err^2 + mu * bits,   mu = 12 D ln2 / 8   (FoM trade-off, D per frame)
    # with bits from the current context model.  Reconstruction offsets dl
    # (per channel and level 1, 2, 3, >=4) are re-estimated as centroids.
    n_frames = C.shape[0] * N
    a = np.abs(C) / step
    m0 = np.round(a).astype(np.int64)
    m = m0.copy()
    dl = np.zeros((2, 4))
    for it in range(iters):
        if rdo:
            D = np.sum((a - recon(m, dl)) ** 2) * step ** 2 / n_frames
            mu = 12 * D * np.log(2) / 8 / step ** 2      # in units of step^2
            b, _ = bucket(m)
            ctx = coef_ctx(b, TS)
            A = int(b.max()) + 2
            cnt = np.bincount((ctx * A + b).ravel(), minlength=NCT * A).reshape(NCT, A)
            with np.errstate(divide='ignore', invalid='ignore'):
                cost = np.minimum(-np.log2(cnt / np.maximum(cnt.sum(1, keepdims=True), 1)), 20)
            J = []
            for mc in (m0, np.maximum(m0 - 1, 0)):
                bc, nlc = bucket(mc)
                bits = cost[ctx, np.minimum(bc, A - 1)] + nlc + (mc > 0)
                J.append((a - recon(mc, dl)) ** 2 + mu * bits)
            m = np.where(J[1] < J[0], np.maximum(m0 - 1, 0), m0)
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
    TS = -(-T // S); Tp = TS * S                    # blocks per segment, padded
    C = np.concatenate([C, np.zeros((Tp - T, 2, N))])
    ang = np.concatenate([ang, np.zeros((Tp - T, NB), np.int64)])
    q, dl = quantize(C, step, rdo, TS)

    m = np.abs(q)
    b, nl = bucket(m)
    low = m - np.where(m < 4, m, (2 + (b & 1)) << nl)
    A = max(int(b.max()) + 1, KA)

    # symbols / contexts per decoding step: array (TS, NB + 2N, S)
    ctx = coef_ctx(b, TS)
    pa = np.zeros_like(ang); pa[1:] = ang[:-1]; pa[::TS] = 0
    da = (ang - pa) % KA
    seg = lambda a: a.reshape(S, TS, -1).transpose(1, 2, 0)
    SY = np.concatenate([seg(da), seg(b.reshape(Tp, -1))], 1)
    CX = np.concatenate([seg(np.broadcast_to(NU * 9 + np.arange(NB), (Tp, NB))),
                         seg(ctx.reshape(Tp, -1))], 1)

    cnt = np.bincount((CX * A + SY).ravel(), minlength=NCT * A).reshape(NCT, A)
    codes = [table_codes(r) for r in cnt]
    f = np.array([codes_to_freqs(k, A) for k in codes])
    cum = np.cumsum(f, 1) - f

    # rANS over all steps in exact reverse of decoding order; within a step
    # words are emitted for streams in descending order
    SY = SY.reshape(-1, S); CX = CX.reshape(-1, S)
    xs = np.full(S, L, np.int64)
    words = []
    for i in range(len(SY) - 1, -1, -1):
        cx, s = CX[i], SY[i]
        fs = f[cx, s]
        need = xs >= ((L >> SB) << 16) * fs
        if need.any():
            words.append(xs[np.flatnonzero(need)[::-1]] & 0xffff)
            xs[need] >>= 16
        xs = ((xs // fs) << SB) + xs % fs + cum[cx, s]
    words = np.concatenate(words)[::-1]

    # raw bit stream: low bits (MSB first) then sign, block order (t, c, k)
    r = (nl + (m > 0)).ravel()
    v = ((low << 1) | (q < 0)).ravel()
    st = np.cumsum(r) - r
    bits = np.zeros(int(r.sum()), np.uint8)
    for j in range(int(r.max())):
        sel = r > j
        bits[st[sel] + j] = (v[sel] >> (r[sel] - 1 - j)) & 1

    out = struct.pack('<IfII', n, step, A, len(words)) + dl.astype('<f4').tobytes()
    out += np.array([len(k) for k in codes], np.uint8).tobytes()
    out += np.concatenate(codes).astype(np.uint8).tobytes() + xs.astype('<u4').tobytes()
    out += words.astype('<u2').tobytes() + np.packbits(bits).tobytes()
    D = np.sum((np.abs(C) - recon(m, dl.astype(np.float64)) * step) ** 2) / n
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
