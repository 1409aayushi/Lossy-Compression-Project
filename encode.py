#!/usr/bin/env python3
# Encoder matching submission/decompress.py (see that file for the format).
#
# Usage: python encode.py STEP [sun.wav] [out_path] [nordo]
#
# Pipeline: MDCT (sine window, N=512) per channel -> per (block, band) stereo
# rotation, angle (KA levels) chosen rate-distortion optimally by a Viterbi
# search over time (see choose_angles) -> uniform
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

N, SB, KA, S = 512, 15, 64, 128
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


def pca_angles(C):
    # principal-axis angle of each (block, band), quantized to KA levels
    ang = np.zeros((C.shape[0], NB), np.int64)
    for j in range(NB):
        Lc, Rc = C[:, E[j]:E[j + 1], 0], C[:, E[j]:E[j + 1], 1]
        th = 0.5 * np.arctan2(2 * (Lc * Rc).sum(1), (Lc * Lc).sum(1) - (Rc * Rc).sum(1))
        ang[:, j] = np.round(th / np.pi * KA).astype(np.int64) % KA
    return ang


def rot_with(C, ang):
    # rotate (L, R) MDCT coefficients (T, N, 2) to (U, V) (T, 2, N)
    out = np.empty((C.shape[0], 2, N))
    for j in range(NB):
        s = slice(E[j], E[j + 1]); t = (ang[:, j] * np.pi / KA)[:, None]
        out[:, 0, s] = np.cos(t) * C[:, s, 0] + np.sin(t) * C[:, s, 1]
        out[:, 1, s] = -np.sin(t) * C[:, s, 0] + np.cos(t) * C[:, s, 1]
    return out


def choose_angles(Cm, step, TS, iters=2, MMAX=64):
    # Rate-distortion choice of the stereo angles.
    # 1. Code once with principal-axis angles; from that coding measure the
    #    average code length of a coefficient of magnitude m in band j
    #    (cost_tab) and the trade-off mu = 12 D ln2 / 8.
    # 2. For every block, band and candidate angle, cost = sum over the band's
    #    U and V coefficients of min over {round, round toward zero} of
    #    err^2 + mu * bits.
    # 3. Per band, a Viterbi search over time adds the cost of coding the angle
    #    change (from the delta histogram; previous angle is 0 at a segment
    #    start) and picks the cheapest path.  Repeated `iters` times.
    T = Cm.shape[0]; Tp = TS * S
    pad = lambda a: np.concatenate([a, np.zeros((Tp - T,) + a.shape[1:], a.dtype)])
    C0 = pad(rot_with(Cm, pca_angles(Cm)))
    q, dl = quantize(C0, step, True, TS)
    m = np.abs(q); b, nl = bucket(m)
    ctx = coef_ctx(b, TS); A = int(b.max()) + 2
    cnt = np.bincount((ctx * A + b).ravel(), minlength=NCT * A).reshape(NCT, A)
    with np.errstate(divide='ignore', invalid='ignore'):
        bits = -np.log2((cnt / np.maximum(cnt.sum(1, keepdims=True), 1))[ctx, b]) + nl + (m > 0)
    mm = np.arange(MMAX + 1)
    cost_tab = np.zeros((NB, MMAX + 1))
    for j in range(NB):
        mb = np.minimum(m[:, :, E[j]:E[j + 1]], MMAX).ravel()
        c_ = np.bincount(mb, minlength=MMAX + 1)
        tab = np.bincount(mb, bits[:, :, E[j]:E[j + 1]].ravel(), MMAX + 1) / np.maximum(c_, 1)
        ok = c_ > 20; ok[0] = False
        fit = np.mean(tab[ok] - 2 * np.log2(mm[ok]))          # sparse sizes: a + 2 log2 m
        cost_tab[j] = np.where(c_ > 20, tab, fit + 2 * np.log2(np.maximum(mm, 1)))
    D = np.sum((np.abs(C0) - recon(m, dl.astype(np.float64)) * step) ** 2) / T / N
    mu = 12 * D * np.log(2) / 8

    U = np.zeros((NB, T, KA))                               # unary costs
    for j in range(NB):
        Lc, Rc = Cm[:, E[j]:E[j + 1], 0], Cm[:, E[j]:E[j + 1], 1]
        for a in range(KA):
            th = a * np.pi / KA
            for c in (np.cos(th) * Lc + np.sin(th) * Rc, -np.sin(th) * Lc + np.cos(th) * Rc):
                av = np.abs(c) / step; m0 = np.round(av).astype(np.int64)
                J = [(av - mc) ** 2 * step ** 2 + mu * (cost_tab[j][np.minimum(mc, MMAX)]
                     + np.where(mc > MMAX, 2 * np.log2(np.maximum(mc, 1) / MMAX), 0))
                     for mc in (m0, np.maximum(m0 - 1, 0))]
                U[j, :, a] += np.minimum(J[0], J[1]).sum(1)

    ang = U.argmin(2).T                                     # start: best ignoring side cost
    dmat = (np.arange(KA)[None, :] - np.arange(KA)[:, None]) % KA   # [prev, cur] delta
    for it in range(iters):
        new = np.zeros_like(ang)
        for j in range(NB):
            pa = np.zeros(T, np.int64); pa[1:] = ang[:-1, j]; pa[::TS] = 0
            h = np.bincount((ang[:, j] - pa) % KA, minlength=KA) + 0.5
            tr = -np.log2(h / h.sum()) * mu                 # side-info cost per delta
            TR = tr[dmat]
            for s0 in range(0, T, TS):                      # Viterbi per segment
                e = min(s0 + TS, T)
                cost = U[j, s0] + tr
                back = np.zeros((e - s0, KA), np.int64)
                for t in range(s0 + 1, e):
                    tot = cost[:, None] + TR
                    back[t - s0] = tot.argmin(0)
                    cost = tot[back[t - s0], np.arange(KA)] + U[j, t]
                a = int(cost.argmin())
                for t in range(e - 1, s0 - 1, -1):
                    new[t, j] = a; a = back[t - s0, a]
        ang = new
    return ang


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
    Cm = mdct(x)
    T = Cm.shape[0]
    TS = -(-T // S); Tp = TS * S                    # blocks per segment, padded
    ang = choose_angles(Cm, step, TS)
    C = rot_with(Cm, ang)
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
