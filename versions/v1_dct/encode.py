#!/usr/bin/env python3
# Encoder matching submission/decompress.py (see that file for the format).
#
# Usage: python encode.py STEP [sun.wav] [out_path]
#
# Steps: block DCT (orthonormal DCT-II, N samples, per channel) -> uniform
# quantizer with one global step -> bucket/raw-bit split -> context-modelled
# interleaved rANS (encoded in reverse, vectorised over the 2*N streams).
import struct, sys, wave
import numpy as np
from scipy.fft import dct

N, SB, NC = 512, 15, 32
M, L = 1 << SB, 1 << 16


def norm_freqs(cnt):
    # scale counts to sum M, keeping every used symbol at frequency >= 1
    if cnt.sum() == 0:
        f = np.zeros_like(cnt); f[0] = M
        return f
    f = np.maximum(np.round(cnt * M / cnt.sum()), cnt > 0).astype(np.int64)
    f[np.argmax(f)] += M - f.sum()
    return f


def encode(x, step):
    n = x.shape[0]
    T = -(-n // N)
    xp = np.zeros((T * N, 2)); xp[:n] = x
    C = dct(xp.reshape(T, N, 2), type=2, norm='ortho', axis=1).transpose(0, 2, 1)  # (T,2,N)
    q = np.round(C / step).astype(np.int64)

    # bucket / low bits / sign
    m = np.abs(q)
    e = np.floor(np.log2(np.maximum(m, 1))).astype(np.int64)
    nl = np.where(m < 4, 0, e - 1)
    b = np.where(m < 4, m, 2 * e + ((m >> np.maximum(nl, 0)) & 1))
    low = m - np.where(m < 4, m, (2 + (b & 1)) << nl)
    A = int(b.max()) + 1

    # contexts from the previous block of the same channel
    pb = np.zeros_like(b); pb[1:] = b[:-1]
    nb = 2 * pb
    nb[:, :, 1:] += pb[:, :, :-1]
    nb[:, :, :-1] += pb[:, :, 1:]
    ctx = np.minimum(nb, NC - 1)

    cnt = np.bincount((ctx * A + b).ravel(), minlength=NC * A).reshape(NC, A)
    f = np.array([norm_freqs(r) for r in cnt])
    cum = np.cumsum(f, 1) - f

    # interleaved rANS, processed in exact reverse of decoding order
    xs_all = np.full((2, N), L, np.int64)
    words = []
    for t in range(T - 1, -1, -1):
        for c in (1, 0):
            cx, s = ctx[t, c], b[t, c]
            fs, cs = f[cx, s], cum[cx, s]
            xs = xs_all[c]
            need = xs >= ((L >> SB) << 16) * fs
            idx = np.flatnonzero(need)[::-1]
            words.append(xs[idx] & 0xffff)
            xs[need] >>= 16
            xs_all[c] = ((xs // fs) << SB) + xs % fs + cs
    words = np.concatenate(words)[::-1]

    # raw bit stream: low bits (MSB first) then sign, coefficient order (t,c,k)
    r = (nl + (m > 0)).ravel()
    v = ((low << 1) | (q < 0)).ravel()
    st = np.cumsum(r) - r
    bits = np.zeros(int(r.sum()), np.uint8)
    for j in range(int(r.max())):
        sel = r > j
        bits[st[sel] + j] = (v[sel] >> (r[sel] - 1 - j)) & 1

    out = struct.pack('<IfII', n, step, A, len(words))
    out += f.astype('<u2').tobytes() + xs_all.astype('<u4').tobytes()
    out += words.astype('<u2').tobytes() + np.packbits(bits).tobytes()
    D = np.sum((C - q * step) ** 2) / n             # coefficient-domain MSE
    return out, D


if __name__ == '__main__':
    step = float(sys.argv[1])
    wav = sys.argv[2] if len(sys.argv) > 2 else 'sun.wav'
    dst = sys.argv[3] if len(sys.argv) > 3 else 'submission/compressed'
    w = wave.open(wav, 'rb'); n = w.getnframes()
    x = np.frombuffer(w.readframes(n), '<i2').reshape(n, 2) / 32768.0
    P = np.sum(x ** 2) / n
    data, D = encode(x, np.float32(step))
    open(dst, 'wb').write(data)
    print(f'step={step} bytes={len(data)} rate={len(data)/n:.4f} B/frame '
          f'SNR={10*np.log10(P/D):.2f} dB  est. FoM (excl. pyc)={len(data)/n - np.log2(P/D)/12:.4f}')
