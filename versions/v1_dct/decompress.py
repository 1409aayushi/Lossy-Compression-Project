# v1 decoder: block DCT (N=512) + uniform quantizer + context-modelled rANS.
# Format: see encode.py in this folder.  FoM -0.4277 at step 0.014.
import struct, wave
import numpy as np
from scipy.fft import idct

N = 512
SB = 15
M = 1 << SB
L = 1 << 16
NC = 32

d = open('compressed', 'rb').read()
n, step, A, nw = struct.unpack('<IfII', d[:16])
T = -(-n // N)
p = 16
f = np.frombuffer(d, '<u2', NC * A, p).reshape(NC, A).astype(np.int64)
p += NC * A * 2
x = np.frombuffer(d, '<u4', 2 * N, p).reshape(2, N).astype(np.int64)
p += 8 * N
w = np.frombuffer(d, '<u2', nw, p).astype(np.int64)
p += 2 * nw
bits = np.unpackbits(np.frombuffer(d, np.uint8, offset=p)).astype(np.int64)

cum = np.cumsum(f, 1) - f
lut = np.array([np.repeat(np.arange(A), r) for r in f])

b = np.zeros((T, 2, N), np.int64)
prev = np.zeros((2, N), np.int64)
k = 0
for t in range(T):
    for c in range(2):
        pb = prev[c]
        nb = 2 * pb
        nb[1:] += pb[:-1]
        nb[:-1] += pb[1:]
        ctx = np.minimum(nb, NC - 1)
        xs = x[c]
        slot = xs & (M - 1)
        s = lut[ctx, slot]
        xs = f[ctx, s] * (xs >> SB) + slot - cum[ctx, s]
        r = np.flatnonzero(xs < L)
        xs[r] = (xs[r] << 16) | w[k:k + len(r)]
        k += len(r)
        x[c] = xs
        b[t, c] = prev[c] = s

b = b.ravel()
e = b >> 1
nl = np.where(b < 4, 0, e - 1)
r = nl + (b > 0)
st = np.cumsum(r) - r
bits = np.append(bits, np.zeros(64, np.int64))
v = np.zeros_like(b)
for j in range(r.max()):
    v = np.where(r > j, (v << 1) | bits[st + j], v)
m = np.where(b < 4, b, ((2 + (b & 1)) << nl) + (v >> 1))
q = np.where(v & 1, -m, m)
del b, e, nl, r, st, v, m, bits

C = (q.reshape(T, 2, N) * step).transpose(0, 2, 1)
y = idct(C, type=2, norm='ortho', axis=1).reshape(T * N, 2)[:n]
y = np.clip(np.round(y * 32768), -32768, 32767).astype('<i2')

o = wave.open('out.wav', 'wb')
o.setparams((2, 2, 44100, n, 'NONE', 'not compressed'))
o.writeframes(y.tobytes())
o.close()
