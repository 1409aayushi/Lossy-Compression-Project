# Lossy audio decoder: MDCT + adaptive stereo rotation + uniform quantizer
# + context-modelled interleaved rANS.   Reads `compressed`, writes `out.wav`.
#
# Signal model
#   Each channel is analysed with an MDCT (sine window, hop N, window 2N),
#   which is an orthonormal lapped transform: block t has N coefficients
#   per channel.  For each block t and each of NB frequency bands (edges E),
#   the (L, R) coefficient pair is rotated by an angle a*pi/KA chosen by the
#   encoder (principal axis of that band), giving (U, V):
#       U =  cos*L + sin*R,   V = -sin*L + cos*R.
#   U and V are quantized with one global uniform step; the encoder rounds
#   rate-distortion optimally (sometimes one step toward zero) and the decoder
#   reconstructs level m at the centroid (m - dl) * step rather than m * step.
#   Rotations and MDCT are orthonormal, so the coefficient-domain error equals
#   the time-domain error.
#
# Representation of a quantized value q
#   m = |q| is mapped to a log-scale "bucket" b:
#       m < 4  -> b = m
#       m >= 4 -> e = floor(log2 m), b = 2e + (second-most-significant bit of m)
#   so m = ((2 + (b & 1)) << (e - 1)) + (e - 1 low bits).
#   b is entropy coded; low bits and the sign (if m > 0) are raw bits.
#
# Entropy coding (rANS: 32-bit state, 16-bit words, probabilities / 2^SB)
#   S = NB + 2N streams, all sharing one word buffer.  For each block t:
#     1. NB angle streams: delta (a[t,j] - a[t-1,j]) mod KA, context NC*9 + j
#     2. N streams for U, context min(nb, NC-1) where
#            nb = 2*b[t-1,k] + b[t-1,k-1] + b[t-1,k+1]   (previous block of U)
#     3. N streams for V, context NC + 8*min(nbV, NC-1) + min(bU[t,k], 7)
#        (previous block of V, and U of the same block and bin)
#   Each of the NC*9 + NB contexts has a static frequency table in the file.
#
# File layout (little-endian)
#   u32 n (frames), f32 step, u32 A (alphabet size), u32 nw (number of words)
#   f32[2][4]    reconstruction offsets per channel and level (1, 2, 3, >=4)
#   u8[NCT]      table lengths, then u8 log-scale codes (NCT = 9*NC + NB)
#   u32[S]       initial rANS states
#   u16[nw]      renormalisation words
#   bytes        raw bit stream (low bits then sign, MSB first), order (t, ch, k)
import struct, wave
import numpy as np
from scipy.fft import dct

N = 512                        # MDCT hop / coefficients per block
SB = 15                        # rANS probability precision
M = 1 << SB
L = 1 << 16                    # rANS state lower bound
NC = 32                        # neighbourhood context classes
KA = 32                        # stereo angle levels over [0, pi)
E = [0, 4, 8, 16, 32, 64, 128, 256, 512]   # stereo band edges
NB = 8
H = N // 2

d = open('compressed', 'rb').read()
n, step, A, nw = struct.unpack('<IfII', d[:16])
dl = np.frombuffer(d, '<f4', 8, 16).reshape(2, 4)   # reconstruction offsets
T = -(-n // N) + 1                          # number of MDCT blocks
NCT = 9 * NC + NB
p = 48
# frequency tables: per context a length byte, then one log-scale byte per
# symbol (0 = unused, else relative frequency 2^((k-255)/16)); rebuilt with
# integer arithmetic so encoder and decoder agree exactly, scaled to sum M
P16 = np.array([1024, 1069, 1117, 1166, 1218, 1272, 1328, 1387,
                1448, 1512, 1579, 1649, 1722, 1798, 1878, 1961])
ln = np.frombuffer(d, np.uint8, NCT, p).tolist()
p += NCT
f = np.zeros((NCT, A), np.int64)
f[:, 0] = M                                 # unused contexts
for i in range(NCT):
    if ln[i]:
        c = np.frombuffer(d, np.uint8, ln[i], p).astype(np.int64)
        p += ln[i]
        g = np.where(c > 0, P16[c & 15] << (c >> 4), 0)
        g = np.maximum(g * M // g.sum(), c > 0)
        g[np.argmax(g)] += M - g.sum()
        f[i] = 0
        f[i, :ln[i]] = g
x = np.frombuffer(d, '<u4', NB + 2 * N, p).astype(np.int64)
p += 4 * (NB + 2 * N)
w = np.frombuffer(d, '<u2', nw, p).astype(np.int64)
p += 2 * nw
bits = np.unpackbits(np.frombuffer(d, np.uint8, offset=p)).astype(np.int64)

cum = np.cumsum(f, 1) - f                   # cumulative frequencies
lut = np.array([np.repeat(np.arange(A), r) for r in f])   # slot -> symbol
k = 0                                       # read position in word buffer


def dec(a, b, ctx):
    # decode one symbol from each of the streams x[a:b] with contexts ctx
    global k
    xs = x[a:b]
    slot = xs & (M - 1)
    s = lut[ctx, slot]
    xs = f[ctx, s] * (xs >> SB) + slot - cum[ctx, s]
    r = np.flatnonzero(xs < L)              # streams needing a new word
    xs[r] = (xs[r] << 16) | w[k:k + len(r)]
    k += len(r)
    x[a:b] = xs
    return s


def nbr(pb):
    # neighbourhood activity of the previous block's buckets
    nb = 2 * pb
    nb[1:] += pb[:-1]
    nb[:-1] += pb[1:]
    return np.minimum(nb, NC - 1)


# --- rANS decoding of angles and buckets -----------------------------------
ang = np.zeros((T, NB), np.int64)
b = np.zeros((T, 2, N), np.int64)
pa = np.zeros(NB, np.int64)
pb = np.zeros((2, N), np.int64)
actx = 9 * NC + np.arange(NB)
for t in range(T):
    pa = ang[t] = (pa + dec(0, NB, actx)) % KA
    u = pb[0] = b[t, 0] = dec(NB, NB + N, nbr(pb[0]))
    pb[1] = b[t, 1] = dec(NB + N, NB + 2 * N, NC + 8 * nbr(pb[1]) + np.minimum(u, 7))

# --- raw bits: magnitude low bits followed by sign -------------------------
b = b.ravel()
nl = np.where(b < 4, 0, (b >> 1) - 1)       # number of low bits
r = nl + (b > 0)                            # raw bits per coefficient
st = np.cumsum(r) - r
bits = np.append(bits, np.zeros(64, np.int64))
v = np.zeros_like(b)
for j in range(r.max()):
    v = np.where(r > j, (v << 1) | bits[st + j], v)
m = np.where(b < 4, b, ((2 + (b & 1)) << nl) + (v >> 1)).reshape(T, 2, N)
# reconstruct level m at (m - dl[ch, min(m,4)-1]) steps (centroid, not midpoint)
mr = np.where(m > 0, m - dl[np.arange(2)[:, None], np.minimum(np.maximum(m, 1), 4) - 1], 0)
C = np.where(v.reshape(T, 2, N) & 1, -mr, mr) * step
del b, nl, r, st, v, m, mr, bits

# --- undo stereo rotation, per block and band ------------------------------
Y = np.empty((T, N, 2))
for j in range(NB):
    th = (ang[:, j] * np.pi / KA)[:, None]
    U, V = C[:, 0, E[j]:E[j + 1]], C[:, 1, E[j]:E[j + 1]]
    Y[:, E[j]:E[j + 1], 0] = np.cos(th) * U - np.sin(th) * V
    Y[:, E[j]:E[j + 1], 1] = np.sin(th) * U + np.cos(th) * V
del C

# --- inverse MDCT: DCT-IV, unfold, window, overlap-add -----------------------
u = dct(Y, 4, norm='ortho', axis=1)         # = (-c_r - d, a - b_r) per block
p1, p2 = u[:, :H], u[:, H:]
win = np.sin(np.pi * (np.arange(2 * N) + 0.5) / (2 * N))[None, :, None]
z = np.concatenate([p2, -p2[:, ::-1], -p1[:, ::-1], -p1], 1) * win
y = np.zeros(((T + 1) * N, 2))
y[:T * N] += z[:, :N].reshape(-1, 2)
y[N:] += z[:, N:].reshape(-1, 2)
y = np.clip(np.round(y[N:N + n] * 32768), -32768, 32767).astype('<i2')

o = wave.open('out.wav', 'wb')
o.setparams((2, 2, 44100, n, 'NONE', 'not compressed'))
o.writeframes(y.tobytes())
o.close()
