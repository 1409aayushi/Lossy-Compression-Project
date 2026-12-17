# Lossy audio decoder: MDCT + adaptive stereo rotation + uniform quantizer
# + context-modelled rANS.   Reads `compressed`, writes `out.wav`.
#
# Signal model
#   Each channel is analysed with an MDCT (sine window, hop N, window 2N),
#   an orthonormal lapped transform: block t has N coefficients per channel.
#   For each block and each of NB frequency bands (edges E) the (L, R)
#   coefficient pair is rotated by an angle a*pi/KA chosen by the encoder
#   (rate-distortion optimal path over time, near the principal axis):
#       U =  cos*L + sin*R,   V = -sin*L + cos*R.
#   U and V are quantized with one global uniform step; the encoder rounds
#   rate-distortion optimally (sometimes one step toward zero) and the decoder
#   reconstructs level m at the centroid (m - dl) * step rather than m * step.
#   Rotations and MDCT are orthonormal, so coefficient error = audio error.
#
# Representation of a quantized value q
#   m = |q| is mapped to a log-scale "bucket" b:
#       m < 4  -> b = m
#       m >= 4 -> e = floor(log2 m), b = 2e + (second-most-significant bit of m)
#   so m = ((2 + (b & 1)) << (e - 1)) + (e - 1 low bits).
#   b is entropy coded; low bits and the sign (if m > 0) are raw bits.
#
# Entropy coding (rANS: 32-bit state, 16-bit words, probabilities / 2^SB)
#   The blocks (padded to Tp = S*TS) are split into S time segments of TS
#   consecutive blocks; segment i is rANS stream i.  All S streams are decoded
#   in lockstep, sharing one word buffer.  For each block j of a segment:
#     1. NB angle deltas (a[j] - a[j-1]) mod KA, context 9*NU + band
#     2. U bins k = 0..N-1 in order, then 3. V bins k = 0..N-1, with context
#          base = CP[2p[k] + p[k-1] + p[k+1]] + CC[2c[k-1] + c[k-2]]
#        p = buckets of the previous block (zero at a segment start),
#        c = buckets already decoded in this block (lower bins);
#        CP/CC map activity to KP/KC log-spaced classes.
#        U uses context base; V uses NU + 8*base + min(bU[k], 7).
#   Each of the NCT = 9*NU + NB contexts has a static frequency table.
#
# File layout (little-endian)
#   u32 n (frames), f32 step, u32 A (alphabet size), u32 nw (number of words)
#   f32[2][4]    reconstruction offsets per channel and level (1, 2, 3, >=4)
#   u8[NCT]      table lengths, then u8 log-scale codes per table
#   u32[S]       initial rANS states
#   u16[nw]      renormalisation words
#   bytes        raw bit stream (low bits then sign, MSB first), block order
import struct, wave
import numpy as np
from scipy.fft import dct

N = 512                        # MDCT hop / coefficients per block
SB = 15                        # rANS probability precision
M = 1 << SB
L = 1 << 16                    # rANS state lower bound
KA = 64                        # stereo angle levels over [0, pi)
S = 128                        # number of rANS streams (time segments)
E = [0, 4, 8, 16, 32, 64, 128, 256, 512]   # stereo band edges
NB = 8
KP, KC = 24, 10                # previous-block / current-block activity classes
NU = KP * KC
NCT = 9 * NU + NB
H = N // 2

d = open('compressed', 'rb').read()
n, step, A, nw = struct.unpack('<IfII', d[:16])
dl = np.frombuffer(d, '<f4', 8, 16).reshape(2, 4)   # reconstruction offsets
T = -(-n // N) + 1                          # number of MDCT blocks
TS = -(-T // S)                             # blocks per segment
Tp = TS * S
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
x = np.frombuffer(d, '<u4', S, p).astype(np.int64)
p += 4 * S
w = np.frombuffer(d, '<u2', nw, p).astype(np.int64)
p += 2 * nw
bits = np.unpackbits(np.frombuffer(d, np.uint8, offset=p)).astype(np.int64)

cum = np.cumsum(f, 1) - f                   # cumulative frequencies
lut = np.array([np.repeat(np.arange(A, dtype=np.uint8), r) for r in f])  # slot -> symbol
CLS = np.round(2 * np.log2(1 + np.arange(256))).astype(np.int64)
CP = np.minimum(CLS, KP - 1) * KC           # previous-block class, pre-scaled
CC = np.minimum(CLS, KC - 1)                # current-block class
k = 0                                       # read position in word buffer


def dec(ctx):
    # decode one symbol from each of the S streams, contexts ctx
    global x, k
    slot = x & (M - 1)
    s = lut[ctx, slot]
    x = f[ctx, s] * (x >> SB) + slot - cum[ctx, s]
    r = np.flatnonzero(x < L)               # streams needing a new word
    if len(r):
        x[r] = (x[r] << 16) | w[k:k + len(r)]
        k += len(r)
    return s


# --- rANS decoding of angles and buckets -----------------------------------
B = np.zeros((TS, 2, N + 3, S), np.int64)   # buckets; bin k stored at k + 2
G = np.zeros((TS, NB, S), np.int64)         # angle indices
Z = np.zeros((N + 3, S), np.int64)
for j in range(TS):
    for i in range(NB):
        G[j, i] = ((G[j - 1, i] if j else 0) + dec(9 * NU + i)) % KA
    for c in (0, 1):
        cu = B[j, c]
        pv = B[j - 1, c] if j else Z
        bs = CP[2 * pv[2:N + 2] + pv[1:N + 1] + pv[3:N + 3]]   # previous-block part
        g = 1
        if c:                                # V: scale and add U of same bin
            bs = NU + 8 * bs + np.minimum(B[j, 0, 2:N + 2], 7)
            g = 8
        for q in range(N):
            cu[q + 2] = dec(bs[q] + g * CC[2 * cu[q + 1] + cu[q]])

b = B[:, :, 2:N + 2].transpose(3, 0, 1, 2).ravel()      # block order (t, ch, k)
ang = G.transpose(2, 0, 1).reshape(Tp, NB)
del B

# --- raw bits: magnitude low bits followed by sign -------------------------
nl = np.where(b < 4, 0, (b >> 1) - 1)       # number of low bits
r = nl + (b > 0)                            # raw bits per coefficient
st = np.cumsum(r) - r
bits = np.append(bits, np.zeros(64, np.int64))
v = np.zeros_like(b)
for j in range(r.max()):
    v = np.where(r > j, (v << 1) | bits[st + j], v)
m = np.where(b < 4, b, ((2 + (b & 1)) << nl) + (v >> 1)).reshape(Tp, 2, N)
# reconstruct level m at (m - dl[ch, min(m,4)-1]) steps (centroid, not midpoint)
mr = np.where(m > 0, m - dl[np.arange(2)[:, None], np.minimum(np.maximum(m, 1), 4) - 1], 0)
C = np.where(v.reshape(Tp, 2, N) & 1, -mr, mr) * step
del b, nl, r, st, v, m, mr, bits

# --- undo stereo rotation, per block and band ------------------------------
Y = np.empty((Tp, N, 2))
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
y = np.zeros(((Tp + 1) * N, 2))
y[:Tp * N] += z[:, :N].reshape(-1, 2)
y[N:] += z[:, N:].reshape(-1, 2)
y = np.clip(np.round(y[N:N + n] * 32768), -32768, 32767).astype('<i2')

o = wave.open('out.wav', 'wb')
o.setparams((2, 2, 44100, n, 'NONE', 'not compressed'))
o.writeframes(y.tobytes())
o.close()
