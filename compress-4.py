#!/usr/bin/env python3
# Dummy encoder: DFT of the whole song, keep the lowest frequencies,
# 16-bit uniform quantizer.
#
# Usage: python3 compress.py [input.wav]     (writes the file `compressed`)
#
# For each channel (left and right), take the real DFT of the entire
# recording and keep only the K lowest-frequency coefficients (everything
# above FC Hz is discarded).  The real and imaginary parts are quantized with
# a 16-bit uniform quantizer whose range is set by the largest kept value in
# that channel.  No entropy coding is performed.

import struct, sys, wave
import numpy as np

FC = 1000         # cutoff frequency in Hz
BITS = 16         # quantizer resolution

f = wave.open(sys.argv[1] if len(sys.argv) > 1 else 'sun.wav', 'rb')
nch, width, rate, n = f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes()
x = np.frombuffer(f.readframes(n), '<i2').reshape(n, nch) / 32768.0
f.close()

K = int(FC * n / rate)                        # number of DFT coefficients kept
X = np.fft.rfft(x, axis=0)[:K]                # shape (K, nch), complex
parts = np.stack([X.real, X.imag], axis=2)    # shape (K, nch, 2)

# uniform quantizer per channel: integers in [-(2^(BITS-1)-1), 2^(BITS-1)-1]
qmax = 2 ** (BITS - 1) - 1
scale = np.abs(parts).max(axis=(0, 2)) / qmax          # step size per channel
q = np.round(parts / scale[None, :, None]).astype('<i2')

with open('compressed', 'wb') as out:
    out.write(struct.pack('<III', n, K, rate))         # frames, kept bins, sample rate
    out.write(scale.astype('<f8').tobytes())           # one step size per channel
    out.write(q.tobytes())                             # K x nch x (re, im) int16
