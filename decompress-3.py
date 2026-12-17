# Dummy decoder: reads `compressed`, writes `out.wav`.
#
# File format (little-endian):
#   uint32 n      number of frames in the song
#   uint32 K      number of low-frequency DFT coefficients kept per channel
#   uint32 rate   sample rate (Hz)
#   float64 x 2   quantizer step size for each channel
#   int16 x (K*2*2)  quantized (real, imag) parts, ordered [bin][channel][re/im]
#
# The decoder rebuilds each channel's DFT (zeros above bin K), inverts it, and
# writes a 16-bit stereo .wav file with the original number of frames.
import struct, wave
import numpy as np

data = open('compressed', 'rb').read()
n, K, rate = struct.unpack('<III', data[:12])
scale = np.frombuffer(data, '<f8', 2, 12)
q = np.frombuffer(data, '<i2', K * 4, 28).reshape(K, 2, 2)

X = np.zeros((n // 2 + 1, 2), complex)
X[:K] = (q[:, :, 0] + 1j * q[:, :, 1]) * scale       # dequantize
y = np.fft.irfft(X, n=n, axis=0)                      # back to the time domain
y = np.clip(np.round(y * 32768), -32768, 32767).astype('<i2')

out = wave.open('out.wav', 'wb')
out.setparams((2, 2, rate, n, 'NONE', 'not compressed'))
out.writeframes(y.tobytes())                          # frames interleave L, R
out.close()
