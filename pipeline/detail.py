import numpy as np
from PIL import Image
N = 512
rng = np.random.default_rng(7)
fy = np.fft.fftfreq(N)[:, None] * N; fx = np.fft.fftfreq(N)[None, :] * N
fr = np.hypot(fx, fy)

def band(center, width, aniso=1.0, angle=0.0):
    w = rng.standard_normal((N, N))
    ca, sa = np.cos(angle), np.sin(angle)
    u = fx * ca + fy * sa; v = (-fx * sa + fy * ca) * aniso
    r = np.hypot(u, v)
    filt = np.exp(-((r - center) / width) ** 2) + 0.0 * r
    out = np.real(np.fft.ifft2(np.fft.fft2(w) * filt))
    out = (out - out.mean()) / out.std()
    return out

def norm01(a):
    lo, hi = np.percentile(a, [1, 99]); return np.clip((a - lo) / (hi - lo), 0, 1)

# canopy: crowns clustered, with clearings
crowns = band(34, 9) * 0.8 + band(60, 14) * 0.45
clear = band(5, 2.5)
canopy = norm01(np.maximum(crowns, -0.4) + 0.55 * clear)
canopy = canopy ** 1.2
# field / grass mottling
mott = norm01(band(6, 2.5) * 0.9 + band(15, 5) * 0.6 + band(45, 15) * 0.25)
# rock striation / dunes: anisotropic ridges
st = band(20, 5, aniso=4.0, angle=0.6) + 0.5 * band(48, 12, aniso=3.0, angle=0.9)
stri = norm01(1 - np.abs(st) ** 0.8)
img = np.stack([canopy, mott, stri], -1)
Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save('out/detail.png', optimize=True)
print('ok')
