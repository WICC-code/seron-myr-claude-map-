import numpy as np

_rng = np.random.default_rng(1337)
_perm = _rng.permutation(256)
P = np.concatenate([_perm, _perm]).astype(np.int32)
G = np.array([[1,1,0],[-1,1,0],[1,-1,0],[-1,-1,0],[1,0,1],[-1,0,1],[1,0,-1],[-1,0,-1],
              [0,1,1],[0,-1,1],[0,1,-1],[0,-1,-1],[1,1,0],[0,-1,1],[-1,1,0],[0,-1,-1]], np.float32)
GX, GY, GZ = G[:, 0], G[:, 1], G[:, 2]


def _fade(t):
    return t * t * t * (t * (t * 6 - 15) + 10)


def perlin(x, y, z):
    xf = np.floor(x); yf = np.floor(y); zf = np.floor(z)
    xi = xf.astype(np.int32) & 255; yi = yf.astype(np.int32) & 255; zi = zf.astype(np.int32) & 255
    x = (x - xf).astype(np.float32); y = (y - yf).astype(np.float32); z = (z - zf).astype(np.float32)
    u = _fade(x); v = _fade(y); w = _fade(z)
    A = P[xi] + yi; AA = P[A] + zi; AB = P[A + 1] + zi
    B = P[xi + 1] + yi; BA = P[B] + zi; BB = P[B + 1] + zi

    def g(h, dx, dy, dz):
        h = P[h] & 15
        return GX[h] * dx + GY[h] * dy + GZ[h] * dz
    x1 = x - 1; y1 = y - 1; z1 = z - 1
    l1 = g(AA, x, y, z) + u * (g(BA, x1, y, z) - g(AA, x, y, z))
    l2 = g(AB, x, y1, z) + u * (g(BB, x1, y1, z) - g(AB, x, y1, z))
    l3 = g(AA + 1, x, y, z1) + u * (g(BA + 1, x1, y, z1) - g(AA + 1, x, y, z1))
    l4 = g(AB + 1, x, y1, z1) + u * (g(BB + 1, x1, y1, z1) - g(AB + 1, x, y1, z1))
    m1 = l1 + v * (l2 - l1); m2 = l3 + v * (l4 - l3)
    return (m1 + w * (m2 - m1)).astype(np.float32)


def fbm(p, freq, octaves=5, lac=2.03, gain=0.5, offset=0.0):
    x, y, z = p
    tot = np.zeros(x.shape, np.float32); amp = 1.0; norm = 0
    f = freq
    for i in range(octaves):
        o = offset + i * 17.31
        tot += amp * perlin(x * f + o, y * f + o * 0.7, z * f - o * 1.3)
        norm += amp; amp *= gain; f *= lac
    return tot / norm


def ridged(p, freq, octaves=5, lac=2.1, gain=0.5, offset=0.0):
    x, y, z = p
    tot = np.zeros(x.shape, np.float32); amp = 1.0; norm = 0; f = freq
    prev = np.ones(x.shape, np.float32)
    for i in range(octaves):
        o = offset + i * 9.17
        n = 1 - np.abs(perlin(x * f + o, y * f - o, z * f + o * 0.5) * 1.4)
        n = np.clip(n, 0, 1) ** 2
        tot += amp * n * prev
        prev = np.clip(n * 1.2, 0, 1)
        norm += amp; amp *= gain; f *= lac
    return tot / norm
