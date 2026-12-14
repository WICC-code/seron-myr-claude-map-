import numpy as np, cv2
from PIL import Image
N = 1024; rng = np.random.default_rng(3)
# poisson-ish crowns with wrap
pts = []
grid = {}
cell = 8
for _ in range(120000):
    x, y = rng.uniform(0, N, 2); r = rng.uniform(5.5, 10.5)
    gx, gy = int(x // cell), int(y // cell); ok = True
    for ix in range(gx - 3, gx + 4):
        for iy in range(gy - 3, gy + 4):
            for (qx, qy, qr) in grid.get((ix % (N // cell), iy % (N // cell)), ()):
                dx = (x - qx + N / 2) % N - N / 2; dy = (y - qy + N / 2) % N - N / 2
                if dx * dx + dy * dy < (0.56 * (r + qr)) ** 2: ok = False; break
            if not ok: break
        if not ok: break
    if ok:
        pts.append((x, y, r)); grid.setdefault((gx % (N // cell), gy % (N // cell)), []).append((x, y, r))
print(len(pts), 'crowns')
S = 2  # supersample
lum = np.full((N * S, N * S), 0.16, np.float32)   # forest floor in shadow
cov = np.zeros((N * S, N * S), np.float32)
var = np.zeros((N * S, N * S), np.float32)
sh = np.zeros((N * S, N * S), np.float32)
order = sorted(pts, key=lambda p: p[1])  # draw back to front
for (x, y, r) in order:
    for ox in (-N, 0, N):
        for oy in (-N, 0, N):
            cx, cy = (x + ox) * S, (y + oy) * S
            if cx < -40 or cy < -40 or cx > N * S + 40 or cy > N * S + 40: continue
            cv2.circle(sh, (int(cx + 3.5 * S), int(cy + 4 * S)), int(r * S), 1.0, -1, cv2.LINE_AA)
lum *= (1 - 0.5 * np.clip(sh, 0, 1))
yy, xx = np.mgrid[-24:25, -24:25].astype(np.float32)
for (x, y, r) in order:
    v = rng.uniform(0, 1)
    rr = r * S
    d = np.sqrt(xx ** 2 + yy ** 2) / rr
    m = np.clip((1 - d) * rr * 0.8, 0, 1)                          # anti-aliased disc
    nz = 0.92 + 0.16 * rng.standard_normal(d.shape).astype(np.float32) * (d < 1)
    shade = np.clip(0.55 + 0.55 * (-(xx + yy) / (1.41 * rr)) * 0.8 + 0.25 * (1 - d), 0.25, 1.15) * nz
    for ox in (-N, 0, N):
        for oy in (-N, 0, N):
            cx, cy = int((x + ox) * S), int((y + oy) * S)
            x0, y0 = cx - 24, cy - 24
            if x0 + 49 <= 0 or y0 + 49 <= 0 or x0 >= N * S or y0 >= N * S: continue
            sx0, sy0 = max(0, -x0), max(0, -y0); sx1, sy1 = min(49, N * S - x0), min(49, N * S - y0)
            sl = (slice(y0 + sy0, y0 + sy1), slice(x0 + sx0, x0 + sx1)); ms = m[sy0:sy1, sx0:sx1]
            lum[sl] = lum[sl] * (1 - ms) + shade[sy0:sy1, sx0:sx1] * ms
            cov[sl] = np.maximum(cov[sl], ms)
            var[sl] = var[sl] * (1 - ms) + v * ms
img = np.stack([np.clip(lum / 1.15, 0, 1), cov, var], -1)
img = cv2.resize(img, (N, N), interpolation=cv2.INTER_AREA)
Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save('out/canopy.png', optimize=True)
Image.fromarray((img[:256, :256] * 255).astype(np.uint8)).resize((512, 512), Image.NEAREST).save('out/canopy_zoom.png')
