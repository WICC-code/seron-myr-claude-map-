"""Plate tectonics for the unknown continents: plates on a sphere, boundary types from
relative motion, and the landforms they raise. Output: equirectangular fields in out/tect.npz"""
import numpy as np, cv2
from noise import fbm

W, H = 2048, 1024
rng = np.random.default_rng(2024)
NP = 15
# plate seeds and rotation poles
seeds = rng.normal(size=(NP, 3)); seeds /= np.linalg.norm(seeds, axis=1, keepdims=True)
omega = rng.normal(size=(NP, 3)); omega /= np.linalg.norm(omega, axis=1, keepdims=True)
omega *= rng.uniform(0.5, 1.5, (NP, 1))

jj, ii = np.meshgrid(np.arange(W), np.arange(H))
lon = (jj + 0.5) / W * 2 * np.pi - np.pi
lat = np.pi / 2 - (ii + 0.5) / H * np.pi
P = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1).astype(np.float32)
p = (P[..., 0], P[..., 1], P[..., 2])
# warped distance so boundaries wander
wx = fbm(p, 2.2, 4, offset=1301.0) * 0.16; wy = fbm(p, 2.2, 4, offset=1311.0) * 0.16; wz = fbm(p, 2.2, 4, offset=1321.0) * 0.16
Pw = P + np.stack([wx, wy, wz], -1); Pw /= np.linalg.norm(Pw, axis=-1, keepdims=True)
ang = np.arccos(np.clip(Pw @ seeds.T, -1, 1))              # H, W, NP
order = np.argsort(ang, axis=-1)
a, b = order[..., 0], order[..., 1]
da = np.take_along_axis(ang, a[..., None], -1)[..., 0]; db = np.take_along_axis(ang, b[..., None], -1)[..., 0]
bdist = (db - da) / 2                                          # radians to the boundary
# relative motion across the boundary
va = np.cross(omega[a], P); vb = np.cross(omega[b], P)
n = seeds[b] - seeds[a]
n = n - (n * P).sum(-1, keepdims=True) * P; n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
conv = ((va - vb) * n).sum(-1)                                 # >0 converging, <0 diverging
shear = np.linalg.norm((va - vb) - conv[..., None] * n, axis=-1)
np.savez_compressed('out/tect_raw.npz', plate=a.astype(np.int8), bdist=bdist.astype(np.float32), conv=conv.astype(np.float32),
                    shear=shear.astype(np.float32), nx=n[..., 0].astype(np.float32), ny=n[..., 1].astype(np.float32), nz=n[..., 2].astype(np.float32))
print('plates ok', float(conv.min()), float(conv.max()))

# ---------------- landforms from the plates ----------------
Fg = cv2.resize(np.load('out/global_F.npy'), (W, H), interpolation=cv2.INTER_LINEAR)
landg = Fg > 0
cp = np.clip(conv, 0, None); cn = np.clip(-conv, 0, None)
rkm = 3800.0
bkm = bdist * rkm
jag = fbm(p, 9, 4, offset=1401.0)
# collision and subduction ranges: high, ridged; wider foothills
oro = cp ** 0.8 * (np.exp(-((bkm - 60 * jag) / 210.0) ** 2) * 3.0 + np.exp(-((bkm - 180 - 60 * jag) / 110.0) ** 2) * 1.3)
foot = cp ** 0.7 * np.exp(-(bkm / 420.0) ** 2) * 0.55
# rift valleys on land, mid-ocean ridges at sea
rift = np.clip(cn * 1.4, 0, 1) * np.exp(-(bkm / 55.0) ** 2)
rift_sh = np.clip(cn * 1.4, 0, 1) * np.exp(-((bkm - 75) / 45.0) ** 2) * 0.9      # raised rift shoulders
ridge = cn * np.exp(-(bkm / 260.0) ** 2) * 1.6
# volcanic island arcs where ocean meets ocean, offset to the over-riding side
dist_land = cv2.distanceTransform((~landg).astype(np.uint8), cv2.DIST_L2, 5) * (2 * np.pi * rkm / W)
arc_zone = (cp > 0.35) & (dist_land > 250)
spots = np.zeros((H, W), np.float32)
vol = np.zeros((H, W), np.float32)
r2 = np.random.default_rng(7)
ys, xs = np.nonzero(arc_zone & (np.abs(bkm - 90) < 25))
pick = r2.permutation(len(xs))[:600]
chosen = []
for k in pick:
    x, y = xs[k], ys[k]
    if all((x - a_) ** 2 + (y - b_) ** 2 > 7 ** 2 for a_, b_ in chosen):
        chosen.append((x, y))
for x, y in chosen:
    rr = r2.uniform(1.6, 3.6) / max(np.cos(lat[y, x]), 0.25)
    cv2.ellipse(spots, (int(x), int(y)), (int(rr * 2), int(rr * 2 * np.cos(lat[y, x]) + 1)), 0, 0, 360, 1.0, -1)
spots = cv2.GaussianBlur(spots, (0, 0), 1.6)
arcF = spots * 520.0                                    # pushes the land field above sea level
# stratovolcanoes along continental arcs (and on the arc islands)
cont_arc = (cp > 0.45) & landg & (np.abs(bkm - 60) < 30)
ys, xs = np.nonzero(cont_arc)
vpts = []
for k in r2.permutation(len(xs))[:3000]:
    x, y = xs[k], ys[k]
    if all((x - a_) ** 2 + (y - b_) ** 2 > 16 ** 2 for a_, b_ in vpts): vpts.append((x, y))
vpts = vpts[:22] + chosen[::5][:18]
yy, xx = np.mgrid[-14:15, -14:15].astype(np.float32)
for x, y in vpts:
    sx = max(np.cos(lat[y, x]), 0.25)
    d = np.hypot(xx * sx, yy) / r2.uniform(3.0, 5.0)
    cone = np.clip(1 - d, 0, 1) ** 1.6 * r2.uniform(1.8, 3.2)
    crater = np.exp(-(d / 0.12) ** 2) * 0.45
    y0, x0 = y - 14, x - 14
    if y0 < 0 or y0 + 29 > H: continue
    xi = (np.arange(x0, x0 + 29) % W)
    vol[y0:y0 + 29][:, xi] = np.maximum(vol[y0:y0 + 29][:, xi], cone - crater)
np.savez_compressed('out/tect.npz', oro=oro.astype(np.float32), foot=foot.astype(np.float32), rift=rift.astype(np.float32),
                    rift_sh=rift_sh.astype(np.float32), ridge=ridge.astype(np.float32), arcF=arcF.astype(np.float32), vol=vol.astype(np.float32))
print('landforms ok; arc islands', len(chosen), 'volcanoes', len(vpts))
