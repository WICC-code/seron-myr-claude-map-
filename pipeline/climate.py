"""Climate for the world: zonal circulation, moisture carried by the prevailing winds and
wrung out by mountains, temperature from latitude, height and continentality; basins become
salt pans or lakes. Output: out/clim.npz (equirectangular)."""
import os
os.environ['CLIMATE'] = '0'
import numpy as np, cv2, heapq
from scipy import ndimage as ndi
import gen
from noise import fbm

W, H = 1024, 512
jj, ii = np.meshgrid(np.arange(W), np.arange(H))
lon = ((jj + 0.5) / W * 2 * np.pi - np.pi).astype(np.float32)
lat = (np.pi / 2 - (ii + 0.5) / H * np.pi).astype(np.float32)
p = (np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon))
p = tuple(a.astype(np.float32) for a in p)
mx, my = gen.map_from_p(p)
hh, FF = [], []
for r0 in range(0, H, 64):
    sl = slice(r0, r0 + 64)
    o = gen.compute(tuple(a[sl] for a in p), lat[sl], mx[sl], my[sl])
    hh.append(o['h']); FF.append(o['F'])
h = np.concatenate(hh); F = np.concatenate(FF)
land = F > 0
latd = np.degrees(lat); alat = np.abs(latd)
dx_km = 2 * np.pi * gen.R * np.cos(lat) / W
print('terrain sampled', land.mean())

# ---- prevailing winds: trades (from the east), westerlies, polar easterlies
def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
u = -1.0 + 2.0 * smooth(26, 34, alat) - 2.0 * smooth(57, 65, alat)        # +1 blows eastward
# ---- background rainfall from the circulation (mm/yr)
P0 = (2600 * np.exp(-(alat / 9.0) ** 2) + 300 + 1100 * np.exp(-((alat - 50) / 11.0) ** 2) - 220 * np.exp(-((alat - 26) / 7.0) ** 2))
P0 = np.clip(P0, 120, None)

# ---- carry moisture downwind along each latitude, wrung out by rising ground
he = np.where(land, np.maximum(h, 0), 0).astype(np.float64)
m = np.zeros((H, W)); oro = np.zeros((H, W))
for y in range(H):
    step = int(np.sign(u[y, 0])) or -1
    xs = np.arange(W) if step > 0 else np.arange(W)[::-1]
    mm = 1.0; prev = 0.0
    dk = dx_km[y, 0]
    for lap in range(2):
        for x in xs:
            if not land[y, x]:
                mm = mm + (1 - mm) * min(1.0, dk / 400.0); prev = 0.0
            else:
                rise = he[y, x] - prev
                loss = 1 - np.exp(-dk / 1800.0)
                lift = max(rise, 0) * 0.9
                o = mm * min(0.85, lift)
                oro[y, x] = o if lap else oro[y, x]
                mm = max(0.04, mm * (1 - loss) - o)
                prev = he[y, x]
            if lap: m[y, x] = mm
# blur across latitudes a little (winds are not perfectly zonal)
m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.0)
oro = cv2.GaussianBlur(oro.astype(np.float32), (0, 0), 1.2)
# coastal sea-breeze moisture and continentality
dsea = cv2.distanceTransform(land.astype(np.uint8), cv2.DIST_L2, 5) * dx_km.mean(1, keepdims=True)
coast_m = np.exp(-dsea / 300.0)
P = P0 * (0.18 + 0.82 * np.clip(m + 0.25 * coast_m, 0, 1.2)) + 2600 * oro
# onshore trade winds keep subtropical east coasts wet (the wet side of the subtropical highs)
P += 1500 * np.exp(-((alat - 24) / 11.0) ** 2) * np.clip(m, 0, 1) ** 2.2 * (u < 0)
# cold currents: subtropical west coasts are fog deserts
west_coast = np.zeros_like(P)
for y in range(H):
    if 12 < alat[y, 0] < 34:
        rowl = land[y]
        ocean_w = np.roll(~rowl, 6)                              # sea just to the west
        west_coast[y] = (rowl & ocean_w).astype(np.float32)
west_coast = cv2.GaussianBlur(cv2.dilate(west_coast, np.ones((3, 9), np.uint8)), (0, 0), 3)
P *= (1 - 0.6 * np.clip(west_coast * 2, 0, 1))
P *= np.exp(0.18 * fbm(p, 4, 4, offset=1601.0))
# ---- temperature (deg C)
Tc = 29 - 0.0072 * latd ** 2 - 6.0 * np.maximum(h, 0) * land
Tc -= 6.0 * smooth(400, 2200, dsea) * smooth(35, 55, alat) * land                  # cold continental interiors
Tc += 2.0 * fbm(p, 3, 3, offset=1611.0)
# ---- basins: salt pans where it is dry, lakes where it is wet
INF = 1e9
filled = np.where(~land, h, INF).astype(np.float64)
done = ~land
pq = [(h[y, x], y, x) for y, x in zip(*np.nonzero(~land & ndi.binary_dilation(land)))]
heapq.heapify(pq)
hl = h.tolist(); fl = filled.tolist(); dl = done.tolist()
while pq:
    z, y, x = heapq.heappop(pq)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        yy, xx = y + dy, (x + dx) % W
        if 0 <= yy < H and not dl[yy][xx]:
            dl[yy][xx] = True; nz = max(hl[yy][xx], z + 1e-4); fl[yy][xx] = nz
            heapq.heappush(pq, (nz, yy, xx))
depth = np.array(fl) - h
basin = (depth > 0.02) & land
salt = basin & (P < 380) & (Tc > 2)
lakes = basin & (P >= 650) & (Tc > -4)
salt = cv2.GaussianBlur(salt.astype(np.float32), (0, 0), 0.8)
lakes = cv2.GaussianBlur(lakes.astype(np.float32), (0, 0), 0.7)
np.savez_compressed('out/clim.npz', Tc=Tc.astype(np.float32), P=np.log10(np.clip(P, 30, 9000)).astype(np.float32),
                    salt=salt, lakes=lakes, land=land.astype(np.float32))
print('climate ok  P range', int(P[land].min()), int(P[land].max()), ' T range', round(float(Tc[land].min()), 1), round(float(Tc[land].max()), 1))
