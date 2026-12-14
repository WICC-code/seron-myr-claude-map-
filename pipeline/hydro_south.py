"""River simulation for the southern continent (Sarnath, Warum, Subu, the wastes)."""
import os
os.environ['SOUTH_RIVERS'] = 'none'
import numpy as np, cv2, heapq, json
from scipy import ndimage as ndi
from PIL import Image
import gen, south as SOUTH

x0, y0, x1, y1 = gen.SRECT
S = 2
Wg, Hg = int((x1 - x0) / S), int((y1 - y0) / S)
jj, ii = np.meshgrid(np.arange(Wg), np.arange(Hg))
mx = (x0 + (jj + .5) * S).astype(np.float32); my = (y0 + (ii + .5) * S).astype(np.float32)
v = gen.p_from_map(mx, my); p = tuple(v[..., k].astype(np.float32) for k in range(3)); lat = np.arcsin(np.clip(p[1], -1, 1))
res = {}
for r0 in range(0, Hg, 160):
    sl = slice(r0, min(Hg, r0 + 160))
    out = gen.compute(tuple(a[sl] for a in p), lat[sl], mx[sl], my[sl])
    for k in ('h', 'F'): res.setdefault(k, []).append(out[k])
h = np.concatenate(res['h']).astype(np.float64); F = np.concatenate(res['F'])
land = F > 0
lab, n = ndi.label(land)
cont = lab == lab[int((2300 - y0) / S), int((400 - x0) / S)]
sea = ~cont
rng = np.random.default_rng(14)
def gnoise(sig, amp):
    r = cv2.GaussianBlur(rng.standard_normal((Hg, Wg)).astype(np.float32), (0, 0), sig); return r / (r.std() + 1e-9) * amp
dcoast = cv2.distanceTransform(cont.astype(np.uint8), cv2.DIST_L2, 5) * S * gen.KMPX
# a gentle fall toward the nearest coast, broken up by rolling relief, so basins drain organically
h = h + 0.00045 * dcoast + gnoise(28, 0.15) + gnoise(9, 0.06) + gnoise(4, 0.025)
SL = SOUTH.build()
def csamp(name):
    return cv2.remap(SL[name], (mx - SOUTH.SX0) / SOUTH.SS, (my - SOUTH.SY0) / SOUTH.SS, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
jun, des, was, fer, mt = csamp('jungle'), csamp('desert'), csamp('waste'), csamp('fertile'), csamp('mtn')

# priority flood
INF = 1e9
dn = sea.copy()
filled = np.where(sea, h, INF)
pq = [(h[y, x], y, x) for y, x in zip(*np.nonzero(sea & ndi.binary_dilation(cont)))]
heapq.heapify(pq)
N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
cost = np.exp(gnoise(7, 1.1)) * 1e-4
cl_ = cost.tolist()
hl = h.tolist(); fl = filled.tolist(); dl = dn.tolist()
while pq:
    z, y, x = heapq.heappop(pq)
    for dy, dx in N8:
        yy, xx = y + dy, x + dx
        if 0 <= yy < Hg and 0 <= xx < Wg and not dl[yy][xx]:
            dl[yy][xx] = True; nz = max(hl[yy][xx], z + cl_[yy][xx] * (1.4142 if dy and dx else 1.0)); fl[yy][xx] = nz
            heapq.heappush(pq, (nz, yy, xx))
filled = np.array(fl); depth = filled - h

# lakes: a few natural basins
basin = (depth > 0.03 + 0.0) & cont & (filled - h > 0.03)
lb, nb = ndi.label(basin)
areas = ndi.sum(np.ones_like(h), lb, range(1, nb + 1)); vols = ndi.sum(depth, lb, range(1, nb + 1))
cities = [(100, 1770), (385, 1712)]
pick = []
for i in np.argsort(-vols):
    if areas[i] < 40 or areas[i] > 1800: continue
    cy, cx = ndi.center_of_mass(lb == i + 1)
    if any(np.hypot(x0 + cx * S - a, y0 + cy * S - b) < 90 for a, b in cities): continue
    if des[int(cy), int(cx)] > 0.4: continue
    if any(np.hypot(cx - a, cy - b) < 70 for a, b in [ndi.center_of_mass(lb == q) for q in pick]): continue
    pick.append(i + 1)
    if len(pick) >= 3: break
lakes = np.isin(lb, pick) & (depth > 0.015)
print('south lakes', len(pick))

# routing
pad = np.pad(filled, 1, constant_values=INF)
best = np.zeros((Hg, Wg)); rec = np.full((Hg, Wg), -1, np.int64); idx = np.arange(Hg * Wg).reshape(Hg, Wg)
for dy, dx in N8:
    nbh = pad[1 + dy:1 + dy + Hg, 1 + dx:1 + dx + Wg]
    drop = (filled - nbh) / (1.4142 if dy and dx else 1.0)
    b = drop > best; best = np.where(b, drop, best); rec = np.where(b, np.clip(idx + dy * Wg + dx, 0, Hg * Wg - 1), rec)
rec[sea] = -1
rain = (0.9 + 0.9 * jun + 0.3 * fer) * (1 - 0.9 * np.clip(des * 1.3, 0, 1)) * (1 - 0.55 * was) * (1 + 0.5 * np.clip(mt, 0, 2))
rain[sea] = 0
acc = rain.ravel().copy(); recf = rec.ravel()
for i in np.argsort(-filled, axis=None):
    r = recf[i]
    if r >= 0: acc[r] += acc[i]
acc = acc.reshape(Hg, Wg)
T = float(os.environ.get('RIVER_T', '2600'))
isr = (acc > T) & cont
src = np.nonzero(isr.ravel())[0]
has_up = np.zeros(Hg * Wg, bool); u = recf[src]; has_up[u[u >= 0]] = True
sources = [i for i in src if not has_up[i]]
seaf = sea.ravel(); visited = np.zeros(Hg * Wg, bool); paths = []
accf = acc.ravel()
for s0 in sorted(sources, key=lambda i: -accf[i]):
    path = [s0]; i = s0
    while True:
        r = recf[i]
        if r < 0: break
        path.append(r)
        if visited[r] or seaf[r]: break
        visited[r] = True; i = r
    visited[s0] = True
    if len(path) >= 4: paths.append(path)
print('south rivers', len(paths))


def chaikin(P, it=3):
    P = np.asarray(P, float)
    for _ in range(it):
        Q = [P[0]]
        for a, b in zip(P[:-1], P[1:]): Q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        Q.append(P[-1]); P = np.array(Q)
    return P


CW, CH = SOUTH.CW, SOUTH.CH
U = 4
up = np.zeros((CH * U, CW * U), np.uint8); wmap = np.zeros((CH, CW), np.float32)
for path in paths:
    xy = np.array([(x0 + (i % Wg + .5) * S, y0 + (i // Wg + .5) * S) for i in path])
    if np.all(xy[:, 1] < 1406) and np.all((xy[:, 0] > 0) & (xy[:, 0] < 2576)): continue   # main map already has these
    a = np.array([accf[i] for i in path])
    P = chaikin(xy, 3)
    A = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(a)), a)
    wv = np.clip(0.35 + 0.55 * np.log2(A / T), 0.35, 2.4)
    for k in range(len(P) - 1):
        c0 = ((P[k] - (SOUTH.SX0, SOUTH.SY0)) / SOUTH.SS); c1 = ((P[k + 1] - (SOUTH.SX0, SOUTH.SY0)) / SOUTH.SS)
        cv2.line(up, tuple((c0 * U).astype(int)), tuple((c1 * U).astype(int)), 255, max(1, int((0.5 + 0.6 * wv[k]) * U * 0.5)), cv2.LINE_AA)
        cx, cy = int(c0[0]), int(c0[1])
        if 0 <= cx < CW and 0 <= cy < CH: wmap[cy, cx] = max(wmap[cy, cx], wv[k] / 2.4)
rv = cv2.resize(up, (CW, CH), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
# lakes to canvas
lk = np.zeros((CH, CW), np.float32)
ys, xs = np.nonzero(lakes)
for y, x in zip(ys, xs):
    cx, cy = int((x0 + (x + .5) * S - SOUTH.SX0) / SOUTH.SS), int((y0 + (y + .5) * S - SOUTH.SY0) / SOUTH.SS)
    if 0 <= cx < CW and 0 <= cy < CH: lk[cy, cx] = 1
lk = cv2.GaussianBlur(lk, (0, 0), 0.8); lk = (lk > 0.3).astype(np.float32)
rv = rv * (1 - lk)
np.save('src/south_river.npy', np.clip(rv * 1.6, 0, 1)); np.save('src/south_lake.npy', lk)
np.save('src/south_river_width.npy', ndi.grey_dilation(wmap, size=5))
v = np.zeros((CH, CW, 3), np.float32)
v[..., :] = (0.25, 0.3, 0.2)
hh = cv2.remap(h.astype(np.float32), ((np.arange(CW)[None, :] * SOUTH.SS + SOUTH.SX0 - x0) / S - .5).astype(np.float32).repeat(CH, 0),
               ((np.arange(CH)[:, None] * SOUTH.SS + SOUTH.SY0 - y0) / S - .5).astype(np.float32).repeat(CW, 1), cv2.INTER_LINEAR)
v = v * (0.5 + 0.5 * np.clip(hh / 2.5, 0, 1))[..., None] * 2
cl = SL['sdf'] > 0
v[~cl] = (0.05, 0.1, 0.25)
v[rv > 0.3] = (0.2, 0.5, 1.0); v[lk > 0] = (0.3, 0.6, 1.0)
Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8)).save('out/south_hydro.png')
