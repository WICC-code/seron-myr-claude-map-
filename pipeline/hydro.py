"""Rivers that obey the terrain: priority-flood the elevation model, route water D8
downhill, accumulate catchment, keep natural basins as lakes, trace rivers to the sea."""
import numpy as np, cv2, heapq, json, os, sys
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
import gen

W0, H0 = gen.W0, gen.H0
S = 2                        # map px per hydro cell
XMAX = 2960
Wg, Hg = XMAX // S, H0 // S
CITIES = [(t[2], t[3]) for t in [eval(l.strip().rstrip(',')) for l in open('extras_labels.py').read().split('labels = [')[1].split(']\n')[0].splitlines() if l.strip().startswith('(')] if t[1] in ('city', 'capital', 'town')]

jj, ii = np.meshgrid(np.arange(Wg), np.arange(Hg))
_mx = ((jj + .5) * S).astype(np.float32); _my = ((ii + .5) * S).astype(np.float32)
_v = gen.p_from_map(_mx, _my); _p = tuple(_v[..., k].astype(np.float32) for k in range(3)); _lat = np.arcsin(np.clip(_p[1], -1, 1))
res = {}
for r0 in range(0, Hg, 120):
    sl = slice(r0, min(Hg, r0 + 120))
    o = gen.compute(tuple(a[sl] for a in _p), _lat[sl], _mx[sl], _my[sl])
    for k in ('h', 'F'): res.setdefault(k, []).append(o[k])
res = {k: np.concatenate(v) for k, v in res.items()}
h = res['h'].astype(np.float64)
sea = res['F'] <= 0
lake0 = np.zeros((Hg, Wg), bool); lake0[:, :W0 // S] = cv2.resize(np.load('src/lake_v9.npy').astype(np.uint8), (W0 // S, Hg), interpolation=cv2.INTER_NEAREST) > 0
# the map's own rivers guide the channels a little
oldr = np.zeros((Hg, Wg), np.float32); oldr[:, :W0 // S] = cv2.resize(np.load('src/river_v9.npy').astype(np.float32), (W0 // S, Hg), interpolation=cv2.INTER_AREA)
oldr[900 // S:1225 // S, 780 // S:965 // S] = 0
oldr = cv2.GaussianBlur(oldr, (0, 0), 1.2)
h = h - 0.13 * np.clip(oldr * 3, 0, 1)
# valley from the Ul'satyr mountains to the head of Mercia's great river: a steadily falling channel
VAL = np.array([(760, 900), (735, 868), (705, 835), (672, 800), (645, 765), (618, 732), (590, 728)], float) / S
seg = gen._meander(VAL * S, 9.0, 71) / S
z0 = h[int(seg[0][1]), int(seg[0][0])]; z1 = h[int(seg[-1][1]), int(seg[-1][0])]
prof = np.full((Hg, Wg), 1e9)
for k_, (x_, y_) in enumerate(seg):
    zz = z0 + (z1 - 0.03 - z0) * k_ / (len(seg) - 1)
    cv2.circle(prof, (int(round(x_)), int(round(y_))), 2, float(zz), -1)
_inv = prof < 1e8
h = np.where(_inv, np.minimum(h, prof), h)
_gd = cv2.distanceTransform((~_inv).astype(np.uint8), cv2.DIST_L2, 5)
h = h - 0.08 * np.exp(-(_gd / 5.0) ** 2) * (~_inv)
print('valley', round(float(z0), 2), '->', round(float(z1), 2))
# small roughness so flat plains don't route in straight lines
rough = cv2.GaussianBlur(np.random.default_rng(4).standard_normal((Hg, Wg)).astype(np.float32), (0, 0), 6) * 0.06
h = h + rough
h[lake0] = np.minimum(h[lake0], ndi.minimum_filter(h, 3)[lake0])

# ---- priority flood (with epsilon so every cell drains)
INF = 1e9
filled = np.full((Hg, Wg), INF)
done = np.zeros((Hg, Wg), bool)
pq = []
edge = np.zeros((Hg, Wg), bool); edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
sea = sea | (edge & ~sea)
sea_true = sea.copy()
sea = sea | lake0
seaB = sea & ndi.binary_dilation(~sea)
ys, xs = np.nonzero(sea)
filled[sea] = h[sea]; done[sea] = True
for y, x in zip(*np.nonzero(seaB)):
    heapq.heappush(pq, (h[y, x], y, x))
N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
eps = 1e-5
_c = cv2.GaussianBlur(np.random.default_rng(8).standard_normal((Hg, Wg)).astype(np.float32), (0, 0), 7)
cl_ = (np.exp(_c / (_c.std() + 1e-9) * 1.1) * 1e-4).tolist()
hl = h.tolist(); fl = filled.tolist(); dn = done.tolist()
while pq:
    z, y, x = heapq.heappop(pq)
    for dy, dx in N8:
        yy, xx = y + dy, x + dx
        if 0 <= yy < Hg and 0 <= xx < Wg and not dn[yy][xx]:
            dn[yy][xx] = True
            nz = max(hl[yy][xx], z + cl_[yy][xx] * (1.4142 if dy and dx else 1.0))
            fl[yy][xx] = nz
            heapq.heappush(pq, (nz, yy, xx))
filled = np.array(fl)
filled[~np.array(dn)] = h[~np.array(dn)]
depth = filled - h

# ---- lakes: deepest natural basins away from towns, plus the map's own lakes
basin = (depth > 0.025) & ~sea
lb, n = ndi.label(basin)
areas = ndi.sum(np.ones_like(h), lb, range(1, n + 1))
vols = ndi.sum(depth, lb, range(1, n + 1))
cand = []
snw_c = {}
snw = np.zeros((Hg, Wg), np.float32); snw[:, :W0 // S] = cv2.resize(gen.snowm, (W0 // S, Hg), interpolation=cv2.INTER_AREA)
for i in np.argsort(-vols):
    if areas[i] < 40 or areas[i] > 1500: continue
    m = lb == i + 1
    cy, cx = ndi.center_of_mass(m)
    if any(np.hypot(cx * S - x, cy * S - y) < 70 for x, y in CITIES): continue
    if lake0[m].mean() > 0.3: continue
    if snw[int(cy), int(cx)] > 0.3 and sum(1 for c in cand if snw_c.get(c)) >= 2: continue
    snw_c[i + 1] = snw[int(cy), int(cx)] > 0.3
    cand.append(i + 1)
    if len(cand) >= 7: break
newlake = np.isin(lb, cand) & (depth > 0.012)
lakes = lake0 | newlake
print('new lakes:', len(cand))

# ---- flow routing on the filled surface
pad = np.pad(filled, 1, constant_values=INF)
best = np.full((Hg, Wg), 0.0); rec = np.full((Hg, Wg), -1, np.int64)
idx = np.arange(Hg * Wg).reshape(Hg, Wg)
for k, (dy, dx) in enumerate(N8):
    nb = pad[1 + dy:1 + dy + Hg, 1 + dx:1 + dx + Wg]
    drop = (filled - nb) / (1.4142 if dy and dx else 1.0)
    better = drop > best
    best = np.where(better, drop, best)
    ri = np.clip(idx + dy * Wg + dx, 0, Hg * Wg - 1)
    rec = np.where(better, ri, rec)
rec[sea] = -1
rain = np.ones((Hg, Wg))
des = np.zeros((Hg, Wg), np.float32); des[:, :W0 // S] = cv2.resize(gen.desm, (W0 // S, Hg), interpolation=cv2.INTER_AREA)
mt = cv2.resize(gen.mtn[gen.PAD:gen.PAD + H0, gen.PAD:gen.PAD + XMAX] + gen.hillf[gen.PAD:gen.PAD + H0, gen.PAD:gen.PAD + XMAX], (Wg, Hg))
snw = np.zeros((Hg, Wg), np.float32); snw[:, :W0 // S] = cv2.resize(gen.snowm, (W0 // S, Hg), interpolation=cv2.INTER_AREA)
rain = rain * (1 - 0.85 * np.clip(des * 1.5, 0, 1)) * (1 - 0.7 * np.clip(snw * 1.5, 0, 1)) * (1 + 0.6 * np.clip(mt, 0, 2))
rain[sea] = 0
order = np.argsort(-filled, axis=None)
acc = rain.ravel().copy()
recf = rec.ravel()
for i in order:
    r = recf[i]
    if r >= 0: acc[r] += acc[i]
acc = acc.reshape(Hg, Wg)

# ---- rivers: trace from sources to sea
T = float(os.environ.get('RIVER_T', '2600'))
isr = (acc > T) & ~sea
rlist = isr.ravel()
has_up = np.zeros(Hg * Wg, bool)
src = np.nonzero(rlist)[0]
up_r = recf[src]
has_up[up_r[up_r >= 0]] = True
sources = [i for i in src if not has_up[i]]
edgef = edge.ravel()
visited = np.zeros(Hg * Wg, bool)
paths = []
for s0 in sorted(sources, key=lambda i: -acc.ravel()[i]):
    path = [s0]; i = s0
    while True:
        r = recf[i]
        if r < 0: break
        path.append(r)
        if visited[r] or sea.ravel()[r]: break
        visited[r] = True; i = r
    visited[s0] = True
    if edgef[path[-1]] and len(path) < 40: continue
    if len(path) >= 4 and (len(path) >= 14 or has_up[path[-1]] is False or True): paths.append(path)
print('rivers:', len(paths), 'sources', len(sources))
# the great river of Mercia rises in the Ul'satyr mountains
for _once in [0]:
    path = []
    for x_, y_ in seg:
        q = int(round(y_)) * Wg + int(round(x_))
        if not path or path[-1] != q: path.append(q)
    i = path[-1]
    while True:
        r = recf[i]
        if r < 0: break
        path.append(r)
        if sea.ravel()[r]: break
        if visited[r]: break
        visited[r] = True; i = r
    for k_, q in enumerate(path): acc.ravel()[q] = max(acc.ravel()[q], T * (1.05 + 1.2 * k_ / len(path)))
    paths.append(path)
    print('Ul\'satyr river length', len(path))



def chaikin(P, it=3):
    P = np.asarray(P, float)
    for _ in range(it):
        Q = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            Q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        Q.append(P[-1]); P = np.array(Q)
    return P


# rasterise at full res (4x supersampled), widths from catchment
U = 4
up = np.zeros((H0 * U, XMAX * U), np.uint8)
wmap = np.zeros((H0, XMAX), np.float32)
accf = acc.ravel()
polys = []
for path in paths:
    xy = np.array([((i % Wg) * S + S / 2, (i // Wg) * S + S / 2) for i in path])
    a = np.array([accf[i] for i in path])
    P = chaikin(xy, 3)
    A = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(a)), a)
    wv = np.clip(0.35 + 0.55 * np.log2(A / T), 0.35, 2.4)    # 0..1 encoded later
    for k in range(len(P) - 1):
        wpx = 0.9 + 1.4 * wv[k]
        cv2.line(up, tuple((P[k] * U).astype(int)), tuple((P[k + 1] * U).astype(int)), 255, max(1, int(wpx * U * 0.5)), cv2.LINE_AA)
        x, y = int(P[k][0]), int(P[k][1])
        if 0 <= x < XMAX and 0 <= y < H0: wmap[y, x] = max(wmap[y, x], wv[k] / 2.4)
    polys.append(P.tolist())
# the Ul'satyr river, as drawn on the original map, carried down to the sea at Lyse
FORCED_OLD = [([(848, 938), (842, 975), (850, 1010), (842, 1048), (852, 1085), (878, 1108), (902, 1135), (913, 1165), (909, 1192), (905, 1212)], [0.35, 0.9]),
          ([(905, 985), (884, 1002), (862, 1015), (850, 1010)], [0.3, 0.45]),
          ([(820, 985), (836, 1005), (850, 1010)], [0.3, 0.4])]
FORCED = []
for pts, (w0, w1) in FORCED:
    P = chaikin(np.array(pts, float), 3)
    wv = np.linspace(w0, w1, len(P)) * 2.4
    for k in range(len(P) - 1):
        wpx = 0.9 + 1.4 * wv[k]
        cv2.line(up, tuple((P[k] * U).astype(int)), tuple((P[k + 1] * U).astype(int)), 255, max(1, int(wpx * U * 0.5)), cv2.LINE_AA)
        x, y = int(P[k][0]), int(P[k][1]); wmap[y, x] = max(wmap[y, x], wv[k] / 2.4)
    polys.append(P.tolist())
rvx = cv2.resize(up, (XMAX, H0), interpolation=cv2.INTER_AREA) > 35
rv = rvx[:, :W0].copy()
# east of the map: stored in ERECT coordinates (2380, -250)
east = np.zeros((2000, 900), bool)
east[250:250 + H0, :XMAX - 2380] = rvx[:, 2380:]
east[250:250 + H0, :W0 - 2380] = False
np.save('src/east_river.npy', east)
wmap = wmap[:, :W0]
lakes_full = cv2.resize(lakes[:, :W0 // S].astype(np.uint8), (W0, H0), interpolation=cv2.INTER_LINEAR) > 0
lakes_full = ndi.binary_opening(lakes_full, iterations=1) | np.load('src/lake_v9.npy')
land = np.load('src/land.npy')
rv &= land & ~lakes_full
lakes_full &= land
wmap = ndi.grey_dilation(wmap, size=5)
np.save('src/river.npy', rv); np.save('src/lake.npy', lakes_full); np.save('src/river_width.npy', wmap)
json.dump(polys, open('out/rivers_v10.json', 'w'))
# preview
a = np.array(Image.open('src/map.jpg').convert('RGB')).astype(np.float32) * 0.5 + 60
v = cv2.resize(np.clip(h[:, :W0 // S] / 2.5, 0, 1).astype(np.float32), (W0, H0))
a = a * (0.6 + 0.6 * v[..., None])
a[lakes_full] = (40, 110, 230); a[rv] = (20, 60, 255)
Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((1288, 703)).save('out/hydro_prev.png')
Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).crop((150, 300, 1450, 1250)).save('out/hydro_w.png')
Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).crop((1250, 300, 2576, 1406)).save('out/hydro_e.png')
