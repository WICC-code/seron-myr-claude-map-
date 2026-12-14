import numpy as np, cv2, json, time, sys, os
RIVER_BAKE = float(os.environ.get('RIVER_BAKE', '1'))
from PIL import Image
from scipy import ndimage as ndi
from noise import fbm, ridged, perlin

T0 = time.time()
def log(*a): print(f'[{time.time()-T0:6.1f}s]', *a, flush=True)

W0, H0 = 2576, 1406
KMPX = 500 / 264.0
R = 3800.0
LAT0, LON0 = np.radians(40.0), 0.0
PAD = 600
SRECT = (-700, 1250, 1400, 3480)
ERECT = (2380, -250, 3280, 1750)
_NP = [(-10, 74), (0, 73), (6, 69), (11, 62), (14, 59.0), (25, 56.5), (35, 54), (45, 50), (55, 44.5), (60, 38.5), (70, 36.5), (85, 39.5),
       (100, 46), (120, 50), (140, 46.5), (160, 52), (180, 55), (195, 60), (205, 66), (220, 72), (260, 75), (300, 73), (350, 74)]
NREF = np.array([np.cos(np.radians(60)) * np.sin(np.radians(55)), np.sin(np.radians(60)), np.cos(np.radians(60)) * np.cos(np.radians(55))])
NLON = np.array([a for a, b in _NP], np.float32); NLAT = np.array([b for a, b in _NP], np.float32)

# ---------------- source features ----------------
land = np.load('src/land.npy'); lake = np.load('src/lake.npy'); river = np.load('src/river.npy')
dots = np.load('src/dots.npy')
pp = np.load('src/prep.npz')
tint = pp['tint'].astype(np.float32); snowm = pp['snow'].astype(np.float32)
desm = pp['desert'].astype(np.float32); form = np.clip(pp['forest'].astype(np.float32) * 2.2, 0, 1)
dl = cv2.distanceTransform(land.astype(np.uint8), cv2.DIST_L2, 5)
do = cv2.distanceTransform((~land).astype(np.uint8), cv2.DIST_L2, 5)
sdf = ((dl - do) * KMPX).astype(np.float32)
# the same field on a padded canvas, so seas past the map's edge keep natural, rounded shallows
_lp = np.pad(land, PAD, constant_values=False).astype(np.uint8)
sdf_pad = ((cv2.distanceTransform(_lp, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - _lp, cv2.DIST_L2, 5)) * KMPX).astype(np.float32)
lakef = cv2.GaussianBlur(lake.astype(np.float32), (0, 0), 1.0)
eriv = cv2.GaussianBlur(np.load('src/east_river.npy').astype(np.float32), (0, 0), 0.8) if os.path.exists('src/east_river.npy') else None
riverf = cv2.GaussianBlur(river.astype(np.float32), (0, 0), 0.8)

ranges = [
    ([(1000, 350), (1080, 390), (1150, 440), (1205, 485)], 2.2, 45),
    ([(1030, 190), (1110, 175), (1190, 215)], 1.6, 35),
    ([(780, 30), (880, 15), (1000, 40), (1060, 20)], 1.8, 40),
    ([(640, 810), (720, 800), (790, 840), (840, 880), (870, 950), (850, 1020)], 3.0, 45),
    ([(1210, 690), (1240, 760), (1265, 830), (1210, 900), (1120, 960)], 3.4, 70),
    ([(1520, 330), (1560, 320), (1600, 345)], 1.6, 35),
    ([(1548, 1062)], 4.2, 42),
    ([(2080, 1000), (2150, 930), (2250, 900), (2330, 905), (2400, 915)], 3.0, 55),
    ([(2190, 995)], 1.0, 18),
    ([(2230, 230), (2300, 300), (2380, 380), (2450, 440), (2510, 500)], 3.4, 70),
    ([(2050, 40), (2150, 25), (2260, 60), (2330, 110)], 2.4, 45),
    ([(2490, 140), (2560, 250), (2640, 300)], 2.6, 50),
    ([(2350, 1000), (2450, 960), (2560, 930), (2700, 900)], 0.9, 60),
    ([(1640, 1300), (1720, 1330), (1800, 1390), (1850, 1450)], 1.1, 50),
    ([(330, 840)], 1.4, 35),
    ([(1030, 1275)], 1.0, 30),
    ([(560, 1370), (640, 1390)], 0.5, 40),
]
from pathlib import Path
TOPO = (json.loads(Path(__file__).with_name('topo_ranges.json').read_text())
        if os.environ.get('TOPO', '1') == '1' else {'ranges': [], 'hills': []})
ranges = ranges + [(pts, a, w) for pts, a, w in TOPO['ranges']]
# v12: the great eastern wall beyond Pojhyz
EAST_RANGE = [(2700, -150), (2690, 60), (2730, 260), (2705, 470), (2760, 660), (2735, 860), (2790, 1060), (2770, 1260), (2830, 1470), (2860, 1700)]
EAST_SPURS = [[(2730, 260), (2650, 330), (2600, 360)], [(2760, 660), (2680, 700)], [(2790, 1060), (2700, 1040), (2650, 1080)], [(2830, 1470), (2740, 1500)]]
ranges = ranges + [(EAST_RANGE, 3.9, 80)] + [(s_, 1.8, 45) for s_ in EAST_SPURS]
TOPO['hills'] = TOPO['hills'] + [[[(2635, 120), (2620, 420), (2665, 760), (2690, 1100), (2715, 1400)], 0.85, 55],
                                 [[(2590, 520), (2560, 640)], 0.5, 45]]
PW, PH = W0 + 2 * PAD, H0 + 2 * PAD
mtn = np.zeros((PH, PW), np.float32)
for pts, amp, w in ranges:
    c = np.full((PH, PW), 255, np.uint8)
    q = np.array([(x + PAD, y + PAD) for x, y in pts], np.int32)
    if len(q) == 1: cv2.circle(c, tuple(int(v) for v in q[0]), 1, 0, -1)
    else: cv2.polylines(c, [q], False, 0, 2)
    d = cv2.distanceTransform(c, cv2.DIST_L2, 5)
    mtn += amp * np.exp(-(d / w) ** 2)
hillf = np.zeros((PH, PW), np.float32)
for pts, amp, w in TOPO['hills']:
    c = np.full((PH, PW), 255, np.uint8)
    cv2.polylines(c, [np.array([(x + PAD, y + PAD) for x, y in pts], np.int32)], False, 0, 2)
    d = cv2.distanceTransform(c, cv2.DIST_L2, 5)
    hillf += amp * np.exp(-(d / w) ** 2)
SCAR_DX = -700  # moved west into the Feywilds, original size and shape
SCAR_LINES = [[(1860 + SCAR_DX, 1235), (1930 + SCAR_DX, 1255), (2000 + SCAR_DX, 1290), (2080 + SCAR_DX, 1330), (2160 + SCAR_DX, 1380), (2220 + SCAR_DX, 1420)],
              [(2000 + SCAR_DX, 1290), (2050 + SCAR_DX, 1262), (2140 + SCAR_DX, 1275)], [(1930 + SCAR_DX, 1255), (1905 + SCAR_DX, 1225)]]


def _meander(pts, amp, seed, step=1.5):
    pts = np.array(pts, float); out = []; s_acc = 0.0
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]; L = np.hypot(*(b - a)); n = max(2, int(L / step))
        dv = (b - a) / L; nv = np.array([-dv[1], dv[0]])
        for k in range(n):
            s = s_acc + k / n * L
            o = amp * (perlin(np.array([s / 28.0]), np.array([seed]), np.array([0.3]))[0] * 1.5
                       + 0.45 * perlin(np.array([s / 9.0]), np.array([seed + 5]), np.array([0.3]))[0])
            out.append(a + dv * k / n * L + nv * o)
        s_acc += L
    out.append(pts[-1]); return np.array(out)


SU = 4
scimg = np.full((PH * SU, PW * SU), 255, np.uint8)
for k, pts in enumerate(SCAR_LINES):
    m = _meander(pts, 7.0 if k == 0 else 4.0, 31 + k)
    cv2.polylines(scimg, [((m + PAD) * SU).astype(np.int32)], False, 0, 1)
scard = (cv2.distanceTransform(scimg, cv2.DIST_L2, 5) / SU)
scard = cv2.resize(scard, (PW, PH), interpolation=cv2.INTER_AREA).astype(np.float32)
blight = np.exp(-(scard / 55) ** 2).astype(np.float32)
TREE = (1268.0, 1312.0)   # the World Tree, heart of the Feywilds
def _unit(la, lo):
    la, lo = np.radians(la), np.radians(lo); return np.array([np.cos(la) * np.sin(lo), np.sin(la), np.cos(la) * np.cos(lo)])
CRATER = _unit(50.0, -118.0)      # a great impact crater with a ring lake (after Manicouagan)
TRAPS = _unit(31.0, 138.0)        # a stepped plateau of dark flood basalt
BIOMES = {  # centre temperature (C), centre log10 rainfall (mm/yr), colour
    'ice': (-20, 2.2, (0.90, 0.92, 0.95)), 'polar_desert': (-9, 2.0, (0.56, 0.54, 0.51)), 'tundra': (-3, 2.5, (0.46, 0.46, 0.37)),
    'taiga': (3, 2.75, (0.14, 0.23, 0.16)), 'cold_steppe': (3, 2.35, (0.56, 0.53, 0.38)), 'temp_forest': (11, 3.0, (0.22, 0.35, 0.16)),
    'temp_rain': (11, 3.3, (0.11, 0.27, 0.15)), 'grassland': (12, 2.65, (0.50, 0.52, 0.28)), 'temp_desert': (11, 2.2, (0.66, 0.58, 0.45)),
    'mediterranean': (17, 2.7, (0.44, 0.43, 0.27)), 'hot_desert': (25, 2.1, (0.82, 0.66, 0.42)), 'xeric': (24, 2.55, (0.64, 0.55, 0.34)),
    'savanna': (25, 2.9, (0.56, 0.53, 0.25)), 'trop_seasonal': (25, 3.2, (0.22, 0.36, 0.14)), 'rainforest': (26, 3.45, (0.08, 0.24, 0.10)),
}
# ---- plate tectonics and climate for the unknown continents (equirectangular fields)
TECT = dict(np.load('out/tect.npz')) if os.path.exists('out/tect.npz') and os.environ.get('TECT', '1') == '1' else None
CLIM = dict(np.load('out/clim.npz')) if os.path.exists('out/clim.npz') and os.environ.get('CLIMATE', '1') == '1' else None


def gsamp(arr, lat, lon):
    Hh, Ww = arr.shape[:2]
    X = ((lon + np.pi) / (2 * np.pi) * Ww - 0.5).astype(np.float32)
    Y = ((np.pi / 2 - lat) / np.pi * Hh - 0.5).astype(np.float32)
    return cv2.remap(arr, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


# ---- Subu: a great tepui plateau, breaking up on its south-west flank into a stone forest of pillars
WX0, WY0, WW, WH = 300, 1950, 950, 850
PLATEAU = [(700, 2130), (790, 2100), (880, 2120), (960, 2150), (1010, 2210), (1000, 2290), (950, 2350), (880, 2380),
           (800, 2400), (735, 2385), (690, 2340), (660, 2270), (665, 2190)]
_pl = np.zeros((WH, WW), np.uint8)
cv2.fillPoly(_pl, [np.array([(x - WX0, y - WY0) for x, y in _meander(PLATEAU + [PLATEAU[0]], 9.0, 91, step=1.0)], np.int32)], 1)
platd = (cv2.distanceTransform(_pl, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - _pl, cv2.DIST_L2, 5)).astype(np.float32)
_rng = np.random.default_rng(77)
PILLARS = []
_fc = np.array([620.0, 2440.0])
_lobes = [(_fc, 1.0), (np.array([700.0, 2390.0]), 0.8), (np.array([560.0, 2520.0]), 0.7), (np.array([520.0, 2400.0]), 0.55)]
def _dens(q):
    v = max(w * np.exp(-np.sum(((q - c) / (75, 60)) ** 2)) for c, w in _lobes)
    return v * (0.55 + 0.45 * np.sin(q[0] / 23.0 + 1.3 * np.sin(q[1] / 31.0)))
for _ in range(14000):
    q = _fc + _rng.normal(0, 1, 2) * np.array([110, 85])
    dpl = platd[int(np.clip(q[1] - WY0, 0, WH - 1)), int(np.clip(q[0] - WX0, 0, WW - 1))]
    if dpl > -1.5: continue
    if _rng.random() > _dens(q): continue
    if all((q[0] - a) ** 2 + (q[1] - b) ** 2 > 4.4 ** 2 for a, b, _r, _h in PILLARS):
        near = np.exp(-max(0, -dpl) / 50)
        PILLARS.append((float(q[0]), float(q[1]), float(1.2 + 1.3 * _rng.random() ** 2), float((0.5 + 0.7 * _rng.random()) * (0.7 + 0.6 * near))))
_pz = np.zeros((WH, WW), np.float32)
_pd = np.full((WH, WW), 99.0, np.float32)
yy_, xx_ = np.mgrid[-8:9, -8:9].astype(np.float32)
for x, y, r, hgt in PILLARS:
    cx, cy = int(x - WX0), int(y - WY0)
    ang = np.arctan2(yy_, xx_)
    rr = r * (1 + 0.22 * np.sin(ang * 3 + x) + 0.12 * np.sin(ang * 5 + y))
    d = np.hypot(xx_ + (cx - (x - WX0)), yy_ + (cy - (y - WY0))) / rr
    prof = hgt * (1 - np.clip((d - 0.8) / 0.3, 0, 1)) ** 0.5
    sl = (slice(cy - 8, cy + 9), slice(cx - 8, cx + 9))
    _pz[sl] = np.maximum(_pz[sl], prof); _pd[sl] = np.minimum(_pd[sl], d)
pillarh = _pz; pillard = _pd
_fm = np.zeros((WH, WW), np.float32)
_fm[_pz > 0.05] = 1
pfield = cv2.GaussianBlur(_fm, (0, 0), 9)


def wsamp(img, mx, my, border=0.0):
    return cv2.remap(img, mx - WX0, my - WY0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


_c = np.full((PH, PW), 255, np.uint8)
cv2.polylines(_c, [np.array([(x + PAD, y + PAD) for x, y in EAST_RANGE], np.int32)], False, 0, 2)
eastd = cv2.distanceTransform(_c, cv2.DIST_L2, 5).astype(np.float32)
_z = np.zeros((PH, PW), np.uint8)
cv2.fillPoly(_z, [np.array([(W0 - 40 + PAD, -600 + PAD)] + [(x + PAD + 40, y + PAD) for x, y in EAST_RANGE] + [(W0 - 40 + PAD, H0 + 600 + PAD)], np.int32)], 1)
ezone = cv2.GaussianBlur(_z.astype(np.float32), (0, 0), 30)
_m = np.full((PH, PW), 255, np.uint8)
cv2.polylines(_m, [np.array([(x + PAD, y + PAD) for x, y in [(2600, 800), (2640, 960), (2615, 1150), (2665, 1330), (2690, 1500)]], np.int32)], False, 0, 2)
marshd = cv2.distanceTransform(_m, cv2.DIST_L2, 5).astype(np.float32)
tintb = cv2.GaussianBlur(tint, (0, 0), 35)
lava = np.zeros((H0, W0), np.float32)
# volcano glow removed in v4
import south as SOUTH
SL = SOUTH.build()
def ssamp(name, mx, my):
    return cv2.remap(SL[name], (mx - SOUTH.SX0) / SOUTH.SS, (my - SOUTH.SY0) / SOUTH.SS, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
log('features ready')

# ---------------- projection ----------------
C = np.array([np.cos(LAT0) * np.sin(LON0), np.sin(LAT0), np.cos(LAT0) * np.cos(LON0)])
E = np.array([np.cos(LON0), 0, -np.sin(LON0)])
N = np.cross(C, E)  # north at center


def map_from_p(p):
    x, y, z = p
    cosc = np.clip(x * C[0] + y * C[1] + z * C[2], -1, 1)
    c = np.arccos(cosc)
    ex = x * E[0] + y * E[1] + z * E[2]
    ny = x * N[0] + y * N[1] + z * N[2]
    s = np.sqrt(ex * ex + ny * ny) + 1e-9
    k = c / s * R / KMPX
    return (W0 / 2 + ex * k).astype(np.float32), (H0 / 2 - ny * k).astype(np.float32)


def p_from_map(mx, my):
    xk = (np.asarray(mx, float) - W0 / 2) * KMPX; yk = (H0 / 2 - np.asarray(my, float)) * KMPX
    rho = np.hypot(xk, yk); c = rho / R
    s = np.where(rho > 0, np.sin(c) / np.maximum(rho, 1e-9), 1 / R)
    v = np.cos(c)[..., None] * C + (s * xk)[..., None] * E + (s * yk)[..., None] * N
    return v


def samp(img, mx, my, pad=0, border=cv2.BORDER_REPLICATE):
    return cv2.remap(img, mx + pad, my + pad, cv2.INTER_LINEAR, borderMode=border, borderValue=0)


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


# palette LUT: rows temperature 0..1, cols moisture 0..1
LUT = np.array([
    [(222, 230, 236), (222, 230, 236), (222, 230, 236), (222, 230, 236)],
    [(150, 142, 118), (128, 128, 102), (82, 96, 70), (66, 86, 62)],
    [(160, 148, 108), (122, 128, 74), (74, 98, 54), (52, 80, 46)],
    [(186, 166, 116), (138, 142, 72), (76, 108, 46), (56, 94, 42)],
    [(212, 182, 130), (172, 152, 88), (72, 110, 42), (36, 84, 36)],
], np.float32) / 255


def lut(T, M):
    T = np.clip(T, 0, 0.9999) * 4; M = np.clip(M, 0, 0.9999) * 3
    ti = T.astype(int); mi = M.astype(int); tf = (T - ti)[..., None]; mf = (M - mi)[..., None]
    a = LUT[ti, mi]; b = LUT[ti, mi + 1]; c = LUT[ti + 1, mi]; d = LUT[ti + 1, mi + 1]
    return (a * (1 - mf) + b * mf) * (1 - tf) + (c * (1 - mf) + d * mf) * tf


def compute(p, lat, mx, my, detail=1.0):
    dxo = np.maximum(np.maximum(-mx, mx - W0), 0); dyo = np.maximum(np.maximum(-my, my - H0), 0)
    far = np.abs(mx) > 1e6
    dout = np.hypot(dxo, dyo) * KMPX
    dout[far] = 1e5
    mxc = np.clip(mx, -5000, W0 + 5000).astype(np.float32); myc = np.clip(my, -5000, H0 + 5000).astype(np.float32)
    wk = np.exp(-dout / 650.0)
    wkc = np.exp(-dout / 70.0)
    ez = samp(ezone, mxc, myc, PAD, cv2.BORDER_CONSTANT)
    wkc = np.maximum(wkc, np.exp(-dout / 330.0) * ez * (0.8 + 0.2 * ss(-0.4, 0.4, fbm(p, 6, 3, offset=811.0))))
    ed = cv2.remap(eastd, mxc + PAD, myc + PAD, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=999.0)
    md = cv2.remap(marshd, mxc + PAD, myc + PAD, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=999.0)
    # ---- land field
    # past the edge, mirror the coastline (so cut islands round off naturally) and let it sink away
    s_ref = cv2.remap(sdf, mxc, myc, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    s_pad = cv2.remap(sdf_pad, mxc + PAD, myc + PAD, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    s = np.clip(np.where(dout > 0, np.maximum(s_ref - 0.9 * dout, s_pad), s_ref), -400, 400)
    nco = fbm(p, 20, 5, offset=1.0)
    din = np.minimum(np.minimum(mxc, W0 - mxc), np.minimum(myc, H0 - myc)) * KMPX
    e_sd = np.where(dout > 0, dout, -np.maximum(din, 0))          # signed distance to the map's edge (km)
    deep = np.maximum(ss(-70, -220, s), ss(0, 260, dout))       # open sea away from your coasts; continuous across the edge
    amp = ss(-320, 240, e_sd) * deep
    K = s - 0.5 * dout + nco * 380 * amp
    wx = fbm(p, 2.0, 3, offset=50.0); wy = fbm(p, 2.0, 3, offset=60.0)
    p2 = (p[0] + 0.35 * wx, p[1] + 0.35 * wy, p[2] - 0.35 * wx)
    Gl = fbm(p2, 1.5, 7, offset=7.0) * 3200 - 260
    tF = ss(-260, 650, e_sd) * deep
    F = (1 - tF) * K + tF * Gl
    # land continues east to the great wall
    w_e = np.maximum(ez, np.exp(-(ed / 420.0) ** 2))
    Fe = 380 * np.exp(-(ed / 260) ** 2) + 300 * ez - 120 + nco * 90 - (1 - w_e) * 2500 - (1 - ss(0, 40, dout)) * 900
    F = np.where(dout > 0, np.maximum(F, Fe), F)
    # ---- hand-designed southern continent
    ws = ss(0, 30, dout) * ssamp('valid', mxc, myc)
    Fs = ssamp('sdf', mxc, myc) + nco * 70 + fbm(p, 70, 4, offset=151.0) * 28
    moat = 180 * ss(0, 200, dout)
    Fdes = np.maximum(Fs, np.minimum(F, -Fs - moat))
    F = F * (1 - ws) + Fdes * ws
    # ---- the endless frozen north (beyond Jarnfolk and Yrdril's Breath)
    lond = np.degrees(np.arctan2(p[0], p[2])); lond = np.where(lond < -10, lond + 360, lond)
    latB = np.interp(lond, NLON, NLAT).astype(np.float32)
    wn = ss(-200, 60, e_sd) * deep
    wnc = ss(0, 220, dout)
    Fn = (np.degrees(lat) - latB) * (np.pi / 180) * R + fbm(p, 5, 5, offset=201.0) * 260 + fbm(p, 24, 5, offset=211.0) * 95
    F = F * (1 - wn) + np.maximum(F, Fn) * wn
    fzw = ss(-250, 60, Fn) * ss(0, 160, dout)
    lonr = np.arctan2(p[0], p[2]).astype(np.float32); latr = lat.astype(np.float32)
    wo = np.clip((1 - wk) * (1 - ws) * (1 - w_e) * (1 - fzw), 0, 1)
    if TECT is not None:
        F = F + gsamp(TECT['arcF'], latr, lonr) * wo
    if CLIM is not None:
        cT = gsamp(CLIM['Tc'], latr, lonr) + 1.5 * fbm(p, 20, 3, offset=1701.0)
        cP = gsamp(CLIM['P'], latr, lonr) + 0.06 * fbm(p, 24, 3, offset=1711.0)
        cTw = np.clip(cT, -24, 29); cPw = np.clip(cP, 2.0, 3.5)
        BW = {k: np.exp(-((cTw - t0) / 3.6) ** 2 - ((cPw - p0) / 0.14) ** 2) for k, (t0, p0, _c) in BIOMES.items()}
        bsum = sum(BW.values()) + 1e-12
        BW = {k: v / bsum for k, v in BW.items()}
        w_des = np.clip((BW['hot_desert'] + BW['temp_desert'] + 0.4 * BW['xeric']) * 1.4, 0, 1) * wo
        w_for = np.clip(BW['taiga'] + BW['temp_forest'] + BW['temp_rain'] + BW['trop_seasonal'] + BW['rainforest'] + 0.4 * BW['savanna'], 0, 1) * wo
        c_salt = gsamp(CLIM['salt'], latr, lonr) * wo
        c_lake = gsamp(CLIM['lakes'], latr, lonr) * wo
    else:
        w_des = w_for = c_salt = c_lake = 0
    sw_d = ssamp('desert', mxc, myc) * ws; sw_f = ssamp('fertile', mxc, myc) * ws
    sw_j = ssamp('jungle', mxc, myc) * ws; sw_x = ssamp('waste', mxc, myc) * ws
    inside = (dout == 0)
    lk = samp(lakef, mxc, myc, border=cv2.BORDER_CONSTANT) * inside
    lk = np.maximum(lk, ssamp('lake', mxc, myc) * ws)
    rv = samp(riverf, mxc, myc, border=cv2.BORDER_CONSTANT) * inside
    rv = np.maximum(rv, ssamp('river', mxc, myc) * ws)
    if eriv is not None:
        ex0, ey0 = 2380, -250
        rv = np.maximum(rv, cv2.remap(eriv, mxc - ex0, myc - ey0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) * (dout > 0))
    # ---- height (km)
    coast = ss(0, 50, F); interior = ss(0, 600, F)
    hills = fbm(p, 28, 6, offset=3.0) * 0.5 + 0.5
    rmod = ss(-0.25, 0.45, fbm(p, 3.0, 3, offset=11.0))
    hl = 0.03 + 0.22 * interior + coast * (0.08 + 0.5 * rmod) * np.clip(hills, 0, 1) ** 1.6
    M = samp(mtn, mxc, myc, PAD, cv2.BORDER_CONSTANT) * wk
    rg = ridged(p, 40, 6, offset=2.0)
    hl += M * (0.22 + 0.78 * rg) * coast
    HL = samp(hillf, mxc, myc, PAD, cv2.BORDER_CONSTANT) * wk
    hl += HL * (0.35 + 0.65 * np.clip(fbm(p, 60, 4, offset=401.0) * 0.8 + 0.5, 0, 1)) * coast
    hsn = 0.25 * interior + M * (0.5 + 0.5 * rg)
    mm = ss(0.12, 0.42, fbm(p, 2.2, 4, offset=21.0)) * (1 - wk) * (1 - (wo if TECT is not None else 0))
    if TECT is not None:
        t_oro = gsamp(TECT['oro'], latr, lonr) * wo; t_foot = gsamp(TECT['foot'], latr, lonr) * wo
        t_rift = gsamp(TECT['rift'], latr, lonr) * wo; t_sh = gsamp(TECT['rift_sh'], latr, lonr) * wo
        t_vol = gsamp(TECT['vol'], latr, lonr) * wo
        r3 = ridged(p, 30, 6, offset=1501.0)
        hl += (t_oro * (0.25 + 0.75 * r3) + t_foot * (0.4 + 0.6 * np.clip(fbm(p, 40, 4, offset=1511.0) + 0.5, 0, 1))) * coast
        hl += t_sh * 0.55 * coast - t_rift * 0.75
        hl += t_vol * coast
        hsn = hsn + t_oro * (0.5 + 0.5 * r3) + t_vol * 1.15
        # rift lakes along the wetter stretches of the rift valleys
        if CLIM is not None:
            rl = t_rift * ss(2.6, 2.85, cP) * ss(-0.05, 0.25, fbm(p, 9, 3, offset=1801.0))
            lk = np.maximum(lk, ss(0.45, 0.6, rl))
    # the great crater: raised rim, sunken floor, an annular lake and a central peak
    dcr = np.arccos(np.clip(p[0] * CRATER[0] + p[1] * CRATER[1] + p[2] * CRATER[2], -1, 1)) * R
    crim = np.exp(-((dcr - 120) / 22.0) ** 2) * 0.9 + np.exp(-((dcr - 150) / 45.0) ** 2) * 0.15
    cfloor = 1 - ss(95, 118, dcr)
    hl += (crim - 0.35 * cfloor + 1.3 * np.exp(-(dcr / 16.0) ** 2) + 0.25 * np.exp(-(dcr / 38.0) ** 2)) * coast * (1 - wk)
    ring = ss(9, 4, np.abs(dcr - 62 - 6 * fbm(p, 60, 2, offset=1811.0))) * (1 - wk)
    lk = np.maximum(lk, ring)
    # flood-basalt traps: wide steps of dark lava
    dtr = np.arccos(np.clip(p[0] * TRAPS[0] + p[1] * TRAPS[1] + p[2] * TRAPS[2], -1, 1)) * R
    traps = (1 - ss(200, 300, dtr * (1 + 0.55 * fbm(p, 3.5, 4, offset=1821.0)) + 120 * fbm(p, 14, 3, offset=1825.0))) * (1 - wk) * coast
    stepz = np.floor((0.9 + 0.5 * fbm(p, 4, 2, offset=1831.0)) * 4.0) / 4.0
    hl += traps * (0.25 + 0.5 * stepz)
    r2 = ridged(p, 26, 6, offset=5.0)
    hl += mm * 3.2 * r2 * coast
    hsn = hsn + mm * 3.2 * (0.5 + 0.5 * r2)
    hl = hl * (1 - 0.65 * sw_j) + 0.04 * sw_j
    # the tepui and the stone forest
    pdist = wsamp(platd, mxc, myc, -99.0)
    plat = ss(-3.0, 1.5, pdist + 1.2 * fbm(p, 400, 2, offset=901.0)) * ws
    cliff = (ss(-7.0, -2.5, pdist) * (1 - ss(-0.5, 4.5, pdist))) * ws
    rav = ss(0.75, 0.95, ridged(p, 45, 3, offset=961.0))
    hl += plat * (1.55 + 0.1 * fbm(p, 120, 3, offset=911.0) - 0.35 * rav)
    pf = wsamp(pfield, mxc, myc) * ws
    hl -= 0.06 * pf
    ph = wsamp(pillarh, mxc, myc) * ws
    pdd = wsamp(pillard, mxc, myc, 99.0)
    hl += ph * 1.2
    pside = ss(1.05, 0.8, pdd) * (1 - ss(0.62, 0.45, pdd)) * ws
    zsel = fbm(p, 2.2, 3, offset=221.0)
    icew = ss(250, 750, F + 380 * fbm(p, 3, 3, offset=231.0)) * fzw * ss(0.0, 0.18, zsel + (np.degrees(lat) - latB) / 110)
    hl += icew * (0.6 + 1.4 * ss(0, 1200, F)) * (0.85 + 0.15 * fbm(p, 18, 3, offset=241.0))
    nm = ss(0.06, 0.28, fbm(p, 2.6, 4, offset=251.0)) * fzw
    # v12: rolling hill country, downs and uplands across the lands
    hcm = ss(-0.08, 0.30, fbm(p, 3.0, 4, offset=701.0)) * coast * (1 - 0.7 * sw_j) * (1 - icew)
    hl += hcm * (0.32 * np.clip(fbm(p, 55, 5, offset=711.0) * 0.7 + 0.5, 0, 1) ** 1.6 + 0.11 * ridged(p, 140, 3, offset=721.0))
    hl += 0.05 * fbm(p, 95, 4, offset=731.0) * coast * (1 - icew)
    # marshes before the eastern wall
    marsh = np.exp(-(md / 75.0) ** 2) * ss(-0.25, 0.15, fbm(p, 7, 3, offset=821.0)) * ss(0, 90, dout)
    hl = hl * (1 - 0.85 * marsh) + 0.02 * marsh
    pools = marsh * ss(0.12, 0.22, fbm(p, 260, 3, offset=831.0))
    lk = np.maximum(lk, pools)
    lk = np.maximum(lk, np.clip(c_lake * 1.6 - 0.3, 0, 1) * ss(0, 40, F))
    rnf = ridged(p, 32, 6, offset=261.0)
    hl += nm * 3.0 * rnf * coast
    hsn = hsn + nm * 3.0 * (0.5 + 0.5 * rnf)
    Ms = ssamp('mtn', mxc, myc) * ws
    hl += Ms * (0.22 + 0.78 * rg) * coast
    hsn = hsn + Ms * (0.5 + 0.5 * rg)
    # the Great Scar: a deep, narrow slot canyon
    sd = cv2.remap(scard, mxc + PAD, myc + PAD, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=999.0)
    sc = 1 - ss(1.3, 3.0, sd)
    sfloor = 1 - ss(0.4, 1.3, sd)
    hl -= sc * 1.7 * (0.85 + 0.15 * fbm(p, 40, 3, offset=9.0))
    hl += 0.10 * np.exp(-((sd - 3.9) / 1.3) ** 2)
    dz = samp(desm, mxc, myc) * np.exp(-dout / 45.0) + sw_d + w_des
    hl += dz * 0.04 * np.abs(perlin(p[0] * 300, p[1] * 300 + 3.3, p[2] * 300))
    # dune seas inside the deserts
    erg = ss(0.02, 0.32, fbm(p, 5, 3, offset=511.0)) * np.clip(dz, 0, 1) * coast
    dn = ridged((p[0], p[1] * 2.6, p[2]), 130, 4, offset=521.0)
    hl += erg * (0.11 * dn + 0.05 * ridged(p, 38, 3, offset=531.0))
    # ridged badland hills (the Sarnath look), used sparingly
    blm = ss(0.20, 0.44, fbm(p, 3.2, 4, offset=601.0)) * np.clip(0.3 + 0.9 * np.clip(dz + sw_x, 0, 1), 0, 1)
    blm = blm * coast * (1 - icew) * (1 - 0.8 * sw_j) * ss(6, 40, sd)
    rb = ridged(p, 55, 6, offset=611.0)
    hl += blm * 1.05 * rb
    # the World Tree's hill: a raised clearing with roots spreading out
    dtree = np.hypot(mx - TREE[0], my - TREE[1]).astype(np.float32)
    mound = np.exp(-(dtree / 24.0) ** 2)
    ang = np.arctan2(my - TREE[1], mx - TREE[0])
    roots = np.clip(np.cos(ang * 7 + 3.0 * fbm(p, 60, 2, offset=551.0) + dtree / 14.0), 0, 1) ** 6 * np.exp(-((dtree - 24) / 12) ** 2)
    hl += 0.32 * mound + 0.05 * roots
    clearing = 1 - ss(16, 30, dtree)
    hl -= 0.035 * rv
    dep = -F
    ho = -(0.06 + 3.9 * ss(0, 520, dep) ** 0.85) + fbm(p, 9, 4, offset=13.0) * 0.7 * ss(30, 400, dep)
    if TECT is not None:
        ho = ho + gsamp(TECT['ridge'], latr, lonr) * ss(300, 900, dep) * (0.6 + 0.4 * ridged(p, 50, 3, offset=1521.0))
    h = np.where(F > 0, hl, ho).astype(np.float32)
    water = np.clip(ss(-6, 6, -F) + lk, 0, 1)
    # ---- colour
    latd = np.degrees(np.abs(lat))
    T = 1.0 - (latd / 90) ** 1.1 * 1.22 - np.maximum(hl, 0) * 0.16 + fbm(p, 5, 3, offset=31.0) * 0.12
    Mo = 0.55 + fbm(p, 3.5, 4, offset=41.0) * 0.9 + 0.2 * (1 - ss(0, 700, F))
    proc = lut(T, Mo)
    if CLIM is not None:
        qv = fbm(p, 60, 3, offset=1721.0)[..., None]
        cc = sum(BW[k][..., None] * np.array(BIOMES[k][2], np.float32) for k in BIOMES)
        reddesert = ss(0.05, 0.3, fbm(p, 4, 3, offset=1731.0))[..., None] * BW['hot_desert'][..., None]
        cc = cc * (1 - reddesert) + np.array([0.70, 0.40, 0.24], np.float32) * reddesert
        cc = cc * (0.92 + 0.16 * qv)
        mang = (ss(21, 25, cT) * ss(3.05, 3.25, cP) * (1 - ss(5, 30, F)) * ss(-4, 4, F))[..., None]
        cc = cc * (1 - mang * 0.8) + np.array([0.12, 0.21, 0.11], np.float32) * (mang * 0.8)
        saltc = np.clip(c_salt * 1.7 - 0.25, 0, 1)[..., None] * (1 - ss(0.55, 0.75, ridged(p, 120, 3, offset=1741.0)))[..., None] * 0.9
        cc = cc * (1 - saltc) + np.array([0.88, 0.86, 0.82], np.float32) * saltc
        tr3 = traps[..., None]
        cc = cc * (1 - tr3 * 0.75) + np.array([0.33, 0.28, 0.24], np.float32) * (0.8 + 0.4 * qv) * (tr3 * 0.75)
        crc = (crim * (1 - wk))[..., None]
        cc = cc * (1 - 0.5 * np.clip(crc, 0, 1)) + np.array([0.45, 0.40, 0.34], np.float32) * 0.5 * np.clip(crc, 0, 1)
        wob = wo[..., None]
        proc = proc * (1 - wob) + cc * wob
    tn = samp(tint, mxc, myc)
    tn = tn * (1 - ss(0, 140, dout)[..., None]) + samp(tintb, mxc, myc) * ss(0, 140, dout)[..., None]
    g = tn.mean(-1, keepdims=True)
    tadj = (g + (tn - g) * 0.85) * 0.88
    tadj = np.clip(tadj ** 1.08, 0, 1)
    fr = samp(form, mxc, myc) * np.exp(-dout / 45.0) * (1 - clearing)
    tadj = tadj * (1 - 0.22 * fr[..., None])
    sn = samp(snowm, mxc, myc) * ss(0, 120, F) * wkc
    known = tadj
    known = known * (1 - sn[..., None]) + np.array([0.86, 0.9, 0.93], np.float32) * sn[..., None]
    wt = (wkc * 0.88)[..., None]
    col = proc * (1 - wt) + known * wt
    # southern continent biomes
    q1 = perlin(p[0] * 520, p[1] * 520, p[2] * 520); q2 = fbm(p, 90, 3, offset=161.0)
    c_des = np.array([0.80, 0.66, 0.44], np.float32) * (0.92 + 0.12 * q2[..., None]) + np.array([0.06, 0.04, 0.0], np.float32) * (q1[..., None] > 0.15)
    c_fer = np.array([0.40, 0.45, 0.22], np.float32) * (0.85 + 0.25 * q2[..., None])
    c_jun = np.array([0.10, 0.27, 0.11], np.float32) * (0.82 + 0.30 * (q1[..., None] * 0.6 + q2[..., None]))
    cracks = ridged(p, 75, 4, offset=171.0)
    c_was = np.array([0.47, 0.40, 0.34], np.float32) * (0.9 + 0.2 * q2[..., None])
    c_was = c_was * (1 - 0.45 * ss(0.5, 0.75, cracks)[..., None]) + np.array([0.12, 0.03, 0.0], np.float32) * ss(-0.1, 0.5, fbm(p, 12, 3, offset=181.0))[..., None]
    sw = np.clip(sw_d + sw_f + sw_j + sw_x, 1e-4, None)
    cs = (c_des * sw_d[..., None] + c_fer * sw_f[..., None] + c_jun * sw_j[..., None] + c_was * sw_x[..., None]) / sw[..., None]
    a_s = np.clip(sw, 0, 1)[..., None] * (1 - wt)
    col = col * (1 - a_s) + cs * a_s
    # tepui top, sandstone escarpment, pillar sides and their green crowns
    if np.any(plat + pf > 0):
        sq = fbm(p, 220, 3, offset=931.0)[..., None]
        streak = ridged((p[0] * 3, p[1] * 0.4, p[2] * 3), 300, 2, offset=941.0)[..., None]
        bare = ss(0.15, 0.4, fbm(p, 70, 4, offset=951.0))[..., None]
        c_top = np.array([0.17, 0.27, 0.12], np.float32) * (0.8 + 0.4 * sq)
        c_top = c_top * (1 - bare * 0.7) + np.array([0.42, 0.40, 0.34], np.float32) * (0.85 + 0.3 * sq) * (bare * 0.7)
        c_rock = np.array([0.56, 0.51, 0.43], np.float32) * (0.78 + 0.32 * streak)
        col = col * (1 - plat[..., None] * 0.9) + c_top * (plat[..., None] * 0.9)
        rk2 = np.clip(cliff + pside, 0, 1)[..., None]
        col = col * (1 - rk2 * 0.92) + c_rock * (rk2 * 0.92)
        gap = (pf * (ph < 0.05))[..., None]
        col = col * (1 - 0.45 * gap)
        crown = (ss(0.6, 0.35, pdd) * ws * (ph > 0.05))[..., None]
        col = col * (1 - crown * 0.85) + np.array([0.13, 0.30, 0.12], np.float32) * (0.85 + 0.3 * sq) * (crown * 0.85)
    # marsh colours
    if np.any(marsh > 0):
        mq = fbm(p, 120, 3, offset=841.0)[..., None]
        c_m = np.array([0.20, 0.24, 0.13], np.float32) * (0.8 + 0.4 * mq) + np.array([-0.06, -0.05, -0.03], np.float32) * ss(0.1, 0.4, fbm(p, 40, 3, offset=851.0))[..., None]
        col = col * (1 - marsh[..., None] * 0.85) + c_m * (marsh[..., None] * 0.85)
    # frozen north palette
    if np.any(fzw > 0):
        fq = fbm(p, 70, 3, offset=271.0); fq2 = fbm(p, 12, 3, offset=281.0)
        c_tun = np.array([0.43, 0.42, 0.36], np.float32) * (0.88 + 0.2 * fq[..., None])
        snowp = ss(0.0, 0.18, fq + 0.3 * fq2 + 0.12 * ss(0, 400, F) - 0.08)[..., None]
        c_tun = c_tun * (1 - snowp) + np.array([0.86, 0.89, 0.93], np.float32) * snowp
        fringe = ss(5.0, 1.0, np.degrees(lat) - latB)[..., None] * ss(-0.3, 0.1, fq2)[..., None]
        c_tun = c_tun * (1 - fringe * 0.8) + np.array([0.15, 0.22, 0.17], np.float32) * (fringe * 0.8)
        lakes = ss(0.30, 0.38, fbm(p, 55, 3, offset=291.0))[..., None] * (1 - icew[..., None])
        c_tun = c_tun * (1 - lakes) + np.array([0.66, 0.82, 0.90], np.float32) * lakes
        basalt = ss(0.30, 0.42, fbm(p, 4, 4, offset=301.0))[..., None]
        c_bas = np.array([0.17, 0.16, 0.17], np.float32) * (0.85 + 0.3 * fq[..., None])
        springs = (ss(0.42, 0.48, fbm(p, 120, 2, offset=311.0)))[..., None]
        c_bas = c_bas * (1 - springs) + np.array([0.20, 0.55, 0.55], np.float32) * springs
        c_tun = c_tun * (1 - basalt * 0.85) + c_bas * (basalt * 0.85)
        streak = ridged(p, 40, 3, offset=321.0)
        c_ice = np.array([0.90, 0.93, 0.97], np.float32) * (0.95 + 0.05 * fq[..., None]) - np.array([0.10, 0.05, 0.0], np.float32) * ss(0.6, 0.9, streak)[..., None]
        iw = icew[..., None]
        c_fz = c_tun * (1 - iw) + c_ice * iw
        a_f = (fzw * wnc * (1 - ss(-6, 6, -F)))[..., None] * (1 - wt)
        col = col * (1 - a_f) + c_fz * a_f
    # mottling / canopy texture
    nd = fbm(p, 160 * detail, 3, offset=71.0)
    canopy = np.clip(fr + (Mo - 0.6) * (1 - wk) * 1.2 * (T > 0.3) * (1 - (wo if CLIM is not None else 0)) + w_for * 0.9, 0, 1)
    fden = np.clip(np.maximum(canopy, sw_j * 0.95) * (1 - sw_x) * (1 - sw_d) * (1 - clearing) * (1 - cliff) * (1 - pside) * (1 - 0.5 * plat), 0, 1)
    col *= (0.93 + 0.14 * nd)[..., None] * (1 - 0.12 * canopy * (perlin(p[0] * 900, p[1] * 900, p[2] * 900) > 0))[..., None]
    # rock + snow caps
    rk = ss(0.9, 2.2, hl + 0.3 * fbm(p, 50, 3, offset=81.0)) * coast * (1 - icew) * (1 - np.clip(plat + 1.5 * pf, 0, 1))
    rock = np.array([0.45, 0.41, 0.37], np.float32) * (0.85 + 0.3 * rg[..., None])
    col = col * (1 - rk[..., None]) + rock * rk[..., None]
    snowline = 1.6 + 2.6 * np.clip(T, 0, 1)
    sk = ss(snowline - 0.45, snowline + 0.35, hsn + 0.4 * fbm(p, 45, 4, offset=91.0)) * coast
    if CLIM is not None:
        sk_out = ss(-1.0, -6.0, cT + 2.0 * fbm(p, 50, 3, offset=1841.0)) * coast
        sk = sk * (1 - wo) + sk_out * wo
    sk = sk * (1 - sw_x) * (1 - 0.45 * sw_j)
    gl = nm * ss(0.35, 0.1, rnf) * ss(0.2, 0.6, ridged(p, 70, 3, offset=331.0))
    col = col * (1 - gl[..., None] * 0.8) + np.array([0.72, 0.83, 0.92], np.float32) * (gl[..., None] * 0.8)
    col = col * (1 - sk[..., None]) + np.array([0.92, 0.94, 0.96], np.float32) * sk[..., None]
    hb = samp(blight, mxc, myc, PAD, cv2.BORDER_CONSTANT)[..., None]
    gcol = col.mean(-1, keepdims=True)
    col = col * (1 - 0.45 * hb) + (gcol * np.array([0.85, 0.72, 0.88], np.float32)) * (0.45 * hb) * 0.75
    # canyon walls: banded red strata; floor in deep shadow
    sb = 0.5 + 0.5 * np.sin(sd * 4.2 + fbm(p, 30, 3, offset=541.0) * 4.0)
    strata = np.array([0.50, 0.22, 0.13], np.float32) * (1 - sb[..., None]) + np.array([0.72, 0.46, 0.30], np.float32) * sb[..., None]
    col = col * (1 - 0.92 * sc[..., None]) + strata * (0.92 * sc[..., None])
    col = col * (1 - 0.9 * sfloor[..., None]) + np.array([0.07, 0.035, 0.03], np.float32) * (0.9 * sfloor[..., None])
    # the clearing round the World Tree
    cl3 = clearing[..., None] * (1 - water[..., None])
    col = col * (1 - 0.7 * cl3) + np.array([0.30, 0.40, 0.19], np.float32) * (0.85 + 0.3 * roots[..., None]) * (0.7 * cl3)
    rcol = np.array([0.16, 0.30, 0.42], np.float32) * (1 - ws[..., None]) + np.array([0.30, 0.44, 0.48], np.float32) * ws[..., None]
    col = col * (1 - rv[..., None] * 0.9 * RIVER_BAKE) + rcol * (rv[..., None] * 0.9 * RIVER_BAKE)
    # ocean
    d = np.maximum(-h, 0)
    sh = np.array([0.16, 0.40, 0.46], np.float32); md = np.array([0.07, 0.25, 0.40], np.float32); dp = np.array([0.03, 0.11, 0.24], np.float32)
    a1 = ss(0.03, 0.30 + 0.15 * fbm(p, 14, 3, offset=121.0), d)[..., None]; a2 = ss(0.5, 3.5, d)[..., None]
    oc = sh * (1 - a1) + md * a1; oc = oc * (1 - a2) + dp * a2
    icecold = ss(0.0, -0.12, T + 0.10 * fbm(p, 12, 4, offset=111.0))[..., None]  # polar sea ice
    oc = oc * (1 - icecold) + np.array([0.84, 0.88, 0.92], np.float32) * icecold
    pk = ss(-450, -60, Fn) * wn * ss(-0.15, 0.25, fbm(p, 9, 4, offset=341.0)) * (F < 0)
    floes = ss(-0.05, 0.15, fbm(p, 140, 3, offset=351.0)) * pk
    oc = oc * (1 - floes[..., None] * 0.85) + np.array([0.82, 0.87, 0.92], np.float32) * (floes[..., None] * 0.85)
    lakec = np.array([0.10, 0.28, 0.40], np.float32)
    wat = ss(-6, 6, -F)[..., None]
    col = col * (1 - wat) + oc * wat
    col = col * (1 - lk[..., None]) + lakec * lk[..., None]
    # explored veil
    ne = fbm(p, 9, 4, offset=101.0)
    ev = dout + 520 * ne - 150
    explored = 1 - ss(110, 620, ev)
    explored = np.maximum(explored, np.clip(ez * 1.15 - 0.05 + 0.3 * ne, 0, 1) * (1 - ss(40, 140, ed) * (1 - ez)))
    explored = np.maximum(explored, np.clip(ssamp('explored', mxc, myc) + 0.25 * ne, 0, 1) * ws)
    dref = np.arccos(np.clip(p[0] * NREF[0] + p[1] * NREF[1] + p[2] * NREF[2], -1, 1)) * R
    en = 1 - ss(1500, 3800, dref + 700 * ne)
    explored = np.maximum(explored, en * ss(-450, 0, Fn) * wn)
    lv = samp(lava, mxc, myc, border=cv2.BORDER_CONSTANT)
    flat = np.clip(water + icecold[..., 0] * (F < 0), 0, 1)
    return dict(h=h, col=np.clip(col, 0, 1).astype(np.float32), water=np.clip(water - icecold[..., 0] * (F < 0) - floes * 0.9, 0, 1).astype(np.float32),
                flat=flat.astype(np.float32), explored=explored.astype(np.float32), lava=(fden * (F > 0)).astype(np.float32), F=F.astype(np.float32))


def run_grid(Wg, Hg, kind, chunk=128):
    out = {}
    for r0 in range(0, Hg, chunk):
        r1 = min(Hg, r0 + chunk)
        if kind == 'global':
            jj, ii = np.meshgrid(np.arange(Wg), np.arange(r0, r1))
            lon = (jj + 0.5) / Wg * 2 * np.pi - np.pi
            lat = np.pi / 2 - (ii + 0.5) / Hg * np.pi
            p = (np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon))
            p = tuple(a.astype(np.float32) for a in p)
            mx, my = map_from_p(p)
        else:
            jj, ii = np.meshgrid(np.arange(Wg), np.arange(r0, r1))
            x0, y0, x1, y1 = (0, 0, W0, H0) if kind == 'region' else SRECT if kind == 'south' else ERECT
            mx = (x0 + (jj + 0.5) / Wg * (x1 - x0)).astype(np.float32); my = (y0 + (ii + 0.5) / Hg * (y1 - y0)).astype(np.float32)
            v = p_from_map(mx, my)
            p = (v[..., 0].astype(np.float32), v[..., 1].astype(np.float32), v[..., 2].astype(np.float32))
            lat = np.arcsin(np.clip(p[1], -1, 1))
        res = compute(p, lat, mx, my, detail=1.0 if kind == 'global' else 1.6)
        for k, v in res.items():
            out.setdefault(k, []).append(v)
        log(kind, r1, '/', Hg)
    return {k: np.concatenate(v, 0) for k, v in out.items()}


def normals(h, flat, dxkm, dykm, ex):
    hh = np.where(flat > 0.5, np.maximum(h, 0), h) * (1 - flat) + 0 * flat
    gy, gx = np.gradient(hh)
    gx = gx / dxkm; gn = -gy / dykm
    n = np.stack([-ex * gx, -ex * gn, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n


def hillshade(n):
    L = np.array([-0.55, 0.6, 0.58]); L /= np.linalg.norm(L)
    return np.clip((n * L).sum(-1), 0, 1)


def save_rgb(a, path, q=90):
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path, quality=q, subsampling=0 if q >= 90 else 2)


def finish(res, dxkm, dykm, prefix, ex=14.0):
    n = normals(res['h'], res['flat'], dxkm, dykm, ex)
    hs = hillshade(n)
    land = 1 - res['flat']
    shade = 1 + (hs / 0.80 - 1) * 0.48 * land  # soft baked relief
    col = res['col'] * shade[..., None]
    save_rgb(col, f'out/{prefix}_albedo.jpg', 88)
    save_rgb(n * 0.5 + 0.5, f'out/{prefix}_normal.jpg', 90)
    return col, n


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which in ('all', 'global'):
        Wg, Hg = 4096, 2048
        res = run_grid(Wg, Hg, 'global')
        lat = np.pi / 2 - (np.arange(Hg) + 0.5) / Hg * np.pi
        dx = (2 * np.pi * R * np.maximum(np.cos(lat), 0.03) / Wg)[:, None]
        finish(res, dx, np.pi * R / Hg, 'global')
        aux = np.stack([res['water'], res['explored'], res['lava']], -1)
        aux = cv2.resize(aux, (2048, 1024), interpolation=cv2.INTER_AREA)
        save_rgb(aux, 'out/global_aux.png', 100)
        Image.fromarray((np.clip(aux, 0, 1) * 255).astype(np.uint8)).save('out/global_aux.png')
        np.save('out/global_F.npy', cv2.resize(res['F'], (1024, 512)))
        log('global done', (res['F'] > 0).mean())
    if which in ('all', 'region'):
        Wr = 3072; Hr = int(round(Wr * H0 / W0))
        res = run_grid(Wr, Hr, 'region')
        kmpx = KMPX * W0 / Wr
        finish(res, kmpx, kmpx, 'region')
        sR = Wr / W0
        bd = np.zeros((Hr * 4, Wr * 4), np.uint8)  # supersampled dots
        for x, y in dots:
            cv2.circle(bd, (int(x * sR * 4), int(y * sR * 4)), int(1.9 * sR * 4), 255, -1, cv2.LINE_AA)
        bd = cv2.resize(bd, (Wr, Hr), interpolation=cv2.INTER_AREA)
        aux = np.stack([(res['water'] * 255).astype(np.uint8), bd, (res['lava'] * 255).astype(np.uint8)], -1)
        Image.fromarray(aux).save('out/region_aux.png', optimize=True)
        log('region done')
    if which in ('all', 'east'):
        x0, y0, x1, y1 = ERECT
        We = 1152; He = int(round(We * (y1 - y0) / (x1 - x0)))
        res = run_grid(We, He, 'east')
        kmpx = KMPX * (x1 - x0) / We
        finish(res, kmpx, kmpx, 'east')
        aux = np.stack([(res['water'] * 255).astype(np.uint8), (res['explored'] * 255).astype(np.uint8), (res['lava'] * 255).astype(np.uint8)], -1)
        Image.fromarray(aux).save('out/east_aux.png', optimize=True)
        log('east done', We, He)
    if which in ('all', 'south'):
        x0, y0, x1, y1 = SRECT
        Ws = 2048; Hs = int(round(Ws * (y1 - y0) / (x1 - x0)))
        res = run_grid(Ws, Hs, 'south')
        kmpx = KMPX * (x1 - x0) / Ws
        finish(res, kmpx, kmpx, 'south')
        aux = np.stack([(res['water'] * 255).astype(np.uint8), np.zeros(res['water'].shape, np.uint8), (res['lava'] * 255).astype(np.uint8)], -1)
        Image.fromarray(aux).save('out/south_aux.png', optimize=True)
        log('south done', Ws, Hs)
