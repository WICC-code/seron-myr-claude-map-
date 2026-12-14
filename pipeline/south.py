"""Hand-designed southern continent: Sarnath (north desert), Warum (gulf coast kingdom),
Subu (equatorial jungle + great river), and a southern wasteland. Coordinates are map px
(same space as the uploaded map, extended beyond its bottom edge)."""
import numpy as np, cv2, os
from noise import perlin

KMPX = 500 / 264.0
SX0, SY0, SX1, SY1 = -1000, 1150, 1700, 3700
SS = 2.0  # map px per canvas px
CW, CH = int((SX1 - SX0) / SS), int((SY1 - SY0) / SS)


def cv(pts):
    return np.array([((x - SX0) / SS, (y - SY0) / SS) for x, y in pts], np.int32)


def poly_mask(pts, blur_px=0):
    m = np.zeros((CH, CW), np.float32)
    cv2.fillPoly(m, [cv(pts)], 1.0)
    if blur_px: m = cv2.GaussianBlur(m, (0, 0), blur_px / SS)
    return m


def wiggle(pts, amp, seed, step=12):
    """densify a polyline and add smooth perpendicular meander"""
    out = []
    pts = np.array(pts, float)
    s_acc = 0.0
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        L = np.hypot(*(b - a)); n = max(2, int(L / step))
        d = (b - a) / L; nrm = np.array([-d[1], d[0]])
        for k in range(n):
            t = k / n; s = s_acc + t * L
            off = amp * (perlin(np.array([s / 140.0]), np.array([seed]), np.array([0.5]))[0] * 1.6
                         + 0.5 * perlin(np.array([s / 45.0]), np.array([seed + 3]), np.array([0.5]))[0])
            out.append(a + d * t * L + nrm * off)
        s_acc += L
    out.append(pts[-1])
    return out


CONTINENT = [(-350, 1300), (-100, 1270), (0, 1290), (100, 1300), (400, 1395), (819, 1402), (870, 1500), (960, 1620),
             (1100, 1700), (1230, 1790), (1300, 1960), (1250, 2120), (1320, 2280), (1270, 2450), (1160, 2600),
             (1090, 2800), (960, 2980), (790, 3150), (610, 3300), (440, 3390), (300, 3340), (210, 3190), (110, 3030),
             (-30, 2860), (-160, 2660), (-310, 2460), (-490, 2290), (-610, 2130), (-560, 1960), (-430, 1900),
             (-180, 1890), (30, 1830), (70, 1720), (-80, 1590), (-280, 1490), (-380, 1400)]


def build(rivers='auto'):
    land = poly_mask(CONTINENT)
    a = cv2.distanceTransform((land > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    b = cv2.distanceTransform((land <= 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    sdf = np.clip((a - b) * SS * KMPX, -700, 700).astype(np.float32)
    valid = np.zeros((CH, CW), np.float32); valid[3:-3, 3:-3] = 1
    valid = cv2.GaussianBlur(valid, (0, 0), 60 / SS)
    valid = np.clip((valid - 0.5) * 2.2, 0, 1)

    desert = poly_mask([(-100, 1250), (850, 1250), (1150, 1700), (1050, 1850), (760, 1890), (430, 1890), (230, 1840), (170, 1700), (60, 1590), (-60, 1440)], 60)
    # Warum: green only along the gulf shore, the river delta and an oasis at Was'azin
    fertile = poly_mask([(-300, 1520), (-120, 1560), (40, 1640), (110, 1730), (130, 1840), (40, 1900), (-200, 1935), (-60, 1700)], 35)
    rib = np.zeros((CH, CW), np.float32)
    cv2.polylines(rib, [cv([(25, 1785), (70, 1800), (150, 1880), (260, 1960), (400, 2020), (540, 2080)])], False, 1.0, int(60 / SS))
    rib = cv2.GaussianBlur(rib, (0, 0), 22 / SS)
    oasis = np.zeros((CH, CW), np.float32); cv2.circle(oasis, tuple(int(v) for v in cv([(385, 1712)])[0]), int(22 / SS), 1.0, -1)
    oasis = cv2.GaussianBlur(oasis, (0, 0), 10 / SS)
    fertile = np.clip(np.maximum(fertile, np.maximum(rib, oasis)), 0, 1)
    desert = desert * (1 - fertile)
    jungle = poly_mask([(-520, 1980), (120, 1930), (450, 1930), (900, 1900), (1260, 1930), (1270, 2500), (1020, 2660),
                        (520, 2720), (20, 2620), (-380, 2380), (-620, 2120)], 85)
    waste = poly_mask([(-120, 2720), (1120, 2700), (1020, 3000), (720, 3320), (420, 3420), (160, 3220), (-60, 2930)], 80)
    known = poly_mask([(-520, 1250), (900, 1250), (1020, 1650), (650, 1760), (330, 1990), (0, 2010), (-560, 2010)], 70)

    mtn = np.zeros((CH, CW), np.float32)
    for pts, amp, w in [([(1180, 1860), (1150, 2050), (1185, 2250), (1120, 2450), (1020, 2650)], 2.5, 60),
                        ([(600, 1650), (800, 1690), (1000, 1720)], 1.3, 50),
                        ([(300, 3000), (600, 2950), (800, 2900)], 1.1, 80),
                        ([(-450, 2250), (-300, 2400)], 0.9, 60),
                        # v11: the great western range of Subu
                        ([(-420, 2010), (-335, 2170), (-215, 2340), (-90, 2520), (20, 2700), (110, 2880)], 2.9, 72),
                        ([(-335, 2170), (-200, 2150), (-60, 2190)], 1.4, 45),
                        ([(-90, 2520), (60, 2470), (180, 2500)], 1.2, 45)]:
        c = np.full((CH, CW), 255, np.uint8)
        cv2.polylines(c, [cv(pts)], False, 0, 2)
        d = cv2.distanceTransform(c, cv2.DIST_L2, 5) * SS
        mtn += amp * np.exp(-(d / w) ** 2)

    # rivers drawn 4x supersampled for anti-aliasing
    up = 4
    rv = np.zeros((CH * up, CW * up), np.uint8)
    main = [(1100, 2330), (950, 2280), (820, 2200), (680, 2160), (540, 2080), (400, 2020), (260, 1960), (150, 1880), (70, 1800), (25, 1785)]
    tribs = [([(620, 2560), (560, 2400), (540, 2250), (540, 2080)], 11),
             ([(980, 1900), (850, 2000), (720, 2080), (680, 2160)], 12),
             ([(250, 2450), (300, 2250), (330, 2100), (400, 2020)], 13),
             ([(1050, 2560), (930, 2460), (880, 2330), (820, 2200)], 14),
             ([(-230, 2350), (-60, 2200), (100, 2060), (260, 1960)], 15),
             ([(1190, 2120), (1060, 2180), (950, 2280)], 16)]
    def draw(pts, seed, w_map):
        q = np.array([((x - SX0) / SS * up, (y - SY0) / SS * up) for x, y in wiggle(pts, 22, seed)], np.int32)
        cv2.polylines(rv, [q], False, 255, max(1, int(round(w_map / SS * up))), cv2.LINE_AA)
    draw(main, 7, 5.0)
    for pts, sd in tribs: draw(pts, sd, 2.6)
    rv = cv2.resize(rv, (CW, CH), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    # delta: a few distributaries at the mouth
    for k, end in enumerate([(-10, 1760), (-5, 1815), (20, 1840)]):
        q = cv([(110, 1840), (60, 1800), end])
        tmp = np.zeros_like(rv); cv2.polylines(tmp, [q], False, 1.0, 1, cv2.LINE_AA); rv = np.maximum(rv, tmp * 0.8)

    if rivers != 'drawn' and os.path.exists('src/south_river.npy') and os.environ.get('SOUTH_RIVERS') != 'none':
        rv = np.load('src/south_river.npy').astype(np.float32)
    if os.environ.get('SOUTH_RIVERS') == 'none' and rivers != 'drawn':
        rv = np.zeros_like(rv)
    lake = np.load('src/south_lake.npy').astype(np.float32) if os.path.exists('src/south_lake.npy') and rivers != 'drawn' else np.zeros((CH, CW), np.float32)
    explored = np.clip(known + (1 - known) * (0.55 * jungle + 0.12 * waste), 0, 1)
    return dict(sdf=sdf, valid=valid, desert=desert, fertile=fertile, jungle=jungle, waste=waste, mtn=mtn, river=rv, explored=explored, lake=lake)


if __name__ == '__main__':
    from PIL import Image
    L = build()
    v = np.zeros((CH, CW, 3), np.float32)
    land = L['sdf'] > 0
    v[~land] = (0.1, 0.2, 0.4)
    col = (L['desert'][..., None] * [0.85, 0.72, 0.5] + L['fertile'][..., None] * [0.45, 0.5, 0.25]
           + L['jungle'][..., None] * [0.1, 0.3, 0.12] + L['waste'][..., None] * [0.5, 0.42, 0.36])
    v[land] = np.clip(col[land] + 0.15, 0, 1)
    v += L['mtn'][..., None] * 0.12
    v[L['river'] > 0.3] = (0.2, 0.5, 0.9)
    Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8)).save('out/south_plan.png')
    print(CW, CH)
