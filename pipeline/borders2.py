"""Clean kingdom borders: traced from the map's dotted lines, closed into continuous
lines, used to partition the land into realms. Outputs the border-line channel (aux G)
and a realm-colour edge band texture for the main map region and the southern region."""
import numpy as np, cv2, json, sys
from PIL import Image
from scipy import ndimage as ndi

W0, H0 = 2576, 1406
chains = json.load(open('src/chains.json'))
C = lambda i: [tuple(p) for p in chains[i]]
R = lambda l: list(reversed(l))

# ---- border lines in map px (each runs coast-to-coast or junction-to-junction)
J_ul = (800, 900)          # junction on the Ul'satyr massif
CASTLE = (985, 725)        # castle junction north of the owl realm
J2 = tuple(max(chains[4], key=lambda q: q[1]))           # junction west of Pojhyz
LINES = [
    # dragon realm | north realm  (north coast -> castle)
    [(720, 318)] + C(1) + [(840, 525)] + C(3) + C(7) + [CASTLE],
    # dragon | owl  (from the line above down to the massif)
    [(892, 640)] + C(5) + [(812, 850), J_ul],
    # dragon | Mercia  (west coast -> massif)
    [(205, 742), (300, 748)] + R(C(11)) + [(420, 790), (470, 815)] + C(15) + [(735, 862), J_ul],
    # Mercia | sea-lion realm  (massif -> Mercian bay)
    [J_ul, (792, 950), (775, 988), (735, 988), (690, 992)],
    # owl | sea-lion (massif -> great inlet, south of Ul'satyr)
    [J_ul, (845, 955), (905, 968), (935, 978)],
    # owl | north realm east part: castle -> inlet
    [CASTLE] + C(12) + [(952, 845)],
    # north realm | Thanemarchs/lion  (castle -> Lyrandor inlet)
    [CASTLE] + R(C(9)) + R(C(6)) + [(1218, 625)],
    # lion enclave west / east
    [(1045, 735), (1055, 790)] + C(13) + [(1040, 930), (1060, 972)],
    [(1112, 715), (1115, 790)] + C(14) + [(1120, 930), (1135, 978)],
    # lion | axe ; Thanemarchs south
    C(20) + [(1159, 947)],
    C(19) + [(1350, 936)] + R(C(16)),
    # Thanemarchs | Lyrandor (round the head of the inlet)
    [(1200, 650), (1262, 702), (1320, 742)],
    # Thanemarchs | griffin realm (east edge)
    [(1322, 740), (1338, 800), (1340, 870), (1340, 936)],
    # Lyrandor south border
    [(1318, 742)] + C(10) + [(1604, 759)],
    # Lyrandor east (castle -> coast)
    [(1650, 628)] + C(8) + [(1604, 759)],
    # griffin | black eagle  (vertical)
    [(1604, 759), (1603, 800), (1601, 837)],
    # black eagle north: Lyrandor castle -> junction J2 -> Jarnfolk sea shore
    [(1604, 759)] + R(C(4)) + [(2015, 630)],
    # Pojhyz west: J2 -> south
    [J2] + C(17) + [(1915, 1050), (1935, 1120), (1950, 1155)],
    # southern plains | black eagle / Skycrown line
    [(1460, 860), (1500, 895)] + C(18) + [(1680, 1045)] + C(22) + C(23) + [(1935, 1120)],
    # axe realm east & south
    [(1131, 977), (1100, 1005), (1090, 1068)] + C(21) + [(990, 1102)],
    # plains | Scar lands (south to map edge)
    [(1950, 1155)] + C(24) + [(1850, 1420)],
    # Pojhyz | Scar lands (east to map edge)
    [(1950, 1155)] + C(25) + [(2585, 1310)],
    # Pojhyz north (lake shore -> Jutun -> east edge)
    [(2015, 630), (2025, 560), (2045, 492), (2200, 500), (2329, 510)] + C(2) + [(2585, 566)],
    # Jutun | Yrdril's Breath
    C(0) + [(2345, 380), (2335, 505)],
    [(2310, -10), C(0)[0]],
    # Jarnfolk | Jutun
    [(2070, 160), (2110, 80), (2135, -10)],
    # Free Cities of Lyse
    [(836, 1210), (842, 1150), (845, 1095), (890, 1072), (940, 1085), (985, 1082)],
    # Elsvere (Feywilds) | southern plains
    [(985, 1190), (1060, 1182), (1150, 1185), (1240, 1196), (1330, 1210), (1395, 1238), (1425, 1268)],
    [(1650, 1330), (1690, 1358), (1712, 1420)],
]


def _dense(L, step=2.0):
    out = []
    for a, b in zip(L[:-1], L[1:]):
        a = np.array(a, float); b = np.array(b, float); n = max(1, int(np.hypot(*(b - a)) / step))
        for k in range(n): out.append(a + (b - a) * k / n)
    out.append(np.array(L[-1], float)); return np.array(out)


def close_lines(lines, land, snap=34, reach=90):
    """snap loose ends onto neighbouring lines, or run them out to the sea"""
    lines = [list(map(tuple, L)) for L in lines]
    for it in range(2):
        dense = [_dense(L) for L in lines]
        for i, L in enumerate(lines):
            for end in (0, -1):
                p = np.array(L[end], float)
                q = np.array(L[1 if end == 0 else -2], float)
                best = None
                for j, D in enumerate(dense):
                    if j == i: continue
                    dd = np.hypot(*(D - p).T); k = int(np.argmin(dd))
                    if dd[k] < snap and (best is None or dd[k] < best[0]): best = (dd[k], tuple(D[k]))
                # own line too (for loops) is ignored
                if best and best[0] > 0.5:
                    if end == 0: L.insert(0, best[1])
                    else: L.append(best[1])
                    continue
                if best: continue
                # not near a line: walk outward until water
                dvec = p - q; dvec /= (np.hypot(*dvec) + 1e-9)
                x, y = p
                if not (0 <= int(y) < H0 and 0 <= int(x) < W0) or not land[int(y), int(x)]:
                    continue
                for s in range(1, reach):
                    xx, yy = p + dvec * s
                    if not (0 <= int(yy) < H0 and 0 <= int(xx) < W0): break
                    if not land[int(yy), int(xx)]:
                        e = tuple(p + dvec * (s + 6))
                        if end == 0: L.insert(0, e)
                        else: L.append(e)
                        break
            lines[i] = L
    return lines


REALMS = [  # name, seed (map px), colour
    ('Fallen Kingdom of Mercia', (480, 960), (190, 48, 48)),
    ('dragon realm', (640, 640), (40, 150, 140)),
    ('owl realm', (880, 760), (210, 160, 50)),
    ('north realm', (1000, 560), (90, 110, 200)),
    ('sea-lion realm', (770, 1060), (40, 160, 110)),
    ('Free Cities of Lyse', (895, 1150), (235, 200, 60)),
    ('lion enclave', (1085, 860), (225, 120, 40)),
    ('Dwarven Thanemarchs', (1230, 830), (150, 160, 175)),
    ('axe realm', (1050, 1030), (150, 95, 60)),
    ('Duchies of Lyrandor', (1450, 600), (60, 90, 230)),
    ('griffin realm', (1440, 815), (150, 70, 200)),
    ('wyvern realm', (1745, 690), (200, 80, 150)),
    ('black eagle realm', (1700, 900), (60, 60, 60)),
    ('southern plains', (1560, 1120), (200, 200, 215)),
    ('Elsvere (Feywilds)', (1250, 1320), (70, 200, 120)),
    ('Tzardom of Pojhyz', (2150, 780), (170, 50, 30)),
    ('Scar lands', (2150, 1290), (120, 110, 120)),
    ('Lands of the Jutun', (2185, 380), (120, 190, 235)),
    ("Yrdril's Breath", (2470, 250), (200, 235, 245)),
    ('Wilds of the Jarnfolk', (1850, 60), (50, 120, 160)),
]


def render(lines, realms, land, x0, y0, sx, sy, Wt, Ht, name):
    """rasterise lines + realm bands on a grid; map px -> grid px via (x-x0)*sx"""
    up = 4
    big = np.zeros((Ht * up, Wt * up), np.uint8)
    bar = np.zeros((Ht, Wt), np.uint8)
    for L in lines:
        q = np.array([((x - x0) * sx * up, (y - y0) * sy * up) for x, y in L], np.int32)
        cv2.polylines(big, [q], False, 255, max(2, int(round(1.8 * sx * up))), cv2.LINE_AA)
        q2 = np.array([((x - x0) * sx, (y - y0) * sy) for x, y in L], np.int32)
        cv2.polylines(bar, [q2], False, 1, 3)
    line = cv2.resize(big, (Wt, Ht), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    line *= land
    comp, n = ndi.label(land & (bar == 0))
    sizes = ndi.sum(np.ones_like(comp), comp, range(1, n + 1))
    owner = np.zeros(n + 1, int) - 1
    for k, (nm, (sx0, sy0), col) in enumerate(realms):
        gx, gy = int((sx0 - x0) * sx), int((sy0 - y0) * sy)
        if 0 <= gx < Wt and 0 <= gy < Ht:
            c = comp[gy, gx]
            if c == 0: print('  seed on barrier/water:', nm)
            elif owner[c] >= 0: print('  shared component:', nm, 'with', realms[owner[c]][0])
            else: owner[c] = k
    big_unowned = [(i + 1, int(sizes[i])) for i in range(n) if owner[i + 1] < 0 and sizes[i] > 3000]
    if big_unowned: print('  unowned components:', big_unowned[:10])
    # fill barrier pixels with nearest component
    idx = ndi.distance_transform_edt(comp == 0, return_distances=False, return_indices=True)
    compf = comp[idx[0], idx[1]] * land
    own = owner[compf]
    dt = cv2.distanceTransform((1 - (line > 0.25)).astype(np.uint8) * 255 // 255, cv2.DIST_L2, 5)
    band = np.exp(-dt / (9.0 * sx / (3072 / 2576))) * land * (own >= 0)
    cols = np.array([r[2] for r in realms] + [(0, 0, 0)], np.float32) / 255
    rgb = cols[own] * band[..., None]
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(f'out/{name}_pol.png', optimize=True)
    return line, own


if __name__ == '__main__':
    LANDSRC = np.load('src/land.npy') & ~np.load('src/lake.npy')
    LINES = close_lines(LINES, LANDSRC)
    json.dump([[list(map(float, p)) for p in L] for L in LINES], open('out/lines_closed.json', 'w'))
    # main region
    Wr, Hr = 3072, 1677
    aux = np.array(Image.open('out/region_aux_dots.png'))
    landr = (aux[..., 0] < 128).astype(np.uint8)
    print('region:')
    line, own = render(LINES, REALMS, landr, 0, 0, Wr / W0, Hr / H0, Wr, Hr, 'region')
    aux[..., 1] = (line * 255).astype(np.uint8)
    Image.fromarray(aux).save('out/region_aux.png', optimize=True)
    # south: Warum | Sarnath
    sys.path.insert(0, '.')
    import gen
    x0, y0, x1, y1 = gen.SRECT
    aux = np.array(Image.open('out/south_aux.png'))
    Hs, Ws = aux.shape[:2]
    lands = (aux[..., 0] < 128).astype(np.uint8)
    WARUM = [[(-215, 1525), (-120, 1552), (-20, 1548), (90, 1560), (210, 1556), (330, 1575), (460, 1568),
              (600, 1590), (740, 1585), (850, 1605), (1010, 1612)]]
    print('south:')
    line, own = render(WARUM, [('Sarnath', (300, 1420), (230, 170, 70)), ('Warum', (300, 1700), (40, 170, 160))],
                       lands, x0, y0, Ws / (x1 - x0), Hs / (y1 - y0), Ws, Hs, 'south')
    aux[..., 1] = (line * 255).astype(np.uint8)
    Image.fromarray(aux).save('out/south_aux.png', optimize=True)
    # preview of the main region
    a = np.array(Image.open('out/region_albedo.jpg')).astype(np.float32) / 255
    pol = np.array(Image.open('out/region_pol.png')).astype(np.float32) / 255
    lr = np.array(Image.open('out/region_aux.png'))[..., 1:2].astype(np.float32) / 255
    pb = pol.max(-1, keepdims=True)
    v = a * (1 - pb * 0.5) + pol * 0.5
    v = v * (1 - lr * 0.9)
    Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8)).resize((1536, 838)).save('out/borders_prev.jpg')
