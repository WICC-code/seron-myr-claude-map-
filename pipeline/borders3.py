"""v7 borders: organic, dotted, more small kingdoms.
Named realms keep their extent (eroded masks as markers); unnamed lands are split among
many seeds. A watershed over a 'border likelihood' field (rivers, mountain crests, smooth
noise) lets frontiers settle along rivers and ridges and wander elsewhere."""
import numpy as np, cv2, json, sys
from PIL import Image
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.morphology import skeletonize

W0, H0 = 2576, 1406
rng = np.random.default_rng(11)
land = np.load('src/land.npy') & ~np.load('src/lake_v9.npy')
river = np.load('src/river_v9.npy')
old = np.load('src/realm_old.npy')

sys.path.insert(0, '.')
import importlib.util
spec = importlib.util.spec_from_file_location('b2', 'borders2.py'); b2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b2)
REALMS = b2.REALMS
import gen  # for the mountain field
mtn = gen.mtn[gen.PAD:gen.PAD + H0, gen.PAD:gen.PAD + W0]


def smooth_noise(shape, sigma, seed):
    r = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    r = cv2.GaussianBlur(r, (0, 0), sigma); return r / (r.std() + 1e-6)


def likelihood(land, river, mtn, shape, seed=0):
    dr = cv2.distanceTransform((~river).astype(np.uint8), cv2.DIST_L2, 5)
    img = 1.3 * np.exp(-dr / 4.0) + 0.7 * np.clip(mtn / 3.0, 0, 1)
    img += 0.6 * smooth_noise(shape, 30, seed + 1) + 0.22 * smooth_noise(shape, 7, seed + 2)
    return img.astype(np.float32)


def poisson(mask, spacing, tries=4000):
    ys, xs = np.nonzero(mask)
    pts = []
    for _ in range(tries):
        k = rng.integers(len(xs)); p = (xs[k], ys[k])
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > spacing ** 2 for q in pts): pts.append(p)
    return pts


def dots_from_labels(lab, land, minor_pairs=set(), spacing=14.0):
    """boundary between different labels -> evenly spaced dots (x, y, minor)"""
    b = np.zeros(lab.shape, bool); pairs = {}
    for dy, dx in ((0, 1), (1, 0)):
        a = lab[:lab.shape[0] - dy, :lab.shape[1] - dx]; c = lab[dy:, dx:]
        m = (a != c) & (a > 0) & (c > 0)
        b[:lab.shape[0] - dy, :lab.shape[1] - dx] |= m
    sk = skeletonize(cv2.dilate(b.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & land
    ys, xs = np.nonzero(sk)
    order = rng.permutation(len(xs))
    grid = {}
    out = []
    cs = spacing
    for k in order:
        x, y = xs[k], ys[k]
        gx, gy = int(x // cs), int(y // cs)
        ok = True
        for ix in (gx - 1, gx, gx + 1):
            for iy in (gy - 1, gy, gy + 1):
                for (qx, qy) in grid.get((ix, iy), ()):
                    if (qx - x) ** 2 + (qy - y) ** 2 < spacing ** 2: ok = False; break
                if not ok: break
            if not ok: break
        if not ok: continue
        grid.setdefault((gx, gy), []).append((x, y))
        # minor if both sides belong to a minor pair
        win = lab[max(0, y - 3):y + 4, max(0, x - 3):x + 4]
        u = tuple(sorted(set(win[win > 0].tolist())))
        out.append((x, y, u in minor_pairs))
    return out


def draw_dots(dots, Wt, Ht, sx, sy, x0=0, y0=0, r_major=2.7, r_minor=1.9):
    up = 4
    big = np.zeros((Ht * up, Wt * up), np.uint8)
    for x, y, minor in dots:
        r = (r_minor if minor else r_major) * sx * up
        cv2.circle(big, (int((x - x0) * sx * up), int((y - y0) * sy * up)), max(1, int(round(r))), 255, -1, cv2.LINE_AA)
    return cv2.resize(big, (Wt, Ht), interpolation=cv2.INTER_AREA)


if __name__ == '__main__':
    name = {nm: k for k, (nm, _, _) in enumerate(REALMS)}
    FIXED = {'Fallen Kingdom of Mercia': 42, 'Free Cities of Lyse': 3, 'Dwarven Thanemarchs': 34,
             'Elsvere (Feywilds)': 60, 'Tzardom of Pojhyz': 75, 'Lands of the Jutun': 75,
             "Yrdril's Breath": 75, 'Wilds of the Jarnfolk': 70}
    markers = np.zeros(land.shape, np.int32)
    nid = 1
    info = []
    for nm, er in FIXED.items():
        m = (old == name[nm]).astype(np.uint8)
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er + 1, 2 * er + 1))) > 0
        markers[m] = nid; info.append((nid, nm)); nid += 1
    # Lyse's towns are held by Lyse
    LYSE_PTS = [(905, 1205), (860, 1123), (890, 1168), (990, 1209), (1030, 1190), (932, 1138), (945, 1212)]
    lyse_id = [i for i, n2 in info if n2 == 'Free Cities of Lyse'][0]
    for x, y in LYSE_PTS: cv2.circle(markers, (x, y), 9, lyse_id, -1)
    # Lyrandor held as one realm first, split into duchies in a second pass
    ly = (old == name['Duchies of Lyrandor']).astype(np.uint8)
    ly = cv2.erode(ly, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))) > 0
    markers[ly] = nid; LY = nid; info.append((nid, 'Duchies of Lyrandor')); nid += 1
    dseeds = [(1470, 430), (1420, 640), (1580, 690)]
    duchy_ids = []
    # unnamed lands -> many small kingdoms
    unnamed = np.isin(old, [name[n] for n in ['dragon realm', 'owl realm', 'north realm', 'sea-lion realm', 'lion enclave',
                                               'axe realm', 'griffin realm', 'wyvern realm', 'black eagle realm',
                                               'southern plains', 'Scar lands']])
    core = cv2.erode(unnamed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))) > 0
    seeds = [s for (nm, s, _) in REALMS if nm in ('dragon realm', 'owl realm', 'sea-lion realm', 'lion enclave', 'axe realm',
                                                  'griffin realm', 'wyvern realm', 'black eagle realm')]
    seeds = [s for s in seeds if core[s[1], s[0]] or unnamed[s[1], s[0]]]
    seeds += [p for p in [(850, 1000), (770, 1060), (800, 960), (1010, 690), (960, 950), (1160, 1110), (1400, 1010), (1280, 1150)] if unnamed[p[1], p[0]]]
    extra = poisson(core, 140)
    allp = list(seeds)
    for p in extra:
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > 120 ** 2 for q in allp): allp.append(p)
    for (x, y) in allp:
        cv2.circle(markers, (int(x), int(y)), 6, nid, -1); info.append((nid, 'small kingdom')); nid += 1
    markers[~land] = 0
    img = likelihood(land, river, mtn, land.shape)
    lab = watershed(img, markers, mask=land, compactness=0.0006)
    # Lyse and Mercia keep their footprint: trim overflow and hand it to the neighbours
    for nm, slack in (('Free Cities of Lyse', 14), ('Fallen Kingdom of Mercia', 45)):
        rid = [i for i, n2 in info if n2 == nm][0]
        allow = cv2.dilate((old == name[nm]).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * slack + 1,) * 2)) > 0
        if nm == 'Free Cities of Lyse':
            for x, y in LYSE_PTS: cv2.circle(allow.view(np.uint8), (x, y), 30, 1, -1)
        over = (lab == rid) & ~allow
        if over.any():
            keepm = (lab > 0) & (lab != rid)
            idx = ndi.distance_transform_edt(~keepm, return_distances=False, return_indices=True)
            lab[over] = lab[idx[0], idx[1]][over]
    # second pass: duchies inside Lyrandor
    lym = lab == LY
    dm = np.zeros(land.shape, np.int32)
    for k, (x, y) in enumerate(dseeds):
        cv2.circle(dm, (x, y), 6, nid, -1); info.append((nid, f'Lyrandor duchy {k + 1}')); duchy_ids.append(nid); nid += 1
    dm[~lym] = 0
    sub = watershed(likelihood(land, river, mtn, land.shape, seed=9), dm, mask=lym, compactness=0.0006)
    lab[lym] = sub[lym]
    # merge slivers and crumbs into the neighbour they share most border with
    fixed_ids = {i for i, nm in info if nm != 'small kingdom'}
    for it in range(3):
        areas = np.bincount(lab.ravel(), minlength=nid + 1)
        changed = False
        for r in range(1, nid + 1):
            if r in fixed_ids or areas[r] == 0 or areas[r] > 26000: continue
            m = lab == r
            per = (m & ~(cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)).sum()
            if areas[r] > 6500 and areas[r] / max(per, 1) > 13: continue
            ring = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            nb = lab[ring & ~m]; nb = nb[nb > 0]
            if len(nb) == 0: continue
            cnt = np.bincount(nb)
            for keep in [i for i, nm in info if nm in ('Free Cities of Lyse', 'Fallen Kingdom of Mercia')]:
                if keep < len(cnt) and cnt.sum() > cnt[keep]: cnt[keep] = 0
            tgt = cnt.argmax(); lab[m] = tgt; changed = True
        if not changed: break
    # realm 7 (south-east of Mercia) belongs to Mercia
    mid = [i for i, n2 in info if n2 == 'Fallen Kingdom of Mercia'][0]
    for x, y in [(776, 1095)]:
        r7 = lab[y, x]
        if r7 != mid: lab[lab == r7] = mid
    # Skycrown is a mountain, not a kingdom: its land goes to the neighbouring realms
    sk = lab[1062, 1548]
    if sk > 0 and sk not in fixed_ids:
        m = lab == sk
        keepm = (lab > 0) & ~m
        idx = ndi.distance_transform_edt(~keepm, return_distances=False, return_indices=True)
        lab[m] = lab[idx[0], idx[1]][m]
    # keep islands / unclaimed lands unbordered
    print('realms:', nid - 1, ' small kingdoms:', len(allp))
    minor = set()
    for a in duchy_ids:
        for b in duchy_ids:
            if a < b: minor.add((a, b))
    dots = dots_from_labels(lab, land, minor)
    np.save('src/realm_v7.npy', lab.astype(np.int16))
    json.dump(info, open('out/realm_info.json', 'w'))
    json.dump([[int(x), int(y), bool(m)] for x, y, m in dots], open('out/dots_v7.json', 'w'))
    print('dots:', len(dots))
    # region texture channel
    Wr, Hr = 3072, 1677
    aux = np.array(Image.open('out/region_aux_dots.png'))
    g = draw_dots(dots, Wr, Hr, Wr / W0, Hr / H0)
    wat = aux[..., 0] > 128
    g[wat] = 0
    aux[..., 1] = g
    Image.fromarray(aux).save('out/region_aux.png', optimize=True)
    # preview
    rngc = np.random.default_rng(5); cols = rngc.integers(60, 230, (nid + 1, 3)).astype(np.uint8); cols[0] = 20
    a = np.array(Image.open('src/map.jpg').convert('RGB')).astype(np.float32)
    pv = (a * 0.45 + cols[lab] * 0.55).astype(np.uint8)
    for x, y, m in dots: cv2.circle(pv, (x, y), 2 if m else 3, (0, 0, 0), -1)
    Image.fromarray(pv).resize((1288, 703)).save('out/v7_realms.png')
    Image.fromarray(pv).crop((150, 300, 1450, 1250)).save('out/v7_realms_w.png')


def south_borders():
    import south as SOUTH
    SL = SOUTH.build(rivers='drawn')
    landc = SL['sdf'] > 0
    rivc = SL['river'] > 0.3
    mt = SL['mtn']
    cv_ = lambda x, y: (int((x - SOUTH.SX0) / SOUTH.SS), int((y - SOUTH.SY0) / SOUTH.SS))
    mk = np.zeros(landc.shape, np.int32)
    seeds = {1: [(100, 1770), (230, 1745), (330, 1725), (385, 1712)],               # Warum (western half only)
             2: [(-200, 1380), (100, 1420), (350, 1440), (600, 1470), (850, 1560), (820, 1730), (1050, 1700), (-100, 1520),
                 (560, 1690), (600, 1820), (520, 1590)],   # Sarnath
             3: [(150, 2080), (550, 2250), (900, 2150), (1150, 2050), (600, 2900)]}   # Subu and beyond
    for k, pts in seeds.items():
        for x, y in pts: cv2.circle(mk, cv_(x, y), 4, k, -1)
    mk[~landc] = 0
    img = likelihood(landc, rivc, mt, landc.shape, seed=21)
    lab = watershed(img, mk, mask=landc, compactness=0.006)
    # only Warum's frontier is drawn
    lab2 = np.where(lab == 1, 1, np.where(lab > 0, 2, 0))
    d = dots_from_labels(lab2, landc, spacing=14.0 / SOUTH.SS)
    dm = [(x * SOUTH.SS + SOUTH.SX0, y * SOUTH.SS + SOUTH.SY0, False) for x, y, m in d]
    x0, y0, x1, y1 = gen.SRECT
    aux = np.array(Image.open('out/south_aux.png'))
    Hs, Ws = aux.shape[:2]
    g = draw_dots(dm, Ws, Hs, Ws / (x1 - x0), Hs / (y1 - y0), x0, y0)
    g[aux[..., 0] > 128] = 0
    aux[..., 1] = g
    Image.fromarray(aux).save('out/south_aux.png', optimize=True)
    pv = np.zeros(landc.shape + (3,), np.uint8); pv[lab == 1] = (60, 170, 160); pv[lab == 2] = (220, 170, 80); pv[lab == 3] = (40, 110, 50)
    for x, y, m in d: cv2.circle(pv, (int(x), int(y)), 2, (0, 0, 0), -1)
    Image.fromarray(pv).save('out/v7_south.png')
    print('south dots', len(d))


if __name__ == '__main__':
    south_borders()
