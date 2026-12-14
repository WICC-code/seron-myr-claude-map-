"""Procedural city map in the style of the Lyse map: Aurevaux, capital of Lyrandor.
An inland river city: castle crag, an island cathedral, an old walled town, a newer
outer wall, faubourgs, mills, vineyards and fields fading into fog."""
import numpy as np, cv2, math, random, json, sys
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from shapely.geometry import Polygon, LineString, Point, MultiPolygon, box
from shapely.ops import unary_union, split
from shapely import affinity

SEED = 7
rng = np.random.default_rng(SEED); random.seed(SEED)
W, H = 1536, 2048
S = 2                                  # supersample
NAME = sys.argv[1] if len(sys.argv) > 1 else 'Aurevaux'

# ---------------- palette (sampled from the Lyse map) ----------------
FOG = (204, 204, 196); GROUND = (226, 194, 140); GROUND2 = (214, 182, 128)
BLD = (88, 86, 82); BLD_HI = (112, 109, 104); INK = (34, 32, 30)
WATER = (92, 166, 168); WATER_D = (58, 120, 124)
WALL = (104, 100, 94); ROCK = (70, 68, 64)


def P(pts):
    return Polygon(pts).buffer(0)


def noisy_poly(cx, cy, rx, ry, amp=0.12, n=72, seed=0, rot=0.0):
    r = np.random.default_rng(seed); ph = r.uniform(0, 6, 4)
    pts = []
    for k in range(n):
        a = k / n * 2 * math.pi
        f = 1 + amp * (0.6 * math.sin(3 * a + ph[0]) + 0.3 * math.sin(5 * a + ph[1]) + 0.2 * math.sin(9 * a + ph[2]) + 0.1 * math.sin(17 * a + ph[3]))
        x, y = rx * f * math.cos(a), ry * f * math.sin(a)
        c, s = math.cos(rot), math.sin(rot)
        pts.append((cx + x * c - y * s, cy + x * s + y * c))
    return Polygon(pts)


def meander(pts, amp, step=6, seed=0):
    r = np.random.default_rng(seed); ph = r.uniform(0, 6, 3)
    out = []; acc = 0
    pts = np.array(pts, float)
    for a, b in zip(pts[:-1], pts[1:]):
        L = np.hypot(*(b - a)); n = max(2, int(L / step)); d = (b - a) / L; nv = np.array([-d[1], d[0]])
        for k in range(n):
            s = acc + k / n * L
            o = amp * (math.sin(s / 90 + ph[0]) * 0.6 + math.sin(s / 37 + ph[1]) * 0.3 + math.sin(s / 13 + ph[2]) * 0.1)
            out.append(tuple(a + d * k / n * L + nv * o))
        acc += L
    out.append(tuple(pts[-1]))
    return out


# ---------------- geography ----------------
river_line = LineString(meander([(930, -40), (960, 260), (930, 470), (780, 640), (610, 760), (560, 930), (600, 1120), (760, 1240),
                                 (960, 1300), (1060, 1470), (1010, 1700), (900, 1880), (880, 2100)], 9, seed=2))
river = river_line.buffer(30, cap_style=2)
# the island splits the river at the bend
island = noisy_poly(578, 1025, 62, 118, amp=0.10, seed=5, rot=0.08)
river = unary_union([river, island.buffer(26)]).difference(island)
# a mill stream from the west hills and a pond
stream = LineString(meander([(-30, 1500), (150, 1460), (260, 1420), (360, 1330), (470, 1240), (560, 1170)], 7, seed=9)).buffer(7)
pond = noisy_poly(205, 1470, 105, 62, amp=0.14, seed=11, rot=-0.2)
water = unary_union([river, stream, pond])

crag = noisy_poly(395, 600, 190, 140, amp=0.16, seed=21, rot=-0.3)            # castle rock
mont = noisy_poly(1290, 1790, 150, 115, amp=0.2, seed=23, rot=0.4)              # abbey hill
gallows = noisy_poly(1390, 1350, 62, 50, amp=0.22, seed=29)
wilds = [noisy_poly(160, 300, 220, 160, amp=0.25, seed=31), noisy_poly(1380, 260, 200, 150, amp=0.25, seed=33),
         noisy_poly(170, 1880, 200, 120, amp=0.25, seed=35)]

old_wall = noisy_poly(470, 905, 285, 400, amp=0.07, seed=41, rot=0.05)
new_wall = noisy_poly(720, 1040, 556, 640, amp=0.06, seed=43, rot=0.1)
inner_ward = noisy_poly(395, 590, 120, 82, amp=0.05, seed=45, rot=-0.3)

# open spaces
grand_place = Polygon([(470, 1030), (535, 1018), (548, 1080), (480, 1095)])
fish_market = Polygon([(820, 1250), (870, 1262), (858, 1300), (810, 1290)])
cloth_square = Polygon([(860, 900), (930, 892), (940, 945), (868, 952)])
tourney = Point(1090, 1500).buffer(1).buffer(0)
tourney = affinity.scale(Point(1255, 1520).buffer(80), 1.0, 0.55)
tourney = affinity.rotate(tourney, -12)
duchess_garden = noisy_poly(980, 1080, 95, 70, amp=0.08, seed=51, rot=0.3)
cemetery = noisy_poly(330, 1290, 60, 45, amp=0.08, seed=53)
cathedral_close = island.buffer(-14)

# ---------------- roads ----------------
gates = {'lances': (575, 505), 'pilgrim': (1255, 1230), 'water': (735, 1665), 'carters': (175, 1010), 'east': (1085, 540)}
ROADS_MAIN = [
    [(1255, 1230), (1300, 1500), (1290, 1700)],
    [(575, 505), (600, 380), (650, 200), (700, -40)],
    [(1255, 1230), (1400, 1280), (1600, 1320)],
    [(735, 1665), (700, 1820), (640, 2100)],
    [(175, 1010), (60, 1000), (-40, 980)],
    [(1085, 540), (1180, 430), (1300, 300), (1600, 180)],
    # through-routes inside the walls
    [(575, 505), (545, 640), (520, 780), (505, 930), (510, 1050), (560, 1110)],
    [(175, 1010), (330, 1020), (470, 1060)],
    [(548, 1060), (585, 1035), (640, 1030), (710, 1050), (820, 1070), (980, 1150), (1150, 1200), (1255, 1230)],
    [(560, 1110), (620, 1200), (700, 1320), (735, 1500), (735, 1665)],
    [(1085, 540), (1000, 640), (900, 760), (860, 900), (850, 1060)],
    [(700, 1320), (900, 1380), (1050, 1420)],
    [(330, 1020), (300, 1200), (330, 1400), (430, 1600), (600, 1700), (735, 1665)],
]
roads_main = unary_union([LineString(meander(r, 3, seed=60 + i)).buffer(7.5) for i, r in enumerate(ROADS_MAIN)])
# bridges (over the river)
BRIDGES = [((560, 1060), (640, 1032)), ((505, 1020), (450, 1028)), ((870, 640), (790, 560)), ((1060, 1420), (1110, 1470)), ((735, 1230), (790, 1180))]
bridges = unary_union([LineString(b).buffer(8, cap_style=2) for b in BRIDGES])
quays = river.buffer(10).difference(river).intersection(new_wall.buffer(-6))

# ---------------- density: where the city is built ----------------
def density(x, y):
    p = Point(x, y)
    if old_wall.contains(p): return 1.0
    if new_wall.contains(p): return 0.85
    d = new_wall.exterior.distance(p)
    return max(0.0, 0.55 * math.exp(-d / 120))


NO_BUILD = unary_union([water.buffer(4), crag.difference(inner_ward).buffer(2), mont, gallows, grand_place, fish_market, cloth_square,
                        tourney.buffer(6), duchess_garden, cemetery, roads_main, bridges, quays, inner_ward] + wilds)

# ---------------- streets and wards ----------------
def poisson(region, spacing, n_try=6000, bias=None):
    minx, miny, maxx, maxy = region.bounds
    pts = []
    for _ in range(n_try):
        x, y = rng.uniform(minx, maxx), rng.uniform(miny, maxy)
        sp = spacing * (bias(x, y) if bias else 1)
        if not region.contains(Point(x, y)): continue
        if all((x - a) ** 2 + (y - b) ** 2 > sp * sp for a, b in pts): pts.append((x, y))
    return pts


from scipy.spatial import Voronoi
region_all = box(-60, -60, W + 60, H + 60)
built_zone = unary_union([new_wall.buffer(260)]).intersection(box(0, 0, W, H))
seeds = poisson(built_zone, 62, 9000, bias=lambda x, y: 1.0 if new_wall.contains(Point(x, y)) else 1.6)
vor = Voronoi(np.array(seeds + [(-2000, -2000), (4000, -2000), (-2000, 5000), (4000, 5000)]))
cells = []
for i, reg_i in enumerate(vor.point_region[:len(seeds)]):
    reg = vor.regions[reg_i]
    if -1 in reg or not reg: continue
    poly = Polygon([vor.vertices[k] for k in reg]).buffer(0)
    cells.append((seeds[i], poly))


def street_w(c):
    x, y = c
    return 2.2 if old_wall.contains(Point(x, y)) else 3.0


lots = []                                     # building polygons
plazas = []


def subdivide(poly, min_area, gap, depth=0):
    if poly.is_empty or poly.area < 4: return
    if poly.geom_type == 'MultiPolygon':
        for g in poly.geoms: subdivide(g, min_area, gap, depth)
        return
    if poly.area < min_area * rng.uniform(0.6, 1.5) or depth > 14:
        lots.append(poly); return
    mrr = poly.minimum_rotated_rectangle
    c = list(mrr.exterior.coords)
    e1 = np.subtract(c[1], c[0]); e2 = np.subtract(c[2], c[1])
    long_e, short_e = (e1, e2) if np.hypot(*e1) >= np.hypot(*e2) else (e2, e1)
    cen = np.array(poly.centroid.coords[0])
    t = rng.uniform(-0.18, 0.18)
    mid = cen + long_e * t
    nv = short_e / (np.hypot(*short_e) + 1e-9) * 2000
    line = LineString([tuple(mid - nv), tuple(mid + nv)])
    g = gap if depth < 3 else (gap * 0.45 if depth < 5 else 0.0)
    if g > 0:
        parts = poly.difference(line.buffer(g / 2, cap_style=2))
    else:
        try:
            parts = split(poly, line)
        except Exception:
            lots.append(poly); return
    geoms = getattr(parts, 'geoms', [parts])
    if len(geoms) < 2:
        lots.append(poly); return
    for gm in geoms: subdivide(gm, min_area, gap, depth + 1)


for (sx, sy), cell in cells:
    d = density(sx, sy)
    if d < 0.06: continue
    sw = street_w((sx, sy)) * (1 if d > 0.5 else 1.5)
    ward = cell.buffer(-sw).intersection(box(0, 0, W, H)).intersection(new_wall.buffer(-9)).difference(NO_BUILD)
    if ward.is_empty: continue
    if d < 0.5:
        continue
    # occasional small square or courtyard garden
    if d > 0.7 and rng.random() < 0.08 and ward.area > 1500:
        pl = Point(ward.representative_point()).buffer(rng.uniform(9, 15))
        plazas.append(pl); ward = ward.difference(pl.buffer(2))
    subdivide(ward, min_area=rng.uniform(70, 120) if d > 0.7 else rng.uniform(110, 170), gap=2.6 if d > 0.7 else 3.4)
outside = box(0, 0, W, H).difference(new_wall.buffer(14)).difference(NO_BUILD.difference(roads_main)).difference(roads_main.buffer(2))
for i, r in enumerate(ROADS_MAIN):
    ls = LineString(meander(r, 3, seed=60 + i))
    strip = ls.buffer(24).difference(ls.buffer(10)).intersection(outside)
    if strip.is_empty: continue
    for g in getattr(strip, 'geoms', [strip]):
        # houses thin out with distance from the walls
        L = g.length / 2
        for t in np.arange(0, ls.length, 10):
            p = ls.interpolate(t)
            dw_ = new_wall.exterior.distance(p)
            if new_wall.contains(p) or rng.random() > math.exp(-dw_ / 170): continue
            cell = g.intersection(Point(p.x, p.y).buffer(rng.uniform(7, 11)))
            if not cell.is_empty and cell.area > 25: lots.append(cell)
# two hamlets and the carters' faubourg
for k, (hx, hy, rr) in enumerate([(330, 260, 55), (1360, 1050, 45), (95, 1090, 60), (560, 1880, 45)]):
    hz = noisy_poly(hx, hy, rr, rr * 0.7, amp=0.35, seed=300 + k, rot=k).difference(NO_BUILD).difference(new_wall.buffer(14))
    _keep = len(lots)
    for g in getattr(hz, 'geoms', [hz]):
        subdivide(g.difference(LineString([(hx - rr * 1.3, hy + rr * 0.2), (hx + rr * 1.3, hy - rr * 0.2)]).buffer(3.5)), 150, 7)
    new = lots[_keep:]; del lots[_keep:]
    lots.extend([q for q in new if rng.random() < 0.6])
print('lots', len(lots))

# ---------------- landmarks (drawn specially) ----------------
LM = {}
def lm(n, name, pt): LM[n] = (name, pt)

# ---------------- rendering ----------------
img = Image.new('RGB', (W * S, H * S), GROUND)
d = ImageDraw.Draw(img)
def xy(g):
    return [(x * S, y * S) for x, y in g.exterior.coords]
def fillpoly(g, fill, outline=None, width=1):
    if g.is_empty: return
    for gg in getattr(g, 'geoms', [g]):
        if gg.geom_type != 'Polygon' or gg.area < 0.5: continue
        d.polygon(xy(gg), fill=fill)
        for hole in gg.interiors:
            d.polygon([(x * S, y * S) for x, y in hole.coords], fill=GROUND)
        if outline:
            d.line(xy(gg), fill=outline, width=width * S, joint='curve')
            for hole in gg.interiors:
                d.line([(x * S, y * S) for x, y in hole.coords], fill=outline, width=width * S)
def line(ls, fill, width):
    for g in getattr(ls, 'geoms', [ls]):
        d.line([(x * S, y * S) for x, y in g.coords], fill=fill, width=int(width * S), joint='curve')

# ground variation: fields beyond the walls
field_zone = box(0, 0, W, H).difference(new_wall.buffer(30)).difference(water.buffer(6)).difference(unary_union(wilds + [mont, gallows, crag]))
fseeds = poisson(field_zone, 170, 4000)
fields_drawn = []
fv = Voronoi(np.array(fseeds + [(-3000, -3000), (5000, -3000), (-3000, 6000), (5000, 6000)]))
for i, ri in enumerate(fv.point_region[:len(fseeds)]):
    reg = fv.regions[ri]
    if -1 in reg or not reg: continue
    f0 = Polygon([fv.vertices[k] for k in reg]).buffer(0).intersection(field_zone)
    if f0.is_empty: continue
    _keep = len(lots); subdivide(f0, 3800, 5.5); strips = lots[_keep:]; del lots[_keep:]
    for f in strips:
        f = f.buffer(-1.2)
        if f.is_empty: continue
        fields_drawn.append(f)
fields_list = fields_drawn
for f in []:
    tone = rng.choice([0, 1, 2, 3])
    col = [GROUND, (220, 188, 133), (230, 200, 148), (218, 185, 128)][tone]
    fillpoly(f, col)
    # furrows
    if rng.random() < 0.7:
        ang = rng.uniform(0, math.pi); dx, dy = math.cos(ang), math.sin(ang)
        cx, cy = f.centroid.x, f.centroid.y
        for k in range(-20, 21):
            off = k * rng.uniform(4.5, 6.5)
            ln = LineString([(cx - dx * 300 - dy * off, cy - dy * 300 + dx * off), (cx + dx * 300 - dy * off, cy + dy * 300 + dx * off)]).intersection(f.buffer(-2))
            if not ln.is_empty: line(ln, (200, 168, 116), 0.6)
    # hedgerow
    fb = f.boundary
    for k in range(0, int(fb.length), 9):
        pt = fb.interpolate(k)
        if rng.random() < 0.55:
            r = rng.uniform(1.6, 3.0)
            d.ellipse([(pt.x - r) * S, (pt.y - r) * S, (pt.x + r) * S, (pt.y + r) * S], fill=(96, 94, 86), outline=INK)

for f in fields_list:
    tone = rng.choice([0, 1, 2, 3])
    col = [GROUND, (220, 188, 133), (231, 201, 150), (217, 184, 127)][tone]
    fillpoly(f, col)
    if rng.random() < 0.75:
        mrr = f.minimum_rotated_rectangle; c = list(mrr.exterior.coords)
        e1 = np.subtract(c[1], c[0]); e2 = np.subtract(c[2], c[1])
        e = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
        ang = math.atan2(e[1], e[0]); dx, dy = math.cos(ang), math.sin(ang)
        cx, cy = f.centroid.x, f.centroid.y
        for k in range(-30, 31):
            off = k * 4.2
            ln = LineString([(cx - dx * 300 - dy * off, cy - dy * 300 + dx * off), (cx + dx * 300 - dy * off, cy + dy * 300 + dx * off)]).intersection(f.buffer(-2))
            if not ln.is_empty: line(ln, (204, 172, 120), 0.6)
    fb = f.boundary
    if rng.random() < 0.18:
        for k in range(0, int(fb.length), 7):
            if rng.random() < 0.6:
                pt = fb.interpolate(k); r = rng.uniform(1.5, 2.8)
                d.ellipse([(pt.x - r) * S, (pt.y - r) * S, (pt.x + r) * S, (pt.y + r) * S], fill=(96, 94, 86), outline=INK)
# vineyards on the abbey hill's south slope and west of the pond
for vz in [noisy_poly(1150, 1820, 120, 150, seed=61).difference(mont.buffer(8)).difference(new_wall.buffer(20)), noisy_poly(150, 1660, 120, 70, seed=63)]:
    fillpoly(vz, (224, 196, 146))
    for k in range(-40, 41):
        ln = LineString([(-100, k * 7 + 0.35 * -100), (1700, k * 7 + 0.35 * 1700)])
        ln = affinity.translate(ln, 0, vz.centroid.y - 300)
        seg = ln.intersection(vz.buffer(-3))
        if not seg.is_empty:
            for g in getattr(seg, 'geoms', [seg]):
                L = g.length
                for t in np.arange(0, L, 3.2):
                    p = g.interpolate(t)
                    d.ellipse([(p.x - 1.1) * S, (p.y - 1.1) * S, (p.x + 1.1) * S, (p.y + 1.1) * S], fill=(90, 88, 80))

# rocky wilds, the castle crag and the abbey hill: tan ground strewn with rocks, cliff rims
def rocky(poly, dens=0.012, rim=True):
    fillpoly(poly, (229, 199, 146))
    n = int(poly.area * dens)
    minx, miny, maxx, maxy = poly.bounds
    for _ in range(n * 3):
        x, y = rng.uniform(minx, maxx), rng.uniform(miny, maxy)
        if not poly.buffer(-3).contains(Point(x, y)): continue
        r = rng.uniform(1.2, 3.6)
        pts = [(x + r * math.cos(a) * rng.uniform(0.7, 1.2), y + r * math.sin(a) * rng.uniform(0.7, 1.2)) for a in np.linspace(0, 2 * math.pi, 7)[:-1]]
        d.polygon([(a * S, b * S) for a, b in pts], fill=(98, 95, 88), outline=INK)
    if rim:
        line(poly.exterior, ROCK, 6.5); line(poly.exterior, (140, 136, 128), 2.6)
        line(poly.buffer(-5).exterior, (60, 58, 54), 1.0)

for w_ in wilds: rocky(w_, 0.006, rim=False)
rocky(gallows, 0.012)
rocky(mont, 0.012)
rocky(crag, 0.014)
# terraces on the crag
for k in (12, 26):
    line(crag.buffer(-k).exterior, (88, 85, 80), 1.6)

# water
fillpoly(water, WATER)
line(water.boundary, INK, 1.6)
# reeds round the pond
for k in range(0, int(pond.length), 5):
    pt = pond.exterior.interpolate(k)
    for _ in range(2):
        a = rng.uniform(0, 6.28); r = rng.uniform(3, 8)
        x, y = pt.x + math.cos(a) * r, pt.y + math.sin(a) * r
        if pond.contains(Point(x, y)): continue
        d.line([(x * S, y * S), ((x + rng.uniform(-1, 1)) * S, (y - 3) * S)], fill=(80, 90, 70), width=S)

# roads
for r in getattr(roads_main, 'geoms', [roads_main]):
    fillpoly(r, (234, 207, 158))

# open squares, gardens, tourney
for sq in [grand_place, fish_market, cloth_square] + plazas:
    fillpoly(sq, (236, 212, 164), outline=(150, 130, 96), width=1)
for sq in plazas:
    c_ = sq.centroid; d.ellipse([(c_.x - 2.6) * S, (c_.y - 2.6) * S, (c_.x + 2.6) * S, (c_.y + 2.6) * S], fill=WATER, outline=INK, width=S)
fillpoly(duchess_garden, (224, 198, 148), outline=INK, width=1)
for _ in range(200):
    x, y = rng.uniform(*duchess_garden.bounds[0::2]), rng.uniform(*duchess_garden.bounds[1::2])
    if duchess_garden.buffer(-4).contains(Point(x, y)) and rng.random() < 0.5:
        r = rng.uniform(2, 4.2)
        d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], fill=(92, 92, 84), outline=INK)
# formal paths in the garden
c0 = duchess_garden.centroid
for a in (0.3, 1.87):
    line(LineString([(c0.x - 120 * math.cos(a), c0.y - 120 * math.sin(a)), (c0.x + 120 * math.cos(a), c0.y + 120 * math.sin(a))]).intersection(duchess_garden), (238, 214, 168), 3)
d.ellipse([(c0.x - 9) * S, (c0.y - 9) * S, (c0.x + 9) * S, (c0.y + 9) * S], fill=WATER, outline=INK, width=S)
# cemetery
fillpoly(cemetery, (222, 194, 142), outline=INK, width=1)
for _ in range(120):
    x, y = rng.uniform(*cemetery.bounds[0::2]), rng.uniform(*cemetery.bounds[1::2])
    if cemetery.buffer(-3).contains(Point(x, y)):
        d.rectangle([(x - 0.9) * S, (y - 1.6) * S, (x + 0.9) * S, (y + 1.6) * S], fill=(90, 88, 84))
# tourney lists: oval field, tilt barrier, stands
fillpoly(tourney.buffer(10), BLD, outline=INK, width=1)
for k in range(0, 360, 6):
    pass
fillpoly(tourney, (238, 216, 170), outline=INK, width=1)
tc = tourney.centroid
line(affinity.rotate(LineString([(tc.x - 60, tc.y), (tc.x + 60, tc.y)]), -12, origin=tc), (70, 66, 60), 2.2)
for k in range(0, int(tourney.buffer(10).length), 8):
    p = tourney.buffer(5).exterior.interpolate(k)
    d.line([(p.x * S, p.y * S), ((p.x + 0.1) * S, (p.y + 0.1) * S)], fill=BLD_HI, width=2 * S)

# ---------------- buildings ----------------
for g in lots:
    gg = g.buffer(-0.35)
    if gg.is_empty or gg.area < 3: continue
    if gg.geom_type != 'Polygon': gg = max(gg.geoms, key=lambda q: q.area)
    tone = rng.integers(-8, 9)
    fill = tuple(int(c + tone) for c in BLD)
    d.polygon(xy(gg), fill=fill, outline=INK)
    # roof ridge
    mrr = gg.minimum_rotated_rectangle
    c = list(mrr.exterior.coords)
    e1 = np.subtract(c[1], c[0]); e2 = np.subtract(c[2], c[1])
    if np.hypot(*e1) >= np.hypot(*e2):
        a_, b_ = (np.add(c[0], c[3]) / 2), (np.add(c[1], c[2]) / 2)
    else:
        a_, b_ = (np.add(c[0], c[1]) / 2), (np.add(c[3], c[2]) / 2)
    if gg.area > 18:
        d.line([(a_[0] * S, a_[1] * S), (b_[0] * S, b_[1] * S)], fill=(62, 60, 57), width=1)
print('drawn')

# ---------------- special buildings ----------------
def big(poly, fill=(96, 93, 88), inner=True):
    fillpoly(poly, fill, outline=INK, width=1)
    if inner:
        line(poly.buffer(-3).exterior, (70, 68, 64), 0.8)

def tower(x, y, r, fill=(112, 108, 102)):
    d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], fill=fill, outline=INK, width=S)
    d.ellipse([(x - r * 0.5) * S, (y - r * 0.5) * S, (x + r * 0.5) * S, (y + r * 0.5) * S], outline=(70, 68, 64), width=1)

# the ducal palace: inner ward on the crag, keep, palace ranges, towers
fillpoly(inner_ward, (230, 206, 160))
for k in range(0, int(inner_ward.length), 34):
    p = inner_ward.exterior.interpolate(k); tower(p.x, p.y, 6.5)
line(inner_ward.exterior, WALL, 6); line(inner_ward.exterior, INK, 1)
keep = affinity.rotate(box(370, 560, 420, 610), -17, origin=(395, 585))
big(keep, (90, 87, 82)); tower(370, 562, 9); tower(419, 598, 8)
pal = affinity.rotate(unary_union([box(420, 575, 495, 600), box(470, 575, 495, 650)]), -17, origin=(450, 600))
big(pal)
chapel = affinity.rotate(unary_union([box(318, 585, 350, 600), box(328, 576, 340, 610)]), -17, origin=(334, 593))
big(chapel)
lm(1, 'The Ducal Palace', (395, 585))
# lion stair: zigzag up the crag
stair = LineString([(520, 690), (500, 672), (520, 660), (497, 645), (515, 628), (488, 610)])
line(stair, (238, 214, 168), 3.2); line(stair.buffer(2.2).exterior, INK, 0.7)
lm(2, 'The Lion Stair', (530, 700))

# cathedral of the Sage on the island
fillpoly(island, (230, 206, 160), outline=INK, width=1)
cx, cy = island.centroid.x, island.centroid.y
cath = unary_union([box(cx - 10, cy - 52, cx + 10, cy + 40), box(cx - 30, cy - 18, cx + 30, cy - 2), Point(cx, cy + 40).buffer(10)])
cath = affinity.rotate(cath, 8, origin=(cx, cy))
big(cath, (92, 90, 86))
tower(cx - 9 + 2, cy - 54, 6); tower(cx + 9 + 2, cy - 52, 6)
for t in np.linspace(-44, 34, 10):
    for sgn in (-1, 1):
        x0, y0 = cx + sgn * 13, cy + t
        d.line([(x0 * S, y0 * S), ((x0 + sgn * 5) * S, y0 * S)], fill=INK, width=S)
cloister = affinity.rotate(box(cx + 14, cy + 4, cx + 40, cy + 30), 8, origin=(cx, cy))
fillpoly(cloister, BLD, outline=INK); fillpoly(cloister.buffer(-6), (238, 214, 168), outline=INK)
lm(3, 'The Cathedral of the Sage', (cx, cy - 10))
lm(4, 'Île Sainte-Clair', (cx - 36, cy + 82))

# bridges
for i, b in enumerate(BRIDGES):
    ls = LineString(b)
    g = ls.buffer(8, cap_style=2)
    fillpoly(g, (190, 180, 160), outline=INK, width=1)
    for t in np.linspace(0.15, 0.85, 4):
        p = ls.interpolate(t, normalized=True)
        d.ellipse([(p.x - 2) * S, (p.y - 2) * S, (p.x + 2) * S, (p.y + 2) * S], outline=INK, width=S)
lm(5, 'The Pont des Rois', (600, 1062))
lm(6, 'The Pont Vieux', (470, 1048))
lm(14, 'The Wine Quay', (900, 1288))

# mills on the river weir
weir = LineString([(1000, 1370), (1080, 1330)])
line(weir, (160, 150, 130), 4)
for (x, y) in [(1006, 1362), (1050, 1340)]:
    big(affinity.rotate(box(x - 9, y - 6, x + 9, y + 6), -25, origin=(x, y)))
    for a in range(0, 360, 45):
        r = math.radians(a); d.line([((x + 11) * S, (y + 8) * S), ((x + 11 + 7 * math.cos(r)) * S, (y + 8 + 7 * math.sin(r)) * S)], fill=INK, width=S)
lm(12, 'The Weirs and Mills', (1040, 1385))
# pond mill
big(box(296, 1418, 316, 1434)); lm(11, 'The Millpond', (190, 1470))

# abbey on the hill
ax, ay = mont.centroid.x + 10, mont.centroid.y - 5
abbey = unary_union([box(ax - 8, ay - 40, ax + 8, ay + 30), box(ax - 24, ay - 12, ax + 24, ay)])
big(abbey); tower(ax, ay - 42, 6)
cl = box(ax + 10, ay + 2, ax + 42, ay + 32); fillpoly(cl, BLD, outline=INK); fillpoly(cl.buffer(-6), (238, 214, 168), outline=INK)
for k, (dx, dy) in enumerate([(-40, 20), (-46, -10), (50, -26), (36, 44), (-20, 50)]):
    big(affinity.rotate(box(ax + dx - 10, ay + dy - 6, ax + dx + 10, ay + dy + 6), k * 23, origin=(ax + dx, ay + dy)))
lm(9, 'The Abbey of Saint Aubrel', (ax, ay))
lm(26, 'The Vineyards of Clos-Lyrande', (1120, 1830))

# knights' chapterhouse, college of heralds, cloth hall, hospice, lantern tower, mews
def courtyard(x, y, w, h, ang, n, name):
    o = affinity.rotate(box(x - w / 2, y - h / 2, x + w / 2, y + h / 2), ang, origin=(x, y))
    big(o); fillpoly(o.buffer(-7), (238, 214, 168), outline=INK)
    lm(n, name, (x, y))
    return o
landmark_polys = []
landmark_polys.append(courtyard(700, 900, 52, 40, 20, 10, "The Knights' Chapterhouse"))
landmark_polys.append(courtyard(352, 1110, 46, 38, -8, 13, 'The College of Heralds'))
cloth = affinity.rotate(box(870, 955, 940, 975), -6, origin=(905, 965)); big(cloth); lm(15, 'The Cloth Hall', (905, 920))
landmark_polys.append(courtyard(930, 1585, 44, 34, 10, 27, 'The Hospice of Saint Mirelle'))
mews = affinity.rotate(unary_union([box(1150, 1590, 1215, 1602), box(1150, 1590, 1162, 1630)]), -12, origin=(1180, 1610)); big(mews)
lm(25, 'The Ducal Mews', (1192, 1622))
tower(1015, 820, 11); lm(23, 'The Lantern Tower', (1015, 820))
lm(7, 'The Grand Market', (508, 1058))
lm(8, 'The Tourney Fields', (1255, 1520))
lm(20, 'The Garden of the Duchess', (980, 1080))
lm(24, 'Gallows Hill', (1390, 1350))
lm(19, 'The Tanneries', (370, 1290 - 120))
lm(21, 'The Old Wall', (205, 840))
lm(28, "The Carters' Faubourg", (90, 1080))
lm(29, 'The Fish Shambles', (840, 1275))

# ---------------- walls, towers, gates ----------------
def draw_wall(poly, width, tower_every, tower_r, gates_xy, gap=18):
    ring = poly.exterior
    L = ring.length
    cut = unary_union([Point(g).buffer(gap) for g in gates_xy] + [water.buffer(2)])
    seg = ring.difference(cut)
    line(seg, INK, width + 2.4); line(seg, WALL, width); line(seg, (130, 126, 118), width * 0.3)
    for k in np.arange(0, L, tower_every):
        p = ring.interpolate(k)
        if cut.buffer(6).contains(p): continue
        tower(p.x, p.y, tower_r)
    for g in gates_xy:
        p = ring.interpolate(ring.project(Point(g)))
        tower(p.x - 0, p.y - 0, tower_r + 2.5, fill=(98, 95, 90))
    # water towers where walls meet the river
    wx = ring.intersection(water.boundary)
    for q in getattr(wx, 'geoms', [wx]):
        if q.geom_type == 'Point': tower(q.x, q.y, tower_r + 1.5)

draw_wall(old_wall, 7, 48, 6.0, [(575, 505), (175, 1010), (505, 1290), (735, 905)], gap=12)
draw_wall(new_wall, 9, 62, 7.5, [gates['lances'], gates['pilgrim'], gates['water'], gates['east'], (175, 1010)], gap=16)
lm(16, 'The Gate of Lances', gates['lances'])
lm(17, 'The Pilgrim Gate', gates['pilgrim'])
lm(18, 'The Water Gate', gates['water'])
lm(22, 'The Barbican', gates['east'])

# ---------------- fog vignette ----------------
img = img.resize((W, H), Image.LANCZOS)
a = np.array(img).astype(np.float32)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
noise = cv2.GaussianBlur(np.random.default_rng(3).standard_normal((H // 8, W // 8)).astype(np.float32), (0, 0), 3)
noise = cv2.resize(noise / noise.std(), (W, H), interpolation=cv2.INTER_CUBIC)
edge = np.minimum(np.minimum(xx, W - xx), np.minimum(yy, H - yy)) / 260.0
cityd = cv2.distanceTransform((np.array(Image.new('L', (W, H))) == 0).astype(np.uint8), cv2.DIST_L2, 3)
m = np.zeros((H, W), np.uint8)
cv2.fillPoly(m, [np.array(new_wall.buffer(420).exterior.coords, np.int32)], 1)
dc = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) / 260.0
base = np.maximum(1.0 - np.minimum(edge, 1.0), dc * 0.9)
t_ = np.clip((base * (1 + 0.45 * noise) - 0.08) / 0.85, 0, 1)
f = t_ * t_ * (3 - 2 * t_)
f = cv2.GaussianBlur(f, (0, 0), 4)
fog = np.array(FOG, np.float32) * (0.93 + 0.07 * noise[..., None])
a = a * (1 - f[..., None]) + fog * f[..., None]
img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
d = ImageDraw.Draw(img)

# ---------------- numbered markers and key ----------------
FB = '/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf'
fnum = ImageFont.truetype(FB, 15); fkey = ImageFont.truetype(FB, 17); ftitle = ImageFont.truetype(FB, 22)
for n, (nm, (x, y)) in LM.items():
    r = 11
    d.ellipse([x - r, y - r, x + r, y + r], fill=(246, 242, 232), outline=(20, 18, 16), width=2)
    d.text((x, y + 0.5), str(n), font=fnum, fill=(15, 14, 12), anchor='mm')

items = sorted(LM.items())
kx, ky, kw = W - 296, 36, 280
kh = 62 + 23.5 * len(items)
d.rectangle([kx, ky, kx + kw, ky + kh], fill=(220, 196, 150), outline=(72, 58, 40), width=3)
d.rectangle([kx + 7, ky + 7, kx + kw - 7, ky + kh - 7], outline=(72, 58, 40), width=1)
for (cxk, cyk) in [(kx + 7, ky + 7), (kx + kw - 7, ky + 7), (kx + 7, ky + kh - 7), (kx + kw - 7, ky + kh - 7)]:
    d.rectangle([cxk - 6, cyk - 6, cxk + 6, cyk + 6], fill=(220, 196, 150), outline=(72, 58, 40), width=2)
d.text((kx + kw / 2, ky + 30), f'THE CITY OF {NAME.upper()}', font=ftitle, fill=(28, 22, 16), anchor='mm')
d.line([(kx + 22, ky + 48), (kx + kw - 22, ky + 48)], fill=(72, 58, 40), width=1)
for i, (n, (nm, _)) in enumerate(items):
    y = ky + 66 + i * 23.5
    d.ellipse([kx + 16, y - 9, kx + 34, y + 9], fill=(246, 242, 232), outline=(20, 18, 16), width=2)
    d.text((kx + 25, y + 0.5), str(n), font=ImageFont.truetype(FB, 12), fill=(15, 14, 12), anchor='mm')
    d.text((kx + 42, y), nm, font=fkey, fill=(24, 18, 12), anchor='lm')
# scale bar
sx0, sy0 = W - 360, H - 70
d.line([(sx0, sy0), (sx0 + 300, sy0)], fill=(60, 50, 40), width=3)
d.line([(sx0, sy0 - 6), (sx0 + 300, sy0 - 6)], fill=(60, 50, 40), width=1)
d.line([(sx0, sy0 + 6), (sx0 + 300, sy0 + 6)], fill=(60, 50, 40), width=1)
d.text((sx0 + 150, sy0), 'One Mile', font=ImageFont.truetype(FB, 13), fill=(60, 50, 40), anchor='mm', stroke_width=4, stroke_fill=FOG)
img.save(f'out/city_{NAME.lower()}.jpg', quality=88, subsampling=0)
json.dump({str(k): v[0] for k, v in LM.items()}, open(f'out/city_{NAME.lower()}_key.json', 'w'), indent=1)
print('saved', len(LM), 'landmarks')
