import numpy as np, json
from PIL import Image
import gen
from noise import fbm

labels = [
    ("The Isles of Eryndor", "region", 470, 170),
    ("Fallen Kingdom of Mercia", "realm", 420, 760),
    ("Ul'satyr", "city", 850, 912),
    ("Free Cities of Lyse", "region", 930, 1120),
    ("Lyse", "city", 905, 1205),
    ("The Dawn Marsh", "minor", 905, 1268),
    ("The Feywilds", "region", 1230, 1330),
    ("The Cursed Sands of Sarnath", "region", 520, 1345),
    ("The Maw", "water", 75, 1023),
    ("The Dwarven Thanemarchs", "realm", 1230, 735),
    ("Duchies of Lyrandor", "realm", 1470, 560),
    ("Skycrown", "peak", 1548, 1062),
    ("Sea of Twilight", "water", 1535, 1300),
    ("The Great Scar", "minor", 2030, 1300),
    ("Tzardom of Pojhyz", "realm", 2100, 780),
    ("Balstoi", "city", 2010, 990),
    ("The Lands of the Jutun", "region", 2190, 330),
    ("The Wilds of the Jarnfolk", "region", 1820, 60),
    ("Yrdril's Breath", "region", 2460, 210),
]
out = []
for name, kind, x, y in labels:
    v = gen.p_from_map(np.array([x]), np.array([y]))[0]
    lat = float(np.degrees(np.arcsin(v[1]))); lon = float(np.degrees(np.arctan2(v[0], v[2])))
    out.append(dict(n=name, k=kind, lat=round(lat, 3), lon=round(lon, 3)))
meta = dict(labels=out, R=gen.R, kmpx=gen.KMPX, W0=gen.W0, H0=gen.H0, lat0=float(np.degrees(gen.LAT0)), lon0=float(np.degrees(gen.LON0)))
v = gen.p_from_map(np.array([75.0]), np.array([1023.0]))[0]
meta['maw'] = [float(a) for a in v]
v = gen.p_from_map(np.array([2190.0]), np.array([993.0]))[0]
meta['volcano'] = [float(a) for a in v]
json.dump(meta, open('out/meta.json', 'w'), indent=1)
print(json.dumps(out[:3]))

# clouds
Wc, Hc = 2048, 1024
jj, ii = np.meshgrid(np.arange(Wc), np.arange(Hc))
lon = (jj + 0.5) / Wc * 2 * np.pi - np.pi; lat = np.pi / 2 - (ii + 0.5) / Hc * np.pi
p = tuple(a.astype(np.float32) for a in (np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)))
wx = fbm(p, 3, 4, offset=200.0); wy = fbm(p, 3, 4, offset=210.0)
# latitudinal swirl
q = (p[0] + 0.5 * wx, p[1] + 0.25 * wy, p[2] - 0.5 * wy)
c = fbm(q, 4.5, 8, gain=0.55, offset=220.0)
band = 0.10 * np.cos(np.abs(lat) * 6.0) - 0.05
v = np.clip((c + band + 0.06) / 0.34, 0, 1) ** 1.3
fine = fbm(p, 60, 3, offset=230.0)
v = np.clip(v * (0.8 + 0.4 * fine), 0, 1)
Image.fromarray((v * 255).astype(np.uint8)).save('out/clouds.jpg', quality=85)
print('cloud cover', (v > 0.3).mean())
