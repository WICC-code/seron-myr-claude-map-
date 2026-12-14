import numpy as np, json
from PIL import Image
import gen
from noise import fbm

labels = [
    ("The Isles|of Eryndor", "region", 470, 170),
    ("Fallen Kingdom|of Mercia", "realm", 490, 950),
    ("Ul'satyr", "city", 850, 912),
    ("Free Cities|of Lyse", "region", 925, 1098),
    ("Lyse", "city", 905, 1205),
    ("The Dawn Marsh", "minor", 905, 1268),
    ("The Feywilds|(The Kingdom of Elsvere)", "realm", 1125, 1385),
    ("The Cursed Sands|of Sarnath", "region", 300, 1405),
    ("The Maw", "water", 75, 1023),
    ("The Dwarven|Thanemarchs", "realm", 1225, 745),
    ("Duchies of|Lyrandor", "realm", 1490, 525),
    ("Skycrown", "peak", 1548, 1062),
    ("Sea of Twilight", "water", 1560, 1318),
    ("The Great Scar", "minor", 1235, 1243),
    ("Tzardom|of Pojhyz", "realm", 2100, 780),
    ("Balstoi", "city", 2010, 990),
    ("The Lands|of the Jutun", "region", 2190, 330),
    ("The Wilds of|the Jarnfolk", "region", 1820, 60),
    ("Yrdril's Breath", "region", 2460, 210),
    ("Warum", "realm", 215, 1680),
    ("Iblith", "capital", 75, 1775),
    ("Was'azin", "city", 385, 1712),
    ("Andovir", "capital", 485, 1091),
    ("Bataro", "city", 232, 908),
    ("Kago", "town", 430, 880),
    ("Drasos", "town", 330, 1010),
    ("Atos", "town", 715, 955),
    ("The World Tree", "minor", 1268, 1352),
    ("Rivadella", "town", 860, 1123),
    ("Torraverde", "town", 890, 1168),
    ("Pieveluna", "town", 990, 1209),
    ("Ssalto", "town", 1030, 1190),
    ("Castel Moro", "city", 932, 1138),
    ("Subu", "realm", 470, 2120),
    ("Chandrae", "capital", 430, 2300),
    ("The Stone Forest", "minor", 600, 2475),
    ("Aurevaux", "capital", 1397, 623),
]
out = []
for name, kind, x, y in labels:
    v = gen.p_from_map(np.array([x]), np.array([y]))[0]
    lat = float(np.degrees(np.arcsin(v[1]))); lon = float(np.degrees(np.arctan2(v[0], v[2])))
    out.append(dict(n=name, k=kind, lat=round(lat, 3), lon=round(lon, 3)))
meta = dict(erect=list(gen.ERECT), srect=list(gen.SRECT), labels=out, R=gen.R, kmpx=gen.KMPX, W0=gen.W0, H0=gen.H0, lat0=float(np.degrees(gen.LAT0)), lon0=float(np.degrees(gen.LON0)))
v = gen.p_from_map(np.array([75.0]), np.array([1023.0]))[0]
meta['maw'] = [float(a) for a in v]
v = gen.p_from_map(np.array([2190.0]), np.array([993.0]))[0]
meta['volcano'] = [float(a) for a in v]
v = gen.p_from_map(np.array([1268.0]), np.array([1312.0]))[0]
meta['worldtree'] = [float(a) for a in v]
json.dump(meta, open('out/meta.json', 'w'), indent=1)
print(json.dumps(out[:3]))

