import numpy as np, json
from PIL import Image
import gen
from noise import fbm

from places import labels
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

