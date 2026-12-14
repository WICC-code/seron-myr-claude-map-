"""A labelled reference sheet: biome map of the world with the new landforms marked."""
import numpy as np, cv2, json
from PIL import Image, ImageDraw, ImageFont
import gen
c = np.load('out/clim.npz'); T = c['Tc']; P = c['P']; L = c['land'] > 0
H, W = T.shape
cols = {k: np.array(v[2]) for k, v in gen.BIOMES.items()}
Tw = np.clip(T, -24, 29); Pw = np.clip(P, 2.0, 3.5)
ws = {k: np.exp(-((Tw - v[0]) / 3.6) ** 2 - ((Pw - v[1]) / 0.14) ** 2) for k, v in gen.BIOMES.items()}
keys = list(ws); stack = np.stack([ws[k] for k in keys], -1); dom = stack.argmax(-1)
img = np.zeros((H, W, 3)); img[:] = (0.08, 0.12, 0.2)
for i, k in enumerate(keys): img[(dom == i) & L] = cols[k]
img[c['salt'] > 0.4] = (0.9, 0.88, 0.84); img[(c['lakes'] > 0.4)] = (0.2, 0.4, 0.6)
big = Image.fromarray((img * 255).astype(np.uint8)).resize((2048, 1024), Image.NEAREST)
d = ImageDraw.Draw(big)
F = ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf', 22)
Fs = ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf', 17)
def xy(la, lo): return ((lo + 180) / 360 * 2048, (90 - la) / 180 * 1024)
for la in range(-60, 90, 30):
    y = (90 - la) / 180 * 1024; d.line([(0, y), (2048, y)], fill=(255, 255, 255, 60)); d.text((4, y + 2), f'{la}°', font=Fs, fill=(230, 230, 230))
notes = json.load(open('out/continent_notes.json'))
for n in notes:
    x, y = xy(n['lat'], n['lon'])
    d.text((x, y), n['t'], font=F, fill=(255, 245, 210), anchor='mm', stroke_width=4, stroke_fill=(0, 0, 0))
leg = [('ice', 'Ice sheet'), ('polar_desert', 'Polar desert'), ('tundra', 'Tundra'), ('taiga', 'Boreal forest'), ('cold_steppe', 'Cold steppe'),
       ('temp_forest', 'Temperate forest'), ('temp_rain', 'Temperate rainforest'), ('grassland', 'Grassland'), ('mediterranean', 'Mediterranean scrub'),
       ('temp_desert', 'Cold desert'), ('hot_desert', 'Hot desert'), ('xeric', 'Dry shrubland'), ('savanna', 'Savanna'),
       ('trop_seasonal', 'Monsoon forest'), ('rainforest', 'Rainforest')]
lx, ly = 12, 1024 - 22 * len(leg) - 14
d.rectangle([lx - 6, ly - 8, lx + 236, 1018], fill=(20, 22, 28))
for i, (k, nm) in enumerate(leg):
    y = ly + i * 22
    d.rectangle([lx, y, lx + 18, y + 16], fill=tuple(int(v * 255) for v in cols[k]))
    d.text((lx + 26, y + 8), nm, font=Fs, fill=(235, 235, 235), anchor='lm')
big.save('seron-myrr-climates.jpg', quality=88)
print('ok')
