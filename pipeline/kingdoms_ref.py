"""Numbered reference map of the realms, for naming."""
import numpy as np, cv2, json
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
lab = np.load('src/realm_v7.npy').astype(int)
info = dict((int(i), n) for i, n in json.load(open('out/realm_info.json')))
a = np.array(Image.open('out/region_albedo.jpg').convert('RGB').resize((2576, 1406))).astype(np.float32)
NAMED = {'Fallen Kingdom of Mercia': 'Mercia', 'Free Cities of Lyse': 'Lyse', 'Dwarven Thanemarchs': 'Thanemarchs',
         'Elsvere (Feywilds)': 'Elsvere', 'Tzardom of Pojhyz': 'Pojhyz', 'Lands of the Jutun': 'Jutun',
         "Yrdril's Breath": "Yrdril's Breath", 'Wilds of the Jarnfolk': 'Jarnfolk'}
ids = [r for r in np.unique(lab) if r > 0 and (lab == r).sum() > 2500]
rng = np.random.default_rng(9)
tint = np.zeros((lab.max() + 1, 3), np.float32)
import os
order = sorted(ids, key=lambda r: (ndi.center_of_mass(lab == r)[1]))
fixed = {int(v): int(k_) for k_, v in json.load(open('out/kingdom_numbers.json')).items()} if os.path.exists('out/kingdom_numbers.json') else None
num = {}
k = 1
for r in order:
    nm = info.get(r, '')
    if nm in NAMED or nm.startswith('Lyrandor duchy'):
        tint[r] = (0.55, 0.55, 0.55)
    else:
        tint[r] = rng.uniform(0.35, 1.0, 3)
        if fixed is None: num[r] = k; k += 1
        elif r in fixed: num[r] = fixed[r]
m = lab > 0
v = a.copy()
v[m] = a[m] * 0.45 + tint[lab[m]] * 255 * 0.55
b = np.zeros(lab.shape, bool)
b[:-1] |= (lab[:-1] != lab[1:]) & m[:-1] & m[1:]; b[:, :-1] |= (lab[:, :-1] != lab[:, 1:]) & m[:, :-1] & m[:, 1:]
v[cv2.dilate(b.astype(np.uint8), np.ones((3, 3))) > 0] = (20, 15, 10)
im = Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
try:
    F = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 30); Fs = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 24)
except Exception:
    F = Fs = ImageFont.load_default()
def put(x, y, t, f, fill):
    d.text((x, y), t, font=f, fill=fill, anchor='mm', stroke_width=4, stroke_fill=(0, 0, 0))
for r in order:
    mm = lab == r
    dt = ndi.distance_transform_edt(mm); y, x = np.unravel_index(np.argmax(dt), dt.shape)
    nm = info.get(r, '')
    if r in num: put(x, y, str(num[r]), F, (255, 240, 170))
    elif nm.startswith('Lyrandor duchy'): put(x, y, 'Lyrandor ' + 'ABC'[int(nm[-1]) - 1], Fs, (220, 230, 255))
    elif nm in NAMED: put(x, y, NAMED[nm], Fs, (220, 230, 255))
im.save('out/kingdoms_numbered.png')
im.resize((1600, 873), Image.LANCZOS).save('out/kingdoms_numbered_small.jpg', quality=88)
json.dump({str(num[r]): int(r) for r in num}, open('out/kingdom_numbers.json', 'w'))
print(len(num), 'unnamed kingdoms numbered')
