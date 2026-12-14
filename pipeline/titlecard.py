import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
W, H = 1600, 900
raw = np.array(Image.open('out/card_raw_2.png').convert('RGB')).astype(np.float32) / 255
bg = np.zeros((H, W, 3), np.float32); bg[:] = (0.016, 0.018, 0.028)
# stars
rng = np.random.default_rng(5)
for _ in range(1400):
    x, y = rng.integers(0, W), rng.integers(0, H); b = rng.uniform(0.15, 0.9) ** 2
    bg[y, x] = np.maximum(bg[y, x], (b * 0.85, b * 0.88, b))
for _ in range(60):
    x, y = rng.integers(0, W), rng.integers(0, H); cv2.circle(bg, (int(x), int(y)), 1, (0.8, 0.82, 0.9), -1, cv2.LINE_AA)
# globe: cut from the render, shifted right
g = raw.copy(); lum = g.max(-1)
mask = cv2.GaussianBlur((lum > 0.07).astype(np.float32), (0, 0), 1.2)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
sx = 300
M = np.float32([[1, 0, sx], [0, 1, 0]])
g = cv2.warpAffine(g, M, (W, H)); mask = cv2.warpAffine(mask, M, (W, H))[..., None]
img = bg * (1 - mask) + g * mask
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
def glow(cx, cy, r, col, power=2.0, k=1.0):
    d = np.hypot(xx - cx, yy - cy) / r
    return np.clip(1 - d, 0, 1)[..., None] ** power * np.array(col, np.float32) * k
# the golden sun, upper right, partly behind the frame
sun = (1470, 120)
img += glow(*sun, 700, (1.0, 0.62, 0.25), 2.6, 0.55) + glow(*sun, 230, (1.0, 0.85, 0.55), 2.2, 0.9) + glow(*sun, 60, (1.0, 0.98, 0.9), 1.0, 1.4)
rays = np.zeros((H, W), np.float32)
for a in np.linspace(0, np.pi, 4, endpoint=False) + 0.3:
    dx, dy = np.cos(a), np.sin(a)
    cv2.line(rays, (int(sun[0] - dx * 900), int(sun[1] - dy * 900)), (int(sun[0] + dx * 900), int(sun[1] + dy * 900)), 1.0, 2, cv2.LINE_AA)
rays = cv2.GaussianBlur(rays, (0, 0), 2.5) * np.exp(-np.hypot(xx - sun[0], yy - sun[1]) / 260)
img += (rays * (1 - 0.75 * mask[..., 0]))[..., None] * np.array([1.0, 0.8, 0.55]) * 1.6
# the red dwarf: a coal-dark disc with a thin smouldering corona, below-left of the sun
dw = (1352, 46); rd = 21
d = np.hypot(xx - dw[0], yy - dw[1])
corona = np.exp(-((d - rd) / 5.0) ** 2) * 0.9 + np.exp(-((d - rd) / 26.0) ** 2) * 0.35 + np.clip(1 - d / 140, 0, 1) ** 3 * 0.25
img += corona[..., None] * np.array([0.62, 0.05, 0.02])
disc = np.clip((rd - d) / 1.5, 0, 1)[..., None]
dcol = np.array([0.10, 0.012, 0.012]) + np.clip(1 - d / rd, 0, 1)[..., None] ** 0.5 * np.array([0.04, 0.0, 0.0]) * -1
img = img * (1 - disc) + np.clip(dcol, 0, 1) * disc
# warm light spilling onto the globe's upper-right limb
gcx, gcy = 800 + sx, 450
rim = np.clip(1 - np.hypot(xx - (gcx + 260), yy - (gcy - 260)) / 520, 0, 1) ** 2 * mask[..., 0]
img += rim[..., None] * np.array([0.22, 0.13, 0.05])
# vignette, left-side darkening for the lettering
v = 1 - 0.55 * np.clip((np.hypot((xx - W / 2) / W, (yy - H / 2) / H) - 0.25) / 0.45, 0, 1) ** 1.5
img *= v[..., None]
left = np.clip(1 - xx / 900, 0, 1) ** 1.6
img *= (1 - 0.45 * left)[..., None]
img = np.clip(img, 0, 1) ** (1 / 1.05)
im = Image.fromarray((img * 255).astype(np.uint8))
# lettering
d = ImageDraw.Draw(im)
FT = ImageFont.truetype('/tmp/fc/cinzel-latin-600-normal.ttf', 100)
FS = ImageFont.truetype('/tmp/fc/cormorant-garamond-latin-500-italic.ttf', 40)
FX = ImageFont.truetype('/tmp/fc/cinzel-latin-600-normal.ttf', 20)
def spaced(x, y, text, font, track, fill):
    w = sum(d.textlength(c, font=font) for c in text) + track * (len(text) - 1)
    cx = x
    for c in text:
        d.text((cx, y), c, font=font, fill=fill, anchor='ls'); cx += d.textlength(c, font=font) + track
    return w
# gold gradient title via mask
tx, ty = 96, 430
tm = Image.new('L', (W, H), 0); dm = ImageDraw.Draw(tm)
d_save = d; d = dm
w = spaced(tx, ty, 'SERON', FT, 22, 255); spaced(tx, ty + 112, 'MYRR', FT, 22, 255)
d = d_save
grad = np.zeros((H, W, 3), np.float32)
gy = np.clip((yy - (ty - 90)) / 240, 0, 1)
grad[..., 0] = 0.98 - 0.15 * gy; grad[..., 1] = 0.86 - 0.30 * gy; grad[..., 2] = 0.58 - 0.33 * gy
shadow = Image.fromarray((np.array(tm) * 0.85).astype(np.uint8)).filter(ImageFilter.GaussianBlur(10))
base = np.array(im).astype(np.float32) / 255
base *= (1 - np.array(shadow, np.float32)[..., None] / 255 * 0.7)
a = np.array(tm, np.float32)[..., None] / 255
base = base * (1 - a) + grad * a
im = Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8)); d = ImageDraw.Draw(im)
# ornament rule and subtitle
ry = ty + 160
d.line([(tx, ry), (tx + 250, ry)], fill=(201, 164, 92), width=2)
d.polygon([(tx + 268, ry - 7), (tx + 275, ry), (tx + 268, ry + 7), (tx + 261, ry)], fill=(232, 200, 130))
d.line([(tx + 286, ry), (tx + 536, ry)], fill=(201, 164, 92), width=2)
d.text((tx + 2, ry + 52), 'the known lands & what lies beyond', font=FS, fill=(226, 208, 168), anchor='ls')
spaced(tx + 2, H - 70, 'A CAMPAIGN ATLAS', FX, 9, (176, 156, 118))
im.save('seron-myrr-title-card.jpg', quality=92)
print('ok')
