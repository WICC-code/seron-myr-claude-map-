"""Derive local relief, in metres, without running the world generator.
The signed offsets affect lighting only. Never feed these back into drainage.
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'out'
TARGET = ROOT / 'site' / 'relief'
META = json.loads((OUT / 'meta.json').read_text(encoding='utf-8'))


def ramp(a, b, v):
    t = np.clip((v-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def generate(name, seed):
    def source(kind, ext):
        return np.asarray(Image.open(OUT / f'{name}_{kind}.{ext}').convert('RGB'), dtype='f') / 255

    n = source('normal', 'jpg') * 2 - 1
    h, w = n.shape[:2]
    x0,y0,x1,y1 = META['srect'] if name == 'south' else (0,0,META['W0'],META['H0'])
    x = x0 + (np.arange(w, dtype='f')[None,:] + .5)*(x1-x0)/w
    y = y0 + (np.arange(h, dtype='f')[:,None] + .5)*(y1-y0)/h
    rng = np.random.default_rng(seed)

    def noise(scale):
        a = rng.uniform(-1,1,(round(h/scale),round(w/scale))).astype('f')
        return np.asarray(Image.fromarray(a).resize((w,h),Image.Resampling.BICUBIC))

    # Signed coast distance, river distance and border coverage are read-only.
    sd = source('sdf','png')
    aux = source('aux','png')
    mask = ramp(1,6,(sd[:,:,0]-.5)*32) * ramp(3,8,sd[:,:,2]*16)
    mask *= (1-aux[:,:,0]) * (1-aux[:,:,1])
    # Preserve the Scar and Tree, Subu's plateau and pillars, Skycrown,
    # volcano and Maw. Use identical map-space exclusions in both tiles.
    for cx,cy,rx,ry in [(1345,1325,270,180),(750,2340,430,380),
                        (1548,1062,75,75),(2190,993,90,90),(75,1023,90,90)]:
        mask *= ramp(1,1.25,((x-cx)/rx)**2+((y-cy)/ry)**2)
    slope = np.hypot(n[:,:,0],n[:,:,1])
    steep = ramp(.09,.47,slope)
    r,g,b = np.moveaxis(source('albedo','jpg'),2,0)
    dry = ramp(.07,.22,r-b)*ramp(.01,.10,r-g)*(1-ramp(.08,.32,aux[:,:,2]))
    broad, medium, fine = noise(46), noise(13), noise(4)
    # Folded spurs and eroded gullies track existing slopes. Lowlands
    # get soft hummocks and warm dry terrain gets wind-shaped dune trains.
    fold = medium+.38*fine+.46*broad
    spurs = (0.39-np.abs(fold))*86 + 14*fine
    hummocks = 12*medium + 4*fine + 18*broad
    phase = .24*x + .39*y + 3.1*broad + .7*medium
    dunes = 28*np.sin(phase) + 8*np.sin(2*phase+.7)
    delta = mask*((1-steep)*((1-dry)*hummocks+dry*dunes)+steep*spurs)
    delta = np.rint(np.clip(delta,-127,127)).astype('f')
    assert np.all(delta[mask == 0] == 0)
    # Save a reproducible height offset raster. 128 is zero, one step = 1 m.
    Image.fromarray((delta+128).astype('uint8')).save(TARGET / f'{name}_height.png')
    dy,dx = np.gradient(delta)
    # Match the slope exaggeration and north axis in gen.normals.
    strength = 14 / (1000*META['kmpx']*(x1-x0)/w)
    n[:,:,0] -= strength * dx * n[:,:,2] * mask
    n[:,:,1] += strength * dy * n[:,:,2] * mask
    n /= np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1.e-5)
    Image.fromarray(np.clip(np.rint((n+1)*127.5),0,255).astype('uint8')).save(
        TARGET / f'{name}_normal.jpg', quality=81, subsampling=0, optimize=True)
    print(name, 'nonzero metres at', np.count_nonzero(delta), 'pixels', delta.min(),delta.max())


if __name__ == '__main__':
    TARGET.mkdir(exist_ok=True)
    generate('region', 251)
    generate('south', 252)
