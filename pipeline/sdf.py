"""Distance-field textures so shores and rivers stay crisp at any zoom.
R: signed distance to shore (land +), G: unused, B: distance to river centreline."""
import numpy as np, cv2, os
from PIL import Image
from skimage.morphology import skeletonize
D = 16.0

def enc_signed(d): return np.clip(0.5 + d / (2 * D), 0, 1)

def shore_sdf(water):
    a = cv2.distanceTransform((~water).astype(np.uint8), cv2.DIST_L2, 5)
    b = cv2.distanceTransform(water.astype(np.uint8), cv2.DIST_L2, 5)
    return a - b  # >0 on land

def river_dist(riv_mask, shape):
    sk = skeletonize(riv_mask)
    # drop tiny fragments
    from scipy import ndimage as ndi
    l, n = ndi.label(sk, structure=np.ones((3, 3)))
    sz = ndi.sum(sk, l, range(1, n + 1)); keep = np.zeros(n + 1, bool); keep[1:] = sz > 6; sk = keep[l]
    sk = cv2.resize(sk.astype(np.uint8) * 255, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR) > 60
    sk = skeletonize(sk)
    return cv2.distanceTransform((~sk).astype(np.uint8), cv2.DIST_L2, 5)

def write(name, water, riv, shape, wsrc=None):
    s = shore_sdf(water)
    r = river_dist(riv, shape)
    r[water] = D  # no river drawn over water
    wch = np.full(s.shape, 0.4, np.float32)
    if wsrc is not None:
        from scipy import ndimage as ndi
        wr = cv2.resize(wsrc, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        wr = ndi.grey_dilation(wr, size=5)
        has = wr > 0.01
        idx = ndi.distance_transform_edt(~has, return_distances=False, return_indices=True)
        wch = wr[idx[0], idx[1]]
    img = np.stack([enc_signed(s), wch, np.clip(r / D, 0, 1)], -1)
    Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(f'out/{name}_sdf.png', optimize=True)

if __name__ == '__main__':
    aux = np.array(Image.open('out/region_aux.png'))
    water = aux[..., 0] > 127
    riv = np.load('src/river.npy')
    write('region', water, riv, water.shape, np.load('src/river_width.npy'))
    import south as SOUTH
    SL = SOUTH.build()
    aux = np.array(Image.open('out/south_aux.png'))
    water = aux[..., 0] > 127
    rs = SL['river'] > 0.3
    # canvas covers SX0..SX1; the south texture covers SRECT; crop canvas to SRECT first
    import gen
    x0, y0, x1, y1 = gen.SRECT
    cx0 = int((x0 - SOUTH.SX0) / SOUTH.SS); cy0 = int((y0 - SOUTH.SY0) / SOUTH.SS)
    cx1 = int((x1 - SOUTH.SX0) / SOUTH.SS); cy1 = int((y1 - SOUTH.SY0) / SOUTH.SS)
    sw = np.load('src/south_river_width.npy') if os.path.exists('src/south_river_width.npy') else None
    write('south', water, rs[cy0:cy1, cx0:cx1], water.shape, sw[cy0:cy1, cx0:cx1] if sw is not None else None)
    print('ok')
