"""Add kingdom labels (placed at each realm's most interior point) to out/meta.json."""
import numpy as np, json
from scipy import ndimage as ndi
import gen
lab = np.load('src/realm_v7.npy').astype(int)
info = dict((int(i), n) for i, n in json.load(open('out/realm_info.json')))
nums = {int(v): k for k, v in json.load(open('out/kingdom_numbers.json')).items()}
for rid, nm in info.items():
    if nm.startswith('Lyrandor duchy'): nums[rid] = 'ABC'[int(nm[-1]) - 1]
from pathlib import Path
K = json.loads(Path(__file__).with_name('kingdoms.json').read_text(encoding='utf-8'))
meta = json.load(open('out/meta.json'))
meta['labels'] = [l for l in meta['labels'] if l['k'] != 'kingdom']
for rid, key in nums.items():
    if key not in K: continue
    m = lab == rid
    if m.sum() < 1500: continue
    dt = ndi.distance_transform_edt(m)
    y, x = np.unravel_index(np.argmax(dt), dt.shape)
    v = gen.p_from_map(np.array([float(x)]), np.array([float(y)]))[0]
    style, name = K[key]
    meta['labels'].append(dict(n=name, s=style, k='kingdom', a=int(m.sum()),
                               lat=round(float(np.degrees(np.arcsin(v[1]))), 3), lon=round(float(np.degrees(np.arctan2(v[0], v[2]))), 3)))
json.dump(meta, open('out/meta.json', 'w'), indent=1)
print(sum(1 for l in meta['labels'] if l['k'] == 'kingdom'), 'kingdom labels')
