import json, numpy as np, gen
meta = json.load(open('out/meta.json'))
meta['pillars'] = json.load(open('out/pillars.json'))
v = gen.p_from_map(np.array([620.0]), np.array([2440.0]))[0]
meta['stoneforest'] = [float(a) for a in v]
meta['citymaps'] = {'Lyse': 'lyse.jpg'}
json.dump(meta, open('out/meta.json', 'w'), separators=(',', ':'))
print('meta ok', len(meta['pillars']))
