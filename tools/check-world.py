"""Check the imported geography before packaging a new revision."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'pipeline'))
from places import labels
from build import build

origin = 'b29edb94e4ccd04e107bb3d97682ec6bf487d1fb'
if '--git' in sys.argv:
    subprocess.run(['git','diff','--exit-code','--stat',origin,'--','src','out',':!out/meta.json',
                    'pipeline/kingdoms.json','pipeline/topo_ranges.json','pipeline/climate.py',
                    'pipeline/tectonics.py','pipeline/south.py'],cwd=root,check=True)
data = (root/'out/meta.json').read_bytes()
assert hashlib.sha256(data).hexdigest() == '36867b6ce7e9b2f3bfdb6fd71b4d1959fb094062fc585023afcad2f9f34b8784'
meta = json.loads(data)
assert [(n,k) for n,k,_,_ in labels] == [(q['n'],q['k']) for q in meta['labels'] if q['k']!='kingdom']
assert hashlib.sha256(json.dumps(labels).encode()).hexdigest() == 'f006e9dca4593f641af7ef448da40c95c539da863eb3d68bd6a5e18906e18b99'
assert (root/'site/index.html').read_text(encoding='utf8') == build(root/'site/index.src.html','hosted')
print('World metadata, original place coordinates and hosted build passed')
from PIL import Image
sizes={'lands':(3072,3072),'world':(2048,1024),'surface':(2048,2048),'clouds':(1024,512)}
for name,size in sizes.items():
    with Image.open(root/'site/globe'/f'{name}.webp') as tex:
        assert tex.size == size
        tex.verify()
html=(root/'site/index.html').read_text(encoding='utf8')
for token in ['#flat','unfold map','id="paper"','atlas.jpg']:
    assert token not in html.lower()
assert 'maps/lyse.jpg' in html and 'maps/tobarwen.jpg' in html and 'id="bVeil" class="on locked" disabled' in html
print('Globe runtime, Lyse city map, locked Veil and four material dimensions passed')
# Borders and water must survive any change to the elevation or materials.
import numpy as np
with Image.open(root/'site/globe/surface.webp') as tex:
    fields=np.array(tex.convert('RGB'))
assert hashlib.sha256(fields[...,1:].tobytes()).hexdigest() == '2fd095cfca9c254491a5594cb027575e806036f6615f7dce7d84af5f086571b9'
assert len(np.unique(fields[...,0])) > 200

globe=root/'site/globe'
ids=json.loads((globe/'detail/index.json').read_text())
assert ids==list(range(28))
for name,size in [('current',(1024,512)),('micro',(1024,512))]+[(f'detail/{i}',(2048,2048)) for i in ids]:
    with Image.open(globe/f'{name}.webp') as tex:
        assert tex.size==size
        tex.load()
    assert f'globe/{name}.webp?' in html
print('All 28 detail tiles, shared materials and packed geography passed')
