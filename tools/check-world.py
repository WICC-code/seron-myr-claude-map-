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
    subprocess.run(['git','diff','--exit-code','--stat',origin,'--','src','out',
                    'pipeline/kingdoms.json','pipeline/topo_ranges.json','pipeline/climate.py',
                    'pipeline/tectonics.py','pipeline/south.py'],cwd=root,check=True)
data = (root/'out/meta.json').read_bytes()
assert hashlib.sha256(data).hexdigest() == 'aa37413ddc8e6b0efc85a0549c8dc68226a27994e975d29cad1738355dd7652d'
meta = json.loads(data)
assert [(n,k) for n,k,_,_ in labels] == [(q['n'],q['k']) for q in meta['labels'] if q['k']!='kingdom']
assert hashlib.sha256(json.dumps(labels).encode()).hexdigest() == '03a90bdf0c287edd090bd0c77ca5d1c4930d86fbce793224b896b912112a51c9'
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
assert 'maps/lyse.jpg' in html and 'id="bVeil" class="on locked" disabled' in html
print('Globe runtime, Lyse city map, locked Veil and four material dimensions passed')
# The packed elevation, border and water fields must survive material changes.
assert hashlib.sha256((root/'site/globe/surface.webp').read_bytes()).hexdigest() == '777e390fd772768f2d8401ed610084c385ffd549b75a4e8a0cdb67433fb57e2a'

globe=root/'site/globe'
ids=json.loads((globe/'detail/index.json').read_text())
assert ids==list(range(28))
for name,size in [('current',(1024,512)),('micro',(1024,512))]+[(f'detail/{i}',(2048,2048)) for i in ids]:
    with Image.open(globe/f'{name}.webp') as tex:
        assert tex.size==size
        tex.load()
    assert f'globe/{name}.webp' in html
print('All 28 detail tiles, shared materials and packed geography passed')
