import json, shutil, os, sys
SRC=sys.argv[1] if len(sys.argv)>1 else 'site/index.src.html'
VER=sys.argv[2] if len(sys.argv)>2 else 'dev'
from PIL import Image
import numpy as np
os.makedirs('site/tex', exist_ok=True)
for f in ['global_albedo.jpg','global_aux.png','region_albedo.jpg','region_normal.jpg','region_aux.png','south_albedo.jpg','south_normal.jpg','south_aux.png','clouds.jpg','detail.png','region_sdf.png','south_sdf.png','east_albedo.jpg']:
    shutil.copy('out/'+f, 'site/tex/'+f)
Image.open('out/global_normal.jpg').save('site/tex/global_normal.jpg', quality=84)
Image.open('out/canopy.png').convert('RGB').save('site/tex/canopy.jpg', quality=82, subsampling=0)
for f in ['region_normal.jpg', 'south_normal.jpg']:
    Image.open('out/' + f).save('site/tex/' + f, quality=78)

meta=json.load(open('out/meta.json'))
import base64
tex={}
srctext=open(SRC).read()
for f in sorted(os.listdir('site/tex')):
    if f not in srctext: continue
    mime='image/png' if f.endswith('.png') else 'image/jpeg'
    tex[f]='data:'+mime+';base64,'+base64.b64encode(open('site/tex/'+f,'rb').read()).decode()
for nm, fn in meta.get('citymaps', {}).items():
    tex['map:' + nm] = 'data:image/jpeg;base64,' + base64.b64encode(open('site/maps/' + fn, 'rb').read()).decode()
import re
def strip_comments(t):
    t = re.sub(r'<!--.*?-->', '', t, flags=re.S)
    t = re.sub(r'/\*.*?\*/', '', t, flags=re.S)                      # CSS / block comments and /* glsl */ tags
    out = []
    for ln in t.split('\n'):
        if re.match(r'^\s*//', ln): continue                           # whole-line comments
        ln = re.sub(r'([;{}),])\s+//(?!/).*$', r'\1', ln)              # trailing comments after code
        out.append(ln.rstrip())
    return '\n'.join(l for i, l in enumerate(out) if l.strip() or (i and out[i - 1].strip()))
html=strip_comments(open(SRC).read()).replace('__VERSION__', VER).replace('__META__', json.dumps(meta, separators=(',',':'))).replace('__TEX__', json.dumps(tex)).replace('__THREE_INLINE__', open('out/three_inline.js').read())
open('site/index.html','w').write(html)
print(os.path.getsize('site/index.html')//1024,'KB html');print({f: os.path.getsize('site/tex/'+f)//1024 for f in os.listdir('site/tex')})
