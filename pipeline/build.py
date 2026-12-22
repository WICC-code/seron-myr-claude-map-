"""Package the same globe for private hosting or a standalone browser."""
import argparse, ast, base64, hashlib, json, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SITE=ROOT/'site'
OUT=ROOT/'out'

def build(src,mode,version=''):
    page=src.read_text(encoding='utf8')
    files=ast.literal_eval(re.search(r'const files = (\[.*?\]);',page)[1])
    meta=json.loads((OUT/'meta.json').read_text(encoding='utf8'))
    urls={}
    ids=json.loads((SITE/'globe/detail/index.json').read_text())
    for name in files+[f'detail/{i}.webp' for i in ids]:
        asset=SITE/'globe'/name
        if not asset.is_file():
            raise FileNotFoundError(asset)
        urls[name]=('globe/'+name+'?'+hashlib.md5(asset.read_bytes()).hexdigest()[:8] if mode=='hosted' else
                    'data:image/webp;base64,'+base64.b64encode(asset.read_bytes()).decode())
    maps={nm:('maps/'+fn if mode=='hosted' else
              'data:image/jpeg;base64,'+base64.b64encode((SITE/'maps'/fn).read_bytes()).decode())
          for nm,fn in meta.get('citymaps',{}).items()}
    page=page.replace('__CITYMAPS__',json.dumps(maps))
    if mode=='hosted':
        (SITE/'three.js').write_bytes((OUT/'three_inline.js').read_bytes())
        page=page.replace('<script type="module">\n__THREE_INLINE__',
                          '<script src="three.js"></script>\n<script type="module">')
    else:
        page=page.replace('__THREE_INLINE__',(OUT/'three_inline.js').read_text(encoding='utf8'))
    return page.replace('__META__',json.dumps(meta,separators=(',',':'))).replace('__TEX__',json.dumps(urls))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['hosted','offline','player'],default='hosted')
    args=p.parse_args()
    dest=SITE/{'hosted':'index.html','offline':'Seron-Myrr.html','player':'Seron-Myrr-Players.html'}[args.mode]
    dest.write_text(build(SITE/'index.src.html',args.mode),encoding='utf8')
    print(dest.name,dest.stat().st_size)
