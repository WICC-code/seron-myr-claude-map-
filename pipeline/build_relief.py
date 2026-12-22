"""Rebuild the globe's elevation, land colour and close-orbit tiles.

    mkdir -p /tmp/relief
    RELIEF_WORK=/tmp/relief python3 pipeline/bake.py    # raw layers only
    python3 pipeline/build_relief.py && python3 pipeline/build.py

1. true heights (km) from gen.compute on the atlas grid
2. landscape evolution (elevation.py, erode.c)
3. colour and light from the terrain (paint.py)
4. detail tiles, lands.webp and the elevation channel of surface.webp
Borders, water and the veil are copied through unchanged. The sea and
veil are taken from the last hand-tuned lands.webp (commit 99c98eb).
Do not run bake.py without RELIEF_WORK: it would write the old relief back.
Each stage is cached in DIR, so delete a file to redo that stage.
"""
import argparse, os, subprocess, sys, time
from pathlib import Path
import cv2, numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]; os.chdir(ROOT); sys.path.insert(0,'pipeline')
import elevation as E, paint as P
from terrain import tiles
a=argparse.ArgumentParser(); a.add_argument('--work',default='/tmp/relief'); W=Path(a.parse_args().work); W.mkdir(exist_ok=True)
T=Path('site/globe'); t0=time.time()
def log(*q): print(f'[{time.time()-t0:5.0f}s]',*q,flush=True)
def cached(name,make):
    f=W/name
    if f.exists(): return np.load(f)
    r=make(); np.savez(f,**r); log(name); return np.load(f)

def world():
    import gen
    S=3072; out={'h':[],'col':[]}
    for r0 in range(0,S,128):
        jj,ii=np.meshgrid(np.arange(S),np.arange(r0,r0+128))
        mx=((jj+.5)*3600/S-720).astype('f'); my=((ii+.5)*3600/S-140).astype('f')
        v=gen.p_from_map(mx,my); p=tuple(v[...,k].astype('f') for k in range(3))
        q=gen.compute(p,np.arcsin(np.clip(p[1],-1,1)),mx,my,detail=1.6)
        for k in out: out[k].append(q[k].astype('f'))
    return {k:np.concatenate(v) for k,v in out.items()}

cov=np.load(W/'bake_in.npz')['coverage']
if not (W/'old_lands.webp').exists(): (W/'old_lands.webp').write_bytes(subprocess.check_output(['git','show','99c98eb:site/globe/lands.webp']))
old=np.asarray(Image.open(W/'old_lands.webp').convert('RGB')).astype('f')
sea=(cov[:,:,1]>128)&(cov[:,:,2]<100); river=cov[:,:,2]/255.; known=cov[:,:,3].astype('f')/255
d=cached('world.npz',world)
def grow():
    z,A,_=E.evolve(d['h'],sea,river,log); return dict(z=z,A=A.astype('f'))
q=cached('evolved.npz',grow)
true=d['h']; h=np.where(sea,0,np.maximum(true,.02)).astype('f'); w=(~sea).astype('f')
env=np.where(sea,0,E.blur(h,9)/np.maximum(E.blur(w,9),.05)).astype('f')
z=P.landmarks(P.plains(np.maximum(P.unwarp(q['z'],sea|(river>.2)),0),env,river),true,known).astype('f')
S=P.lighting(z,sea,E.lib()); log('light')
rgb,_=P.colour(old,d['col'].astype('f'),cov,z,q['A'],env); log('colour')
land=np.clip((1-cov[:,:,1]/255.)*(1-cov[:,:,2]/255.),0,1).astype('f')
unlit=P.mix(old,rgb,land)
z3=cv2.resize(z,(3072,3072),interpolation=cv2.INTER_AREA)
tiles(T,cov,np.clip(z3*45,0,255).astype('uint8'),unlit,S,old)
# Elevation in red: value = 255*sqrt(km/6.5). Borders and water pass through.
z2=cv2.resize(z,(2048,2048),interpolation=cv2.INTER_AREA)
f=np.array(Image.open(T/'surface.webp').convert('RGB')); f[:,:,0]=np.rint(255*np.sqrt(np.clip(z2/6.5,0,1)))
Image.fromarray(f).save(T/'surface.webp',lossless=True,method=4)
log('done; summit km',float(z.max()))
