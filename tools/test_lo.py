import numpy as np, sys
import gen
from PIL import Image
Wg,Hg=1024,512
res=gen.run_grid(Wg,Hg,'global',chunk=512)
print('land frac',(res['F']>0).mean())
lat=np.pi/2-(np.arange(Hg)+0.5)/Hg*np.pi
dx=(2*np.pi*gen.R*np.maximum(np.cos(lat),0.03)/Wg)[:,None]
col,n=gen.finish(res,dx,np.pi*gen.R/Hg,'test')
ex=res['explored'][...,None]
v=col*(0.35+0.65*ex)+0.0
Image.fromarray((np.clip(v,0,1)*255).astype(np.uint8)).save('out/test_veil.png')
