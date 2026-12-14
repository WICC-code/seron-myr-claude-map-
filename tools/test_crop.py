import numpy as np, gen, sys
from PIL import Image
x0,y0,x1,y1=[float(v) for v in sys.argv[1:5]]; W=int(sys.argv[5]); H=int(W*(y1-y0)/(x1-x0))
jj,ii=np.meshgrid(np.arange(W),np.arange(H))
mx=(x0+(jj+.5)/W*(x1-x0)).astype(np.float32); my=(y0+(ii+.5)/H*(y1-y0)).astype(np.float32)
v=gen.p_from_map(mx,my); p=tuple(v[...,k].astype(np.float32) for k in range(3)); lat=np.arcsin(np.clip(p[1],-1,1))
res=gen.compute(p,lat,mx,my,detail=1.6)
k=gen.KMPX*(x1-x0)/W
col,n=gen.finish(res,k,k,'tc')
Image.open('out/tc_albedo.jpg').save(sys.argv[6])
