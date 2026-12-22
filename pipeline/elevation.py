"""True elevation for the atlas, then landscape evolution.

heights : evaluate gen.compute on the 3600x3600 map-unit atlas (kilometres).
evolve  : uplift the real ranges while rain cuts valleys that drain into the
          existing rivers, lakes and seas. Coasts and channels never move.
Run through pipeline/build_relief.py.
"""
import ctypes, subprocess, tempfile
from pathlib import Path
import cv2, numpy as np
from scipy import ndimage as nd
HERE=Path(__file__).parent
SPAN=3600*1.89393939        # atlas width, km
P=ctypes.c_void_p; F=ctypes.c_float; I=ctypes.c_int
def lib():
    so=Path(tempfile.gettempdir())/'seron_erode.so'
    subprocess.run(['gcc','-O3','-march=native','-ffast-math','-shared','-fPIC','-o',str(so),str(HERE/'erode.c'),'-lm'],check=True)
    L=ctypes.CDLL(str(so))
    L.evolve.argtypes=[P]*7+[I,I,F,F,I]
    L.light.argtypes=[P]*3+[I,I,F,F,F,I]
    return L
def ramp(a,b,x):
    t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def blur(a,s):
    if s<6: return cv2.GaussianBlur(a,(0,0),s)
    k=max(2,int(s//3)); h,w=a.shape[:2]
    q=cv2.resize(a,(w//k,h//k),interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(q,(0,0),s/k),(w,h),interpolation=cv2.INTER_CUBIC)
def grid(n):
    y,x=np.ogrid[:n,:n]
    return ((x+.5)*3600/n-720).astype('f'),((y+.5)*3600/n-140).astype('f')
def noise(n,cell,seed):
    k=max(4,int(n/cell)); r=np.random.default_rng(seed).normal(0,1,(k,k)).astype('f')
    return cv2.resize(r,(n,n),interpolation=cv2.INTER_CUBIC)
def ellipse(n,cx,cy,rx,ry,a,b):
    x,y=grid(n); return ramp(a,b,np.sqrt(((x-cx)/rx)**2+((y-cy)/ry)**2))

STAGES=lambda n:[(n//2,130,1.),(n,45,1.),(2*n,14,1.)]
def evolve(h,sea,river,log=print):
    """h km, sea/river masks at 3072. Returns z (km) and drained area at 6144."""
    L=lib(); n=h.shape[0]
    h=np.where(sea,0,np.maximum(h,.02)).astype('f')
    # The tepui and pillars are added back afterwards as rock, not eroded hills.
    tep=1-ellipse(n,790,2290,300,260,.95,1.15)
    low=np.minimum(h,.25); h=h*(1-tep)+low*tep
    # Lakes sit at the lowest point of their own shoreline.
    lab,cnt=nd.label(sea); size=np.bincount(lab.ravel()); lakes=np.zeros_like(h)
    ring=cv2.dilate(lab.astype('f'),np.ones((5,5)))*(~sea)
    big=size[1:].argsort()[::-1]+1
    for i in range(1,cnt+1):
        if size[i]>60000: continue
        sl=nd.find_objects(lab==i)[0] if cnt<40 else None
        sel=ring==i
        if sel.any(): lakes[lab==i]=np.percentile(h[sel],5)*.6
    land=~sea
    w=land.astype('f')
    env=blur(h,9)/np.maximum(blur(w,9),.05); env=np.where(land,env,0).astype('f')
    coast=cv2.distanceTransform(land.astype('u1'),cv2.DIST_L2,5)
    rough=ramp(.35,1.5,env)
    out=None
    for size_,steps,kk in STAGES(n):
        m=size_; dx=SPAN/m
        rs=lambda a,i=cv2.INTER_AREA if m<n else cv2.INTER_CUBIC:cv2.resize(a,(m,m),interpolation=i)
        S=(rs(sea.astype('f'),cv2.INTER_LINEAR if m>n else cv2.INTER_AREA)>.5)
        rv=np.clip(rs(river.astype('f'),cv2.INTER_LINEAR if m>n else cv2.INTER_AREA)*2,0,1)*(~S)
        e=rs(env); lk=cv2.resize(lakes,(m,m),interpolation=cv2.INTER_NEAREST)
        lit=noise(m,m/110,5)*.5+noise(m,m/310,6)*.35         # rock strength varies
        if out is None:
            z=e*.35+.03*np.abs(noise(m,3,1))+.05*np.abs(noise(m,11,2))
        else:
            z=cv2.resize(out,(m,m),interpolation=cv2.INTER_CUBIC)+(.006+.03*rs(rough))*noise(m,2,m)
        z=np.where(S,lk,np.maximum(z-.12*rv*np.minimum(1,z*4),.004)).astype('f')
        U=np.where(S,0,e*(.040+.045*rs(rough))*(1-.5*rv)).astype('f')
        K=(.070*np.exp(-.55*lit)*(1+.5*rv)).astype('f')
        Q=(1+12*rv).astype('f')
        T=(.06+.22*rs(rough)*np.exp(.25*lit)).astype('f')
        A=np.zeros((m,m),'f'); fx=np.ascontiguousarray(S.astype('u1'))
        z=np.ascontiguousarray(z)
        L.evolve(*[a.ctypes.data for a in (z,fx,U,K,Q,T,A)],m,m,dx,.055 if m<=n else .03,steps)
        # Keep every range at the height the world data gives it.
        s=26*m/n; mean=blur(z*(~S),s); goal=blur(e*(~S),s)
        z=np.where(S,z,z*np.clip((goal+.01)/(mean+.01),.3,3.5)).astype('f')
        out=z; log('evolved',m,'max km',float(z.max()),'p99',float(np.percentile(z[~S],99)))
    return out,A,L
