"""Bake the satellite material from the locked world and the chosen orbital study.
Only the RGB surface changes. No generation of climate, elevations, labels or paths.
"""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd

def ramp(lo, hi, x):
    t = np.clip((x-lo)/(hi-lo), 0, 1)
    return t*t*(3-2*t)

def mix(a,b,t):
    return a+(np.asarray(b,dtype="f")-a)*t[...,None]

def orbit(x,y):
    # Original concept camera in the east/north/centre frame of the regional chart.
    a=(x-1288)*(1.89393939/3800)
    b=(703-y)*(1.89393939/3800)
    r=np.hypot(a,b)
    f=np.sin(r)/np.maximum(r,1e-8)
    east,north,centre=a*f,b*f,np.cos(r)
    axis=np.array([-.17,-.17,1.],dtype='f')
    axis/=np.linalg.norm(axis)
    right=np.cross(np.array([0,np.cos(np.deg2rad(40)),np.sin(np.deg2rad(40))],dtype='f'),axis)
    right/=np.linalg.norm(right)
    up=np.cross(axis,right)
    def project(q):
        return q[0]*east+q[1]*north+q[2]*centre
    z=project(axis)
    scale=512/np.tan(np.deg2rad(19))/(1.68-z)
    return (768+scale*project(right)).astype('f'),(512-scale*project(up)).astype('f'),z>.62

def satellite(art, coverage, field, h, target):
    base=np.array(art,dtype='f')
    H,W=h.shape
    row,col=np.ogrid[:H,:W]
    x=(col.astype('f')+.5)*3600/W-720
    y=(row.astype('f')+.5)*3600/H-140
    forest,water,stream,known=np.moveaxis(coverage.astype('f')/255,2,0)
    land=water<.50
    # Nearest terrain sample underneath the old stylized shoreline and river strokes.
    valid=(water<.045)&(stream<.03)&(known>.05)
    idx=nd.distance_transform_edt(~valid,return_distances=False,return_indices=True)
    safe=base[tuple(idx)]
    del idx
    rng=np.random.default_rng(2203)
    def noise(k):
        values=rng.normal(0,.59,(round(H/k),round(W/k))).astype('f')
        return np.asarray(Image.fromarray(values).resize((W,H),Image.Resampling.BICUBIC))
    broad,mid,fine=noise(47),noise(13),noise(3)
    # Warp a ridged multi-scale field along the original topographic gradients.
    gy,gx=np.gradient(nd.gaussian_filter(h.astype('f'),2.5))
    warpX=col.astype('f')+10*mid+5*broad+1.4*gx
    warpY=row.astype('f')+9*noise(18)-4*broad+1.4*gy
    ridges=np.zeros((H,W),dtype='f')
    for wavelength,amp in [(28,.85),(12,.65),(5,.52),(2,.28)]:
        val=nd.map_coordinates(noise(wavelength),[warpY,warpX],order=1,mode='reflect')
        ridges+=amp*(.39-np.abs(val))
        warpX=.62*warpX+.38*col+val*1.8
        warpY=.62*warpY+.38*row+val*1.2
    dy,dx=np.gradient(ridges)
    sun=np.clip((dx+dy)*1.32+.18*ridges,-.70,.72)
    red,green,blue=np.moveaxis(safe,2,0)
    dry=ramp(6,46,red-green)*ramp(20,58,red-blue)
    snow=ramp(116,187,blue)*ramp(115,186,red)
    steep=ramp(.8,9,np.hypot(gx,gy))
    high=ramp(12,120,h.astype('f'))
    rocky=np.maximum(steep*.74,high)
    rgb=safe*np.array([1.035,1.015,1.03],dtype='f')
    rgb[:,:,2]+=np.maximum(0,green-blue)*.13
    rgb=mix(rgb,np.array([44,68,43],dtype='f'),forest*.33)
    rgb=mix(rgb,np.array([187,148,97],dtype='f'),dry*.22)
    rgb=mix(rgb,np.array([118,112,101],dtype='f'),rocky*.49*(1-snow))
    rgb=mix(rgb,np.array([225,232,238],dtype='f'),snow*.32)
    # Forest canopy and fine talus share a light direction, with different roughness.
    grit=noise(1)
    shade=1+sun*(.34+.49*rocky+.19*dry)+.08*broad+.10*mid+grit*(.10+.25*forest)
    rgb*=np.clip(shade,.31,1.67)[...,None]
    # Reproject the approved illustration onto the original sphere, rejecting
    # its water and letting the simulation own the coast and river network.
    ref=np.asarray(Image.open(Path(__file__).with_name('materials')/'highlands.webp').convert('RGB'),dtype='f')
    u,v,front=orbit(x,y)
    weight=ramp(0,145,np.minimum.reduce([u,1535-u,v,1023-v]))*front
    rock=np.stack([nd.map_coordinates(ch,[v,u],order=1,mode='nearest') for ch in ref.transpose(2,0,1)],2)
    wet=(rock[:,:,2]>rock[:,:,0]+15)&(rock[:,:,1]>rock[:,:,0]+9)&(rock[:,:,0]<95)
    # Reject pale river-like marks in the study away from snow and rock.
    pale=(np.min(rock,axis=2)>148)&(rocky<.21)&(snow<.05)
    reject=nd.gaussian_filter(nd.maximum_filter((wet|pale).astype('f'),3),1.3)
    weight*=1-reject
    weight*=1-ramp(.12,.45,stream)
    # Protect the scar and tree clearing, including their immediate surroundings.
    weight*=ramp(.75,1.2,((x-1340)/245)**2+((y-1320)/130)**2)
    rgb=mix(rgb,rock,weight*.89)
    # Turquoise shelves, dark offshore water and suspended silt. These
    # distance fields only shade water already present on the globe.
    ocean=(water>.5)&(stream<.2)
    dist=nd.distance_transform_edt(ocean).astype('f')
    inland=nd.distance_transform_edt(~ocean).astype('f')
    depth=dist*np.clip(1+.38*mid+.27*broad+.15*fine,.27,1.7)
    shelf=np.exp(-depth/12)
    shoal=np.exp(-depth/3.5)
    mouth=nd.gaussian_filter(stream,12)*np.exp(-dist/24)
    sea=np.stack([3+6*shelf+24*shoal,42+46*shelf+34*shoal,61+33*shelf+19*shoal],2)
    sea+=np.array([8,10,9],dtype='f')*(.38*broad+.36*mid+.12*fine)[...,None]
    sea=mix(sea,np.array([126,155,132],dtype='f'),np.clip(mouth*5,0,.65))
    coast=(1-ramp(1,4,inland))*land*(1-stream)
    rgb=mix(rgb,np.array([183,163,125],dtype='f'),coast*.37*(1-snow))
    river=np.clip(stream,0,1)
    rgb=mix(rgb,sea,np.clip(water-.85*river,0,1))
    silver=np.stack([129+34*fine,164+31*fine,167+23*fine],2)
    rgb=mix(rgb,silver,river*.87)
    # Preserve the source veil and fade at the global texture boundary.
    edge=np.minimum(np.minimum(row,H-row-1),np.minimum(col,W-col-1)).astype('f')
    rgb=mix(base,rgb,known*ramp(0,120,edge))
    Image.fromarray(np.clip(rgb,0,255).astype('uint8')).save(target/'lands.webp',quality=82,method=5)
