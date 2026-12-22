"""Render optional close-orbit colour tiles on a shared 12288px grid."""
import json
from pathlib import Path
from multiprocessing.pool import ThreadPool
import numpy as np
from scipy import ndimage as nd
from PIL import Image, ImageDraw
from satellite import ramp,mix

def tiles(target,coverage,h,unlit,shade,old):
    """unlit: 3072 land colour, shade: 6144 baked sun and sky, old: 3072 atlas
    that still supplies the veil. Light comes from the terrain itself."""
    lo=Image.fromarray(old.astype('uint8'))
    out=target/'detail'
    out.mkdir(exist_ok=True)
    # Coordinates sampled from gen.py's original _meander at its original seeds.
    lines=json.loads(Path(__file__).with_name('scar.json').read_text())
    sc=Image.new('L',(1800,960),255)
    for pts in lines:
        ImageDraw.Draw(sc).line([((x-1080)*3.413333,(y-1180)*3.413333) for x,y in pts],0,width=2)
    sd=nd.distance_transform_edt(np.asarray(sc)).astype('f')
    forest,water,stream,known=coverage.transpose(2,0,1)
    sea=nd.label((water>128)&(stream<100))[0]
    ocean=sea==np.bincount(sea.ravel())[1:].argmax()+1
    shore=nd.distance_transform_edt(ocean).astype('f')
    bank=nd.distance_transform_edt(stream<80).astype('f')
    # Continuous world coordinates prevent changes in noise at tile edges.
    rng=np.random.default_rng(709)
    noise=rng.normal(0,.82,(1024,1024)).astype('f')
    def render(i):
        j,k=i%6,i//6
        box=(j*512,k*512,j*512+512,k*512+512)
        if np.max(known[k*512:k*512+512,j*512:j*512+512])<32:return
        parts=[]
        for offset in range(0,2048,256):
            Y,X=np.ogrid[k*2048+offset-4:k*2048+offset+260,j*2048-4:j*2048+2052]
            X=X.astype('f')+.5;Y=Y.astype('f')+.5
            x=X/3.413333-720;y=Y/3.413333-140
            def sample(a,u=X,v=Y):
                return nd.map_coordinates(a,np.broadcast_arrays(v*.25-.5,u*.25-.5),order=1,mode='nearest',output=np.float32)
            def n(w,u=X,v=Y):
                return nd.map_coordinates(noise,np.broadcast_arrays(v/w+w*59,u/w+w*17),order=1,mode='grid-wrap')
            fine=n(1); mid=n(6); big=n(37)
            u=X+mid*2.8+big*8;v=Y+n(8)*2.4+n(31)*7
            ridge=1-np.abs(n(22,u,v))-.51*np.abs(n(9,u,v))-.26*np.abs(n(3,u,v))
            dy,dx=np.gradient(ridge)
            forestK=sample(forest)/255
            w=sample(water)/255
            s=sample(stream)/255
            z=sample(h)
            land=(1-w)*(1-s)
            mountain=ramp(24,99,z)
            ground=sample(known)/255
            # Sample beneath fine rock folds without disturbing water boundaries.
            shift=land*(.65+mountain*2)
            rgb=np.stack([sample(a,X+shift*mid,Y+shift*n(5)) for a in srcArray],2)
            r,g,b=rgb.transpose(2,0,1)
            dry=ramp(8,37,r-g)*ramp(14,54,r-b)
            snow=ramp(128,197,b)
            vegetation=land*(1-dry)*(1-snow)*(1-mountain)
            # Actual spherical latitude, including the southern hemisphere.
            ex=(x-1288)*.000498405;ny=(703-y)*.000498405
            rad=np.hypot(ex,ny)
            lat=np.abs(np.arcsin(np.clip(.642788*np.cos(rad)+.766044*ny*np.sinc(rad/np.pi),-1,1)))*57.29578
            cold=ramp(43,57,lat+big*3)
            fir=cold*forestK*vegetation
            heath=cold*(1-forestK)*vegetation
            cover=n(2.3,u,v)
            cy,cx=np.gradient(cover)
            rgb=mix(rgb,[25,59,55],fir*(.24+.12*mid))
            rgb=mix(rgb,[153,130,89],heath*ramp(-.6,.65,mid+big*.75)*.28)
            # Reeds and pools in low floodplains, dark flooded stands in warm forests.
            flood=np.exp(-sample(bank)/7)
            dawn=np.exp(-((x-905)/47)**2-((y-1268)/32)**2)
            wet=np.maximum(dawn,np.maximum(flood,.76*np.exp(-((x-2645)/54)**2-((y-1100)/315)**2)))
            wet*=vegetation*(1-ramp(18,36,z))*(1-cold)
            swamp=forestK*(1-ramp(19,36,lat))
            pool=ramp(.03,.26,n(11,u,v)+.31*mid+.11*fine)
            rgb=mix(rgb,[151,153,78],wet*.77*(1-swamp))
            rgb=mix(rgb,[20,61,44],wet*swamp)
            rgb=mix(rgb,[34,79,76],wet*pool*.88)
            # Fringing reef chains only in warm shallow connected ocean.
            d=sample(shore)
            coral=ramp(3,7,d)*(1-ramp(15,27,d))*(1-ramp(19,28,lat))*w
            chain=ramp(.15,.62,ridge+.45*big-.1*np.abs(d-10))
            rgb=mix(rgb,[32,157,153],coral*chain*.86)
            rgb=mix(rgb,[182,218,182],coral*ramp(.71,1.02,ridge+mid*.3)*.85)
            # Fluted rock, needles, rolling lowlands and windward dune faces.
            def lamp(c):
                return nd.map_coordinates(shade[:,:,c],np.broadcast_arrays(Y*.5-.5,X*.5-.5),order=1,mode='nearest',output=np.float32)
            S=np.stack([lamp(c) for c in range(3)],2)
            rockLight=np.clip((dx+dy)*1.65+.18*ridge,-.68,.64)
            light=rockLight*(.07+.17*mountain)+.05*fine
            light+=forestK*(.23*(cy+cx)+.085*cover)*(1-mountain)
            light+=dry*np.sin(.63*u+.22*v+ridge)*.095
            rgb*=np.clip(1+light*land,.32,1.68)[...,None]*(1+(S-1)*land[...,None])
            # Gravel point bars, deep running water and steep broken rapids.
            bed=ramp(.07,.48,s)
            rgb=mix(rgb,[181,162,115],bed*(1-ramp(.48,.81,s))*.70)
            depth=ramp(.34,.83,s+.045*mid)
            rgb=mix(rgb,[32,110,120],depth*.95)
            rgb=mix(rgb,[20,65,83],ramp(.72,1,s)*.74)
            foam=ramp(.43,.97,cover+.36*fine+.16*mid)
            rgb=mix(rgb,[193,227,214],foam*depth*(.19+.76*ramp(15,55,sample(high))))
            if j==3 and k==2:
                dist=nd.map_coordinates(sd,np.broadcast_arrays((y-1180)*3.413333,(x-1080)*3.413333),order=1,mode='constant',cval=300)
                t=dist/(1+.17*big+.09*mid)+1.6*ridge
                side=np.gradient(dist,axis=0)+np.gradient(dist,axis=1)
                cliff=(1-ramp(11,38,t))*ramp(0,6,dist)
                terraces=.86+.17*np.cos(.85*t+2*mid)+.23*rockLight+.08*fine
                walls=np.array([164,97,57],dtype='f')*(terraces*np.clip(.74-.43*side,.29,1.24))[...,None]
                rgb=mix(rgb,walls,cliff)
                rgb=mix(rgb,[222,163,89],np.exp(-((t-12)/2)**2)*.57)
                rgb=mix(rgb,[10,6,12],1-ramp(3,10,t))
            base=np.stack([sample(a) for a in oldArray],2)
            parts.append(np.clip(mix(base,rgb,ground)[4:-4,4:-4],0,255).astype('uint8'))
        tile=Image.fromarray(np.concatenate(parts))
        tile.save(out/f'{i}.webp',quality=80,method=4)
        return i,tile.resize((512,512),Image.Resampling.LANCZOS)
    srcArray=unlit.transpose(2,0,1)
    oldArray=old.transpose(2,0,1)
    high=nd.maximum_filter(h,9)
    ids=[]
    with ThreadPool(2) as pool:
        for entry in pool.imap_unordered(render,[15,14,13]+[a for a in range(36) if a not in (15,14,13)]):
            if entry:
                i,patch=entry
                lo.paste(patch,((i%6)*512,(i//6)*512))
                ids.append(i)
                print('tile',i,flush=True)
    (out/'index.json').write_text(json.dumps(sorted(ids)))
    lo.save(target/'lands.webp',quality=84,method=5)

def micro(target):
    """Shared repeating canopy and scree, with a local rift distance field in blue."""
    grid=Image.new('L',(2048,1024),255)
    for branch in json.loads(Path(__file__).with_name('scar.json').read_text()):
        ImageDraw.Draw(grid).line([((x-1120)*2048/440,(y-1200)*1024/240) for x,y in branch],0)
    dist=nd.distance_transform_edt(np.asarray(grid),sampling=(240/1024,440/2048))
    mask=Image.fromarray(np.uint8(np.clip(dist*16,0,255))).resize((1024,512))
    src=np.asarray(Image.open('out/canopy.png').convert('RGB').resize((512,512)),dtype='f').mean(axis=2)
    canopy=np.tile(src,(1,2))
    rng=np.random.default_rng(185)
    rough=rng.normal(size=canopy.shape)
    rock=np.zeros_like(rough)
    for scale in [.68,1.45,3.6,8]:
        h=np.abs(nd.gaussian_filter(rough,scale,mode='wrap'))
        gy,gx=np.gradient(h)
        rock+=(gy+gx)/np.std(gy+gx)
    detail=np.stack([128+(canopy-canopy.mean())*.85,128+rock*24,mask],axis=2)
    detail[:,:,:2]=np.round(detail[:,:,:2]/7)*7
    Image.fromarray(np.clip(detail,0,255).astype('uint8')).save(target/'micro.webp',method=5,lossless=True)
