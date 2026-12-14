import numpy as np, cv2
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
a=np.array(Image.open('src/map.jpg').convert('RGB'))
land=np.load('src/land.npy'); lake=np.load('src/lake.npy')
hsv=cv2.cvtColor(a,cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
H=hsv[...,0]*360/256; S=hsv[...,1]/255; V=hsv[...,2]/255
r,g,b=[a[...,i].astype(np.float32) for i in range(3)]
dark=V<0.33
inner=ndi.binary_erosion(land,iterations=9)
# ---- border dots: small round very dark low-sat blobs
blk=(V<0.26)&inner
l,n=ndi.label(blk)
objs=ndi.find_objects(l)
areas=ndi.sum(blk,l,range(1,n+1))
cent=[];
for i,sl in enumerate(objs):
    h=sl[0].stop-sl[0].start; w=sl[1].stop-sl[1].start; A=areas[i]
    if 4<=A<=40 and 0.5<=w/max(h,1)<=2 and A/(w*h)>0.45 and max(w,h)<=8:
        cent.append(((sl[1].start+sl[1].stop)/2,(sl[0].start+sl[0].stop)/2))
cent=np.array(cent)
from scipy.spatial import cKDTree
t=cKDTree(cent); cnt=np.array([len(t.query_ball_point(c,16))-1 for c in cent])
dots=cent[(cnt>=1)&(cnt<=3)]
t=cKDTree(dots); pairs=t.query_pairs(14)
import scipy.sparse as sp, scipy.sparse.csgraph as cg
m=sp.coo_matrix((np.ones(len(pairs)),([p[0] for p in pairs],[p[1] for p in pairs])),shape=(len(dots),len(dots)))
nc,lab=cg.connected_components(m,directed=False)
deg=np.bincount([p[0] for p in pairs]+[p[1] for p in pairs],minlength=len(dots))
good=np.zeros(len(dots),bool)
for c in range(nc):
    idx=lab==c
    if idx.sum()>=7 and deg[idx].mean()<=2.3: good|=idx
dots=dots[good]
print('dots',len(cent),len(dots))
np.save('src/dots.npy',dots)
# ---- rivers: dark brown, thin, long
brown=dark&(H>5)&(H<50)&(S>0.25)&inner
brown[735:790,2010:2170]=False
l,n=ndi.label(brown)
sk=skeletonize(brown)
sklen=ndi.sum(sk,l,range(1,n+1)); ar=ndi.sum(brown,l,range(1,n+1))
width=ar/np.maximum(sklen,1)
keep=np.zeros(n+1,bool); sl=ndi.find_objects(l)
diag=np.array([np.hypot(q[0].stop-q[0].start,q[1].stop-q[1].start) for q in sl])
keep[1:]=(sklen>90)&(width<9.5)&(diag/np.maximum(sklen,1)>0.42)
cy=ndi.center_of_mass(brown,l,range(1,n+1))
EX=[(360,0,620,300),(190,600,500,1010),(1000,520,1110,710),(360,480,490,600),(660,250,830,380),(850,700,910,790),(1040,800,1120,920),
(1640,1160,1700,1260),(720,1020,800,1100),(2190,640,2290,750),(1950,950,2125,1130),(2140,950,2230,1070),(2240,1130,2310,1190),
(1880,1220,2130,1360),(410,450,470,520),(870,1100,900,1150),(1400,780,1475,845),(690,1100,870,1230),(690,930,760,1000)]
for i,(yc,xc) in enumerate(cy):
    for x0,y0,x1,y1 in EX:
        if x0<=xc<x1 and y0<=yc<y1: keep[i+1]=False
riv=keep[l]
# extend rivers to coast: dilate within land into the eroded band using original brown pixels connected
brown_all=dark&(H>5)&(H<50)&(S>0.25)&land
grow=ndi.binary_propagation(riv,mask=ndi.binary_dilation(brown_all,iterations=1))
riv=(riv|(grow&~inner))&land
blue=(H>185)&(H<235)&(S>0.40)&(V>0.35)&land&~np.load('src/lake.npy')
l2,n2=ndi.label(blue); sz=ndi.sum(blue,l2,range(1,n2+1)); k2=np.zeros(n2+1,bool); k2[1:]=sz>60
blue=k2[l2]
riv=riv|blue
np.save('src/river.npy',riv)
vis=a.copy()//3+120
vis[riv]=(0,60,255)
for x,y in dots.astype(int): cv2.circle(vis,(x,y),3,(255,0,0),-1)
vis[~land]=(vis[~land]*0.6).astype(np.uint8)
Image.fromarray(vis).resize((1288,703)).save('src/feat.png')
