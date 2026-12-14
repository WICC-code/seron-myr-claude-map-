import numpy as np, cv2
from PIL import Image
from scipy import ndimage as ndi
a=np.array(Image.open('src/map.jpg').convert('RGB'))
Hh,Ww=a.shape[:2]
hsv=cv2.cvtColor(a,cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
H=hsv[...,0]*360/256; S=hsv[...,1]/255; V=hsv[...,2]/255
ocean=((H<32)|(H>340))&(S>0.10)&(S<0.55)&(V>0.42)
dark=V<0.36
# manual edits: compass/scale area, Maw, raven, text in ocean -> ocean
oc=ocean.copy()
yy,xx=np.mgrid[0:Hh,0:Ww]
def box(x0,y0,x1,y1,val,m): m[y0:y1,x0:x1]=val
box(0,30,340,370,True,oc)          # compass+scale
oc[((xx-75)**2+(yy-1023)**2)<95**2]=True  # maw swirl
box(10,925,160,968,True,oc)        # 'The Maw' text
box(600,225,700,295,True,oc)       # raven
box(585,120,735,230,True,oc)       # Eryndor label (in sea)
box(1280,0,1520,110,True,oc)       # icebergs
box(1680,270,1920,410,True,oc)     # sea serpent
# classify: dark pixels take label of majority of non-dark neighbours
lab=np.where(oc,1.0,0.0); valid=(~dark)|oc
num=cv2.GaussianBlur(lab*valid,(0,0),4); den=cv2.GaussianBlur(valid.astype(np.float32),(0,0),4)
frac=num/np.maximum(den,1e-3)
water=np.where(dark&~oc, frac>0.5, oc)
# open/close
water=ndi.binary_opening(water,iterations=1)
land=~water
# remove small land comps (noise) and small water comps (speckle)
l,n=ndi.label(land); sz=ndi.sum(land,l,range(1,n+1))
keep=np.zeros(n+1,bool); keep[1:]=sz>=900
land=keep[l]
w,n=ndi.label(~land); sz=ndi.sum(~land,w,range(1,n+1))
keepw=np.zeros(n+1,bool); keepw[1:]=sz>=1500
land=~keepw[w]
land=ndi.binary_closing(land,iterations=2)|land
land=ndi.binary_opening(land,structure=np.ones((3,3)),iterations=3)
l,n=ndi.label(land); sz=ndi.sum(land,l,range(1,n+1)); keep=np.zeros(n+1,bool); keep[1:]=sz>=900; land=keep[l]
for (x0,y0,x1,y1) in [(1490,1030,1650,1150),(2140,980,2330,1070)]:
    land[y0:y1,x0:x1]=True
np.save('src/land.npy',land)
# water bodies inside land detected by grey-blue colour (lakes)
r,g,b=[a[...,i].astype(np.float32) for i in range(3)]
lakecol=(((b>=r-8)&(S<0.40))|(S<0.17))&(V>0.36)&(V<0.80)
lakebox=np.zeros_like(land)
for (x0,y0,x1,y1) in [(1410,1235,1670,1370),(1750,995,1935,1075),(2250,1150,2576,1300),(1890,1020,1960,1080)]:
    lakebox[y0:y1,x0:x1]=True
lake=lakecol&lakebox&land
lake=ndi.binary_closing(lake,iterations=3); lake=ndi.binary_opening(lake,iterations=2)
l,n=ndi.label(lake); sz=ndi.sum(lake,l,range(1,n+1)); k=np.zeros(n+1,bool); k[1:]=sz>400; lake=k[l]
lake=ndi.binary_fill_holes(lake)
np.save('src/lake.npy',lake)
# ocean-coloured enclosed water already handled as water (not land)
vis=np.zeros(a.shape,np.uint8); vis[land]=(120,190,90); vis[~land]=(70,120,200); vis[lake]=(40,80,255)
Image.fromarray(vis).resize((1288,703)).save('src/seg1.png')
print(land.mean(), lake.sum())
