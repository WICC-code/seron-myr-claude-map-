import numpy as np, cv2
from PIL import Image
from scipy import ndimage as ndi
a=np.array(Image.open('src/map.jpg').convert('RGB')).astype(np.float32)/255
land=np.load('src/land.npy'); lake=np.load('src/lake.npy'); riv=np.load('src/river.npy')
Hh,Ww=land.shape
hsv=cv2.cvtColor((a*255).astype(np.uint8),cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
H=hsv[...,0]*360/256; S=hsv[...,1]/255; V=hsv[...,2]/255
r,g,b=a[...,0],a[...,1],a[...,2]
# valid colour samples: land, not dark, not text/heraldry, not lake
oceanish=((H<32)|(H>340))&(S>0.10)&(S<0.55)&(V>0.42)
valid=ndi.binary_erosion(land,iterations=5)&(V>0.36)&~lake&~oceanish
valid[1250:,250:850]|=(ndi.binary_erosion(land,iterations=5)&(V>0.36))[1250:,250:850]
def nblur(img,m,s):
    m=m.astype(np.float32)
    if img.ndim==3:
        num=cv2.GaussianBlur(img*m[...,None],(0,0),s); den=cv2.GaussianBlur(m,(0,0),s)[...,None]
    else:
        num=cv2.GaussianBlur(img*m,(0,0),s); den=cv2.GaussianBlur(m,(0,0),s)
    return num/np.maximum(den,1e-4)
# erase the original Great Scar (it has moved west into the Feywilds)
scarbox=np.zeros(land.shape,np.uint8)
for pts in [[(1860,1235),(1930,1255),(2000,1290),(2080,1330),(2160,1380),(2220,1420)],[(2000,1290),(2050,1262),(2140,1275)],[(1930,1255),(1905,1225)]]:
    cv2.polylines(scarbox,[np.array(pts,np.int32)],False,1,150)
scarbox=scarbox.astype(bool)
valid&=~scarbox
tint=nblur(a,valid,6)
t2=nblur(a,valid,30)
den=cv2.GaussianBlur(valid.astype(np.float32),(0,0),6)[...,None]
tint=np.where(den>0.05,tint,t2)
snow=((b>r+0.03)&(V>0.70)&(S<0.40)&land).astype(np.float32)
snow=nblur(snow,land,9)
desert=(((H>22)&(H<48)&(S>0.35)&(V>0.50))&land).astype(np.float32)
desert[:1180,:]=0; desert[:, 900:]=0; desert[:, :250]=0
desert=nblur(desert,land,14)
# forest density: local texture variance in vegetated areas
lum=cv2.cvtColor((a*255).astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32)/255
m1=cv2.GaussianBlur(lum,(0,0),3); m2=cv2.GaussianBlur(lum*lum,(0,0),3)
std=np.sqrt(np.maximum(m2-m1*m1,0))
veg=((H>25)&(H<110)&(S>0.30))|( (H<40)&(S>0.45)&(V>0.35))   # greens + autumn golds/reds
forest=((((H<55)|(H>340))&(S>0.55)&(V>0.36))|((H>=55)&(H<170)&(V<0.45)&(V>0.18)&(S>0.30)))&land
forest=forest.astype(np.float32); forest[1250:,250:850]*=0.2; forest[scarbox]=0
forest=nblur(forest,land,8)
np.savez_compressed('src/prep.npz',tint=tint.astype(np.float16),snow=snow.astype(np.float16),desert=desert.astype(np.float16),forest=forest.astype(np.float16))
vis=np.concatenate([tint,np.dstack([snow,desert,forest])],0)
Image.fromarray((np.clip(vis,0,1)*255).astype(np.uint8)).resize((1288,1406)).save('src/prep.png')
