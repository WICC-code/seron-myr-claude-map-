import numpy as np, cv2, json
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
import scipy.sparse as sp, scipy.sparse.csgraph as cg
dots=np.load('src/dots.npy'); land=np.load('src/land.npy')
t=cKDTree(dots); pairs=np.array(sorted(t.query_pairs(24)))
n=len(dots)
d=np.hypot(*(dots[pairs[:,0]]-dots[pairs[:,1]]).T)
m=sp.coo_matrix((d,(pairs[:,0],pairs[:,1])),shape=(n,n)).tocsr()
mst=cg.minimum_spanning_tree(m)
mst=(mst+mst.T).tocsr()
nc,lab=cg.connected_components(mst,directed=False)
chains=[]
for c in range(nc):
    idx=np.where(lab==c)[0]
    if len(idx)<4: continue
    sub=mst[idx][:,idx]
    # longest path in the tree: double BFS
    dist=cg.shortest_path(sub,directed=False,unweighted=True,indices=0)
    a=int(np.argmax(np.where(np.isinf(dist),-1,dist)))
    dist,pred=cg.shortest_path(sub,directed=False,unweighted=True,indices=a,return_predecessors=True)
    b=int(np.argmax(np.where(np.isinf(dist),-1,dist)))
    path=[b]
    while path[-1]!=a: path.append(pred[path[-1]])
    pts=dots[idx[path]]
    chains.append(pts.tolist())
json.dump(chains,open('src/chains.json','w'))
print(len(chains),'chains')
a=np.array(Image.open('src/map.jpg').convert('RGB'))
im=Image.fromarray((a*0.6+60).astype(np.uint8)); dr=ImageDraw.Draw(im)
for i,c in enumerate(chains):
    dr.line([tuple(p) for p in c],fill=(255,0,0),width=4)
    dr.text(tuple(np.array(c[0])+4),str(i),fill=(0,0,0))
    dr.ellipse([c[0][0]-5,c[0][1]-5,c[0][0]+5,c[0][1]+5],outline=(0,0,255),width=2)
    dr.ellipse([c[-1][0]-5,c[-1][1]-5,c[-1][0]+5,c[-1][1]+5],outline=(0,0,255),width=2)
for x in range(0,2576,100): dr.text((x+2,2),str(x),fill=(0,0,0)); dr.line([(x,0),(x,12)],fill=(0,0,0))
for y in range(0,1406,100): dr.text((2,y+2),str(y),fill=(0,0,0)); dr.line([(0,y),(12,y)],fill=(0,0,0))
im.save('src/chains.png')
im.crop((150,300,1450,1250)).save('src/chains_w.png'); im.crop((1150,250,2576,1250)).save('src/chains_e.png')
for i,c in enumerate(chains): print(i, [int(v) for v in c[0]], [int(v) for v in c[-1]], len(c))
