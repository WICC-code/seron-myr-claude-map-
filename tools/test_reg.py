import numpy as np, gen
from PIL import Image
Wr=1288; Hr=703
res=gen.run_grid(Wr,Hr,'region',chunk=703)
k=gen.KMPX*gen.W0/Wr
col,n=gen.finish(res,k,k,'testreg')
