"""Precompute globe material layers with surfaceless EGL. Run from repository root."""
import ctypes as c,os,json,re
import numpy as np
from PIL import Image
os.environ['EGL_PLATFORM']='surfaceless'
e=c.CDLL('libEGL.so.1')
g=c.CDLL('libGLESv2.so.2')
P=c.c_void_p
I=c.c_int
def arr(*a):return (I*len(a))(*a)
for f in [e.eglGetDisplay,e.eglCreateContext,e.eglCreatePbufferSurface]: f.restype=P
D=P(e.eglGetDisplay(0))
assert e.eglInitialize(D,None,None)
cfg=P()
count=I()
assert e.eglChooseConfig(D,arr(0x3033,1,0x3040,64,0x3024,8,0x3023,8,0x3022,8,0x3021,8,0x3038),c.byref(cfg),1,c.byref(count)) and count.value
W,H=3072,3072
surf=P(e.eglCreatePbufferSurface(D,cfg,arr(0x3057,W,0x3056,H,0x3038)))
ctx=P(e.eglCreateContext(D,cfg,None,arr(0x3098,3,0x3038)))
assert e.eglMakeCurrent(D,surf,surf,ctx)
g.glGetString.restype=c.c_char_p
print(g.glGetString(0x1F02))
src=open('pipeline/surface.glsl.js').read()
def part(key):return src.split('const '+key+' = /* glsl */`')[1].split('`;')[0].replace('${META.W0.toFixed(1)}','2576.0').replace('${META.H0.toFixed(1)}','1406.0')
def shader(k,s):
 a=g.glCreateShader(k)
 b=c.c_char_p(s.encode())
 g.glShaderSource(a,1,c.byref(b),None)
 g.glCompileShader(a)
 ok=I()
 g.glGetShaderiv(a,0x8B81,c.byref(ok))
 if not ok.value:
  buf=c.create_string_buffer(2048);g.glGetShaderInfoLog(a,2048,None,buf);raise Exception(buf.value)
 return a
def link(v,f):
 prog=g.glCreateProgram()
 for a in [v,f]:g.glAttachShader(prog,a)
 g.glLinkProgram(prog)
 ok=I()
 g.glGetProgramiv(prog,0x8B82,c.byref(ok))
 if not ok.value:
  buf=c.create_string_buffer(2048);g.glGetProgramInfoLog(prog,2048,None,buf);raise Exception(buf.value)
 return prog
f=shader(35632,'#version 300 es\n#define varying in\nout highp vec4 gl_FragColorNew;\n#define gl_FragColor gl_FragColorNew\n'.replace('gl_FragColorNew','pixel')+part('frag').replace('${common}',part('common')))
v=shader(35633,'#version 300 es\n#define varying out\n#define attribute in\nprecision highp float; in vec3 position; uniform mat4 projectionMatrix,viewMatrix;\n'+part('vert').replace('${common}',part('common')))
link(v,f)
# Sample a rect in the unfolded projection at high resolution.
v=shader(35633,'''#version 300 es
precision highp float;
uniform vec3 uC,uE,uN; uniform vec3 rect; out vec3 vP,vW;out float vC;
void main(){
 vec2 screen=vec2(gl_VertexID%129,gl_VertexID/129)/128.;
 vec2 km=((screen-.5)*vec2(1.,-1.)*rect.z+rect.xy-vec2(1288.,703.))*vec2(1.,-1.)*1.89393939/3800.;
 vC=length(km);vec3 d=uE*km.x+uN*km.y;vP=cos(vC)*uC+sin(vC)*normalize(d);vW=uC+d;
 gl_Position=vec4(2.*screen-1.,0.,1.);
}''')
pr=link(v,f)
g.glUseProgram(pr)
def loc(k):return g.glGetUniformLocation(pr,k.encode())
def u(k,*vs):getattr(g,'glUniform%df'%len(vs))(loc(k),*[c.c_float(x) for x in vs])
m=json.load(open('out/meta.json'))
C=np.array([0,np.sin(np.deg2rad(40)),np.cos(np.deg2rad(40))]);E=np.array([1,0,0]);N=np.cross(C,E)
for k,v in dict(uC=C,uE=E,uN=N,uL=.75*C-.5*E+.55*N,uMaw=m['maw'],uVolc=m['volcano'],uERect=[2380,-250,900,2000],uSRect=[-700,1250,2100,2230]).items():u(k,*v)
for k,v in dict(uR=3800,uMapW=2576*m['kmpx'],uMapH=1406*m['kmpx'],uMorph=1,uDetail=1,uVeil=1,uTime=5,uBorders=1).items():u(k,v)
files=json.loads(re.search('const files = (.*);',src)[1].replace("'",'"'))
for i,(k,file) in enumerate(zip('tGA tGN tGX tRA tRN tRX tSA tSN tSX tCl tDet tRS tSS tCan tEA'.split(),files)):
 path='out/'+file.replace('canopy.jpg','canopy.png')
 if file in ['region_normal.jpg','south_normal.jpg']:path='site/relief/'+file
 a=np.ascontiguousarray(Image.open(path).convert('RGBA'))
 tid=I();g.glGenTextures(1,c.byref(tid));g.glActiveTexture(33984+i);g.glBindTexture(3553,tid)
 g.glTexImage2D(3553,0,6408,a.shape[1],a.shape[0],0,6408,5121,P(a.ctypes.data))
 for j in (10242,10243):g.glTexParameteri(3553,j,10497 if i in [10,13] or (i in [0,1,2,9] and j==10242) else 33071)
 g.glTexParameteri(3553,10241,9987);g.glGenerateMipmap(3553);g.glUniform1i(loc(k),i)
assert g.glGetError()==0
idx=np.array([i+j*129 for j in range(128) for i in range(128)],dtype='uint16')
idx=(idx[:,None]+np.array([0,1,129,1,130,129],dtype='uint16')).flatten()
u('rect',1080,1660,3600)
def render(mode):
 u('uDebug',mode)
 g.glDrawElements(4,idx.size,5123,P(idx.ctypes.data))
 out=np.empty((H,W,4),dtype=np.uint8)
 g.glReadPixels(0,0,W,H,6408,5121,P(out.ctypes.data))
 assert g.glGetError()==0
 return out[::-1]
color=render(0)
field=render(1)
coverage=render(2)
if os.environ.get('RELIEF_WORK'):
    np.savez(os.environ['RELIEF_WORK']+'/bake_in.npz',color=color,field=field,coverage=coverage)
    raise SystemExit('raw layers saved')
from PIL import ImageFilter
from pathlib import Path
target=Path('site/globe')
target.mkdir(exist_ok=True)
# Fit a smooth relative height field to the imported, exaggerated east/north
# slope normals. Damped integration prevents low-frequency drift at seams.
def relative_height(field):
    # Input pixels encode normals, border coverage and water.
    # Use individual channels, since the fourth channel holds water, not opacity.
    nx,ny=[np.array(Image.fromarray(field[:,:,k]).resize((1536,1536)),dtype='f')/127.5-1 for k in [0,1]]
    nx,ny=-nx,ny
    fx=2j*np.pi*np.fft.rfftfreq(1536)[None,:]
    fy=2j*np.pi*np.fft.fftfreq(1536)[:,None]
    z=np.fft.irfft2((fx*np.fft.rfft2(nx)+fy*np.fft.rfft2(ny))/(fx**2+fy**2-0.0012))
    z=np.clip((z+.25)*.145,0,1)**.84
    return np.array(Image.fromarray(z.astype('f')).resize((3072,3072)))
elev=relative_height(field)
# Exclude sea and river channels, and feather the existing landmark footprints.
Y,X=np.ogrid[:3072,:3072]
x=X.astype('f')*3600/3072-720
y=Y.astype('f')*3600/3072-140
for cx,cy,rx,ry in [(1345,1325,264,160),(750,2340,430,380),(1548,1062,45,45),(2190,993,70,70)]:
    elev *= np.clip((((x-cx)/rx)**2+((y-cy)/ry)**2-1)*1.8,0,1)
elev *= (1-field[:,:,3].astype('f')/255)
h=np.clip(elev*255,0,255).astype('uint8')
# Northwest light, with broad shadows on the leeward side of mountain spurs.
occlusion=np.zeros_like(elev)
for stride in [2,5,10,17,26,40]:
    occlusion=np.maximum(occlusion,np.roll(elev,(stride,stride),axis=(0,1))-elev-stride*.019)
base=Image.fromarray(color).convert('RGB')
shade=np.minimum(occlusion*1.2,.56)
rgb=np.array(base,dtype='f')
rgb+=(rgb-np.array(base.filter(ImageFilter.GaussianBlur(2)),dtype='f'))*.46
rgb*=1-shade[:,:,None]*np.array([1.,.84,.57],dtype='f')
art=Image.fromarray(np.clip(rgb,0,255).astype('uint8'))
from satellite import satellite
satellite(art, coverage, field, h, target)
from terrain import tiles
tiles(target,coverage,h)
# Preserve narrow borders and water in separate channels, losslessly.
fields=Image.merge('RGB',[Image.fromarray(a) for a in [h,field[:,:,2],field[:,:,3]]]).resize((2048,2048),Image.Resampling.LANCZOS)
fields=fields.point(lambda v: min(255,round(v/4)*4))
fields.save(target/'surface.webp',lossless=True,method=4)
size=(2048,1024)
globalmap=Image.open('out/global_albedo.jpg').convert('RGB').resize(size)
visibility=Image.open('out/global_aux.png').getchannel('G').resize(size).point(lambda a: min(255,a*1.15))
clouds=Image.open('out/clouds.jpg').convert('L').resize(size)
mist=Image.merge('RGB',[clouds.point(lambda a:offset+a*.21) for offset in [68,80,93]])
Image.composite(globalmap,mist,visibility).save(target/'world.webp',quality=81)
clouds.resize((1024,512)).save(target/'clouds.webp',quality=84)
from maelstrom import whirlpool
whirlpool(target)
from terrain import micro
micro(target)
