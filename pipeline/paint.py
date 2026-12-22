"""Paint the land from its elevation: rock, scree, alpine meadow and snow follow
height, slope and latitude; valleys are greener than ridges. Water, rivers,
borders and the veil come from the existing layers and are not repainted."""
import cv2, numpy as np
from elevation import SPAN, ramp, blur, noise, grid, ellipse

EX=8.5                                   # slope exaggeration used for lighting
SUN=np.array([-.5,-.55,.75])/np.linalg.norm([-.5,-.55,.75])   # map frame, y down

def mix(a,b,t): return a+(np.asarray(b,'f')-a)*t[...,None]

def landmarks(z,true_h,known):
    """Mesa back in, flat footings under the 3D tree and pillars, veil respected."""
    n=z.shape[0]
    rock=cv2.resize(true_h,(n,n),interpolation=cv2.INTER_LINEAR)
    top=cv2.morphologyEx((rock>1.15).astype('u1'),cv2.MORPH_OPEN,np.ones((25,25),'u1')).astype('f')
    top*=1-ellipse(n,828,2236,215,190,1,1.02)
    top=cv2.GaussianBlur(top,(0,0),1.6)
    z=z*(1-top)+top*(1.25+.25*(z-blur(z,30)))
    # Skycrown is one great peak: smoothing must not rob it of its summit.
    xx,yy=grid(n); z=z*(1+.75*np.exp(-((xx-1548)**2+(yy-1062)**2)/30**2))
    z=z*ellipse(n,1345,1325,215,125,.9,1.75)
    z=z*ellipse(n,576,2416,150,135,.9,1.5)
    k=cv2.resize(known,(n,n),interpolation=cv2.INTER_LINEAR)
    return (z*ramp(.12,.6,k)).astype('f')

def plains(z,env,river):
    """Rolling relief stays in hill country; plains and floodplains lie flatter."""
    n=z.shape[0]; k=n/3072
    e=cv2.resize(env,(n,n)); r=cv2.resize(river.astype('f'),(n,n))
    wild=ramp(.10,.50,e+.10*noise(n,n/70,31)+.06*noise(n,n/160,32))
    flood=np.clip(blur(r,5*k)*2.2,0,1)
    keep=np.clip(.55+.45*wild,0,1)*(1-.6*flood*(1-ramp(.6,1.5,e)))
    s=blur(z,7*k)
    return np.maximum(s+(z-s)*keep,0).astype('f')

def unwarp(z,wet):
    """Bend the terrain a little so no ridge keeps the simulation grid's compass
    directions. Displacement fades to nothing at water and rivers."""
    n=z.shape[0]; w=cv2.resize(wet.astype('u1'),(n,n),interpolation=cv2.INTER_NEAREST)
    away=ramp(3,26,cv2.distanceTransform(1-w,cv2.DIST_L2,5))
    y,x=np.mgrid[:n,:n].astype('f')
    for q,(cell,amp) in enumerate([(130,6.),(42,1.3)]):
        x+=away*amp*noise(n,cell,81+2*q); y+=away*amp*noise(n,cell,82+2*q)
    return cv2.remap(z,x,y,cv2.INTER_CUBIC)

def lighting(z,sea,L):
    n=z.shape[0]; zc=np.ascontiguousarray((z/(SPAN/n)*EX).astype('f'))
    gy,gx=np.gradient(zc)
    # Cartographer's trick: gentle country gets more exaggeration than the peaks.
    g=np.hypot(gx,gy); lift=1+1.5/(1+(blur(g,14)/.35)**2); gx*=lift; gy*=lift
    d=np.clip((-SUN[0]*gx-SUN[1]*gy+SUN[2])/np.sqrt(1+gx*gx+gy*gy),0,1)
    ao=np.empty_like(zc); sh=np.empty_like(zc)
    L.light(zc.ctypes.data,ao.ctypes.data,sh.ctypes.data,n,n,float(SUN[0]),float(SUN[1]),float(SUN[2]),46)
    sh=cv2.GaussianBlur(sh,(0,0),1.1)
    sun=d*(.30+.70*sh); sky=ao*ao
    s=np.stack([.86*sun+.30*sky,.84*sun+.335*sky,.78*sun+.42*sky],2)
    s/=np.array([.86,.84,.78],'f')*SUN[2]+np.array([.30,.335,.42],'f')
    w=cv2.resize(sea.astype('f'),(n,n))[...,None]
    return (s*(1-w)+w).astype('f')

def colour(old,col,cov,z6,A6,env):
    """Unlit land colour at 3072. old = present atlas, col = generator colour."""
    n=3072
    z=cv2.resize(z6,(n,n),interpolation=cv2.INTER_AREA)
    A=cv2.resize(np.log2(A6+1),(n,n),interpolation=cv2.INTER_AREA)
    dx=SPAN/n; gy,gx=np.gradient(cv2.GaussianBlur(z,(0,0),.8)/dx); slope=np.hypot(gx,gy)
    forest,water,stream,known=np.moveaxis(cov.astype('f')/255,2,0)
    land=(water<.3)&(stream<.05)
    white=(col.min(2)>.60)&(np.ptp(col,2)<.12)
    high=(env>.95)|((white|(old.min(2)>150))&(env>.5))
    # Old painted rock, snow and Scar pixels must not bleed into their surroundings.
    r,g,b=np.moveaxis(old,2,0); sat=np.ptp(old,2)
    grey=(sat<30)&(old.max(2)>62)&(known>.8)&(forest<.5)
    x,y=grid(n); near=((x-1345)/290)**2+((y-1325)/170)**2<1
    scar=near&((r>g+5)|(old.max(2)<34))
    scar=cv2.dilate(scar.astype('u1'),np.ones((9,9),'u1'))>0
    ok=(land&~high&~grey&~scar).astype('f')
    def fill(mask,s):
        w=blur(mask,s); return np.stack([blur(old[:,:,c]*mask,s) for c in range(3)],2),w
    out=None
    wide,ww=fill(ok,46); far,fw=fill(ok,150)
    far/=np.maximum(fw,1e-4)[...,None]; t=ramp(.03,.25,ww)[...,None]
    base=far*(1-t)+wide/np.maximum(ww,1e-3)[...,None]*t
    for cls in (forest>.5,forest<=.5):
        m=ok*cls; a,w=fill(m,4.5); t=ramp(.05,.4,w)[...,None]
        part=a/np.maximum(w,1e-3)[...,None]*t+base*(1-t)
        out=part if out is None else np.where(cls[...,None],part,out)
    rgb=out
    ex=(x-1288)*.000498405; ny=(703-y)*.000498405; rad=np.hypot(ex,ny)
    lat=np.degrees(np.arcsin(np.clip(.642788*np.cos(rad)+.766044*ny*np.sinc(rad/np.pi),-1,1)))
    a1,a2,a3,a4=noise(n,n/40,51),noise(n,14,52),noise(n,5,53),noise(n,1.6,54)
    # Lowland snow keeps the climate it always had.
    cold=ramp(.36,.66,col.min(2))*(1-ramp(.12,.22,np.ptp(col,2)))*((env<.95)|(lat>51))*land
    frost=ramp(.18,.72,cv2.GaussianBlur(cold.astype('f'),(0,0),5)+.10*a2+.08*a3+.03*a4)*ramp(38,42,lat)
    dry=ramp(8,46,rgb[:,:,0]-rgb[:,:,1])*ramp(22,60,rgb[:,:,0]-rgb[:,:,2])
    green=(1-frost)*(1-dry)
    # moisture: wet, dark valley floors; paler, straw-coloured crests
    twi=A-2.2*np.log2(slope*60+1); twi=np.clip((twi-blur(twi,16))/3.2,-1.2,1.4)
    rgb=rgb*(1+(.03*a1+.045*a2+.06*a3+.05*a4)*(1-frost))[...,None]
    rgb=rgb*(1+green[...,None]*(-twi)[...,None]*np.array([.115,.055,.10],'f'))
    # Woodland climbs damp lower slopes of the hills
    wood=ramp(.25,.9,.55*twi+.35*a2+.3*a3+.35*ramp(.02,.09,slope))*ramp(.25,.6,z)*(1-ramp(1.3,2.0,z))*green*ramp(24,36,np.abs(lat))
    rgb=mix(rgb,np.array([50,68,40],'f'),wood*.62)
    trees=np.maximum(forest*(1-ramp(1.5,2.3,z)),wood)*(1-frost)
    rgb=rgb*(1+trees*(.12*a4+.10*a3))[...,None]
    # Alpine belts
    zz=z+.10*a2+.08*a3+.12*a1
    alp=ramp(.8,1.5,zz)*green
    rgb=mix(rgb,np.stack([117+9*a2,112+8*a2,76+6*a2],2),alp*.62)
    bare=np.clip(ramp(.085,.20,slope+.018*a3)*ramp(.45,1.1,zz)+ramp(1.55,2.5,zz)*.9,0,1)
    strata=np.sin(z*26+1.6*a1+.5*a2)
    grey=np.stack([116+10*strata+9*a3,107+9*strata+9*a3,97+7*strata+9*a3],2)
    warm=np.stack([164+15*strata+9*a3,116+11*strata+8*a3,78+8*strata+7*a3],2)
    rgb=mix(rgb,mix(grey,warm,dry),bare*.86)
    line=np.interp(np.abs(lat),[0,18,30,38,44,50,56,62],[8,5.2,3.4,2.3,1.75,1.3,.8,.3]).astype('f')
    # Ranges drawn snow-capped on the original map stay snow-capped.
    line=line-1.05*np.clip(blur((white&(env>.9)).astype('f'),18)*7,0,1)*np.clip(line-.9,0,1)
    line=line-.7*(1-ellipse(n,1548,1062,48,48,.4,1.2))
    hollow=np.clip((blur(z,5)-z)*3,-.35,.35)
    snow=ramp(-.35,.55,z+hollow+.13*a2+.07*a3-line)*(1-.90*ramp(.19,.40,slope+.035*a3+.02*a4))
    snow=np.maximum(snow,frost*(1-.7*ramp(.17,.36,slope)))
    rgb=mix(rgb,np.stack([231+4*a3,237+4*a3,244+3*a3],2),snow*.95)
    return np.clip(rgb,0,255).astype('f'),dict(z=z,slope=slope,snow=snow,land=land)
