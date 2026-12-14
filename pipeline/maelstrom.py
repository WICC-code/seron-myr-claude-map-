"""Polar foam and currents. Horizontal wrap is one complete revolution."""
import numpy as np
from scipy.ndimage import map_coordinates
from PIL import Image
from satellite import ramp,mix

def whirlpool(target):
    rng=np.random.default_rng(271)
    r,a=np.mgrid[0:512,0:1024].astype('f')
    r/=511
    a*=np.pi/512
    theta=a+2.92*np.log(.067+r)
    def eddies(x,y,n):
        noise=rng.normal(0,.72,(n,n)).astype('f')
        return map_coordinates(noise,[y*n,x*n],order=3,mode='grid-wrap')
    x=theta/(np.pi*2);y=r
    s=eddies(x,y,8);q=eddies(x,y,21)
    u=x+.018*s+.007*q
    v=y+.028*eddies(x,y,10)+.013*q
    grain=sum(eddies(u,v*2.8,n)*k for n,k in [(21,.42),(45,.33),(91,.24),(213,.20),(419,.19)])
    t=theta+.18*s+.08*q+.07*grain
    swell=np.sin(t*4+.75*np.sin(t*3)+s*.3)
    spray=np.sin(19*t+12*r+q)
    lip=np.exp(-((r-.192+.018*s+.01*q)/.056)**2)
    foam=ramp(.64,1.38,.74*swell+.31*spray+.26*q+.8*grain+.69*lip+.25*(1-r))
    body=ramp(.075,.31,r+.025*s+.009*q)
    sea=mix(np.array([1,5,16]),[8,97,122],body)
    sea=mix(sea,[50,170,177],body*ramp(-.69,1.18,swell+.34*spray+.65*grain))
    sea=mix(sea,[199,241,237],foam*ramp(.118,.19,r)*.96)
    sea*=np.clip(.77+.31*np.cos(a+2.1)+.19*grain+.25*lip,.3,1.2)[...,None]
    Image.fromarray(np.clip(sea,0,255).astype('uint8')).save(target/'current.webp',quality=91)
