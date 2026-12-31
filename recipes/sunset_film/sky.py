"""Panorama of soft evening clouds: density and how thick they are towards the sun, 360 x 46 degrees, 10 px a degree -> t/sky.npy"""
import numpy as np,cv2,math; from numba import njit,prange
@njit(cache=True,fastmath=True)
def hsh(i,j,s):
    n=(i*374761393+j*668265263+s*1274126177)&0xffffffff; n=((n^(n>>13))*1274126177)&0xffffffff; return ((n^(n>>16))&0xffff)/65535.
@njit(cache=True,fastmath=True)
def vn(x,y,s):
    i,j=math.floor(x),math.floor(y); u,v=x-i,y-j; u=u*u*u*(u*(u*6-15)+10); v=v*v*v*(v*(v*6-15)+10); i=int(i); j=int(j)
    return (hsh(i,j,s)*(1-u)+hsh(i+1,j,s)*u)*(1-v)+(hsh(i,j+1,s)*(1-u)+hsh(i+1,j+1,s)*u)*v
@njit(cache=True,fastmath=True)
def fbm(x,y,s,far):
    a,t,w=.5,0.,0.; c,d=.8,.6
    for o in range(7):
        k=a/(1+far*(1.9**o)*.012); t+=k*vn(x,y,s+o)+(a-k)*.5; w+=a; a*=.52; x,y=(x*c-y*d)*2.03+17.1,(x*d+y*c)*2.03+9.7
    return t/w
@njit(cache=True,parallel=True,fastmath=True)
def pano(W,H,seed):
    P=np.zeros((H,W,2),np.float32)
    for y in prange(H):
        el=(y+.5)/H*46*math.pi/180+.012; r=1/math.tan(el)
        for x in range(W):
            az=(x+.5)/W*2*math.pi; X=math.sin(az)*r*1.05; Z=math.cos(az)*r*1.05; far=r
            q=fbm(X*.55+3.1,Z*.55,seed,far)-.5; q2=fbm(X*.55-8.2,Z*.55+5.7,seed+40,far)-.5
            d=fbm(X*.62+q*2.6,Z*1.05+q2*2.6,seed+11,far); d2=fbm(X*2.1+q*5,Z*3.4+q2*5,seed+23,far)
            v=d*.76+d2*.24; c=(v-.485)/.17; c=0. if c<0 else 1. if c>1 else c; c=c*c*(3-2*c); P[y,x,0]=c; P[y,x,1]=min(max((v-.50)/.22,0),1)
    return P
if __name__=='__main__':
    P=pano(3600,460,5); P[...,0]=cv2.GaussianBlur(P[...,0],(0,0),1.1); np.save('projects/ny27/at/t/sky.npy',P); cv2.imwrite('projects/ny27/at/t/sky.jpg',(np.vstack([P[::-1,:1800,0],P[::-1,1800:,0]])*255).astype(np.uint8)); print(P.mean((0,1)))
