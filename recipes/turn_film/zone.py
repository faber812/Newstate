"""The violet veil of the zone at the edges of the picture: taken off as a veil (picture = scene*(1-a) + violet*a), a found on a small smooth copy so no blocks show.  dz(BGR uint8, k=1) -> BGR uint8"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
W,H=1920,1080; V=np.float32([250,38,62])
_x,_y=(np.arange(240)-119.5)/120,(np.arange(135)[:,None]-67)/67.5; _r=np.maximum(np.hypot(_x,_y),np.maximum(np.abs(_x),np.abs(_y))*1.02); _q=np.clip((_r-.50)/.34,0,1); EDGE=(_q*_q*(3-2*_q)).astype(np.float32)
def veil(f,ratio=1.22,amax=.80):
    s=cv2.GaussianBlur(cv2.resize(f,(240,135),interpolation=cv2.INTER_AREA).astype(np.float32),(0,0),2.2); m=np.maximum(s[...,1],s[...,2]*.9); a=(s[...,0]-ratio*m-6)/(V[0]-ratio*V[1]); a=np.clip(a,0,amax)*EDGE; return cv2.GaussianBlur(a,(0,0),2.5)
def dz(f,k=1.,a=None):
    a=veil(f) if a is None else a; A=cv2.resize(a*k,(W,H),interpolation=cv2.INTER_CUBIC)[...,None]; g=f.astype(np.float32); o=(g-A*V)/(1-A)
    o=o*(1+.45*A); m=np.maximum(o[...,1],o[...,2]); cap=1.30*m+18; e=np.clip(cv2.resize(EDGE,(W,H)),0,1)*min(k,1.); b=o[...,0]; o[...,0]=np.where(b>cap,b+(cap+(b-cap)*.35-b)*e,b)          # the edge gets its light back, what is left of the violet fades
    return np.clip(o,0,255).astype(np.uint8)
if __name__=='__main__':
    from sheet import rd
    O=[]
    for k in map(int,sys.argv[2:]): f=next(rd(k,k+1,1,W,H))[1]; o=dz(f); O.append(np.vstack([cv2.resize(x,(800,450),interpolation=cv2.INTER_AREA) for x in (f,o)]))
    while len(O)%3: O.append(O[0]*0)
    cv2.imwrite(sys.argv[1],np.vstack([np.hstack(O[i:i+3]) for i in range(0,len(O),3)]),[1,88])
