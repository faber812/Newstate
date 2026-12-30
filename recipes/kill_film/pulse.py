"""Waves of light that start at the enemy and run through the real shape of a recorded scene.
W = World(depth of the frame, enemy pixel, ...) gives for every pixel u = distance to the enemy / distance camera-enemy, and the normals.
front(u, R) = what the wave has passed, edge(u, R) = its bright line."""
import sys,os,math,numpy as np,cv2; sys.path[:0]=['projects/film02','.']
from looks import lin,srgb,white
DEEP='projects/film02/tmp/deep'; F0=987.
GOLD=np.float32([1.9,1.18,.42]); VIO=np.float32([.62,.16,1.9]); MAG=np.float32([1.75,.18,1.15]); RED=np.float32([.95,.03,.09]); ICE=np.float32([.55,.95,1.9])
def gb(a,s):
    """gaussian blur; a wide one is done on a smaller copy"""
    if s<7: return cv2.GaussianBlur(a,(0,0),s)
    f=2 if s<14 else 4 if s<32 else 8; h,w=a.shape[:2]; b=cv2.resize(a,(max(w//f,1),max(h//f,1)),interpolation=cv2.INTER_AREA); return cv2.resize(cv2.GaussianBlur(b,(0,0),s/f),(w,h),interpolation=cv2.INTER_LINEAR)
def st(a,b,x): x=np.clip((x-a)/(b-a),0,1); return x*x*(3-2*x)
_D={}
def raw(k):
    if k not in _D:
        p=f'{DEEP}/{k:05d}.npy'; _D[k]=np.load(p).astype(np.float32) if os.path.exists(p) else None
        if len(_D)>14: _D.pop(next(iter(_D)))
    return _D[k]
class Deep:
    """depth of a scene, one scale for the whole effect: every measured frame is fitted to the one before"""
    def __init__(s,ks,near=2.2,far=400.,cache=None):
        import json; s.ks=[k for k in ks if os.path.exists(f'{DEEP}/{k:05d}.npy')]; s.c={}; p=cache and f'{DEEP}/{cache}.json'
        if p and os.path.exists(p): j=json.load(open(p)); s.c={int(k):v for k,v in j['c'].items()}; s.r=j['r']
        else:
            last=None
            for k in s.ks:
                d=raw(k)[::12,::12].ravel()
                if last is None: s.c[k]=(1.,0.)
                else:
                    A=np.stack([d,np.ones_like(d)],1); y=last; w=np.ones_like(d)
                    for _ in range(12): q=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0]; r=np.abs(A@q-y); w=1/np.sqrt(1+(r/(np.median(r)*1.5+1e-6))**2)
                    q=(q[0]*.97+.03*(last.std()/(d.std()+1e-6)),q[1]); s.c[k]=(float(q[0]),float(np.median(y-q[0]*d)))
                last=s.c[k][0]*d+s.c[k][1]
            a=np.concatenate([(s.c[k][0]*raw(k)[::20,::20]+s.c[k][1]).ravel() for k in s.ks[::3]]); s.r=(float(np.percentile(a,.6)),float(np.percentile(a,99.7)))
            if p: json.dump(dict(c=s.c,r=s.r),open(p,'w'))
        s.near,s.far=near,far
    def iz(s,x):
        """inverse metres at source frame x (may lie between two measured ones), 960x540"""
        i=int(np.clip(np.searchsorted(s.ks,x,'right')-1,0,len(s.ks)-1)); a=s.ks[i]; b=s.ks[min(i+1,len(s.ks)-1)]; u=0 if a==b else np.clip((x-a)/(b-a),0,1); f=lambda k:s.c[k][0]*raw(k)+s.c[k][1]; d=f(a) if u<.02 else f(a)*(1-u)+f(b)*u; q=np.clip((d-s.r[0])/(s.r[1]-s.r[0]),0,1.2); return q*(1/s.near-1/s.far)+1/s.far
def fill(d,m):
    """values under the mask m (0..1) are taken from around it, from coarse to fine"""
    w=1-m; P=[(d*w,w)]
    while min(P[-1][0].shape)>6: P.append(tuple(cv2.pyrDown(a) for a in P[-1]))
    o=P[-1][0]/np.maximum(P[-1][1],1e-4)
    for a,b in P[-2::-1]: u=cv2.pyrUp(o,dstsize=(a.shape[1],a.shape[0])); k=np.clip(b*1.6-.3,0,1); o=np.where(b>1e-3,a/np.maximum(b,1e-3),u)*k+u*(1-k)
    return o.astype(np.float32)
def guided(d,im,r=6,e=4e-4):
    g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype(np.float32)/255; b=lambda a:cv2.boxFilter(a,-1,(r,r)); mg,md=b(g),b(d); A=(b(g*d)-mg*md)/(b(g*g)-mg*mg+e); return b(A)*g+b(md-A*mg)
class World:
    def __init__(s,iz,im,at,dist,W,H,zoom=1.,flat=2.6,hole=None):
        """at: enemy pixel (1920x1080), dist: its metres (None = as measured there); flat: things further than flat*dist are pulled in"""
        h,w=540,960; sm=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA); iz=np.maximum(guided(iz.astype(np.float32),sm),1/900.); iz=iz if hole is None else fill(iz,hole); z=1/iz; x,y=at[0]/2,at[1]/2
        if dist is None: p=z[int(np.clip(y-6,0,h-1)):int(np.clip(y+7,1,h)),int(np.clip(x-6,0,w-1)):int(np.clip(x+7,1,w))]; dist=float(np.percentile(p,35))
        zm=flat*dist; z=zm*(1-np.exp(-z/zm*1.25)); ze=zm*(1-math.exp(-dist/zm*1.25)); fx=F0/2*zoom; fy=fx*1.2273; yy,xx=np.mgrid[0:h,0:w].astype(np.float32); X,Y=(xx+.5-w/2)/fx*z,(yy+.5-h/2)/fy*z; ex,ey=(x-w/2)/fx*ze,(y-h/2)/fy*ze; s.ze=ze
        u=np.sqrt((X-ex)**2+(Y-ey)**2+(z-ze)**2)/ze; q=lambda a:cv2.GaussianBlur(a,(0,0),2.2); X,Y,Z=q(X),q(Y),q(z); dx=lambda a:cv2.Sobel(a,cv2.CV_32F,1,0,ksize=3); dy=lambda a:cv2.Sobel(a,cv2.CV_32F,0,1,ksize=3); a=np.stack([dx(X),dx(Y),dx(Z)],-1); b=np.stack([dy(X),dy(Y),dy(Z)],-1); n=np.cross(b,a); n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9; n=np.where(n[...,2:]>0,-n,n)
        L=np.stack([ex-X,ey-.10*ze-Y,ze*.96-Z],-1); s.nl=np.clip((n*L).sum(-1)/(np.linalg.norm(L,axis=-1)+1e-6),0,1); sun=np.clip((n*(np.float32([-.52,-.70,-.49]))).sum(-1),0,1); s.sun=cv2.GaussianBlur(sun,(0,0),1.2); up=lambda a:a if W==w else cv2.resize(a,(W,H),interpolation=cv2.INTER_LINEAR if W>w else cv2.INTER_AREA); s.u=up(u); s.nl=up(cv2.GaussianBlur(s.nl,(0,0),1.5)); s.z=up(z); s.sun=up(s.sun); s.W,s.H=W,H
_N=None
def noise(W,H,sh=0.):
    """slow wobble, so that a front is not a perfect ball"""
    global _N
    if _N is None: r=np.random.default_rng(5); n=cv2.GaussianBlur(np.tile(r.standard_normal((270,480)).astype(np.float32),(3,3)),(0,0),16)[270:540,480:960].copy(); _N=n/n.std()
    return cv2.resize(np.roll(_N,(int(sh*3),int(sh*5)),(0,1)),(W,H),interpolation=cv2.INTER_CUBIC)
def front(w,R,soft=.05,wob=.035,sh=0.):
    q=(R-w.u)/(soft*(.35+R)); return np.clip(st(-1,1,q+wob/soft*noise(w.W,w.H,sh)*.6),0,1)[...,None]
def edge(w,R,thick=.030,wob=.035,sh=0.,soft=.05):
    q=(R-w.u)/(soft*(.35+R))+wob/soft*noise(w.W,w.H,sh)*.6; q=q*soft/thick; return np.exp(-q*q)[...,None]
def tail(w,R,l=.22): q=(R-w.u)/(l*(.3+R)); return np.where(q>0,np.exp(-q),0.)[...,None].astype(np.float32)
def night(x,g=3.2,sat=1.12,mix=(1.03,1.0,1.02)):
    """a dark night picture (linear) as a bright evening: lifts the shadows, keeps the interface from burning"""
    k=x.shape[1]/1920; y=x@np.float32([.2126,.7152,.0722]); yb=gb(y,30*k); a=1/(1+yb/.16); z=y*(g*a+1-a); z=z/(1+z*.18); r=(z/np.maximum(y,1e-4))[...,None]; o=x*r; m=o@np.float32([.2126,.7152,.0722]); return np.clip(m[...,None]+(o-m[...,None])*sat,0,None)*np.float32(mix)
def bloom(o,t=.78,a=.5):
    b=cv2.resize(np.maximum(o-t,0),(480,270),interpolation=cv2.INTER_AREA); b=cv2.GaussianBlur(b,(0,0),7)+.6*cv2.GaussianBlur(b,(0,0),22); return o+a*cv2.resize(b,(o.shape[1],o.shape[0]),interpolation=cv2.INTER_LINEAR)
def lit(w,x,R,col,power,r0=.35,since=None):
    """light of the colour col at the enemy: power falls off with the distance, only where the front has been"""
    a=power/(1+(w.u/r0)**2)*(.35+.65*w.nl); return x*(a[...,None]*col)
_G={}
def clay(w,clean,hud=None,amt=1.):
    """the paper world: the scene's shape in soft white light, a little of the picture's own edges. clean: rgb without the interface (float or uint8), size of w"""
    H,W=w.H,w.W; g=cv2.cvtColor(np.clip(clean,0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(np.float32)/255; g=np.sqrt(g+.002); k=W/1920; b=gb(g,22*k); d=g-b; s=np.sqrt(gb(d*d,40*k))+.045; t=d/s*np.clip(s/.09,.5,1.15)
    if hud is not None: t=t*hud
    t=np.tanh(t*.9)*.30+.16*np.clip(b-.5,-.35,.35)
    iz=1/w.z; q=[(gb(iz,r*k)-iz)/iz for r in (14,60)]; ao=np.clip(q[0],0,1.)*.75+np.clip(q[1],0,1.)*.38
    v=np.clip(.40+.42*w.sun+t-ao,0.,1); v=v*v*(3-2*v)*.55+v*.45; lo=np.float32([.10,.09,.19]); hi=np.float32([.93,.925,.965]); o=lo+(hi-lo)*v[...,None]; far=np.clip((w.z/w.ze-1.65)/.7,0,1)[...,None]*.86; return (o*(1-far)+np.float32([.90,.92,1.0])*far)*amt
