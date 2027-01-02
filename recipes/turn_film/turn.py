"""The world turns over: the roof after the fifth kill -> the crossroads that hangs above it.  One camera that only turns; both places are the live cleaned frames, the interface stays still on the screen.
python turn.py out_dir scale sub frames...      (film frames 318..392)"""
import sys,os,glob,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from cam import rot,RY
from place import Place
NEAR='NEAR' in os.environ; W,Hh=1920,1080; BEAT=44.302
T0=318.
HIT,ARR,FALL,LAND,HIT6=304.9,349.2,371.35,393.5,482.1          # kill, both towns stand as walls, they let go, the second one slams into place, next kill
FA,FB=1940,2654          # the moment that stands still while the world turns
def srcA(t):
    if t>=334: return FA          # from the fastest part of the turn on one clean picture stands still
    u=min(max(t-T0,0),32.); return int(round(1911+T0-HIT+(t-T0 if t<T0 else u-u*u/64)))          # he runs on and comes to rest in mid-air
UNF=374.5
def srcB(t): return max(2636,int(round(FB if t<UNF else (FB-(t-UNF)*(FB-(2724-(HIT6-LAND)))/(LAND-UNF) if t<LAND else 2724-(HIT6-t)))))          # runs back to where the next fight needs it, unseen in the fall
GAP=24.; DRIFT=.26
def _path():
    """degrees of the turn over film time: thrown over, hanging for a moment with both towns as walls, then it falls like something heavy and bounces twice"""
    h=1/16; t=np.arange(T0,LAND+40+h,h); x=np.clip((t-T0)/(ARR-T0),0,1); sm=lambda q:np.clip(q,0,1)**2*(3-2*np.clip(q,0,1))
    dr=DRIFT*sm((t-T0-20)/10)*(t<LAND); g1=np.where(t<ARR,x**1.5*(1-x)**1.7,0); y=np.clip((t-FALL)/(LAND-FALL),0,1); g2=np.where((t>FALL)&(t<LAND),y**1.55,0); want=90-DRIFT*(FALL-ARR)*.62
    v=g1*(want-(dr*(t<ARR)).sum()*h)/(g1.sum()*h)+dr; v=v+g2*(180-v.sum()*h)/(g2.sum()*h); e=np.cumsum(v)*h
    for t0,n,a in ((LAND,8.,2.1),(LAND+8,5.,.55)): z=(t-t0)/n; m=(z>=0)&(z<1); e[m]=180-a*4*z[m]*(1-z[m])
    e[t>=LAND+13]=180.; return t,e/180
_T,_E=_path()
def ease(t): return float(np.interp(t,_T,_E))
def jolt(t):
    """the thud: the camera is knocked down and comes back (pixels at 1080p)"""
    z=t-LAND; return 0. if z<0 or z>22 else float(15*np.exp(-z/4.2)*np.cos(z*1.15))
def gap(t):
    """how high above this horizon the other town's horizon hangs: it comes down out of the sky while the turn begins, and this one is carried off again at the end"""
    a=np.interp(t,[T0,T0+6,T0+20,ARR-6],[62.,54.,31.,24.]); b=np.interp(t,[FALL+6,LAND-8,LAND-2,LAND],[0.,4.,16.,26.]); return float(a+b)
def nosky(im):
    """what is not sky: 255 on houses, trees and ground, soft by a pixel"""
    b,g,r=[im[...,i].astype(np.int32) for i in range(3)]; c=(((b>=r+2)&(b>=g-6)&(b+g+r>495))|(np.minimum(np.minimum(b,g),r)>212)).astype(np.uint8); c=cv2.morphologyEx(c,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); n,lab,st,_=cv2.connectedComponentsWithStats(c,connectivity=4); k=np.zeros(n,np.uint8); k[1:]=(st[1:,1]<8)&(st[1:,4]>1500); sky=k[lab]; n,lab,st,_=cv2.connectedComponentsWithStats(1-sky); k=np.ones(n,np.uint8); k[1:]=st[1:,4]>260; m=(k[lab]*(1-sky)*255).astype(np.uint8); return cv2.GaussianBlur(m,(0,0),.8)
class Pl:
    """one place: picture and camera of a live frame, and a higher look of the same place for what lies above its upper edge"""
    def __init__(s,nm,tr,caps): s.nm=nm; s.P=Place(tr); s.c={}; s.caps=caps
    def im(s,k):
        if k not in s.c:
            d=f'projects/edit04/cl/{s.nm}/'; im=None
            for a in 'sxw':
                if os.path.exists(d+f'{a}_{k:05d}.png'): im=cv2.imread(d+f'{a}_{k:05d}.png'); break
            if im is None and NEAR: q=min((int(os.path.basename(q)[2:7]) for q in glob.glob(d+'[xw]_*.png')),key=lambda q:abs(q-k)); im=cv2.imread(d+(f'x_{q:05d}.png' if os.path.exists(d+f'x_{q:05d}.png') else f'w_{q:05d}.png'))
            if im is None: raise SystemExit(f'no {d} {k}')
            if len(s.c)>6: s.c.pop(next(iter(s.c)))
            s.c[k]=np.dstack([im,nosky(im)])
        return s.c[k]
    def cap(s,k):
        q=f'projects/edit04/cl/{s.nm}/c_{k:05d}.png'
        if not hasattr(s,'_c'): s._c={}
        if k not in s._c: im=cv2.imread(q) if os.path.exists(q) else s.im(k)[...,:3]; s._c[k]=np.dstack([im,nosky(im)])
        return s._c[k]
    def cam(s,k): _,R,f=s.P.cam(k); return float(np.degrees(np.arcsin(R[2][2]))),f
    def sky(s):
        """smooth sky: its colour by height only"""
        if not hasattr(s,'_s'): im=s.cap(s.caps[0])[...,:3]; s._s=np.append(np.median(cv2.GaussianBlur(im[2:60].astype(np.float32),(0,0),6).reshape(-1,3),0),0).astype(np.float32)
        return s._s
x_,y_=np.meshgrid(np.arange(W,dtype=np.float32)+.5-W/2,np.arange(Hh,dtype=np.float32)+.5-Hh/2)
def dirs(f,sc):
    x,y=(x_,y_) if sc==1 else np.meshgrid((np.arange(int(W*sc),dtype=np.float32)+.5)/sc-W/2,(np.arange(int(Hh*sc),dtype=np.float32)+.5)/sc-Hh/2); r=np.stack([x/f,y/(f*RY),np.ones_like(x)],-1); return r/np.linalg.norm(r,axis=-1,keepdims=True)
def proj(c,f): z=np.maximum(c[...,2],1e-3); return (c[...,0]/z*f+W/2-.5).astype(np.float32),(c[...,1]/z*f*RY+Hh/2-.5).astype(np.float32),c[...,2]>.05
UP=np.array([[0,1,0],[0,0,-1],[1,0,0]],np.float32)
def look(pl,k,D):
    """directions in a place's own level frame (ahead = where frame k looks) -> its picture.  Above the upper edge: the higher look, then plain sky; elsewhere outside: mirrored"""
    pit,f=pl.cam(k); c=D@rot(0,pit).astype(np.float32); u,v,ok=proj(c,f); im=pl.im(k); o=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101).astype(np.float32); out=(~ok)|(u<0)|(u>W-1)|(v>Hh-1)
    FE=46.; top=ok&(v<FE)&(c[...,2]>.05)
    if top.any():
        _,Rk,_=pl.P.cam(k); w=c@Rk.astype(np.float32); q=np.zeros_like(o); have=np.zeros(u.shape,np.float32)          # world directions
        for kc in pl.caps:
            _,Rc,fc=pl.P.cam(kc); uc,vc,oc=proj(w@Rc.T.astype(np.float32),fc); a=np.clip(np.minimum(np.minimum(uc,W-1-uc)/40.,np.minimum(vc/26.,(Hh-1-vc)/40.)),0,1)*oc*(1-have); q+=cv2.remap(pl.cap(kc),uc,vc,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)*a[...,None]; have=have+a
        q=q+pl.sky()*(1-have[...,None]); m=np.where(ok,np.clip((v-4)/(FE-4),0,1),0); m=m*m*(3-2*m); m=np.where(v>=FE,1,m).astype(np.float32); o=o*m[...,None]+q*(1-m[...,None])
    return o,out,v
def zoomof(e): return float(np.interp(e*180,[0,18,48,66,84,96,114,132,162,180],[1,1.08,1.28,1.24,1.06,1.06,1.24,1.28,1.08,1]))
def pose(A,B,ka,kb,e,G):
    pa,fa=A.cam(ka); pb,fb=B.cam(kb); rho=180*e; f=(fa*(1-e)+fb*e)*zoomof(e); tgt=G-pb; el=pa+(tgt-pa)*np.interp(e,[0,.1,.333,.5,.667,.9,1],[0,.10,.40,.5,.60,.90,1.]) if G<=GAP+.01 else pa+(GAP-pb-pa)*np.interp(e,[0,.1,.333,.5,.667,.9,1],[0,.13,.42,.5,.58,.87,1.])+(G-GAP)*np.interp(e,[0,.5,1],[0,0,1.])
    return rot(0,el)@rot(0,0,rho),f,pb
def one(A,B,ka,kb,e,sc,j=0.,G=GAP):
    M,f,pb=pose(A,B,ka,kb,e,G)
    r=dirs(f,sc)
    if j: r=r+np.array([0,-j/(f*RY),0],np.float32)
    D=r@M.T.astype(np.float32); E=D@(rot(0,0,180)@rot(0,G).T).T.astype(np.float32)
    elA=np.degrees(np.arcsin(np.clip(-D[...,1],-1,1))); elB=np.degrees(np.arcsin(np.clip(-E[...,1],-1,1)))
    # the two skies meet halfway between the horizons, a little nearer to the one that stands lower
    w=np.clip((elA-elB)/7.+.5,0,1); w=w*w*(3-2*w); ia,oa,_=look(A,ka,D); ib,ob,_=look(B,kb,E)
    # houses and trees of either town reach into the other's sky
    na=ia[...,3]/255*np.clip((24-elA)/4,0,1); nb=ib[...,3]/255*np.clip((24-elB)/4,0,1); w=w*(1-na*(1-nb))+(1-w)*nb*(1-na); w=w.astype(np.float32)[...,None]
    return ia[...,:3]*(1-w)+ib[...,:3]*w,(oa&(w[...,0]<.5))|(ob&(w[...,0]>=.5))
def world(A,B,t,sub,sc=1.,shutter=.5):
    """the picture of film time t with the blur of the turn: a few true pictures, each smeared further along the same turn by half steps, so the blur has no steps of its own"""
    d=abs(ease(t+.25)-ease(t-.25))*2*180; n=int(np.clip(np.ceil(d*sub/3.),1,sub)); acc=0; miss=0; ka,kb=srcA(t),srcB(t)
    def mat(q):
        M,f,_=pose(A,B,ka,kb,ease(q),gap(q)); K=np.array([[f*sc,0,W*sc/2-.5],[0,f*RY*sc,Hh*sc/2-.5],[0,0,1.]]); return M,K
    for i in range(n):
        q=t+((i+.5)/n-.5)*shutter; o,m=one(A,B,ka,kb,ease(q),sc,jolt(q),gap(q)); miss=miss+m.mean(); step=shutter/n; M0,K0=mat(q); far=np.radians(d/n)*1100*sc
        while far>1.6:
            s_=0
            for g in (-step/4,step/4): M1,K1=mat(q+g); H=K1@M1.T@M0@np.linalg.inv(K0); s_=s_+cv2.warpPerspective(o,H,(o.shape[1],o.shape[0]),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            o=s_*.5; step/=2; far/=2
        acc=acc+o
    return acc/n,miss/n,n
if __name__=='__main__':
    out,sc,sub=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); os.makedirs(out,exist_ok=True); A,B=Pl('A','r4',(1927,)),Pl('B','b5',(2674,2670))
    for a in sys.argv[4:]:
        r=list(map(int,a.split(':'))); r=range(r[0],r[0]+1) if len(r)==1 else range(*r)
        for t in r:
            if os.path.exists(f'{out}/{t:05d}.png') and 'AGAIN' not in os.environ: continue
            o,m,n=world(A,B,t,sub,sc); cv2.imwrite(f'{out}/{t:05d}.png',np.clip(o,0,255).astype(np.uint8)); print(t,'A',srcA(t),'B',srcB(t),'turn %.1f'%(180*ease(t)),'sub',n,'outside %.3f'%m,flush=True)
