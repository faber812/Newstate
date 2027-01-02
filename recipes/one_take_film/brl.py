"""Bulbs on the arches of the bridge: the squad is wiped out, the arches light up one after another towards the horizon.
brl.py still out.jpg cols w F...   |   brl.py run p/n  -> f/F.jpg (F1914..1949)   |   brl.plate() for the flight"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
import numba as nb
from sheet import rd
from foot import OP,T
from brtrk import K,OFF,D,V
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()): import arch1
W,H=1920,1080; Z0=19.4; DK=.548*Z0; Dn=D/np.linalg.norm(D); ON0,ON1=1915.5,1938.4; LAST=15; RB=.088
_d=np.load('projects/bad05/trk/br7.npz'); PO={int(f):p for f,p in zip(_d['F'],_d['p'])}
def curve():
    """portal 0 in the camera of the plate: left post, arch, right post; the bulbs sit on the face of the beam"""
    c=arch1.C0.copy(); v=arch1.s.x[:2]; c=np.r_[[[404,318]],[[406,240]],c,[[1181,240]],[[1182,318]]]; n=len(c); up=np.zeros((n,2)); up[2:-2,1]=-9; up[[0,1,2,3],0]=-5; up[[-1,-2,-3,-4],0]=5; c=c+up
    r=np.c_[(c-[960,540])/[985,1203.4],np.ones(n)]; X=r*(Z0/(r@Dn))[:,None]; s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(X,axis=0),axis=1))]; m=int(round(s[-1]/1.12)); q=np.linspace(0,s[-1],m+1); return np.stack([np.interp(q,s,X[:,i]) for i in range(3)],1)
_c=curve(); B=np.concatenate([_c+Dn*DK*k for k in range(-1,LAST)]); AK=np.repeat(np.arange(-1,LAST),len(_c))
def level(F):
    """how bright every arch is at film frame F (1 = on)"""
    k=np.arange(-1,LAST); t=ON0+(ON1-ON0)*((k+1)/(LAST))**.85; d=F-t; a=np.where(d<0,0.,np.where(d<1,.55,1+.6*np.exp(-np.maximum(d-1,0)/3.))); b=F-ON1; a=a+(.45*np.exp(-b/5.) if b>=0 else 0)*(a>0); return a
@nb.njit(cache=True)
def splat(L,G,x,y,r,a,sg,ill):
    h,w=L.shape[:2]
    for i in range(len(x)):
        if a[i]<=0: continue
        R=max(r[i],.75); am=a[i]*min((r[i]/.75)**1.5,1.); fa=min(max(r[i]/2.2,.12),1.); q=int(R*11+3); x0=int(x[i]); y0=int(y[i])
        for yy in range(max(y0-q,0),min(y0+q+1,h)):
            for xx in range(max(x0-q,0),min(x0+q+1,w)):
                d2=(xx-x[i])**2+(yy-y[i])**2; d=d2**.5; c=min(max((R-d)/max(R*.45,.6)+.5,0.),1.); g1=fa*np.exp(-d2/(2*(R*1.8)**2)); g2=fa*np.exp(-d2/(2*(R*4.5)**2)); 
                L[yy,xx,0]+=am*(300*c+50*g1+9*g2); L[yy,xx,1]+=am*(430*c+110*g1+24*g2); L[yy,xx,2]+=am*(520*c+170*g1+44*g2)
        s=sg[i]; 
        if ill and s>1.2:
            q=int(s*2.6); st=1
            for yy in range(max(y0-q,0),min(y0+q+1,h),st):
                for xx in range(max(x0-q,0),min(x0+q+1,w),st): G[yy,xx]+=am*np.exp(-((xx-x[i])**2+(yy-y[i])**2)/(2*s*s))
_x=np.arange(W,dtype=np.float32)[None]; _y=np.arange(H,dtype=np.float32)[:,None]
def light(pic,R,t,lv,free=None,lamps=True):
    """pic with the lamps on; R,t camera against the plate; free = where the interface does not cover the world"""
    P=(B@R.T)+t; z=P[:,2]; a=lv[AK+1].copy(); a[z<1.2]=0; z=np.maximum(z,1.2); x=960+985*P[:,0]/z; y=540+1203.4*P[:,1]/z; r=RB*1085/z; L=np.zeros((H,W,3),np.float32); G=np.zeros((H,W),np.float32); splat(L,G,x,y,r,a,.62*1085/z,True); L*=lamps
    f=pic.astype(np.float32); lum=f@np.array([.114,.587,.299],np.float32); hz=540+1203.4*(R@Dn)[1]/(R@Dn)[2]
    # steel: dark and grey, above the road; the sky behind it takes no light
    s=np.clip((150-lum)/55,0,1)*np.clip((60-(f.max(2)-f.min(2)))/30,0,1); E=np.minimum(G*.34,1.5)*s*(_y<hz+75)
    # road: pools under every arch
    Vr=R@V; h=1.-Vr@(R@(-R.T@t))*0; ray=np.stack([np.broadcast_to((_x-960)/985,(H,W)),np.broadcast_to((_y-540)/1203.4,(H,W)),np.ones((H,W),np.float32)],-1).astype(np.float32); C=-R.T@t; den=ray@Vr.astype(np.float32); zr=(1-C@V)/np.maximum(den,1e-4); Q=zr*(ray@(R@Dn).astype(np.float32))+C@Dn; X=(zr[...,None]*ray)[...,0]; Er=np.zeros((H,W),np.float32)
    for k,l in zip(range(-1,LAST),lv):
        if l>0: Er+=l*(1+((Q-Z0-k*DK)/3.2)**2)**-1.5
    road=np.clip((den-.006)/.01,0,1)*np.clip((_y-hz-4)/10,0,1)*np.clip((150-lum)/80+.35,0,1); Er=np.minimum(Er*.55,1.1)*road*np.clip((Q-5.5)/3.5,0,1)
    add=f*(E+Er)[...,None]*np.array([.55,.86,1.08],np.float32)+L
    if free is not None: add*=free[...,None]
    return np.clip(f+add,0,255)
@nb.njit(cache=True)
def dots(S,X,Y,R,A):
    """cores only, many steps: the trail of a lamp while the camera flies"""
    h,w=S.shape
    for i in range(X.size):
        r=R[i]; am=A[i]
        if am<=0: continue
        if r<.8: am*=(r/.8)**2; r=.8
        q=int(r+2); x0=int(X[i]); y0=int(Y[i])
        if x0<-q or y0<-q or x0>=w+q or y0>=h+q: continue
        for yy in range(max(y0-q,0),min(y0+q+1,h)):
            for xx in range(max(x0-q,0),min(x0+q+1,w)): S[yy,xx]+=am*min(max(r-((xx-X[i])**2+(yy-Y[i])**2)**.5+.5,0.),1.)
class Flight:
    """the same lamps for the flight down the bridge: they sit on the flight's own walls where they are in its picture"""
    def __init__(s,box,zend):
        z=np.maximum(B[:,2],.3); x=960+985*B[:,0]/z; y=540+1203.4*B[:,1]/z; xv,yv,h,w,t=box; inv=np.maximum.reduce([(y-yv)/(1203.4*h),np.abs(x-xv)/(985*w),(yv-y)/(1203.4*t),np.full(len(x),1/zend)]); zb=1/inv; s.X=np.stack([(x-960)/985*zb,(y-540)/1203.4*zb,zb],1); s.r=RB*zb/z
    def trail(s,cams,peak=5200.):
        S=np.zeros((H,W),np.float32); n=len(cams)
        for C,R in cams: P=(s.X-C)@R.T; z=P[:,2]; ok=z>.06; z=np.maximum(z,.06); dots(S,960+985*P[:,0]/z,540+1203.4*P[:,1]/z,np.minimum(s.r*1085/z,26.),ok*(peak/n))
        L=np.minimum(S,900.); return L[...,None]*np.array([.58,.83,1.],np.float32)+cv2.GaussianBlur(L,(0,0),5)[...,None]*np.array([.10,.22,.34],np.float32)+cv2.GaussianBlur(L,(0,0),15)[...,None]*np.array([.03,.08,.14],np.float32)
def plate(pl): return light(pl,np.eye(3),np.zeros(3),np.ones(LAST+1),None,False).astype(np.uint8)
def free(F):
    from foot import FEED,CAP
    m=T*(1-np.clip(OP*1.5,0,1)); m[:90,600:1330]=np.maximum(m[:90,600:1330],.8); x0,y0,x1,y1=FEED; q=np.zeros((H,W),np.float32); q[446:520,134:690]=1; q[640:0]=0; q[780:870,640:1200]=1; q=cv2.GaussianBlur(q,(0,0),1.5); return (m*(1-q)).astype(np.float32)
def frame(F,pic): p=PO[F]; return light(pic,cv2.Rodrigues(p[:3])[0],p[3:],level(F),free(F))
if __name__=='__main__':
    if sys.argv[1]=='still':
        o,c,w=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); O=[]
        for F in map(int,sys.argv[5:]):
            for _,f in rd(F+OFF,F+OFF+1,1,1920,1080): q=frame(F,f).astype(np.uint8); q=cv2.resize(q,(w,w*9//16),interpolation=cv2.INTER_AREA); cv2.putText(q,str(F),(8,w*9//16-10),0,w/900,(0,255,255),2); O.append(q)
        while len(O)%c: O.append(O[0]*0)
        cv2.imwrite(o,np.vstack([np.hstack(O[i:i+c]) for i in range(0,len(O),c)]),[1,92])
    else:
        p,n=(int(v) for v in sys.argv[2].split('/'))
        for k,f in rd(1914+OFF,1950+OFF,1,1920,1080):
            F=k-OFF
            if F%n==p: cv2.imwrite(f'projects/bad05/f/{F:05d}.jpg',frame(F,f).astype(np.uint8),[1,97,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111])
        print('BRL',p,flush=True)
