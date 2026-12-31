"""New Year in the game picture: a number of bulbs on a real wall that lights the recorded pixels, evening, snow lying and falling.
World axes are those of the wall: x right, y up, z out of the wall, metres; the pose of the camera comes from the wall itself."""
import numpy as np,cv2,numba as nb,sys
sys.path[:0]=['projects/ny27']; from strokes import dots,even
W,H=1920,1080; FX,FY=990.,1210.; UP=2.2
def Kmat(z=1.): return np.array([[FX*z,0,960.],[0,FY*z,540.],[0,0,1.]])
def pose(quad,height,z=1.,x0=0.,y0=0.):
    """quad: tl,tr,br,bl of an upright rectangle on the wall, height in metres -> R,t (world to camera), width"""
    q=np.array(quad,np.float64); H_=cv2.getPerspectiveTransform(np.float32([[0,1],[1,1],[1,0],[0,0]]),np.float32(q)); M=np.linalg.inv(Kmat(z))@H_; a,b,c=M.T; s=height/1.; k=1/np.linalg.norm(b); w=np.linalg.norm(a)*k*height
    r1=a/np.linalg.norm(a); r2=b/np.linalg.norm(b); o=(r1+r2)/np.linalg.norm(r1+r2); d=(r1-r2)/np.linalg.norm(r1-r2); r1=(o+d)/np.sqrt(2); r2=(o-d)/np.sqrt(2); t=c*k*height
    if t[2]<0: r1,r2,t=-r1,-r2,-t
    R=np.stack([r1,r2,np.cross(r1,r2)],1); return R,t-R@np.array([x0,y0,0.]),w
def proj(P,R,t,z=1.):
    q=P@R.T+t; K=Kmat(z); return np.stack([q[:,0]/q[:,2]*K[0,0]+960,q[:,1]/q[:,2]*K[1,1]+540],1),q[:,2]
def smooth(x,a,b): x=np.clip((x-a)/(b-a),0,1); return x*x*(3-2*x)
def lin(f): return (np.asarray(f,np.float32)/255)**UP
@nb.njit(cache=True,parallel=True,fastmath=True)
def bulblight(P,N,B,I,wrap,eps):
    """P,N h,w,3 world points and normals; B n,3 bulbs; I n power -> h,w"""
    h,w=P.shape[:2]; O=np.zeros((h,w),np.float32)
    for y in nb.prange(h):
        for x in range(w):
            px,py,pz=P[y,x,0],P[y,x,1],P[y,x,2]; nx,ny,nz=N[y,x,0],N[y,x,1],N[y,x,2]; s=0.
            for b in range(len(B)):
                if I[b]<=0: continue
                dx=B[b,0]-px; dy=B[b,1]-py; dz=B[b,2]-pz; d2=dx*dx+dy*dy+dz*dz; d=np.sqrt(d2)+1e-6; c=(dx*nx+dy*ny+dz*nz)/d; c=(c+wrap)/(1+wrap)
                if c>0: s+=I[b]*c/(d2+eps)
            O[y,x]=s
    return O
class Scene:
    """one frame: picture, inverse depth, pose -> world points and normals at half size"""
    def __init__(s,f,disp,R,t,z=1.,wallbox=None,far=.004):
        s.f=lin(f); s.R,s.t,s.z=R,t,z; h,w=540,960; K=Kmat(z); u,v=np.meshgrid(np.arange(w)*2+.5,np.arange(h)*2+.5); r=np.stack([(u-960)/K[0,0],(v-540)/K[1,1],np.ones_like(u)],-1).astype(np.float32); s.ray=r
        n=R[:,2]; dn=float(n@t); s.zw=dn/(r@n.astype(np.float32)); d=cv2.resize(disp.astype(np.float32),(w,h)) if disp.shape!=(h,w) else disp.astype(np.float32); s.disp=d
        # inverse depth of the network -> metres: fitted on the wall, zero stays far away
        c=(-R.T@t); X=(r@R.astype(np.float32))*s.zw[...,None]+c.astype(np.float32); m=(s.zw>0)&(X[...,0]>wallbox[0])&(X[...,0]<wallbox[2])&(X[...,1]>wallbox[1])&(X[...,1]<wallbox[3]); q=1/s.zw[m]; e=d[m]; wt=np.ones_like(e)
        for _ in range(12):
            A=np.array([[np.sum(wt*e*e),np.sum(wt*e)],[np.sum(wt*e),np.sum(wt)+len(e)*.02]]); b=np.array([np.sum(wt*e*q),np.sum(wt*q)]); a_,b_=np.linalg.solve(A,b); rs=(a_*e+b_-q)/q; wt=1/(1+(rs/.06)**2)
        s.fit=(a_,b_); s.wall=m; Z=1/np.maximum(a_*d+b_,far); c=c.astype(np.float32); Ri=R.astype(np.float32); b=wallbox; e=.5
        k=(1-smooth(np.abs(Z/np.maximum(s.zw,1e-3)-1),.05,.12))*(s.zw>0)*smooth(X[...,0],b[0]-e,b[0])*(1-smooth(X[...,0],b[2],b[2]+e))*smooth(X[...,1],b[1]-e*.4,b[1])*(1-smooth(X[...,1],b[3],b[3]+e*.4)); k=cv2.GaussianBlur(k.astype(np.float32),(0,0),1.); s.onwall=k; Z=Z*(1-k)+np.where(s.zw>0,s.zw,Z)*k; s.Z=Z.astype(np.float32)
        s.P=(r*s.Z[...,None])@Ri+c; s.cam=c
        g=cv2.GaussianBlur((r*(1/np.maximum(a_*d+b_,far)).astype(np.float32)[...,None])@Ri+c,(0,0),2.2); gx=np.roll(g,-2,1)-np.roll(g,2,1); gy=np.roll(g,-2,0)-np.roll(g,2,0); N=np.cross(gx,gy); N/=np.linalg.norm(N,axis=-1,keepdims=True)+1e-9; vd=s.P-c; N*=np.where((N*vd).sum(-1,keepdims=True)>0,-1,1); N=N*(1-k[...,None])+np.array([0,0,1.],np.float32)*k[...,None]; s.N=(N/(np.linalg.norm(N,axis=-1,keepdims=True)+1e-6)).astype(np.float32)
    @staticmethod
    def near_box(X,b,p): return (X[...,0]>b[0]-p)&(X[...,0]<b[2]+p)&(X[...,1]>b[1]-p)&(X[...,1]<b[3]+p)
    def front(s,P,Q,soft=.10):
        """how far world points Q (n,3) are hidden by things in front: 1 free, 0 hidden"""
        p,z=proj(Q,s.R,s.t,s.z); Zf=cv2.resize(s.Z,(W,H),interpolation=cv2.INTER_LINEAR); x=np.clip(p[:,0].round().astype(int),0,W-1); y=np.clip(p[:,1].round().astype(int),0,H-1); return np.where((p[:,0]>-60)&(p[:,0]<W+60)&(p[:,1]>-60)&(p[:,1]<H+60)&(z>.05),smooth(Zf[y,x]/z,1-soft*1.6,1-soft*.6),0),p,z
def up2(a): return cv2.resize(a,(W,H),interpolation=cv2.INTER_LINEAR)
def bloom(I,k=(.18,.12,.08),r=(4,16,60)):
    b=np.zeros_like(I); s=cv2.resize(np.minimum(I,14),(960,540),interpolation=cv2.INTER_AREA)
    for w,q in zip(k,r): b+=up2(cv2.GaussianBlur(s,(0,0),q/2))*w
    return I*(1-.5*sum(k))+b
def tone(I,k=1.): I=np.maximum(I*k,0); return I*(1+I*.10)/(1+I*.62)*1.0
def out(I): return (np.clip(I,0,1)**(1/UP)*255)

WARM=np.array([1.,.60,.26],np.float32); DUSK=np.array([.36,.56,1.],np.float32)
class Lights:
    """bulbs on wires: number and strings. add(points n,3, wires m,2, power, size, order 0..1 for switching on)"""
    def __init__(s): s.P=np.zeros((0,3)); s.E=np.zeros((0,2),int); s.I=np.zeros(0); s.r=np.zeros(0); s.o=np.zeros(0)
    def add(s,P,E,power,size,order):
        n=len(s.P); s.P=np.concatenate([s.P,P]); s.E=np.concatenate([s.E,np.asarray(E,int).reshape(-1,2)+n]); s.I=np.r_[s.I,np.full(len(P),power)]; s.r=np.r_[s.r,np.full(len(P),size)]; s.o=np.r_[s.o,np.broadcast_to(order,len(P))]; return s
    def number(s,text,x,y,h,z=.05,step=.055,power=1.,size=.021,order=(0,.6)):
        """standing on y, middle at x, h high"""
        p,e,d=dots(text,step); w=p[:,0].max(); q=np.stack([x+(p[:,0]-w/2)*h,y+p[:,1]*h,np.full(len(p),z)],1); return s.add(q,e,power,size,np.linspace(*order,len(p)))
    def string(s,pts,step=.12,sag=0.,z=.04,power=.35,size=.014,order=(.1,1.)):
        """along a line of world points x,y; sag between them"""
        Q=[]
        for (x0,y0),(x1,y1) in zip(pts[:-1],pts[1:]):
            n=max(int(round(np.hypot(x1-x0,y1-y0)/step)),1); t=np.arange(n)/n; Q.append(np.stack([x0+(x1-x0)*t,y0+(y1-y0)*t-sag*4*t*(1-t),np.full(n,z)],1))
        Q.append(np.array([[*pts[-1],z]])); Q=np.concatenate(Q); return s.add(Q,[(i,i+1) for i in range(len(Q)-1)],power,size,np.linspace(*order,len(Q)))
def draw(sc,L,lv,scale=1.):
    """bulbs and wires over the picture: returns light to add (h,w,3) and the wire's cover (h,w)"""
    fr,p,z=sc.front(None,L.P); G=np.zeros((H,W),np.float32); C=np.zeros((H,W),np.float32); K=Kmat(sc.z)
    for a,b in L.E:
        if min(z[a],z[b])<.1 or fr[a]+fr[b]<.1 or not(-50<p[a,0]<W+50): continue
        q=max(int(round(.0045*K[0,0]/z[a]*8)),6); m=np.zeros((1,1)); cv2.line(C,tuple(int(v*8) for v in p[a]),tuple(int(v*8) for v in p[b]),float(.75*min(fr[a],fr[b])),max(int(round(.007*K[0,0]/z[a])),1),cv2.LINE_AA,3)
    for i in np.where((fr>.02)&(lv>0))[0]:
        rx=max(L.r[i]*K[0,0]/z[i]*scale,1.1); ry=rx*FY/FX; x,y=p[i]; a=int(np.ceil(rx*3.2)); c=int(np.ceil(ry*3.2)); x0,y0=int(x)-a,int(y)-c; xs=np.arange(max(x0,0),min(x0+2*a+1,W)); ys=np.arange(max(y0,0),min(y0+2*c+1,H))
        if len(xs)==0 or len(ys)==0: continue
        d=((xs-x)/rx)[None]**2+((ys-y)/ry)[:,None]**2; G[ys[0]:ys[-1]+1,xs[0]:xs[-1]+1]+=(np.exp(-d*1.1)*lv[i]*fr[i]).astype(np.float32)
    return G,C
def evening(sc,L,lv,w,amb=.30,gain=1.,snow=1.,warm=WARM,core=9.,wrap=.12,skyk=.8):
    """the scene at night under the bulbs. lv: level of every bulb 0..1; w: how far the evening has come at every pixel (half size)"""
    I=sc.f; B=L.P.astype(np.float32); E=bulblight(sc.P,sc.N,B,(L.I*lv).astype(np.float32),wrap,.0035); E=up2(E)[...,None]; w=up2(w.astype(np.float32))[...,None]
    N=up2(sc.N); P=up2(sc.P); lum=I@np.array([.25,.65,.10],np.float32); alb=I.copy()
    if snow:
        base=cv2.GaussianBlur(lum,(0,0),9); tex=np.clip(lum/(base+.02),.45,1.7); up_=smooth(N[...,1]+.10*(tex-1),.62,.86)*(1-up2(sc.onwall))*(up2(sc.Z)<120); c=np.clip(.62+.30*(tex-1)+.25*(base-.25),.25,.95)[...,None]*np.array([.93,.97,1.],np.float32); a=(up_*snow)[...,None]*w; alb=alb*(1-a)+c*a
    d=alb*DUSK*amb*(.62+.38*np.clip(N[...,1:2],0,1)); I2=I*(1-w)+d*w; o=I2+alb*warm*E*gain; G,C=draw(sc,L,lv); o=o*(1-C[...,None]*.8); hot=np.clip(G,0,4)[...,None]; o=o+hot*warm*core+np.clip(G-.5,0,1)[...,None]*core*.35
    return o
