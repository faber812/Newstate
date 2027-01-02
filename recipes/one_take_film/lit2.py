"""The tiled floor of the bunker as a source of light.   lit2.py still out.jpg cols w F...  |  lit2.py run p/n [F0 F1]   -> f/{F}.jpg
Every tile is a lamp under glass: score() says what it does in time.  All sums are made in linear light: the floor shines by itself, walls, crates, ceiling
and the man get what the lamps near them send, by their distance from the floor (camera from tile8.py, depth of the frame)."""
import sys,os,time,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
import numba as nb
from sheet import rd
P='/home/user/Newstate/projects/bad05/'; W,H=1920,1080; OFF=2042; FX,FY=985.,985*1080/884.; A0=5088
X0,X1,Y0,Y1=-34,34,-26,26; BEAT=31.90735
import os; CAM0=np.load(P+'trk/tile8.npz')['s']; CAM=np.load(P+'trk/tile9.npz')['s'] if os.path.exists(P+'trk/tile9.npz') else CAM0
def pose(k): return CAM[int(np.clip(k-A0,0,len(CAM)-1))]
def Fb(b): return 24+BEAT*b
# ---------------------------------------------------------------- what the tiles do
TX,TY=np.meshgrid(np.arange(X0,X1)+.5,np.arange(Y0,Y1)+.5); PAR=(np.floor(TX)+np.floor(TY)).astype(int)%2; K11=(.4,.6); K11B=(1.4,2.1)
def env(a,att,dec): return np.where(a<-.5,0.,np.where(a<att,(a+1)/(att+1),np.exp(-(a-att)/dec)))
def score(F):
    """brightness of every tile at film frame F"""
    e=np.zeros_like(TX)
    for b in range(95,100):                     # before the kill: with every beat light runs from the man down the corridor
        f0=Fb(b)
        if f0-1<=F<f0+75: x=pose(int(round(f0))+OFF)[3]-1.6; d=x-TX; e=np.maximum(e,env(F-f0-d/.95,1.6,7.5)*(d>-2)*np.where(PAR==b%2,1.,.10)*(.78+.04*(b-95)))
    def ring(f0,c,sp,att,dec,amp): r=np.hypot(TX-c[0],TY-c[1]); return env(F-f0-r/sp,att,dec)*amp
    e=np.maximum(e,ring(3215,K11,1.1,1.6,15.,1.))
    for b,a in ((101,.8),(102,.8),(103,.85)): e=np.maximum(e,env(F-Fb(b),1.6,12.)*np.where(PAR==b%2,1.,.10)*a)
    e=np.maximum(e,ring(3331,K11B,1.25,1.6,7.,1.05))
    return e*np.clip((3374-F)/12.,0,1)
# ---------------------------------------------------------------- the floor seen by the camera
@nb.njit(cache=True,fastmath=True)
def emit(e,p,H,W,S,FX,FY,X0,Y0):
    o=np.zeros((H,W),np.float32); ny,nx=e.shape; cw,sw,c,s,cr,sr=np.cos(p[0]),np.sin(p[0]),np.cos(p[1]),np.sin(p[1]),np.cos(p[2]),np.sin(p[2]); cx,cy,h=p[3],p[4],p[5]
    for j in range(H):
        for i in range(W):
            y=((j+.5)*S-540)/FY; x=((i+.5)*S-960)/FX; Zc=(x*sr+y*cr)*c+s
            if Zc<.02: continue
            t=h/Zc; n=int(min(9,max(1,np.ceil(t*t/(h*FY)*S*3.5)))); a=0.
            for q in range(n):
                yy=((j+(q+.5)/n)*S-540)/FY; xx=x*cr-yy*sr; y2=x*sr+yy*cr; z=y2*c+s
                if z<.02: continue
                t=h/z; f=c-y2*s; X=cx+(xx*cw+f*sw)*t-X0; Y=cy+(-xx*sw+f*cw)*t; Y=(Y*1.045 if Y<0 else Y)-Y0
                if X<0 or Y<0 or X>=nx or Y>=ny: continue
                ix=int(X); iy=int(Y); v=e[iy,ix]
                if v<=.002: continue
                ux=X-ix; uy=Y-iy; m=min(min(ux,1-ux),min(uy,1-uy)); w=min(.25,.9*t/FX*S); g=(m-.035+w*.5)/(.05+w); g=0. if g<0 else (1. if g>1 else g); g=g*g*(3-2*g); r=(ux-.5)**2+(uy-.5)**2; a+=v*g*(1.05-.55*r)
            o[j,i]=a/n
    return o
@nb.njit(cache=True,fastmath=True)
def place(inv,p,H,W,S,FX,FY):
    """where in the bunker every pixel is: X, Y, height"""
    o=np.empty((H,W,3),np.float32); cw,sw,c,s,cr,sr=np.cos(p[0]),np.sin(p[0]),np.cos(p[1]),np.sin(p[1]),np.cos(p[2]),np.sin(p[2])
    for j in range(H):
        for i in range(W):
            y=((j+.5)*S-540)/FY; x=((i+.5)*S-960)/FX; x2=x*cr-y*sr; y2=x*sr+y*cr; t=1/inv[j,i]; f=(c-y2*s)*t; a=x2*t; o[j,i,0]=p[3]+a*cw+f*sw; o[j,i,1]=p[4]-a*sw+f*cw; o[j,i,2]=p[5]-(y2*c+s)*t
    return o
G=4
@nb.njit(cache=True,fastmath=True)
def gather(st,XYZ,X0,Y0,G):
    """light that reaches a point: the lamps blurred by its height over them"""
    H,W,_=XYZ.shape; n,ny,nx=st.shape; o=np.zeros((H,W),np.float32)
    for j in range(H):
        for i in range(W):
            z=max(XYZ[j,i,2],.0); l=np.log2(max(z,.3)/.3); l=min(l,n-1.001); a=int(l); fl=l-a; x=(XYZ[j,i,0]-X0)*G-.5; y=(XYZ[j,i,1]-Y0)*G-.5; x=min(max(x,0),nx-1.01); y=min(max(y,0),ny-1.01); ix=int(x); iy=int(y); ux=x-ix; uy=y-iy; v=0.
            for q in range(2): w=(1-fl) if q==0 else fl; s=st[a+q]; v+=w*((s[iy,ix]*(1-ux)+s[iy,ix+1]*ux)*(1-uy)+(s[iy+1,ix]*(1-ux)+s[iy+1,ix+1]*ux)*uy)
            o[j,i]=v
    return o
def stack(e): b=np.kron(e,np.ones((G,G))).astype(np.float32); return np.stack([cv2.GaussianBlur(b,(0,0),G*s,borderType=cv2.BORDER_REPLICATE) for s in (.35,.6,1.05,1.9,3.4)])
def guided(I,p,r,eps):
    b=lambda a:cv2.boxFilter(a,-1,(2*r+1,2*r+1)); mI=[b(I[...,i]) for i in range(3)]; mp=b(p); C=np.empty(p.shape+(3,3),np.float32); cv=np.empty(p.shape+(3,),np.float32)
    for i in range(3):
        cv[...,i]=b(I[...,i]*p)-mI[i]*mp
        for j in range(i,3): C[...,i,j]=C[...,j,i]=b(I[...,i]*I[...,j])-mI[i]*mI[j]+(eps if i==j else 0)
    a=np.linalg.solve(C,cv[...,None])[...,0]; q=mp-sum(a[...,i]*mI[i] for i in range(3)); return sum(b(a[...,i])*I[...,i] for i in range(3))+b(q)
import tile6 as T6
from tile3 import floorm as _f3
VV,UU=np.mgrid[0:540,0:960]; _xx=((UU+.5)*2-960)/FX; _yy=((VV+.5)*2-540)/FY
def calib(d,hd,p,rng=np.random.default_rng(5)):
    """inverse distance = a*depth + b.  The camera and the floor are known: on the floor both must agree, and nothing can lie under it."""
    iz=np.maximum((_xx*np.sin(p[2])+_yy*np.cos(p[2]))*np.cos(p[1])+np.sin(p[1]),0)/p[5]; ok=~hd&(iz>1/34.); ok[265:,275:520]=False; y,x=np.nonzero(ok); q=rng.choice(len(y),min(5000,len(y)),replace=False); D=d[y[q],x[q]]; I=iz[y[q],x[q]]; n=1500; a=rng.integers(0,len(q),(n,2)); dd=D[a[:,0]]-D[a[:,1]]; g=np.abs(dd)>.05; a=a[g]; A=(I[a[:,0]]-I[a[:,1]])/dd[g]; B=I[a[:,0]]-A*D[a[:,0]]; g=(A>.15)&(A<2.5)&(np.abs(B)<.25); A,B=A[g],B[g]; r=A[:,None]*D[None]+B[:,None]-I[None]; tol=.012+.05*I[None]; sc=(np.abs(r)<tol).mean(1)-2.5*(r<-2*tol).mean(1); k=sc.argmax(); c=np.array([A[k],B[k]])
    for _ in range(6): r=c[0]*D+c[1]-I; w=np.abs(r)<.008+.035*I; c=np.linalg.lstsq(np.stack([D[w],np.ones(w.sum())],1),I[w],rcond=None)[0]
    return c,iz,float(sc[k]),float(w.mean())
def normals(X):
    """how much a surface looks up: 1 floor and tops, 0 walls, -1 ceiling"""
    b=cv2.GaussianBlur(X,(0,0),1.6); du=cv2.Sobel(b,cv2.CV_32F,1,0,ksize=3); dv=cv2.Sobel(b,cv2.CV_32F,0,1,ksize=3); n=np.cross(dv,du); l=np.linalg.norm(n,axis=-1)+1e-9; nz=n[...,2]/l; return nz
import plan
def floorray(p,H,W):
    """where every pixel's ray meets the floor: X, Y, distance"""
    sc=1920/W; v,u=np.mgrid[0:H,0:W].astype(np.float32); x=((u+.5)*sc-960)/FX; y=((v+.5)*sc-540)/FY; c,sn,cr,sr=np.cos(p[1]),np.sin(p[1]),np.cos(p[2]),np.sin(p[2]); x,y=x*cr-y*sr,x*sr+y*cr; g=y*c+sn; t=np.where(g>1e-3,p[5]/np.maximum(g,1e-3),1e3); f=(c-y*sn)*t; a=x*t; cw,sw=np.cos(p[0]),np.sin(p[0]); return (p[3]+a*cw+f*sw).astype(np.float32),(p[4]-a*sw+f*cw).astype(np.float32),t.astype(np.float32)
BINS=np.geomspace(1/34.,1/1.6,13)
def geo(k,f):
    p=pose(k); d=np.load(P+f'dp/{k}.npy').astype(np.float32); hd=T6.hud(k); X,Y,t=floorray(p,540,960); V=plan.seen(X,Y,t,p[3],p[4],plan.SOLID,plan.FLOOR,33.)>0; iz=1/t; kn=V&~hd; kn[255:,262:528]=False
    # depth against the floor that is in plain sight: most of it is bare
    y,x=np.nonzero(kn); rng=np.random.default_rng(3); q=rng.choice(len(y),min(6000,len(y)),replace=False); D=d[y[q],x[q]]; I=iz[y[q],x[q]]; a=rng.integers(0,len(q),(1200,2)); dd=D[a[:,0]]-D[a[:,1]]; g=np.abs(dd)>.04; a=a[g]; A=(I[a[:,0]]-I[a[:,1]])/dd[g]; B=I[a[:,0]]-A*D[a[:,0]]; g=(A>.1)&(A<3)&(np.abs(B)<.25); A,B=A[g],B[g]; r=np.abs(A[:,None]*D[None]+B[:,None]-I[None])/(.005+.05*I[None]); j=np.minimum(r,2.5).mean(1).argmin(); c=np.array([A[j],B[j]])
    for _ in range(8): r=(c[0]*D+c[1]-I)/(.004+.03*I); w=1/(1+r*r)/(.004+.03*I)**2; M=np.stack([D,np.ones(len(D))],1); c=np.linalg.solve((M*w[:,None]).T@M+1e-9*np.eye(2),(M*w[:,None]).T@I)
    inv=c[0]*d+c[1]; ra=np.ones(len(BINS),np.float32); last=1.
    for b in range(len(BINS)):
        lo,hi=BINS[b]/1.2,BINS[b]*1.2; m=kn&(iz>lo)&(iz<hi); v=inv[m]/iz[m]; v=v[(v>.6)&(v<1.5)]
        if len(v)>150:
            h,e=np.histogram(v,np.arange(.6,1.52,.02)); h=np.convolve(h,[1,2,3,2,1],'same'); j=h.argmax(); last=np.median(v[np.abs(v-(e[j]+.01))<.05])
        ra[b]=last
    ra=np.convolve(np.pad(ra,1,'edge'),[.25,.5,.25],'valid'); fix=np.interp(np.log(np.clip(iz,BINS[0],BINS[-1])),np.log(BINS),ra).astype(np.float32); fx2=np.interp(np.log(np.clip(inv,BINS[0],BINS[-1])),np.log(BINS),ra).astype(np.float32); rho=inv/fix/iz; z=np.where(V,p[5]*(1-1/np.maximum(rho,.3)),9.)
    inv=np.clip(inv/fx2,1/40.,3).astype(np.float32); return p,inv,place(inv,p,540,960,2.,FX,FY),hd,(V&(np.abs(rho-1)<.06)&~hd),(c,float((np.abs(rho-1)<.06)[kn].mean()),ra.round(2)),z.astype(np.float32),t
WARM=np.array([.43,.77,1.],np.float32)   # blue, green, red: light of a lamp
AMB=.30                                  # light of the room as recorded, a lit white tile = 1
LMAX=1.02
def lin(a): return np.power(np.clip(a,0,1),2.2)
def gam(a): a=np.maximum(a,0); k=.72; a=np.where(a>k,k+(1-k)*(1-np.exp(-(a-k)/(1-k))),a); return np.power(a,1/2.2)
def light(k,F,f,dbg=None):
    e=score(F).astype(np.float32)
    if e.max()<.012: return f
    p,inv,XYZ,hd,fm,cc,z,t=geo(k,f); g=f.astype(np.float32)/255.; L=lin(g).astype(np.float32); E=emit(e,p,H,W,1.,FX,FY,X0,Y0)
    # share of the floor in every pixel: height over the floor, then the edges of the picture itself
    lim=.07+.011*np.minimum(t,30); q=np.clip((z-lim)/(.08+.012*np.minimum(t,30)),0,1); m=1-q*q*(3-2*q); m=cv2.resize(m.astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR)
    X,Y,tt=floorray(p,H,W); V=plan.seen(X,Y,tt,p[3],p[4],plan.SOLID,plan.FLOOR,33.); V=cv2.GaussianBlur(V,(0,0),.9); M=np.clip((guided(g,m,9,2e-4)-.12)/.76,0,1)*V; gb=cv2.GaussianBlur(g,(0,0),1.1); ch=(gb[...,0]-gb[...,2])/np.maximum(gb.mean(-1),.04); w=np.clip((ch+.03)/.11,0,1); M=M*w*w*(3-2*w)      # the floor is bluish: blood, wood and sun are not
    # what the recording lets through: blood, things lying on the floor, panels of the interface
    wt=(fm&~hd).astype(np.float32); q=cv2.resize(L,(960,540),interpolation=cv2.INTER_AREA); bw=cv2.GaussianBlur(wt,(0,0),26)+1e-4; av=np.stack([cv2.GaussianBlur(q[...,c]*wt,(0,0),26)/bw for c in range(3)],-1); gl=(q[wt>0].mean(0) if wt.sum()>50 else np.array([.2,.13,.13],np.float32)); u=np.clip(bw/.02,0,1)[...,None]; av=av*u+gl*(1-u); av=cv2.resize(av.astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR); tr=np.clip(L/np.maximum(av,.01),0,1.6)**.66; tr=np.clip(tr,0,1.16)
    irr=gather(stack(e),XYZ,X0,Y0,G); irr=cv2.resize(irr,(W,H),interpolation=cv2.INTER_LINEAR); far=np.clip(cv2.resize(inv,(W,H))*22-.6,0,1)
    fl=E[...,None]*WARM*LMAX*tr; M=M[...,None]; nz=normals(XYZ); vf=cv2.resize(cv2.GaussianBlur(np.clip((1-nz)*.5,0,1),(0,0),3.),(W,H),interpolation=cv2.INTER_LINEAR); body=L*(1+(irr*far*vf)[...,None]*WARM*.85/AMB*(1-M)+.16*irr[...,None]*WARM*M)
    out=body+fl*M; glow=cv2.resize((fl*M),(480,270),interpolation=cv2.INTER_AREA); glow=.16*cv2.GaussianBlur(glow,(0,0),2.2)+.10*cv2.GaussianBlur(glow,(0,0),9.)+.05*cv2.GaussianBlur(glow,(0,0),26.); out=out+cv2.resize(glow,(W,H),interpolation=cv2.INTER_LINEAR)
    if dbg is not None: dbg.update(M=M[...,0],E=E,irr=irr,vf=vf,z=z,tr=tr,cc=cc)
    import foot
    hw=np.zeros((H,W),np.float32); hw[820:1046,732:880]=1; hw[0:88]=np.maximum(foot.OP[0:88],0); hw[930:1062,1650:1796]=0; hw=cv2.GaussianBlur(hw,(0,0),1.)[...,None]; t=foot.T[...,None]; out=L+(out-L)*t*(1-hw); return np.clip(gam(out)*255+.5,0,255).astype(np.uint8) if False else np.clip(np.where(np.abs(out-L)<1e-4,g,gam(out))*255+.5,0,255).astype(np.uint8)
def get(k):
    for _,f in rd(k,k+1,1,W,H): return f.copy()
if __name__=='__main__':
    if sys.argv[1]=='still':
        cols,w=int(sys.argv[3]),int(sys.argv[4]); O=[]; D='--dbg' in sys.argv
        for F in [int(a) for a in sys.argv[5:] if a[0]!='-']:
            t=time.time(); q={}; f=get(F+OFF); o=light(F+OFF,F,f,q); print(F,'%.1fs'%(time.time()-t),q.get('cc')); 
            if D and q: o=np.vstack([np.hstack([o,np.repeat((q['M'][...,None]*255).astype(np.uint8),3,2)]),np.hstack([np.repeat((np.clip(q['E'],0,1)[...,None]*255).astype(np.uint8),3,2),np.repeat((np.clip(q['vf'],0,1)[...,None]*255).astype(np.uint8),3,2)])])
            o=cv2.resize(o,(w,int(w*o.shape[0]/o.shape[1])),interpolation=cv2.INTER_AREA); cv2.putText(o,str(F),(10,o.shape[0]-12),0,.9,(0,255,255),2); O.append(o)
        while len(O)%cols: O.append(O[0]*0)
        cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[i:i+cols]) for i in range(0,len(O),cols)]),[1,92])
    else:
        i,n=map(int,sys.argv[2].split('/')); a,b=(int(sys.argv[3]),int(sys.argv[4])) if len(sys.argv)>4 else (3046,3374); q=np.linspace(a,b,n+1).astype(int); t=time.time()
        for k,f in rd(q[i]+OFF,q[i+1]+OFF,1,W,H): cv2.imwrite(P+f'f/{k-OFF:05d}.jpg',light(k,k-OFF,f.copy()),[1,97])
        print('LIT',i,q[i],q[i+1],'%.0fs'%(time.time()-t))
