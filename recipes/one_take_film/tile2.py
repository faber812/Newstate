"""Follow the tiled floor of the bunker through the whole scene.  World: 1 = one tile, X across the corridor, Y along it, floor at 0.
Per frame: yaw, pitch, x, y, height of the camera.   python tile2.py track  -> trk/tile.npz, tmp/mos.jpg"""
import sys,os,time,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from sheet import rd
import foot
RY=1080/884.; F=985.; P='/home/user/Newstate/projects/bad05/'; A0,A1=5088,5417; PX=20; X0,X1,Y0,Y1=-24,24,-8,72
W2,H2=960,540
def hudmask(w=W2,h=H2):
    """1 where the picture is the place itself"""
    m=np.ones((1080,1920),np.uint8); m[foot.OP>.5]=0; m[foot.T<.95]=0
    for x0,y0,x1,y1 in [(60,440,700,660),(330,440,490,710),foot.CAP,(560,540,1010,1080),(540,800,1040,1080),(1160,570,1470,670),(1140,380,1360,580),(900,380,1020,620),(560,640,1360,760)]: m[y0:y1,x0:x1]=0
    return (cv2.resize(cv2.erode(m,np.ones((9,9),np.uint8)),(w,h),interpolation=cv2.INTER_AREA)>0).astype(np.uint8) if (w,h)!=(1920,1080) else m
def world(u,v,p):
    """points of the picture (1920x1080) on the floor; also the distance along the view"""
    yaw,pitch,cx,cy,h=p; x=(u-960)/F; y=(v-540)/(F*RY); c,s=np.cos(pitch),np.sin(pitch); Yc=c-y*s; Zc=-y*c-s; cw,sw=np.cos(yaw),np.sin(yaw); t=h/np.maximum(-Zc,1e-4); return cx+(x*cw+Yc*sw)*t,cy+(-x*sw+Yc*cw)*t,np.where(-Zc>1e-3,t,1e6)
def image(X,Y,Z,p):
    yaw,pitch,cx,cy,h=p; dx,dy=X-cx,Y-cy; cw,sw=np.cos(yaw),np.sin(yaw); a=dx*cw-dy*sw; b=dx*sw+dy*cw; c,s=np.cos(pitch),np.sin(pitch); u=Z-h; f=b*c-u*s; q=b*s+u*c; f=np.where(f>.02,f,np.nan); return 960+F*a/f,540-F*RY*q/f,f
def planefit(d,m,it=400,rng=np.random.default_rng(3)):
    """the floor in the depth picture: inverse depth is linear there"""
    yy,xx=np.nonzero(m); q=rng.choice(len(yy),min(6000,len(yy)),replace=False); x,y=xx[q]/480.-1,yy[q]/270.-1; z=d[yy[q],xx[q]]; A=np.stack([x,y,np.ones_like(x)],1); best=(-1,None)
    for _ in range(it):
        i=rng.choice(len(q),3,replace=False)
        try: k=np.linalg.solve(A[i],z[i])
        except np.linalg.LinAlgError: continue
        if k[1]<=0: continue
        n=(np.abs(A@k-z)<.02).sum()
        if n>best[0]: best=(n,k)
    k=best[1]
    for _ in range(6): r=A@k-z; w=(np.abs(r)<.025); k=np.linalg.lstsq(A[w],z[w],rcond=None)[0]
    return k,best[0]/len(q)
def floormask(d,k,lim=.03):
    yy,xx=np.mgrid[0:H2,0:W2]; f=k[0]*(xx/480.-1)+k[1]*(yy/270.-1)+k[2]; return ((np.abs(d-f)<lim)&(f>.012)).astype(np.uint8)
def samp(M,X,Y): return cv2.remap(M,((X-X0)*PX-.5).astype(np.float32).reshape(-1,1),((Y-Y0)*PX-.5).astype(np.float32).reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0).reshape(-1)
class Mos:
    def __init__(s): s.a=np.zeros(((Y1-Y0)*PX,(X1-X0)*PX),np.float32); s.c=np.zeros(s.a.shape+(3,),np.float32); s.w=np.zeros_like(s.a)
    def add(s,g,bgr,mask,p):
        yy,xx=np.mgrid[0:s.a.shape[0],0:s.a.shape[1]]; X=(xx+.5)/PX+X0; Y=(yy+.5)/PX+Y0; u,v,f=image(X,Y,0.,p); ok=np.isfinite(u)&(u>2)&(u<1917)&(v>2)&(v<1077); mu=np.where(ok,(u*.5-.25),-9).astype(np.float32); mv=np.where(ok,(v*.5-.25),-9).astype(np.float32)
        m=cv2.remap(mask.astype(np.float32),mu,mv,cv2.INTER_LINEAR,borderValue=0); q=np.where(ok&(f<15),np.clip(6/np.maximum(f,1),.05,1)**2,0)*(m>.98); i=cv2.remap(g,mu,mv,cv2.INTER_AREA if False else cv2.INTER_LINEAR); b=cv2.remap(bgr,mu,mv,cv2.INTER_LINEAR)
        n=s.w*.97+q; s.a=np.where(n>0,(s.a*s.w*.97+i*q)/np.maximum(n,1e-6),0).astype(np.float32); s.c=np.where((n>0)[...,None],(s.c*(s.w*.97)[...,None]+b*q[...,None])/np.maximum(n,1e-6)[...,None],0).astype(np.float32); s.w=n.astype(np.float32)
def solve(M,w,g,mask,p,it=14,blur=0,step=3):
    """Gauss-Newton: the picture against the floor seen so far"""
    yy,xx=np.nonzero(mask[::step,::step]); yy,xx=yy*step,xx*step; I=g[yy,xx]; u,v=(xx+.5)*2.,(yy+.5)*2.; p=np.array(p,float); d=np.array([2e-4,2e-4,2e-3,2e-3,2e-3]); wm=(w>0).astype(np.float32); res=None
    for n in range(it):
        X,Y,t=world(u,v,p); k=(t<15)&(samp(wm,X,Y)>.99)
        if k.sum()<300: return p,999,0
        uu,vv,i=u[k],v[k],I[k]; m0=samp(M,X[k],Y[k]); J=[]
        for j in range(5): e=np.zeros(5); e[j]=d[j]; a=samp(M,*world(uu,vv,p+e)[:2]); b=samp(M,*world(uu,vv,p-e)[:2]); J.append((a-b)/(2*d[j]))
        J=np.stack(J+[np.ones_like(m0),m0-m0.mean()],1); r=i-m0; r=r-np.median(r); s=1.4826*np.median(np.abs(r))+1e-3; c=4.7*s; W=np.where(np.abs(r)<c,(1-(r/c)**2)**2,0); A=(J*W[:,None]).T@J; A[np.diag_indices(7)]*=1.0001; q=np.linalg.solve(A+np.eye(7)*1e-6,(J*W[:,None]).T@r); p+=q[:5]; res=s
        if np.abs(q[:2]).max()<1e-6 and np.abs(q[2:5]).max()<1e-5: break
    return p,res,int(k.sum())
def load(k):
    d=np.load(P+f'dp/{k}.npy').astype(np.float32); return d
if __name__=='__main__':
    hm=hudmask(); k0=5130; fr={}
    from tile0 import segs,vp
    from tile1 import pose_from
    f=[x for _,x in rd(k0,k0+1,1,1920,1080)][0]; L=segs(f); w=np.hypot(L[:,2]-L[:,0],L[:,3]-L[:,1]); p1,_,_=vp(L,w,box=lambda p:-400<p[1]<540 and abs(p[0]-960)<3000); yaw,pitch=pose_from(p1)
    # the floor repeats every two tiles (one dark tile of four, thick seams at even numbers): one averaged cell is the ruler for all frames
    g=cv2.resize(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),(W2,H2),interpolation=cv2.INTER_AREA).astype(np.float32); d=load(k0); k,_=planefit(d,hm&(np.mgrid[0:H2,0:W2][0]>200)); m=floormask(d,k,.022)&hm; m=cv2.erode(m,np.ones((5,5),np.uint8))
    def cell(G,MM,Q,lim,n=2*PX):
        """average 2x2 cell of the floor as seen with these cameras, and how well its parts agree"""
        a=np.zeros((n,n)); w=np.zeros((n,n)); sq=0; X=[];Z=[]
        for g_,m_,q in zip(G,MM,Q):
            yy,xx=np.nonzero(m_); x,y,t=world((xx+.5)*2.,(yy+.5)*2.,q); ok=t<lim*q[4]; z=g_[yy,xx][ok]; x=x[ok]; y=y[ok]; i=(np.floor((x%2)*PX).astype(int)%n)+n*(np.floor((y%2)*PX).astype(int)%n); X.append(i); Z.append(z)
        i=np.concatenate(X); z=np.concatenate(Z); w=np.bincount(i,minlength=n*n).astype(float); a=np.bincount(i,z,minlength=n*n)/np.maximum(w,1); v=((z-a[i])**2).mean(); c=cv2.inpaint(np.clip(a,0,255).reshape(n,n).astype(np.uint8),(w.reshape(n,n)==0).astype(np.uint8),2,cv2.INPAINT_TELEA).astype(np.float32); c=np.where(w.reshape(n,n)>0,a.reshape(n,n),c).astype(np.float32); return c,v,z.var()
    best=(1e9,)
    from scipy.optimize import minimize
    def cost(q): return cell([g],[m],[q],4.5)[1]
    for T in np.arange(.40,.50,.002):
        q=np.array([yaw,pitch,0.,0.,1/T]); v=cost(q)
        if v<best[0]: best=(v,T)
    r=minimize(lambda a:cost(np.array([yaw+a[0]*.01,pitch+a[1]*.01,0,0,(1/best[1])*(1+a[2]*.01)])),[0,0,0],method='Nelder-Mead',options=dict(initial_simplex=[[0,0,0],[.5,0,0],[0,.5,0],[0,0,1.]],maxiter=160)); q=np.array([yaw+r.x[0]*.01,pitch+r.x[1]*.01,0,0,(1/best[1])*(1+r.x[2]*.01)]); print('tile',best,'->',r.fun,1/q[4],np.degrees(q[:2]),'of',g[m>0].var())
    c,v,_=cell([g],[m],[q],5.); cv2.imwrite(P+'tmp/cell0.png',cv2.resize(np.tile(c,(2,2)),None,fx=6,fy=6,interpolation=cv2.INTER_NEAREST))
    # the darkest tile goes to (1,1), seams to whole numbers
    hc=c-cv2.blur(np.tile(c,(3,3)),(15,15))[2*PX:4*PX,2*PX:4*PX]; sx=hc.mean(0); sy=hc.mean(1)
    def ph(a): z=np.array([a[(np.array([0,1,-1])+o)%(2*PX)].sum()*1.+.7*a[(np.array([0,1,-1])+o+PX)%(2*PX)].sum() for o in range(2*PX)]); return int(np.argmin(z))
    ox,oy=ph(sx),ph(sy); b=np.roll(c,(-oy,-ox),(0,1)); t=[[b[2+j*PX:(j+1)*PX-2,2+i*PX:(i+1)*PX-2].mean() for i in (0,1)] for j in (0,1)]; j,i=np.unravel_index(np.argmin(t),(2,2)); print('seams',ox,oy,'tiles',np.round(t,1)); ox=(ox+(i-1)*PX)%(2*PX); oy=(oy+(j-1)*PX)%(2*PX); p=q.copy(); p[2]-=ox/PX; p[3]-=oy/PX
    def period(c): return np.tile(np.roll(c,0),((Y1-Y0)//2,(X1-X0)//2)).astype(np.float32)   # X0,Y0 are even
    ONE=np.ones(((Y1-Y0)*PX,(X1-X0)*PX),np.float32); c,_,_=cell([g],[m],[p],5.)
    for n in range(3): Mw=period(c); p,r,cnt=solve(cv2.GaussianBlur(Mw,(0,0),1.2),ONE,cv2.GaussianBlur(g,(0,0),.8),m,p,12,step=2); c,v,_=cell([g],[m],[p],5.); print('start',np.degrees(p[:2]).round(2),p[2:].round(3),'res %.1f'%r,'cell var %.1f'%v)
    M=Mos(); R={}; t0=time.time()
    G={k:cv2.resize(x,(W2,H2),interpolation=cv2.INTER_AREA) for k,x in rd(A0,A1,1,1920,1080)}; print('read %.0fs'%(time.time()-t0),flush=True)
    def prep(k):
        b=G[k].astype(np.float32); g=cv2.cvtColor(G[k],cv2.COLOR_BGR2GRAY).astype(np.float32); d=load(k); q,_=planefit(d,hm&(np.mgrid[0:H2,0:W2][0]>200)); m=floormask(d,q,.022)&hm; m=cv2.erode(m,np.ones((5,5),np.uint8)); return b,g,m
    Mw=period(c); Ma=cv2.GaussianBlur(Mw,(0,0),3.); Mb=cv2.GaussianBlur(Mw,(0,0),1.)
    def go(ks,p,v):
        for k in ks:
            b,g,m=prep(k); q=p+v; q,r0,n0=solve(Ma,ONE,cv2.GaussianBlur(g,(0,0),2.),m,q,10,step=4); q,r,n=solve(Mb,ONE,g,m,q,12,step=3); R[k]=(q,r,n); v=.5*v+.5*(q-p); p=q; M.add(g,b,m,q)
            if k%24==0: print(k,np.degrees(q[:2]).round(2),q[2:].round(3),'res %.1f n %d  %.0fs'%(r,n,time.time()-t0),flush=True)
        return p
    b,g,m=prep(k0); M.add(g,b,m,p); R[k0]=(p,0,0); go(range(k0+1,A1),p,np.zeros(5)); z=R[k0+1][0]; go(range(k0-1,A0-1,-1),R[k0][0],-(z-R[k0][0]))
    K=np.arange(A0,A1); np.savez(P+'trk/tile.npz',K=K,p=np.array([R[k][0] for k in K]),r=np.array([R[k][1] for k in K]),n=np.array([R[k][2] for k in K])); cv2.imwrite(P+'tmp/mos.jpg',np.clip(M.c[::-1],0,255).astype(np.uint8),[1,92]); print('TRACKED %.0fs'%(time.time()-t0))
