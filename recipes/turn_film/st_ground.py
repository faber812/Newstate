"""The street from above, clean (no interface, people, fences), put together from seven frames.  -> cl/st_ground.npz (g uint8 BGR, ok), X -22..46, Y 8..74 m, 100 px/m, row 0 = far"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
import zone
from wallgeo import live4k
from place import RY
X0,X1,Y0,Y1,S=-22.,46.,8.,74.,100; ZS=-8.05; GW,GH=int((X1-X0)*S),int((Y1-Y0)*S); W,H=1920,1080
def dz4(f):
    s=cv2.resize(f,(W,H),interpolation=cv2.INTER_AREA); a=zone.veil(s); A=cv2.resize(a,(f.shape[1],f.shape[0]),interpolation=cv2.INTER_CUBIC)[...,None]; g=(f.astype(np.float32)-A*zone.V)/(1-A)*(1+.45*A); m=np.maximum(g[...,1],g[...,2]); cap=1.30*m+18; e=np.clip(cv2.resize(zone.EDGE,(f.shape[1],f.shape[0])),0,1); b=g[...,0]; g[...,0]=np.where(b>cap,b+(cap+(b-cap)*.35-b)*e,b); return np.clip(g,0,255).astype(np.uint8),a
def hud(): z=np.load('projects/edit04/cl/tc_zone.npz'); T=np.clip(z['T'].astype(np.float32),0,1); T=T if T.ndim==2 else T.min(2); return T
def homo(C,R,F,w=3840,h=2160):
    """mosaic pixel (col,row) -> frame pixel"""
    s=w/W; K=np.array([[F*s,0,w/2],[0,F*s*RY,h/2],[0,0,1.]]); A=np.array([[1/S,0,X0],[0,-1/S,Y1],[0,0,0],[0,0,1.]]); P=K@np.c_[R,-R@np.asarray(C)]; A[2,2]=ZS; return P@A
def cam(k):
    if k==686: q=np.load('projects/edit04/cl/st_pose686.npz'); return q['C'],q['R'],float(q['f']),cv2.resize(np.load('projects/edit04/cl/st_inv686.npy'),(960,540),interpolation=cv2.INTER_NEAREST)
    q=np.load('projects/edit04/cl/st_m%d.npz'%k); return q['C'],q['R'],float(q['F']),q['inv']
def height(k):
    C,R,F,v=cam(k); u,t=np.meshgrid((np.arange(960)*2+.5-960)/F,(np.arange(540)*2+.5-540)/(F*RY)); D=u*R[0,2]+t*R[1,2]+R[2,2]; return C[2]+D/v-ZS,D/(ZS-C[2])
def weight(k,T):
    """(4K frame without the veil, weight 540x960, matrix mosaic->frame)"""
    f,a=dz4(live4k(k)); C,R,F,v=cam(k); Z,vg=height(k); bad=(np.abs(Z)>.35)|(vg<1/75.)
    m=(cv2.resize(T,(960,540),interpolation=cv2.INTER_AREA)<.93); bad|=m
    for x0,y0,x1,y1 in ((60,440,660,610),(600,0,1360,150),(100,0,480,70),(620,640,1300,760),(120,600,360,720)) if k<700 else ((60,430,660,800),(600,0,1360,150),(100,0,480,70),(560,420,1330,1080)): bad[y0//2:y1//2,x0//2:x1//2]=True
    if k==686: bad[180:,385:600]=True; bad[:210,640:935]=True; bad[300:,690:]|=Z[300:,690:]>.12
    bad=cv2.dilate(bad.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))); ve=cv2.resize(a,(960,540)); q=(1-bad).astype(np.float32); q=cv2.erode(q,np.ones((3,3))); q=cv2.GaussianBlur(q,(0,0),3)*(1-bad); dist=1/np.maximum(vg,1e-4); res=(F/dist)**2*np.clip((C[2]-ZS)/dist,0,1); q*=(res/400.)**1.5*np.clip(1-ve*1.35,0.02,1)**5*(3. if k==686 else 1.)
    yy,xx=np.mgrid[0:540,0:960]; q*=np.clip(np.minimum(np.minimum(xx,959-xx),np.minimum(yy,539-yy))/25.,0,1)
    return f,q.astype(np.float32),homo(C,R,F)
def warp(f,q,M,s,fs=1.):
    """mosaic at s px per metre"""
    D=np.diag([S/s,S/s,1.]); w_,h_=int((X1-X0)*s),int((Y1-Y0)*s); P=M@D; g=cv2.warpPerspective(f,np.diag([fs,fs,1.])@P,(w_,h_),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP); w=cv2.warpPerspective(q,np.diag([.25,.25,1.])@P,(w_,h_),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP); c,r=np.meshgrid(np.arange(0,w_,20),np.arange(0,h_,20)); z=P[2,0]*c+P[2,1]*r+P[2,2]; w[cv2.resize(z.astype(np.float32),(w_,h_))<=.5]=0; return g,w
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    KS=(686,648,751,736,742,799,805,781,763,757,772,790); T=hud(); cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as ex: Q=dict(zip(KS,ex.map(lambda k:weight(k,T),KS)))
    s0=25
    with ThreadPoolExecutor(4) as ex: A=list(ex.map(lambda k:warp(cv2.resize(Q[k][0],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),Q[k][1],Q[k][2],s0,.5),KS))
    G=np.stack([a[0] for a in A]).astype(np.float32); Wt=np.stack([a[1] for a in A])
    c_,r_=np.meshgrid((np.arange(G.shape[2])+.5)/s0+X0,Y1-(np.arange(G.shape[1])+.5)/s0)
    near=((c_-3.9)**2+(r_-28.0)**2<1.9**2)                      # the crate with its green smoke lies here after the kill
    near2=((c_-3.9)**2+(r_-28.0)**2<1.1**2)
    for i,k in enumerate(KS): Wt[i][near if k>=700 else near2 if k==686 else near&False]=0
    gain=np.ones((len(KS),3),np.float32); cur=None
    for i,k in enumerate(KS):
        if cur is not None:
            o=(Wt[i]>1e-3)&(den>1e-3)
            if o.sum()>500: gain[i]=np.clip(np.median((num/np.maximum(den,1e-9)[...,None])[o],0)/np.maximum(np.median(G[i][o],0),1),.7,1.4)
            num+=G[i]*gain[i]*Wt[i][...,None]; den+=Wt[i]
        else: cur=1; num=G[i]*Wt[i][...,None]; den=Wt[i].copy()
    G*=gain[:,None,None]; X=np.where((Wt>1e-4)[...,None],G,np.nan)
    import warnings; warnings.simplefilter('ignore'); med=np.nanmedian(X,0); n=(Wt>1e-4).sum(0)
    bolt=[]
    for i,k in enumerate(KS):
        d=np.abs(G[i]-med).mean(2); d=np.where(np.isnan(d),0,d); b=(d>26)&(n>=3)&(Wt[i]>1e-4); g=G[i]; b|=(g[...,0]>170)&(g[...,0]-g[...,2]>75)&(Wt[i]>1e-4)&(k!=686); b|=(g[...,0]>165)&(g[...,0]-g[...,2]>95)&(c_<2)&(r_<32); b=cv2.dilate(cv2.morphologyEx(b.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2),np.uint8)),np.ones((5,5),np.uint8)); bolt.append(b); print(k,'gain',gain[i].round(2),'cleaned %.3f'%(b.sum()/max(1,(Wt[i]>1e-4).sum())),flush=True)
    num=np.zeros((GH,GW,3),np.float32); den=np.zeros((GH,GW),np.float32)
    for i,k in enumerate(KS):
        f,q,M=Q.pop(k); g,w=warp(f,q,M,S); hole=cv2.resize((bolt[i]>0).astype(np.float32),(GW,GH)); dd=np.hypot(c_-3.9,r_-28.0).astype(np.float32); so=np.clip((dd-1.7)/1.8,0,1) if k>=700 else np.clip((dd-1.0)/.5,0,1) if k==686 else np.ones_like(dd); w=w*np.clip(1-hole*1.5,0,1)*cv2.resize(so*so*(3-2*so),(GW,GH)); num+=g.astype(np.float32)*gain[i]*w[...,None]; den+=w
    ok=den>2e-4; g=np.clip(num/np.maximum(den,1e-9)[...,None],0,255).astype(np.uint8); np.savez('projects/edit04/cl/st_ground.npz',g=g,ok=ok); o=g.copy(); o[~ok]=(90,0,90); cv2.imwrite('projects/edit04/tmp/sgr.jpg',cv2.resize(o,(1700,1650),interpolation=cv2.INTER_AREA),[1,90]); print('known %.2f'%ok.mean())
