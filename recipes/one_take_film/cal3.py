"""Depth of the last fight tied to points of the bunker whose place is known.
python cal3.py tri p/n   follows corners from every 8th frame and finds where they stand (cameras are known)
python cal3.py fit       inverse distance = a*depth + b for every frame, smooth in time -> trk/cal3.npz"""
import sys,glob,cv2,numpy as np
sys.path[:0]=['/home/user/Newstate/projects/bad05','/home/user/Newstate']
from lit2 import pose,P,FX,FY,T6
from sheet import rd
A0,A1=5088,5417; W2,H2=960,540
def ray(u,v,p):
    """direction in the world, forward part 1, of pixel u,v at 1920x1080"""
    x=(u-960)/FX; y=(v-540)/FY; cr,sr=np.cos(p[2]),np.sin(p[2]); x,y=x*cr-y*sr,x*sr+y*cr; c,s=np.cos(p[1]),np.sin(p[1]); cw,sw=np.cos(p[0]),np.sin(p[0]); f=c-y*s
    return np.stack([x*cw+f*sw,-x*sw+f*cw,-(y*c+s)],-1)
def proj(X,p):
    d=X-np.array(p[3:6]); c,s=np.cos(p[1]),np.sin(p[1]); cw,sw=np.cos(p[0]),np.sin(p[0]); a=d[:,0]*cw-d[:,1]*sw; f=d[:,0]*sw+d[:,1]*cw; z=d[:,2]; t=f*c-z*s; y=-(f*s+z*c)/t; x=a/t; cr,sr=np.cos(p[2]),np.sin(p[2]); return np.stack([960+FX*(x*cr+y*sr),540+FY*(-x*sr+y*cr)],-1),t
if __name__=='__main__' and sys.argv[1]=='tri':
    i,n=map(int,sys.argv[2].split('/')); S0=list(range(A0,A1-12,8)); m=(len(S0)+n-1)//n; mine=S0[i*m:(i+1)*m]; G={}; lo=mine[0]; hi=min(A1-1,mine[-1]+40)
    for k,f in rd(lo,hi+1,1,W2,H2): G[k]=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
    out=[]; w=dict(winSize=(17,17),maxLevel=3,criteria=(3,30,.01))
    for s in mine:
        hd=T6.hud(s); hd[260:,270:525]=True; q=cv2.goodFeaturesToTrack(G[s],900,.004,8,mask=(~hd).astype(np.uint8)*255,blockSize=5)
        if q is None: continue
        T=[q[:,0].copy()]; ok=np.ones(len(q),bool); a=q; K=[s]
        for k in range(s+1,min(s+33,hi+1)):
            r,st,_=cv2.calcOpticalFlowPyrLK(G[k-1],G[k],a,None,**w); z,s2,_=cv2.calcOpticalFlowPyrLK(G[k],G[k-1],r,None,**w); g=(st[:,0]>0)&(s2[:,0]>0)&(np.hypot(*(z-a)[:,0].T)<.4)
            # the pattern must not slide on the picture's own interface
            h=T6.hud(k); xi=np.clip(np.nan_to_num(r[:,0,0]),0,W2-1).astype(int); yi=np.clip(np.nan_to_num(r[:,0,1]),0,H2-1).astype(int); g&=~h[yi,xi]; ok&=g; T.append(np.where(ok[:,None],r[:,0],np.nan)); K.append(k); a=r
        T=np.array(T)
        for j in range(T.shape[1]):
            g=np.isfinite(T[:,j,0]); nn=int(g.sum())
            if nn<(9 if not 5236<=s<=5340 else 6): continue
            u=(T[g,j]+.5)*2.; ks=np.array(K)[g]; D=np.stack([ray(u[e,0],u[e,1],pose(ks[e])) for e in range(nn)]); O=np.stack([pose(k)[3:6] for k in ks]); D/=np.linalg.norm(D,axis=1,keepdims=True); M=np.eye(3)[None]-D[:,:,None]*D[:,None,:]; A=M.sum(0); ev=np.linalg.eigvalsh(A)
            if ev[0]<(1e-4 if not 5236<=s<=5340 else 3e-5)*nn: continue
            X=np.linalg.solve(A,(M@O[:,:,None]).sum(0)[:,0])
            for _ in range(3):
                e=[]
                for o,k in enumerate(ks): pq,t=proj(X[None],pose(k)); e.append([*(pq[0]-u[o]),t[0]])
                e=np.array(e); r=np.hypot(e[:,0],e[:,1]); w_=1/(1+(r/1.5)**2); A=(M*w_[:,None,None]).sum(0); X=np.linalg.solve(A+1e-9*np.eye(3),((M@O[:,:,None])*w_[:,None,None]).sum(0)[:,0])
            span=np.linalg.norm(O[-1]-O[0]); par=span/max(np.median(e[:,2]),.1)
            if np.median(r)<(1.6 if not 5236<=s<=5340 else 4.) and e[:,2].min()>.5: out.append([*X,np.median(r),ks[0],ks[-1],np.median(e[:,2]),par,ev[0]/nn])
    np.save(P+f'trk/pts{i}.npy',np.array(out)); print('TRI',i,len(out),flush=True)
if __name__=='__main__' and sys.argv[1]=='fit':
    Q=np.concatenate([np.load(f) for f in sorted(glob.glob(P+'trk/pts?.npy'))]); print('points',len(Q)); z=Q[:,2]; np.set_printoptions(suppress=True,linewidth=170)
    h,e=np.histogram(z,np.arange(-1,6.1,.25)); print('heights',dict(zip(e.round(2),h))); R=[]; rng=np.random.default_rng(1); yy,xx=np.mgrid[2:540:6,2:960:6]; prev=None
    for k in range(A0,A1):
        p=pose(k); d=np.load(P+f'dp/{k}.npy').astype(np.float32); hd=T6.hud(k); hd[260:,270:525]=True; near=(Q[:,4]-4<=k)&(k<=Q[:,5]+4)
        for ex in (12,24,48):
            if near.sum()<160: near=(Q[:,4]-ex<=k)&(k<=Q[:,5]+ex)
        uv,t=proj(Q[near,:3],p); g=(t>.5)&(uv[:,0]>4)&(uv[:,0]<1916)&(uv[:,1]>4)&(uv[:,1]<1076); uv,t=uv[g],t[g]; x=np.clip(uv[:,0]/2-.5,0,958).round().astype(int); y=np.clip(uv[:,1]/2-.5,0,538).round().astype(int); g=~hd[y,x]; D=d[y[g],x[g]]; I=1/t[g]
        R.append((D,I))
    best=[]
    for k in range(A0,A1):
        o=k-A0; D,I=R[o]; n=900; a=rng.integers(0,len(D),(n,2)); dd=D[a[:,0]]-D[a[:,1]]; g=np.abs(dd)>.04; a=a[g]; A=(I[a[:,0]]-I[a[:,1]])/dd[g]; B=I[a[:,0]]-A*D[a[:,0]]; g=(A>.1)&(A<3)&(np.abs(B)<.25); A,B=A[g],B[g]; r=np.abs(A[:,None]*D[None]+B[:,None]-I[None])/(.006+.05*I[None]); sc=np.minimum(r,2).mean(1); j=sc.argmin(); c=np.array([A[j],B[j]])
        for _ in range(12): r=(c[0]*D+c[1]-I)/(.004+.04*I); w=1/(1+r*r)/(.004+.04*I)**2; M=np.stack([D,np.ones(len(D))],1); c=np.linalg.solve((M*w[:,None]).T@M+1e-9*np.eye(2),(M*w[:,None]).T@I)
        r=np.abs(c[0]*D+c[1]-I)/I; best.append([k,*c,len(D),np.median(r)*100,(r<.1).mean()])
    best=np.array(best); print(best[::8].round(3)); np.savez(P+'trk/cal3.npz',k=best[:,0],c=best[:,1:3],raw=best); print('jitter a %.4f b %.4f'%(np.abs(np.diff(best[:,1],2)).mean(),np.abs(np.diff(best[:,2],2)).mean()))
