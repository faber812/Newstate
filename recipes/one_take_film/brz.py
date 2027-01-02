"""Distance of arch 0 and the trusses from points followed over F1922..1950 (road units)."""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from sheet import rd
from foot import OP,T
from brtrk import K,OFF,D
import arch1
d=np.load('projects/bad05/trk/br7.npz'); PO={int(f):p for f,p in zip(d['F'],d['p'])}; Dn=D/np.linalg.norm(D)
F={k-OFF:cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for k,f in rd(1922+OFF,1951+OFF,1,1920,1080)}
m=np.zeros((1080,1920),np.uint8); m[0:330]=255; m[cv2.dilate(((OP>.05)|(T<.9)).astype(np.uint8),np.ones((9,9),np.uint8))>0]=0; m[0:75,600:1320]=0
p=cv2.goodFeaturesToTrack(F[1950],1200,.01,7,mask=m); q=p.copy(); ok=np.ones(len(p),bool); g=F[1950]; TR=[q[:,0].copy()]; FR=[1950]
for f in range(1949,1921,-1):
    n,st,_=cv2.calcOpticalFlowPyrLK(g,F[f],q,None,winSize=(17,17),maxLevel=4); b,_,_=cv2.calcOpticalFlowPyrLK(F[f],g,n,None,winSize=(17,17),maxLevel=4); ok&=(st[:,0]>0)&(np.linalg.norm((b-q)[:,0],axis=1)<.5); q=n; g=F[f]; TR.append(q[:,0].copy()); FR.append(f)
TR=np.array(TR); Kn=np.linalg.inv(K); res=[]
for i in np.nonzero(ok)[0]:
    A=[]
    for t,f in zip(TR[:,i],FR):
        R=cv2.Rodrigues(PO[f][:3])[0]; M=K@np.c_[R,PO[f][3:]]; A+= [t[0]*M[2]-M[0],t[1]*M[2]-M[1]]
    X=np.linalg.svd(np.array(A))[2][-1]; X=X[:3]/X[3]; e=[]
    for t,f in zip(TR[:,i],FR): R=cv2.Rodrigues(PO[f][:3])[0]; y=K@(R@X+PO[f][3:]); e.append(np.hypot(*(y[:2]/y[2]-t)))
    res.append([*p[i,0],X@Dn,np.mean(e)])
r=np.array(res); g=r[(r[:,3]<1.5)&(r[:,2]>3)&(r[:,2]<300)]; print(len(r),len(g))
# which arch/post belongs to a point: scale from the vanishing point is 1/z
v=arch1.s.x[:2]; left=g[(g[:,0]<500)&(g[:,1]>60)]; 
for n,w in (('left gusset of arch 0',(g[:,0]>395)&(g[:,0]<540)&(g[:,1]>45)&(g[:,1]<135)),('right gusset of arch 0',(g[:,0]>1090)&(g[:,0]<1200)&(g[:,1]>60)&(g[:,1]<150)),('left gusset of arch 1',(g[:,0]>590)&(g[:,0]<700)&(g[:,1]>140)&(g[:,1]<190)),('right gusset of arch 1',(g[:,0]>1000)&(g[:,0]<1100)&(g[:,1]>145)&(g[:,1]<200)),('big post right',(g[:,0]>1380)&(g[:,0]<1600)&(g[:,1]<330))): z=g[w,2]; print(n,len(z),'z',np.percentile(z,[20,50,80]).round(1) if len(z) else '','err',g[w,3].mean().round(2) if len(z) else '')
