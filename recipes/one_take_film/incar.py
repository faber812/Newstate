"""Where my camera is once the view jumps into the car (frames 231-246): points of the solved field followed from frame 230.  -> trk/p0/incar.json"""
import sys,cv2,numpy as np,json; sys.path[:0]=['projects/bad05','.']
from sheet import rd
from duel import Duel
W=Duel('p0'); F={i:f.copy() for i,f in rd(228,247,1,1920,1080)}; G={i:cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for i,f in F.items()}
q=W.proj(W.P,'a',230); ok=(q[:,2]>.5)&(q[:,0]>10)&(q[:,0]<1900)&(q[:,1]>150)&(q[:,1]<1000); ok&=~((q[:,0]>560)&(q[:,0]<1280)&(q[:,1]>620)); X=W.P[ok]; p=q[ok,:2].astype(np.float32); K=np.float32([[1004,0,960],[0,1004*1080/884,540],[0,0,1]]); Q={}; C,R,f=W.cam('a',230)
# far points first: the jump keeps the direction, near points move apart
s=cv2.SIFT_create(6000,contrastThreshold=.01); k0,d0=s.detectAndCompute(G[230],None); P0=np.float32([k.pt for k in k0])
from scipy.spatial import cKDTree
t=cKDTree(p); dist,idx=t.query(P0); good=dist<2.5; print('model points seen in 230',good.sum())
for i in range(229,247):
    k1,d1=s.detectAndCompute(G[i],None); P1=np.float32([k.pt for k in k1]); m=cv2.BFMatcher().knnMatch(d0[good],d1,k=2); M=[(a.queryIdx,a.trainIdx) for a,b in m if a.distance<.8*b.distance]
    if len(M)<12: print(i,'few',len(M)); continue
    Q[i]=(X[idx[good]][[a for a,_ in M]],P1[[b for _,b in M]])
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
RY=1080/884; r0=Ro.from_matrix(R); ks=sorted(Q); ks=[k for k in ks if 231<=k<=241]
def unpack(x): return x[:3],x[3:].reshape(-1,4)
def res(x,full=False):
    d,Y=unpack(x); o=[]
    for k,y in zip(ks,Y):
        c=C+d+np.array([-.045,.0,0])*(k-230); q=(Q[k][0]-c)@(Ro.from_rotvec(y[:3])*r0).as_matrix().T; ff=1004*y[3]; e=np.stack([960+ff*q[:,0]/q[:,2],540+ff*RY*q[:,1]/q[:,2]],1)-Q[k][1]; o.append(e if full else e.ravel())
    return o if full else np.concatenate(o+[(d-np.array([.35,1.,-.06]))*40])
x=np.concatenate([[.35,1.,-.06],np.tile([0,0,0,1.15],len(ks))]); z=least_squares(res,x,loss='cauchy',f_scale=4.); d,Y=unpack(z.x); print('car seat from the outside camera',d.round(2)); O={}
for k,y,e in zip(ks,Y,res(z.x,True)):
    r=(Ro.from_rotvec(y[:3])*r0).as_matrix(); c=C+d+np.array([-.045,0,0])*(k-230); g=np.linalg.norm(e,axis=1); O[k]=dict(C=c.tolist(),R=r.tolist(),f=float(1004*y[3])); print(k,'zoom %.3f'%y[3],'yaw %.1f pitch %.1f'%W.yp(r),'within 6 px',(g<6).sum(),'of',len(g),'median %.1f'%np.median(g[g<15]))
json.dump(O,open('projects/bad05/trk/p0/incar.json','w'))
