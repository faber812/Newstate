"""Place of the camera from points on the ground of the school yard -> t/pose.npz (frames 50..206: C, pitch, heading)"""
import sys; sys.path[:0]=['projects/ny27/at']; from base import *; import math
from scipy.signal import savgol_filter
FX,FY=990.,1210.; A,B=48,212; py=np.load('projects/ny27/at/t/py.npy'); py=py[py[:,0]<=200]
def R_(p,y): f=np.array([math.sin(y)*math.cos(p),math.cos(y)*math.cos(p),-math.sin(p)]); r=np.array([math.cos(y),-math.sin(y),0.]); return np.stack([r,np.cross(f,r),f])
from scipy.interpolate import CubicSpline
ks=np.arange(A,B); w=lambda v:CubicSpline(py[:,0],savgol_filter(v,7,2))(np.clip(ks,40,200)); P,Y=w(py[:,1]),w(py[:,2])
for i,k in enumerate(ks):
    if k>200: P[i]=P[ks==200][0]+(k-200)*(P[ks==200][0]-P[ks==196][0])/4; Y[i]=Y[ks==200][0]+(k-200)*(Y[ks==200][0]-Y[ks==196][0])/4
HUD=np.load('projects/ny27/tmp/hud.npz')['T']; hud=cv2.dilate((cv2.resize(1-HUD.astype(np.float32),(W,H))>.10).astype(np.uint8),np.ones((9,9)))
gr=[cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in rd(A,B)]; r0=100-A
ray=lambda i,u:np.stack([(u[:,0]-960)/FX,(u[:,1]-540)/FY,np.ones(len(u))],1)@R_(P[i],Y[i])
poly=np.int32([(1150,215),(1230,215),(1905,560),(1905,700),(1560,640),(1260,450)]); m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[poly],1); m[hud>0]=0
f0=[v for v in rd(100,101)][0].copy(); cv2.polylines(f0,[poly],True,(255,0,0),2); cv2.imwrite('projects/ny27/at/t/poly.jpg',cv2.resize(f0[...,::-1],(1280,720)))
p0=cv2.goodFeaturesToTrack(gr[r0],400,.01,8,mask=m); d=ray(r0,p0[:,0]); C0=np.array([0,0,45.]); X=C0-d*(C0[2]/d[:,2:3]); C={r0:C0}; E={r0:0.}
for dr in (1,-1):
    pts,XX=p0.copy(),X.copy(); i=r0
    while 0<=i+dr<len(gr):
        q,st,_=cv2.calcOpticalFlowPyrLK(gr[i],gr[i+dr],pts,None,winSize=(21,21),maxLevel=4); b,s2,_=cv2.calcOpticalFlowPyrLK(gr[i+dr],gr[i],q,None,winSize=(21,21),maxLevel=4); ok=(st[:,0]>0)&(np.abs(b-pts).max((1,2))<.6)&(q[:,0,0]>4)&(q[:,0,0]<W-5)&(q[:,0,1]>4)&(q[:,0,1]<H-5); ok&=hud[np.clip(q[:,0,1].astype(int),0,H-1),np.clip(q[:,0,0].astype(int),0,W-1)]==0; i+=dr; pts,XX=q[ok],XX[ok]
        if len(pts)<12: print('stop',A+i,len(pts)); break
        d=ray(i,pts[:,0]); d/=np.linalg.norm(d,axis=1)[:,None]; wt=np.ones(len(d))
        for _ in range(6):
            M=np.eye(3)[None]-d[:,:,None]*d[:,None,:]; a=(M*wt[:,None,None]).sum(0); c=np.linalg.solve(a,np.einsum('nij,nj->i',M*wt[:,None,None],XX)); e=np.linalg.norm(np.einsum('nij,nj->ni',M,XX-c),axis=1); wt=1/(1+(e/.25)**2)
        C[i]=c; E[i]=float(np.median(e))
        # new points on the ground when many have gone
        if len(pts)<150:
            im=np.zeros((H,W),np.uint8); R=R_(P[i],Y[i]); Q=(np.array([[X[:,0].min(),X[:,1].min(),0],[X[:,0].max(),X[:,1].min(),0],[X[:,0].max(),X[:,1].max(),0],[X[:,0].min(),X[:,1].max(),0]]))
            hull=cv2.convexHull(pts[:,0].astype(np.float32)).astype(np.int32); cv2.fillPoly(im,[hull],1); im[hud>0]=0
            for t in pts[:,0]: cv2.circle(im,(int(t[0]),int(t[1])),8,0,-1)
            n=cv2.goodFeaturesToTrack(gr[i],200,.01,8,mask=im)
            if n is not None: dn=ray(i,n[:,0]); Xn=c-dn*(c[2]/dn[:,2:3]); pts=np.concatenate([pts,n]); XX=np.concatenate([XX,Xn])
k=sorted(C); c=np.array([C[i] for i in k]); print('frames',A+k[0],A+k[-1],'median error m',np.round([E[i] for i in k[::12]],3)); print(np.round(c[::12],1))
cs=np.stack([savgol_filter(c[:,j],9,2) for j in range(3)],1); np.savez('projects/ny27/at/t/pose.npz',k=np.array(k)+A,C=cs,P=P[k],Y=Y[k],X=X); print('smoothed away',np.abs(cs-c).max(0).round(3))
