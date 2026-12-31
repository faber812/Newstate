"""Camera of source frames 190..207 (the fast turn into the canopy) from points whose place is known -> adds to t/pose.npz as t/pose2.npz"""
import sys; sys.path[:0]=['projects/ny27/at']; from base import *; import math; import sign as G
T=np.load('projects/ny27/at/t/tri.npy'); r=(T[:,0]>12)&(T[:,0]<40)&(T[:,1]>32)&(T[:,1]<51); print('roof heights',np.percentile(T[r,2],[10,50,90]).round(2)); zr=float(np.median(T[r,2]))
A,B=190,208; F=[cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in rd(A,B)]; HUD=np.load('projects/ny27/tmp/hud.npz')['T']; hud=cv2.dilate((cv2.resize(1-HUD.astype(np.float32),(W,H))>.10).astype(np.uint8),np.ones((9,9)))
CP=np.load('projects/ny27/at/t/canopy.npz'); sf=cv2.SIFT_create(6000,contrastThreshold=.012); K=np.array([[990.,0,960],[0,1210.,540],[0,0,1]])
def det(i): k=A+i; m=255*(1-hud); m[cv2.dilate(cv2.resize(CP['m'][min(k-int(CP['a']),len(CP['m'])-1)],(W,H)),np.ones((25,25)))>20]=0; return sf.detectAndCompute(F[i],m)
def lift(kp,C,R):
    u=np.array([p.pt for p in kp]); d=np.stack([(u[:,0]-960)/990,(u[:,1]-540)/1210,np.ones(len(u))],1)@R; X=np.full((len(u),3),np.nan)
    a=C+d*((zr-C[2])/d[:,2:3]); on=(a[:,0]>12)&(a[:,0]<40.5)&(a[:,1]>32)&(a[:,1]<51.5); X[on]=a[on]; b=C+d*((7.9-C[2])/d[:,2:3]); o2=~on&(b[:,0]>31)&(b[:,0]<47)&(b[:,1]<29)&(b[:,1]>-30); X[o2]=b[o2]; g=C+d*((0-C[2])/d[:,2:3]); o3=~on&~o2&(g[:,0]>66)&(g[:,0]<88)&(g[:,1]<76); X[o3]=g[o3]; return u,X
D=[det(i) for i in range(B-A)]; i0=196-A; C,R,*_=G.cam(196.); C=np.asarray(C,float); R=np.asarray(R,float); base={196:(C,R)}; X={}; u,X3=lift(D[i0][0],C,R); ref=[(D[i0][1],X3)]; bf=cv2.BFMatcher(); prev=(C,R)
for i in range(i0+1,B-A):
    P3,P2=[],[]
    for de,x3 in ref[-3:]:
        m=bf.knnMatch(de,D[i][1],k=2); 
        for a,b in m:
            if a.distance<.78*b.distance and np.isfinite(x3[a.queryIdx,0]): P3.append(x3[a.queryIdx]); P2.append(D[i][0][a.trainIdx].pt)
    if len(P3)<12: print(A+i,'few matches',len(P3)); break
    ok,rv,tv,inl=cv2.solvePnPRansac(np.array(P3),np.array(P2),K,None,iterationsCount=3000,reprojectionError=4.,flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl)<10: print(A+i,'no pose',len(P3)); break
    rv,tv=cv2.solvePnPRefineLM(np.array(P3)[inl[:,0]],np.array(P2)[inl[:,0]],K,None,rv,tv); R=cv2.Rodrigues(rv)[0]; C=(-R.T@tv)[:,0]; f=R[2]; base[A+i]=(C,R); print(A+i,'matches',len(P3),'good',len(inl),'C',C.round(1),'pitch %.1f heading %.1f roll %.2f'%(math.degrees(-math.asin(f[2])),math.degrees(math.atan2(f[0],f[1])),math.degrees(math.asin(max(-1,min(1,R[0,2]))))))
    u,x=lift(D[i][0],C,R); ref.append((D[i][1],x))
ks=sorted(base); np.savez('projects/ny27/at/t/pose2.npz',k=np.array(ks),C=np.array([base[k][0] for k in ks]),R=np.array([base[k][1] for k in ks]))
