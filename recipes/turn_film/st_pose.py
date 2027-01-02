"""Where the frozen frame 686 stands in the solved place s2.  -> cl/st_pose686.npz (C,R,f), tmp/sp.jpg"""
import sys,cv2,numpy as np,concurrent.futures as cf; sys.path[:0]=['projects/edit04','.']
from place import Place,RY
from wallgeo import live4k
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
W,H=1920,1080; P=Place('s2'); ZS=-8.05; KS=[642,645,648,712,715,718,724,730,739,748,757,805,811,817]
if __name__=='__main__':
    def im(k): return cv2.resize(live4k(k),(W,H),interpolation=cv2.INTER_AREA)
    with cf.ThreadPoolExecutor(4) as ex: I=dict(zip([686]+KS,ex.map(im,[686]+KS)))
    z=np.load('projects/edit04/cl/tc_zone.npz'); hud=cv2.dilate((np.clip(z['T'],0,1).astype(np.float32)<.9).astype(np.uint8),np.ones((7,7),np.uint8))
    def feat(k):
        m=1-hud; m[430:600,100:640]=0; m[0:140,560:1340]=0; m[640:760,620:1300]=0; m[0:70,100:480]=0
        if k==686: m[360:,780:1190]=0; m[0:420,1260:]=0; m[110:190,380:520]=0
        else: m[330:,360:1010]=0
        s=cv2.SIFT_create(9000,contrastThreshold=.01); g=cv2.createCLAHE(3.,(12,8)).apply(cv2.cvtColor(I[k],cv2.COLOR_BGR2GRAY)); a,d=s.detectAndCompute(g,m); return np.array([p.pt for p in a]),d
    with cf.ThreadPoolExecutor(4) as ex: D=dict(zip([686]+KS,ex.map(feat,[686]+KS)))
    O3,O2,KK=[],[],[]
    for k in KS:
        M=[a for a,b in cv2.BFMatcher().knnMatch(D[k][1],D[686][1],k=2) if a.distance<.8*b.distance]
        if len(M)<12: print(k,'few',len(M)); continue
        u=D[k][0][[a.queryIdx for a in M]]; x=D[686][0][[a.trainIdx for a in M]]; _,i=cv2.findFundamentalMat(u,x,cv2.USAC_MAGSAC,2.,.9999,20000); i=i[:,0]>0; u,x=u[i],x[i]
        C,R,f=P.cam(k); j=int(np.argmin(np.abs(P.k-k))); ids=np.unique(np.concatenate([P.vis[a] for a in range(max(0,j-2),min(len(P.k),j+3))])); p=P.proj(P.P[ids],k); n=0
        for a,b in zip(u,x):
            e=np.hypot(p[:,0]-a[0],p[:,1]-a[1])+1e3*(p[:,2]<=0); c=int(e.argmin())
            if e[c]<5: O3.append(P.P[ids[c]]); O2.append(b); KK.append(k); n+=1
        print(k,'matched',len(u),'with a solved point',n)
    O3,O2,KK=np.array(O3),np.array(O2,float),np.array(KK); print('all',len(O3)); best=None
    for f in (1300,1350,1400,1450,1500):
        K=np.array([[f,0,W/2],[0,f*RY,H/2],[0,0,1.]]); r=cv2.solvePnPRansac(O3,O2,K,None,reprojectionError=7.,iterationsCount=20000,confidence=.99999,flags=cv2.SOLVEPNP_AP3P)
        if r[0] and (best is None or len(r[3])>best[0]): best=(len(r[3]),f,r[1],r[2])
        print(f,'inliers',0 if r[3] is None else len(r[3]))
    _,f,rv,tv=best; R=cv2.Rodrigues(rv)[0]; C=(-R.T@tv)[:,0]
    def res(p): R=Ro.from_rotvec(p[:3]).as_matrix(); q=(O3-p[3:6])@R.T; zc=np.maximum(q[:,2],.1); return np.r_[(W/2+p[6]*q[:,0]/zc-O2[:,0]),(H/2+p[6]*RY*q[:,1]/zc-O2[:,1])]
    r=least_squares(res,np.r_[Ro.from_matrix(R).as_rotvec(),C,f],loss='cauchy',f_scale=2.5,x_scale=np.r_[.01,.01,.01,.1,.1,.1,20]); p=r.x; R=Ro.from_rotvec(p[:3]).as_matrix(); C=p[3:6]; f=p[6]; e=np.hypot(*np.split(res(p),2)); print('camera',C.round(2),'f %.0f'%f,'yaw %.1f pitch %.1f roll %.1f'%(np.degrees(np.arctan2(R[2,0],R[2,1])),np.degrees(np.arcsin(R[2,2])),np.degrees(np.arcsin(R[0,2]))),'inliers<6px',int((e<6).sum()),'median of them %.2f'%np.median(e[e<6]))
    for k in KS: w=KK==k; print(k,w.sum(),'good',int((e[w]<6).sum()),end='; ')
    np.savez('projects/edit04/cl/st_pose686.npz',C=C,R=R,f=f); o=I[686].copy()
    for a,b in np.ndindex(13,13): 
        X=np.array([-18+3*a,8+3*b,ZS]); q=(X-C)@R.T
        if q[2]>1: cv2.circle(o,(int(W/2+f*q[0]/q[2]),int(H/2+f*RY*q[1]/q[2])),4,(0,255,255),-1)
    for X,x,d in zip(O3,O2,e): cv2.circle(o,tuple(np.int32(x)),5,(0,255,0) if d<6 else (0,0,255),2)
    cv2.imwrite('projects/edit04/tmp/sp.jpg',o,[1,88])
