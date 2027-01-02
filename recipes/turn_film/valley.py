"""The open country east of the roofs: one wide clean picture from the turning camera (frames 1704..1730).  -> cl/valley.npz (im BGR, ok, f and centre of the picture), tmp/valley.jpg
Every frame is laid on the middle one with a homography found on the far country only."""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
Z=np.load('projects/edit04/cl/tc_plain.npz'); T=Z['T'].astype(np.float32); C=Z['C'].astype(np.float32); W,H=1920,1080
BOX=[(60,440,640,560),(30,540,200,620),(716,800,892,1045),(120,980,1340,1080),(440,0,1380,140),(900,395,1020,505),(155,645,255,765),(1385,405,1475,500),(1580,395,1690,525),(1690,530,1790,625),(1720,950,1920,1080),(460,930,540,1030),(500,770,620,900),(920,825,1180,925),(1160,915,1500,1070),(600,650,1330,745),(1830,100,1910,420),(1660,0,1730,60),(1180,70,1290,140),(880,440,1040,640),(1840,690,1920,760),(1000,1020,1160,1080)]
def bad(k):
    m=((T<.55)|(np.abs(cv2.Laplacian(cv2.GaussianBlur(T,(0,0),1.2),cv2.CV_32F))>.05)).astype(np.uint8)
    for x0,y0,x1,y1 in BOX: m[y0:y1,x0:x1]=1
    m[630:,650:1060]=1
    if k>=1706: m[440:700,330:480]=1
    return cv2.dilate(m,np.ones((9,9),np.uint8))
T4=cv2.resize(np.maximum(T,.3),(3840,2160),interpolation=cv2.INTER_LINEAR)[...,None]; C4=cv2.resize(C,(3840,2160),interpolation=cv2.INTER_LINEAR)
def frame(k): f=cv2.resize(cv2.imread(f'projects/edit04/k4/{k:05d}.jpg'),(3840,2160),interpolation=cv2.INTER_CUBIC); return np.clip((f.astype(np.float32)-C4)/T4,0,255).astype(np.uint8)
if __name__=='__main__':
    K=1716; D=[k for k in range(1706,1732,2)]; F={k:frame(k) for k in D}; B={k:bad(k) for k in D}; si=cv2.SIFT_create(6000,contrastThreshold=.02); fe={}
    for k in D:
        g=cv2.cvtColor(cv2.resize(F[k],(W,H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY); m=(1-B[k])*255; m[700:]=0; fe[k]=si.detectAndCompute(g,m)
    Hs={K:np.eye(3)}; bf=cv2.BFMatcher()
    for side in ([k for k in D if k>K],[k for k in D if k<K][::-1]):
        p=K
        for k in side:
            best=None
            for q in (K,p):
                mt=[a for a,b in bf.knnMatch(fe[k][1],fe[q][1],k=2) if a.distance<.75*b.distance]
                if len(mt)<12: continue
                A=np.float32([fe[k][0][a.queryIdx].pt for a in mt]); Q=np.float32([fe[q][0][a.trainIdx].pt for a in mt]); h,i=cv2.findHomography(A,Q,cv2.USAC_MAGSAC,2.,maxIters=5000,confidence=.999)
                if h is not None and (best is None or i.sum()>best[1]): best=(Hs[q]@h,int(i.sum()),q,len(mt))
            Hs[k]=best[0]/best[0][2,2]; print(k,'on',best[2],'inliers',best[1],'of',best[3]); p=k
    OX,OY,CW,CH=1500,500,6900,3200; A=np.array([[2,0,OX+.5],[0,2,OY+.5],[0,0,1.]])@np.eye(3); S2=np.array([[.5,0,-.25],[0,.5,-.25],[0,0,1.]])
    n=len(D); wt=np.zeros((n,CH//2,CW//2),np.float32); im=np.zeros((n,CH,CW,3),np.uint8)
    for i,k in enumerate(D):
        M=A@Hs[k]@S2; im[i]=cv2.warpPerspective(F[k],M,(CW,CH),flags=cv2.INTER_LINEAR); e=np.minimum(np.minimum(np.arange(W)+1,W-np.arange(W))[None]/60.,np.minimum(np.arange(H)+1,H-np.arange(H))[:,None]/40.).clip(0,1).astype(np.float32); w=e*(1-B[k]); M2=np.array([[.5,0,0],[0,.5,0],[0,0,1.]])@A@Hs[k]; wt[i]=cv2.warpPerspective(w,M2,(CW//2,CH//2),flags=cv2.INTER_LINEAR)*np.exp(-abs(k-K)/10.)
    out=np.zeros((CH,CW,3),np.uint8); tot=wt.max(0)
    for y in range(0,CH,100):          # the best frame wins, two best are mixed where they are near equal
        w=np.stack([cv2.resize(wt[i,y//2:y//2+50],(CW,100),interpolation=cv2.INTER_LINEAR) for i in range(n)]); w=w**6; s=w.sum(0)+1e-12; out[y:y+100]=np.clip((im[:,y:y+100].astype(np.float32)*w[...,None]).sum(0)/s[...,None],0,255)
    np.savez('projects/edit04/cl/valley.npz',im=out,tot=tot.astype(np.float16),off=np.array([OX,OY]),K=K); v=cv2.resize(out,(CW//4,CH//4),interpolation=cv2.INTER_AREA); z=v.copy(); z[cv2.resize(tot,(CW//4,CH//4))<.02]=(255,0,255); cv2.imwrite('projects/edit04/tmp/valley.jpg',np.vstack([v,z]),[1,90])
