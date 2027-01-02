"""The next scene begins at a hard cut of the recording, so nothing was recorded before it: its first picture is led in at the speed the recording then goes on with.
pic(k,n) -> the recorded picture k as it stood n film frames earlier (with the interface, without it);  back(k,n) -> 3x3 matrix k -> n frames earlier"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from foot import scene,put,frame,OP,BT
W,H=1920,1080; TAU=7.
_V={}; _S={}
def speed(k,m=3):
    """similarity per frame round the middle of the picture: dx,dy,log scale for the first m steps"""
    if k in _V: return _V[k]
    M=np.full((H,W),255,np.uint8); M[cv2.dilate((OP>.02).astype(np.uint8),np.ones((9,9),np.uint8))>0]=0; M[540:,360:1000]=0; M[:100]=0; M[830:]=0; M[440:665,120:700]=0; M[590:800,560:1340]=0
    s=cv2.SIFT_create(5000,contrastThreshold=.006); F=[s.detectAndCompute(cv2.cvtColor(np.clip(frame(k+i),0,255).astype(np.uint8),6),M) for i in range(m+1)]; V=[]
    for a,b in zip(F,F[1:]):
        g=[p for p,q in cv2.BFMatcher().knnMatch(a[1],b[1],k=2) if p.distance<.75*q.distance]; A=np.float32([a[0][t.queryIdx].pt for t in g]); B=np.float32([b[0][t.trainIdx].pt for t in g]); Q,i=cv2.estimateAffinePartial2D(A,B,ransacReprojThreshold=4,maxIters=5000); c=Q@[W/2,H/2,1]-[W/2,H/2]; V.append((c[0],c[1],np.log(np.hypot(Q[0,0],Q[1,0])),int(i.sum())))
    _V[k]=np.array(V); return _V[k]
def back(k,n,tau=TAU):
    v=speed(k)
    if n>=0: d=-v[0,:3]*tau*(1-np.exp(-n/tau))
    else:
        d=np.zeros(3); m=-n
        for i in range(len(v)): t=min(max(m-i,0),1); d+=v[i,:3]*t
    s=np.exp(d[2]); return np.array([[s,0,W/2*(1-s)+d[0]],[0,s,H/2*(1-s)+d[1]],[0,0,1]])
def still(k):
    if k not in _S:
        from pm import patch
        f=frame(k); S,op=scene(k,f,feed=False,extra=[(b[1]-b[3],b[2]-b[3],b[1]+b[3],b[2]+b[3]) for b in BT if b[0]=='c' and (k==5088 or (k==4370 and b[1] not in (1088,1096,1243)))]);
        if k in (4370,1495):          # what shines through is better than a patch
            for x0,y0,x1,y1 in ((610,838,682,1060),(920,826,1236,1014)): op[y0:y1,x0:x1]=0; S[y0:y1,x0:x1]=f[y0:y1,x0:x1]
        h=patch(cv2.resize(S,(960,540),interpolation=cv2.INTER_AREA).astype(np.float32),(cv2.resize(op*255,(960,540),interpolation=cv2.INTER_AREA)>0).astype(np.uint8),110,60); e=cv2.GaussianBlur(cv2.dilate(op,np.ones((5,5),np.uint8)).astype(np.float32),(0,0),2)[...,None]; _S[k]=(f,(S*(1-e)+cv2.resize(h,(W,H),interpolation=cv2.INTER_LINEAR)*e).astype(np.float32))
    return _S[k]
def pic(k,n,tau=TAU,edge=cv2.BORDER_REFLECT_101):
    f,S=still(k); q=cv2.warpPerspective(S,back(k,n,tau),(W,H),flags=cv2.INTER_CUBIC,borderMode=edge); return np.clip(put(q,f,cap=0.,feed=0.),0,255).astype(np.float32),q
if __name__=='__main__':
    for k in map(int,sys.argv[1:]): print(k,speed(k).round(3).tolist(),[back(k,n)[:2,2].round(0).tolist() for n in (1,2,4,8,20)])
