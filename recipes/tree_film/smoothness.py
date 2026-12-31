"""how far the picture moves from frame to frame in a stretch of the film (upper part without interface).  python smoothness.py F0 F1"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/ny27','.']; import asm
a,b=map(int,sys.argv[1:3]); p=None; R=[]
for F in range(a,b):
    g=cv2.cvtColor(asm.at(F),cv2.COLOR_RGB2GRAY)[150:760]; g=cv2.resize(g,(960,305),interpolation=cv2.INTER_AREA).astype(np.uint8)
    if p is not None:
        q=cv2.goodFeaturesToTrack(p,300,.01,8); n,s,_=cv2.calcOpticalFlowPyrLK(p,g,q,None,winSize=(21,21),maxLevel=4); s=s.ravel()==1; R.append(np.median(np.linalg.norm((n-q).reshape(-1,2)[s]*2,axis=1)))
    p=g
print(a,'px a frame',' '.join('%.1f'%v for v in R))
