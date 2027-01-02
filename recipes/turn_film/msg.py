"""The red message over the street: its exact plate and letters are measured once, then lifted off any frame, so the real picture under it comes back.
python msg.py measure | python msg.py show k k k"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
Y0,Y1,X0,X1=346,432,700,1200; FN='projects/edit04/cl/msg.npz'; G=lambda m,s: cv2.GaussianBlur(m.astype(np.float32),(0,0),s)
def sift(f,skip=None):
    g=cv2.resize(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA); m=np.zeros((1080,1920),np.uint8); m[150:640,330:1330]=1; m[Y0:Y1,X0:X1]=0; m[400:,820:1180]=0; m[430:520,80:560]=0
    p,d=cv2.SIFT_create(4000,contrastThreshold=.01).detectAndCompute(g,cv2.resize(m,(960,540),interpolation=cv2.INTER_NEAREST)*255); return np.array([q.pt for q in p],np.float32)/.5+.5,d
def H_(a,b):
    M=cv2.BFMatcher().knnMatch(a[1],b[1],k=2); M=[m for m,n in M if m.distance<.8*n.distance]; H,i=cv2.findHomography(a[0][[m.queryIdx for m in M]],b[0][[m.trainIdx for m in M]],cv2.RANSAC,2.5,maxIters=5000); return H,int(i.sum())
def measure():
    F={k:f.copy() for k,f in rd(2702,2741,1,1920,1080)}; S={k:sift(f) for k,f in F.items()}; A=[];B=[]
    refs=[k for k in range(2726,2741)]
    for k in range(2702,2722):
        W=[]
        for r in refs[::2]:
            H,n=H_(S[r],S[k]); q=cv2.warpPerspective(F[r].astype(np.float32),H,(1920,1080),flags=cv2.INTER_CUBIC)[Y0:Y1,X0:X1]; W.append(q)
        A.append(F[k][Y0:Y1,X0:X1].astype(np.float32)); B.append(np.median(W,0)); print(k,n,end='  ',flush=True)
    A,B=np.array(A),np.array(B); np.savez_compressed('projects/edit04/cl/msgraw.npz',A=A.astype(np.uint8),B=np.clip(B,0,255).astype(np.uint8))
if __name__=='__main__' and sys.argv[1]=='measure': measure()
