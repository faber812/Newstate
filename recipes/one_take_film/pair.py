"""Both cameras at the same moment, one under the other.  python pair.py out.jpg offset first last step cols [width]"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from sheet import rd
o=sys.argv[1]; off,a,b,s,c=map(int,sys.argv[2:7]); w=int(sys.argv[7]) if len(sys.argv)>7 else 620
A={i:f.copy() for i,f in rd(a,b,s,1920,1080)}; B={i:f.copy() for i,f in rd(a+off,b+off,s,1920,1080)}; C=[]
for i in A:
    p=cv2.resize(A[i],(w,w*9//16),interpolation=cv2.INTER_AREA); q=B[i+off][66:1008,518:1402]; h=w*9//16; q=cv2.resize(q,(h*884//942,h),interpolation=cv2.INTER_AREA); r=np.zeros((h,w,3),np.uint8); r[:,(w-q.shape[1])//2:(w-q.shape[1])//2+q.shape[1]]=q
    cv2.putText(p,str(i),(6,24),0,.7,(0,255,255),2); cv2.putText(r,str(i+off),(6,24),0,.7,(0,255,255),2); C.append(np.vstack([p,r]))
while len(C)%c: C.append(C[0]*0)
cv2.imwrite(o,np.vstack([np.hstack(C[i:i+c]) for i in range(0,len(C),c)]),[1,90])
