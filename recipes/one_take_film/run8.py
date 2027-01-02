"""The run to the wreck, faster and faster: every film frame is the mean of all recorded frames it covers.  -> f/01156..01167"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from sheet import rd
P='/home/user/Newstate/projects/bad05/'; F0,N,A0,A1=1150,12,2189,2355
g=lambda u:.22*u+.78*u**1.9
a=[A0+(A1-A0)*g(i/N) for i in range(N+1)]
acc=[0]*N; n=[0]*N
for k,f in rd(A0,A1+1,1,1920,1080):
    for i in range(N):
        w=max(0,min(k+1,a[i+1])-max(k,a[i]))
        if w>0: acc[i]=acc[i]+np.power(f.astype(np.float32)/255,2.2)*w; n[i]+=w
for i in range(N): cv2.imwrite(P+f'f/{F0+i:05d}.jpg',np.clip(np.power(acc[i]/n[i],1/2.2)*255,0,255).astype(np.uint8),[1,97,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111])
print('RUN8',[round(v,1) for v in np.diff(a)])
