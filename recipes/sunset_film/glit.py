"""single frames that stick out, repeated frames and light that jumps, on the rendered pieces: python glit.py F0 F1"""
import sys,subprocess,numpy as np
from clock import *
a,b=int(sys.argv[1]),int(sys.argv[2]); w,h=320,180; X=[]
for p in range(a,b,40):
    r=subprocess.run(['ffmpeg','-v','error','-threads','1','-i',f'projects/ny27/at/pc/{p:05d}.mkv','-vf',f'scale={w}:{h}:flags=area','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,stdin=subprocess.DEVNULL).stdout; f=np.frombuffer(r,np.uint8).reshape(-1,h,w,3); X.append(f.astype(np.float32)); 
    if len(f)!=40: print('piece',p,'has',len(f))
X=np.concatenate(X); L=X@np.float32([.3,.59,.11]); m=L.mean((1,2)); d=np.abs(np.diff(L,axis=0)).mean((1,2)); n=len(L)
print('repeats',[a+i+1 for i in range(n-1) if d[i]<.12][:40])
g=[]
for i in range(1,n-1):
    s=np.abs(L[i+1]-L[i-1]).mean()
    if min(d[i-1],d[i])>3 and s<.55*min(d[i-1],d[i]): g.append((a+i,round(float(min(d[i-1],d[i])/max(s,.1)),1)))
print('odd frames',g)
j=[(a+i+1,round(float(m[i+1]-m[i]),1)) for i in range(n-1) if abs(m[i+1]-m[i])>4 and (a+i+1) not in CUTS]; print('light jumps',j)
# blocks of the picture whose light jumps while the neighbours stay
B=L.reshape(n,6,30,8,40).mean((2,4)); e=np.abs(np.diff(B,2,axis=0)); q=[(a+i+1,tuple(int(v) for v in np.unravel_index(e[i].argmax(),e[i].shape)),round(float(e[i].max()))) for i in range(n-2) if e[i].max()>34 and not any(abs(a+i+1-c)<3 for c in CUTS)]; print('blocks',q[:40])
