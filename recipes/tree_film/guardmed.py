"""Single wrong outlines go: every mask becomes the median of itself and its two neighbours moved onto it. python guardmed.py a b (source frames, b included)"""
import sys,os,cv2,numpy as np
T='projects/ny27/tmp/'; os.makedirs(T+'guardm',exist_ok=True); a,b=int(sys.argv[1]),int(sys.argv[2]); D=cv2.DISOpticalFlow_create(1); g={}; m={}
def G(k):
    if k not in g: i=cv2.imread(f'{T}clean/{k:05d}.png',0); g[k]=None if i is None else cv2.resize(i,(960,540),interpolation=cv2.INTER_AREA); q=cv2.imread(f'{T}guard/{k:05d}.png',0); m[k]=None if q is None else q.astype(np.float32)/255
    return g[k],m[k]
y,x=np.mgrid[0:540,0:960].astype(np.float32)
for k in range(a,b+1):
    I,M=G(k); L=[M]
    for j in (k-1,k+1):
        J,N=G(j)
        if J is None or N is None or not(a<=j<=b): continue
        f=D.calc(I,J,None); L.append(cv2.remap(N,x+f[...,0],y+f[...,1],cv2.INTER_LINEAR))
    o=np.median(np.stack(L),0) if len(L)==3 else M; o=cv2.morphologyEx(o,cv2.MORPH_OPEN,np.ones((3,3))); cv2.imwrite(f'{T}guardm/{k:05d}.png',(o*255).clip(0,255).astype(np.uint8)); g.pop(k-2,None); m.pop(k-2,None)
print('median',a,b)
