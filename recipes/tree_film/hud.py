"""On-foot interface layer: how much of the picture shows through each pixel (T) and what the interface adds (C), learned from many different scenes."""
import sys,cv2,numpy as np; sys.path.insert(0,'.'); from studio.video import frames
R=[(225,660),(700,735),(900,1190),(1310,1640),(1670,1840),(1900,2030),(2060,2170),(2200,2420),(2600,3100),(3200,3400),(3440,3510),(3530,3730),(3760,4000),(4050,4155)]
F=[]
for a,b in R:
    n=max(2,int((b-a)/22)); st=(b-a)/n
    for i in range(n):
        for f in frames('projects/ny27/src.mp4',1920,1080,(a+i*st)/60,1,fps=60): F.append(cv2.resize(f,(960,540),interpolation=cv2.INTER_AREA))
F=np.stack(F).astype(np.float32); print('frames',F.shape)
g=F.mean(-1); gx=np.median(np.stack([cv2.Sobel(x,cv2.CV_32F,1,0) for x in g]),0); gy=np.median(np.stack([cv2.Sobel(x,cv2.CV_32F,0,1) for x in g]),0); act=np.median(np.stack([np.hypot(cv2.Sobel(x,cv2.CV_32F,1,0),cv2.Sobel(x,cv2.CV_32F,0,1)) for x in g[::3]]),0)
e=np.hypot(gx,gy); hud=((e>9)&(e>.33*act)).astype(np.uint8)*255; hud=cv2.morphologyEx(hud,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); n,lab,st,_=cv2.connectedComponentsWithStats(hud); hud[np.isin(lab,np.where(st[:,4]<25)[0])]=0
c,_=cv2.findContours(hud,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); fill=np.zeros_like(hud); cv2.drawContours(fill,c,-1,255,-1); fill=cv2.dilate(fill,np.ones((5,5),np.uint8))
sd=F.std(0).mean(-1); mean=F.mean(0); free=fill==0
def spread(v,w,s):
    k=(0,0); return cv2.GaussianBlur(v*w,k,s)/np.maximum(cv2.GaussianBlur(w,k,s),1e-4)
w=free.astype(np.float32); so=spread(sd,w,40); T=np.clip(cv2.GaussianBlur(sd,(0,0),1.0)/so,0,1); T=np.where(free,1,T); mo=np.stack([spread(mean[...,i],w,40) for i in range(3)],-1); C=np.clip(mean-T[...,None]*mo,0,255); C[free]=0
np.savez_compressed('projects/ny27/tmp/hud.npz',T=T.astype(np.float16),C=C.astype(np.float16),fill=fill)
v=np.hstack([mean,np.repeat(T[...,None]*255,3,-1)]); u=np.hstack([C,np.repeat(fill[...,None].astype(np.float32),3,-1)]); cv2.imwrite('projects/ny27/tmp/hud.jpg',np.vstack([v,u])[...,::-1].astype(np.uint8),[1,88])
