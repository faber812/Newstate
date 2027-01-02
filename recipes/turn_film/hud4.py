"""Interface layer of this recording at full size: how much of the scene shows through (T) and what is added (C). python hud4.py plain|zone -> cl/hud_*.npz"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
kind=sys.argv[1]; R={'plain':[(840,1060,5),(1400,1560,4),(1690,1860,4),(1930,2036,4),(2040,2300,4),(2320,2420,20),(2832,2916,4),(3160,3204,4),(3262,3372,4)],'zone':[(452,556,4),(566,652,4),(708,816,4),(3490,3716,4),(3772,3836,4),(4100,4200,4),(4368,4512,8)]}[kind]
F=[]
for a,b,s in R:
    for i,f in rd(a,b,s): F.append(f)
F=np.stack(F); print(kind,F.shape,flush=True); H,W=1080,1920
mean=np.zeros((H,W,3),np.float32); sd=np.zeros((H,W),np.float32); gx=np.zeros((H,W),np.float32); gy=gx.copy(); act=gx.copy()
g=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in F]
def strip(y0,y1):
    q=F[:,y0:y1].astype(np.float32); mean[y0:y1]=q.mean(0); sd[y0:y1]=q.std(0).mean(-1)
    a=max(0,y0-4); b=min(H,y1+4); X=np.stack([cv2.Sobel(x[a:b],cv2.CV_32F,1,0) for x in g[::2]]); Y=np.stack([cv2.Sobel(x[a:b],cv2.CV_32F,0,1) for x in g[::2]]); s=slice(y0-a,y0-a+y1-y0); gx[y0:y1]=np.median(X,0)[s]; gy[y0:y1]=np.median(Y,0)[s]; act[y0:y1]=np.median(np.hypot(X[::2],Y[::2]),0)[s]
for y in range(0,H,60): strip(y,min(H,y+60))
e=np.hypot(gx,gy); hud=((e>7)&(e>.33*act)).astype(np.uint8)*255; hud=cv2.morphologyEx(hud,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8)); n,lab,st,_=cv2.connectedComponentsWithStats(hud); hud[np.isin(lab,np.where(st[:,4]<50)[0])]=0
c,_=cv2.findContours(hud,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); fill=np.zeros_like(hud); cv2.drawContours(fill,c,-1,255,-1); fill=cv2.dilate(fill,np.ones((7,7),np.uint8))
np.savez_compressed(f'projects/edit04/cl/hud_{kind}.npz',mean=mean.astype(np.float16),sd=sd.astype(np.float16),e=e.astype(np.float16),act=act.astype(np.float16),fill=fill)
cv2.imwrite(f'projects/edit04/tmp/hud_{kind}.jpg',np.vstack([cv2.resize(np.hstack([mean,np.repeat(np.clip(sd*3,0,255)[...,None],3,-1)]).astype(np.uint8),(2560,720)),cv2.resize(np.hstack([np.repeat(np.clip(e*6,0,255)[...,None],3,-1).astype(np.uint8),np.repeat(fill[...,None],3,-1)]),(2560,720))]),[1,88]); print('DONE',kind)
