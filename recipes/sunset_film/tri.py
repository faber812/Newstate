"""Heights of the roofs: features tracked through the descent, triangulated with the known camera"""
import sys; sys.path[:0]=['projects/ny27/at']; from base import *; import math
z=np.load('projects/ny27/at/t/pose.npz'); ok=(z['k']<=196)&(z['k']>=52); k,C,P,Y=z['k'][ok],z['C'][ok],z['P'][ok],z['Y'][ok]
def R_(p,y): f=np.array([math.sin(y)*math.cos(p),math.cos(y)*math.cos(p),-math.sin(p)]); r=np.array([math.cos(y),-math.sin(y),0.]); return np.stack([r,np.cross(f,r),f])
HUD=np.load('projects/ny27/tmp/hud.npz')['T']; hud=cv2.dilate((cv2.resize(1-HUD.astype(np.float32),(W,H))>.10).astype(np.uint8),np.ones((9,9)))
gr=[cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in rd(int(k[0]),int(k[-1])+1)]; r0=int(np.where(k==100)[0][0])
named=dict(raised_right=(1177,437),raised_front=(712,725),raised_left=(548,488),box_tr=(1333,553),box_br=(1316,628),box_front=(1200,662),box_sh=(1393,711),court=(1178,743),roof_edge=(1545,628),wing_corner=(1235,455),box_left=(1125,597))
m=(1-hud).astype(np.uint8); g=cv2.goodFeaturesToTrack(gr[r0],700,.01,14,mask=m)[:,0]; g=np.concatenate([np.float32(list(named.values())),g]); n=len(named); obs=[{r0:tuple(p)} for p in g]
for dr in (1,-1):
    idx=np.arange(len(g)); pts=g[:,None].astype(np.float32).copy(); i=r0
    while 0<=i+dr<len(gr) and len(pts):
        q,_,_=cv2.calcOpticalFlowPyrLK(gr[i],gr[i+dr],pts,None,winSize=(25,25),maxLevel=4); b,_,_=cv2.calcOpticalFlowPyrLK(gr[i+dr],gr[i],q,None,winSize=(25,25),maxLevel=4); e=(np.abs(b-pts).max((1,2))<.8)&(q[:,0,0]>12)&(q[:,0,0]<W-13)&(q[:,0,1]>12)&(q[:,0,1]<H-13); i+=dr; idx=idx[e]; pts=q[e]; h=hud[pts[:,0,1].astype(int),pts[:,0,0].astype(int)]
        for a,p,hh in zip(idx,pts[:,0],h):
            if not hh: obs[a][i]=tuple(p)
Rs=[R_(p,y) for p,y in zip(P,Y)]; out=[]
for a,o in enumerate(obs):
    if len(o)<16: out.append(None); continue
    M=np.zeros((3,3)); v=np.zeros(3); D=[]
    for i,u in o.items(): d=np.array([(u[0]-960)/990,(u[1]-540)/1210,1.])@Rs[i]; d/=np.linalg.norm(d); q=np.eye(3)-np.outer(d,d); M+=q; v+=q@C[i]; D.append((q,C[i]))
    x=np.linalg.solve(M,v); e=np.median([np.linalg.norm(q@(x-c)) for q,c in D]); out.append((x,e,len(o)))
for nm,o in zip(named,out[:n]): print(nm,None if o is None else (o[0].round(1).tolist(),'err %.2f'%o[1],o[2]))
Z=np.array([np.r_[o[0],o[1],o[2],g[i+n]] for i,o in enumerate(out[n:]) if o is not None and o[1]<.35]); hh,ed=np.histogram(Z[:,2],bins=np.arange(-4,26,1.)); print('heights',dict(zip(ed[:-1].astype(int).tolist(),hh.tolist()))); np.save('projects/ny27/at/t/tri.npy',Z)
