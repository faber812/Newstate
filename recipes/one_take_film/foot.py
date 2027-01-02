"""The interface on foot: picture = scene*T + C; OP = places where nothing of the scene is left (texts, map, weapon boxes).
scene(k) -> scene without what can be taken off, OP;  put(S,rec) -> the interface back on, its texts from the recorded frame rec"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from sheet import rd
P='/home/user/Newstate/projects/bad05/'; W,H=1920,1080
BT=[('c',1243,104,33),('b',1838,108,1896,402),('c',1633,450,44),('c',1738,582,48),('c',206,705,46),('c',1088,505,42),('c',1426,452,36),('c',500,980,38),('c',567,855,48),('c',1353,978,52),('c',1450,978,44),('b',1672,2,1722,52),('c',1096,600,42)]
BOX=[(128,8,462,62),(620,0,1302,86),(610,838,682,1060),(728,820,882,1050),(920,826,1236,1014),(128,1002,1230,1072),(1656,962,1790,1060),(1600,485,1665,522),(60,540,300,655)]          # texts, map, weapons: taken as they are
FEED=(134,446,690,660); CAP=(560,655,1340,745)
def maps():
    p=P+'trk/hudfoot.npz'
    if os.path.exists(p): z=np.load(p); return z['T'],z['C'],z['OP']
    z=np.load(P+'trk/hudraw.npz'); m,sd=z['m'],z['sd']; yy,xx=np.mgrid[0:H,0:W]; hole=np.zeros((H,W),np.uint8); B=[]
    for b in BT: q=((xx-b[1])**2+((yy-b[2])*1.0)**2<b[3]**2) if b[0]=='c' else ((xx>=b[1])&(xx<b[3])&(yy>=b[2])&(yy<b[4])); hole|=q.astype(np.uint8); B.append(q)
    for x0,y0,x1,y1 in BOX+[FEED,CAP]: hole[y0:y1,x0:x1]=1
    from pm import smooth
    mr=smooth(m,hole); sr=smooth(sd,hole); T=np.ones((H,W),np.float32); C=np.zeros((H,W,3),np.float32)
    for q in B: t=sd.mean(-1)/np.maximum(sr.mean(-1),1); t=np.where(t>.92,1,np.clip(t,0,1)); T=np.where(q,t,T); C=np.where(q[...,None],np.clip(m-t[...,None]*mr,0,255)*(t[...,None]<1),C)
    OP=np.zeros((H,W),np.float32)
    for x0,y0,x1,y1 in BOX: OP[y0:y1,x0:x1]=1
    OP=np.maximum(OP,(T<.16).astype(np.float32)); np.savez_compressed(p,T=T.astype(np.float32),C=C.astype(np.float32),OP=OP); return T.astype(np.float32),C.astype(np.float32),OP
T,C,OP=maps()
def frame(k):
    for _,f in rd(k,k+1,1,W,H): return f.astype(np.float32)
def scene(k,f=None,feed=True,cap=False,extra=()):
    f=frame(k) if f is None else f.astype(np.float32); t=np.maximum(T,.16)[...,None]; s=np.clip((f-C)/t,0,255); op=(OP>.5).astype(np.uint8)
    for x0,y0,x1,y1 in ([FEED] if feed else [])+([CAP] if cap else [])+list(extra): op[y0:y1,x0:x1]=1
    return s,op
def put(S,rec,cap=0.,feed=1.,w=1.):
    """S with the interface over it (w: how much of it)"""
    m=OP.copy(); x0,y0,x1,y1=FEED; m[y0:y1,x0:x1]=np.maximum(m[y0:y1,x0:x1],feed); x0,y0,x1,y1=CAP; m[y0:y1,x0:x1]=np.maximum(m[y0:y1,x0:x1],cap); m=cv2.GaussianBlur(m,(0,0),1.2)[...,None]*w; a=(1-(1-T)*w)[...,None]; return (S*a+C*w)*(1-m)+rec*m
if __name__=='__main__':
    k=[int(v) for v in sys.argv[2:]]; O=[]
    for q in k: s,op=scene(q); s[op>0]=(60,0,90); O.append(cv2.resize(np.clip(s,0,255).astype(np.uint8),(960,540),interpolation=cv2.INTER_AREA))
    cv2.imwrite(sys.argv[1],np.vstack([np.hstack(O[i:i+2]) for i in range(0,len(O)//2*2,2)]),[1,90])
