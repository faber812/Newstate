"""finished lit frames: jumps of light that the recording does not have.  python flick.py [k7 ...]"""
import sys,os; sys.path[:0]=['projects/ny27','.']; import cv2,numpy as np; from tl import *; from concurrent.futures import ThreadPoolExecutor
T='projects/ny27/tmp/'
def g(F):
    p=f'{T}lit/{F:05d}.png'; f=cv2.imread(p) if os.path.exists(p) else None; return None if f is None else cv2.resize(f,(240,135),interpolation=cv2.INTER_AREA).astype(np.float32)
def c(k): f=cv2.imread(f'{T}clean/{k:05d}.png'); return None if f is None else cv2.resize(f,(240,135),interpolation=cv2.INTER_AREA).astype(np.float32)
for k in sys.argv[1:] or EVE:
    a,b=EVE[k]; n=scene(a)
    with ThreadPoolExecutor(3) as e: G=list(e.map(g,range(a,b))); ks=sorted({int(np.floor(src(n,F))) for F in range(a,b)}|{int(np.floor(src(n,F)))+1 for F in range(a,b)}); C=dict(zip(ks,e.map(c,ks)))
    def day(F):
        q=src(n,F); i=int(np.floor(q)); u=q-i; x,y=C.get(i),C.get(i+1); return x if y is None or u<.02 else y if x is None else x*(1-u)+y*u
    o=[]
    for i in range(1,b-a-1):
        if any(G[j] is None for j in (i-1,i,i+1)): continue
        d=np.abs(G[i]-(G[i-1]+G[i+1])/2).max(-1); s0=day(a+i); r=np.abs(s0-(day(a+i-1)+day(a+i+1))/2).max(-1) if s0 is not None and day(a+i-1) is not None and day(a+i+1) is not None else 0; x=np.maximum(d-1.3*cv2.dilate(np.float32(r),np.ones((5,5)))-6,0); m=float(x.mean()); o.append((a+i,m,int((x>25).sum())))
    if not o: print(k,'nothing'); continue
    M=np.median([v for _,v,_ in o]); bad=[(F,round(v,2),c_) for F,v,c_ in o if v>max(4*M,.35) or c_>60]; print(k,'frames',sum(x is not None for x in G),'of',b-a,'typical %.3f'%M,'odd',bad[:40],flush=True)
