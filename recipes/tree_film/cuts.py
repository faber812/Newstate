"""where the game itself jumps to another view inside a slowed piece: an in-between picture there is a ghost"""
import sys; sys.path[:0]=['projects/ny27','.']; from tl import *; import cv2,numpy as np,glob,os; from concurrent.futures import ThreadPoolExecutor
T='projects/ny27/tmp/'
def sm(k): 
    f=cv2.imread(f'{T}clean/{k:05d}.png'); return None if f is None else cv2.GaussianBlur(cv2.resize(f,(160,90),interpolation=cv2.INTER_AREA).astype(np.float32),(0,0),1.5)
R=[]
for k,(a,b) in EVE.items():
    n=scene(a); q=[src(n,F) for F in range(a,b)]; R.append((k,a,b,n,int(np.floor(min(q))),int(np.ceil(max(q)))))
ks=sorted({i for r in R for i in range(r[4]-1,r[5]+2)}); 
with ThreadPoolExecutor(3) as e: S=dict(zip(ks,e.map(sm,ks)))
for k,a,b,n,lo,hi in R:
    d={i:float(np.abs(S[i+1]-S[i]).mean()) for i in range(lo-1,hi+1) if S.get(i) is not None and S.get(i+1) is not None}; v=np.array(list(d.values())); out=[]
    for i,x in d.items():
        near=[d[j] for j in range(i-4,i+5) if j in d and j!=i]; m=np.median(near) if near else 0
        if x>2.6*m+4: fr=[(F,round(src(n,F),2)) for F in range(a,b) if i+.04<src(n,F)<i+.96]; out.append((i,round(x,1),round(float(m),1),fr))
    print(k,lo,hi,out)
