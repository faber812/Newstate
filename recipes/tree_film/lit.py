"""python lit.py k2 k3 ... : finished pictures of the lit pieces -> tmp/lit/FFFF.jpg (waits for the in-between frames of each kill)"""
import sys,os,time,cv2,numpy as np; sys.path[:0]=['projects/ny27','.']; import kills as KL; from kills import *
O=os.environ.get('LITOUT','projects/ny27/tmp/lit'); os.makedirs(O,exist_ok=True); t0=time.time(); n=0
def ready(k,F):
    v=speed(scene(F),F); q=round(src(scene(F),F),2); u=q-np.floor(q+1e-6); return u<.04 or u>.96 or v>1.25 or os.path.exists(f'{T}mid/{k}_{int(round(q*100)):06d}.png')
L=[]; KK={}
for a in sys.argv[1:]:
    k,*r=a.split(':'); x,y=EVE[k]; x,y,st=(int(r[0]),int(r[1]),int(r[2])) if r else (x,y,1); L+=[(k,F) for F in range(x,y,st)]
w=0
while L and w<9000:                                            # what is ready first; the rest as soon as its in-between picture is there
    rest=[]
    for k,F in L:
        p=f'{O}/{F:05d}.png'
        if os.path.exists(p): continue
        if not ready(k,F): rest.append((k,F)); continue
        if k not in KK: KK.clear(); KK[k]=Kill(k)
        g=KK[k].frame(F); t=p[:-4]+f'.{os.getpid()}.t.png'; cv2.imwrite(t,g[...,::-1].clip(0,255).astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1]); os.rename(t,p); n+=1
        if n%10==1: print(k,F,'%.2f s a frame'%((time.time()-t0)/n),flush=True)
    if len(rest)==len(L): time.sleep(2); w+=2
    L=rest
print('ALLLIT',n)
