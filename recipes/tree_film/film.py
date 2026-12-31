"""The fights of the film as finished pictures. pic(F) = RGB uint8 1080p of film frame F (day = the recording itself, lit = tmp/lit, fast joins = open shutter)
python film.py day       makes the in-between pictures the slow day pieces need
python film.py look out.jpg cols width F F F ..."""
import sys,os,subprocess,cv2,numpy as np; sys.path[:0]=['projects/ny27','.']; from tl import *; from smear import smear; from studio.video import frames
T='projects/ny27/tmp/'; SRC='projects/ny27/src.mp4'; W,H=1920,1080; _o={}
ln=lambda a:(np.asarray(a,np.float32)/255)**2.2; un=lambda a:np.clip(a,0,1)**(1/2.2)*255
def orig(k):
    k=int(k)
    if k not in _o:
        if len(_o)>40:
            for q in list(_o)[:20]: _o.pop(q)
        for i,f in enumerate(frames(SRC,W,H,k/60-.004,8,fps=60)): _o[k+i]=f.copy()
    return _o[k]
def ss(x,a,b): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
BOX=np.zeros((H,W),np.float32)
for x0,y0,x1,y1 in ((130,436,790,700),(560,652,1370,744),(620,0,1310,128)): BOX[y0:y1,x0:x1]=1
BOX=cv2.GaussianBlur(BOX,(0,0),5); MM=np.zeros((H,W),np.float32); MM[820:1002,735:882]=1; MM=cv2.GaussianBlur(MM,(0,0),1.2)[...,None]
def top(o,k):
    """letters of the feed and the caption and the small map stay sharp"""
    f=orig(k).astype(np.float32); m=f.max(-1); a=(ss(m,118,175)*ss(m-cv2.GaussianBlur(m,(0,0),13),10,42)*BOX)[...,None]; o=o*(1-a)+np.maximum(f,o)*a; return o*(1-MM)+f*MM
def lift(g,k,F):
    """the two rooms at the end are dark in the recording too: a little more light, grown in after the kill"""
    if k not in ('k9','k10'): return g
    a,b=EVE[k]; e=float(ss(F,a+6,a+36))*(1-float(ss(F,b-24,b-6)) if k=='k9' else 1.); y=1-(.10 if k=='k9' else .15)*e; return cv2.LUT(np.ascontiguousarray(g),(255*(np.arange(256)/255)**y).round().astype(np.uint8))
def day(q): return f'{T}day/{int(round(q*100)):06d}.png'
def pic(F,n=None):
    F=int(F); n=n or scene(F); k=kill(F)
    if k and SC[n][0]<=EVE[k][0]<SC[n][1]: 
        g=cv2.imread(f'{T}lit/{F:05d}.png')
        if g is not None: return lift(g[...,::-1],k,F)
    q=src(n,F); v=speed(n,F); a=int(np.floor(q+1e-6)); u=q-a
    if v>1.25:
        lo,hi=C[n][0],C[n][-1]; x,y=max(q-.3*v,lo),min(q+.3*v,hi-1.01); y=max(y,x+.3); return top(un(smear(x,y,lambda k:ln(orig(k)),orig)),round(q)).clip(0,255).astype(np.uint8)
    if u<.04 or u>.96: return orig(round(q))
    g=cv2.imread(day(q)); g=g[...,::-1] if g is not None else cv2.addWeighted(orig(a),1-u,orig(a+1),u,0); return top(g.astype(np.float32),round(q)).clip(0,255).astype(np.uint8)
def between():
    Q=set()
    for n,(a,b,_) in SC.items():
        for F in range(a,b):
            if kill(F) or speed(n,F)>1.25: continue
            q=src(n,F); u=q-np.floor(q+1e-6)
            if .04<=u<=.96: Q.add(round(q,2))
    return sorted(Q)
if __name__=='__main__':
    if sys.argv[1]=='day':
        from studio import HOME; from concurrent.futures import ThreadPoolExecutor; import glob
        Q=between(); os.makedirs(T+'day',exist_ok=True); print('in between',len(Q),Q[:6],Q[-6:])
        for k in sorted({int(np.floor(q)) for q in Q}|{int(np.floor(q))+1 for q in Q}): p=f'{T}day/s{k:05d}.png'; os.path.exists(p) or cv2.imwrite(p,orig(k)[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,1])
        tool=f'{HOME}/rife'; D=[0]
        def one(q):
            a=int(np.floor(q+1e-6)); p=day(q); t=p[:-4]+'.tmp.png'
            if os.path.exists(p): return
            subprocess.run([f'{tool}/rife-ncnn-vulkan','-0',f'{T}day/s{a:05d}.png','-1',f'{T}day/s{a+1:05d}.png','-o',t,'-s',f'{q-a:.4f}','-m',f'{tool}/rife-v4.6','-g','-1','-j','1:1:1'],check=True,capture_output=True); os.rename(t,p); D[0]+=1
            if D[0]%20==0: print(D[0],'of',len(Q),flush=True)
        with ThreadPoolExecutor(int(sys.argv[2])) as e: list(e.map(one,Q))
        print('ALLDAY')
    else:
        O=[]; c,w=int(sys.argv[3]),int(sys.argv[4])
        for F in sys.argv[5:]: g=cv2.resize(pic(int(F))[...,::-1],(w,w*9//16),interpolation=cv2.INTER_AREA); cv2.putText(g,f'F{F} s{src(scene(int(F)),int(F)):.1f}',(8,w*9//16-8),0,.7,(0,255,255),2); O.append(g)
        while len(O)%c: O.append(O[0]*0)
        cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[i:i+c]) for i in range(0,len(O),c)]),[1,88])
