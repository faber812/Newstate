"""The world without the interface, and the interface without the world, for a run of frames.  python clean.py A|B  -> cl/<A|B>/fffff.npz (w world, l interface colour, a its cover) + tmp/clean_<A|B>.jpg"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
SH={'A':dict(f=(1922,1992),boxes=[('cap',600,1330,660,752),('feed1',120,560,446,504),('feed2',120,560,527,585)],solid=[(728,892,826,1046)],sf=(1934,1966)),
    'B':dict(f=(2640,2677),boxes=[('msg',700,1190,346,426)],solid=[(728,892,826,1046)],sf=(2658,2677))}
def hp(f,s=7): f=f.astype(np.float32); return f-cv2.blur(f,(2*s+1,2*s+1))
def strokes(F,thr=9.):
    """what stays in place while the world moves: median over time of the fine detail"""
    H=np.stack([hp(f) for f in F]).astype(np.float16); m=np.zeros(H.shape[1:],np.float32); s=np.zeros(H.shape[1:3],np.float32)
    for y in range(0,1080,90): h=H[:,y:y+90].astype(np.float32); m[y:y+90]=np.median(h,0); s[y:y+90]=np.median(np.abs(h-m[y:y+90]),0).max(-1)
    a=np.abs(m).max(-1); return ((a>thr)&(a>1.3*s)).astype(np.uint8),m
def boxfit(F,box):
    """inside = T(x)*outside + (1-T(x))*B : T along the box, B the colour of the box"""
    n,x0,x1,y0,y1=box; g=5; out=[];ins=[]
    for f in F:
        f=f.astype(np.float32); out+=[f[y0-14:y0-8,x0:x1].mean(0),f[y1+8:y1+14,x0:x1].mean(0)]; ins+=[f[y0+12:y0+16,x0:x1].mean(0),f[y1-16:y1-12,x0:x1].mean(0)]
    O,I=np.stack(out),np.stack(ins); B=np.array([20.,20.,20.]); W=np.ones(O.shape[:2])
    for _ in range(12):
        d=O-B; T=(W[...,None]*d*(I-B)).sum((0,2))/np.maximum((W[...,None]*d*d).sum((0,2)),1e-3); T=cv2.GaussianBlur(np.clip(T,0,1)[None].astype(np.float32),(0,0),14,borderType=cv2.BORDER_REPLICATE)[0]
        r=I-T[None,:,None]*O; w=(1-T)[None,:,None]*W[...,None]; B=(r*w).sum((0,1))/np.maximum((w*(1-T)[None,:,None]).sum((0,1)),1e-3); B=np.clip(B,0,110); e=np.abs(I-T[None,:,None]*O-(1-T)[None,:,None]*B).max(-1); W=1/np.maximum(e,3)
    return T,B,np.median(e)
if __name__=='__main__':
    nm=sys.argv[1]; S=SH[nm]; os.makedirs(f'projects/edit04/cl/{nm}',exist_ok=True); a,b=S['f']; fr={n:f for n,f in rd(a,b,1,1920,1080)}; sa,sb=S['sf']; st=[fr[n] for n in range(sa,sb,2 if sb-sa>24 else 1)]
    m,med=strokes(st); z=np.load('projects/edit04/cl/tc_plain.npz'); T=z['T'].astype(np.float32); C=z['C'].astype(np.float32); big=z['big']>0
    q=[(x,boxfit(st,x)) for x in S['boxes']]
    for x,(t,B,e) in q: print(x[0],'T',t[::max(1,len(t)//8)].round(2),'colour',B.round(0),'error %.1f'%e)
    cv2.imwrite(f'projects/edit04/tmp/st_{nm}.png',m*255); np.savez_compressed(f'projects/edit04/cl/mask_{nm}.npz',m=m,T=T.astype(np.float16),C=C.astype(np.float16),big=big,**{'T_'+x[0]:t for x,(t,B,e) in q},**{'B_'+x[0]:B for x,(t,B,e) in q})
    o=st[len(st)//2].copy(); o[m>0]=(255,0,255); cv2.imwrite(f'projects/edit04/tmp/clean_{nm}.jpg',np.vstack([o,np.repeat((np.clip(T,0,1)*255).astype(np.uint8)[...,None],3,-1)]),[1,88])
