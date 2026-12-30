"""Scene 3: the scope, the bullet through the white world, the red man bursts into petals. python c3.py out_dir from to step [scale]
frames count from the shot (beat 28): 0..71 the flight, 72 the hit (beat 30), 72+CUT the recording comes back"""
import sys,os,math,time,cv2,numpy as np; sys.path[:0]=['projects/film02','.']
from studio.video import frames; from looks import white,lin,srgb; from unhud import Unhud
SRC='projects/drop01/src.mp4'; T0=12.0833; C=(948.,527.); RX,RY=424.,500.; HIT=72; CUT=17
GOLD=np.float32([1.9,1.18,.42])
def st(a,b,x): x=np.clip((x-a)/(b-a),0,1); return x*x*(3-2*x)
def exr(p):
    q=p.replace('/bul/r/','/bul/rn/')[:-3]+'npy'                          # the bullet with the right name
    if q[:-3]!=p[:-3] and os.path.exists(q): return np.load(q).astype(np.float32)
    if not os.path.exists(p) and os.path.exists(p[:-3]+'npy'): return np.load(p[:-3]+'npy').astype(np.float32)
    import OpenEXR; return OpenEXR.File(p).channels()['ViewLayer.Combined'].pixels[...,:3].astype(np.float32)
def fit(a,W,H): return a if a.shape[1]==W else cv2.resize(a,(W,H),interpolation=cv2.INTER_AREA if a.shape[1]>W else cv2.INTER_CUBIC)
def grow(a,s,W,H,border=cv2.BORDER_REPLICATE):
    """picture scaled round the middle of the scope"""
    k=W/1920; x,y=C[0]*k,C[1]*k; return cv2.warpAffine(a,np.float32([[s,0,x*(1-s)],[0,s,y*(1-s)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=border)
class C3:
    def __init__(s,W=1920,H=1080,ridge='projects/film02/tmp/bul/r',wall='projects/film02/tmp/wall/red'):
        s.W,s.H=W,H; F=[next(frames(SRC,1920,1080,x-.004,1,fps=60)).copy() for x in (10.6,11.2,11.6,12.0,T0,12.9)]; s.f0=lin(fit(F[4],W,H).astype(np.float32)); cl=Unhud(F)(F[4]).clip(0,255).astype(np.uint8); s.w0=fit(white(cl,1.,lo=(.24,.22,.34)),W,H); yy,xx=np.mgrid[0:1080,0:1920].astype(np.float32); d=np.sqrt(((xx-C[0])/RX)**2+((yy-C[1])/RY)**2); s.m=fit(st(.985,1.02,d).astype(np.float32),W,H); s.shade=fit((1-.42*st(.80,1.0,d)).astype(np.float32),W,H); s.xx,s.yy=[fit(q,W,H) for q in (xx,yy)]; s.r=ridge; s.wall=wall; rng=np.random.default_rng(3); n=cv2.GaussianBlur(np.tile(rng.standard_normal((256,256)).astype(np.float32),(3,3)),(0,0),6)[256:512,256:512]; s.n=n/n.std()
    def world(s,i): return fit(np.clip(exr(f'{s.r}/{i:04d}.exr'),0,8),s.W,s.H)*1.16
    def rings(s,o,i):
        """air rings round the bullet: the picture bends in them"""
        from ridge2d import bulpix
        x,y=bulpix(i); u=np.log(1); dx=(s.xx-x); dy=(s.yy-y)/1.2273*1.; r=np.sqrt(dx*dx+dy*dy)+1e-3; D=np.zeros_like(r); G=np.zeros_like(r)
        for b in (12,30,48):
            t=(i-b)/17.
            if not 0<t<1: continue
            R=46+430*t**.75; w=13+20*t; a=(1-t)**1.2*min(t*8,1); q=(r-R)/w; e=np.exp(-q*q); D+=a*24*e*q*1.6; G+=a*.17*(np.exp(-((q-.5)*1.6)**2)-.75*np.exp(-((q+.6)*1.6)**2))
        if not D.any(): return o
        k=s.W/1920; mx=(s.xx-dx/r*D)*k; my=(s.yy-dy/r*D*1.2273)*k; return cv2.remap(o,mx.astype(np.float32),my.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)*(1+G[...,None])
    def frame(s,i):
        if i<16:
            zoom=lambda q:math.exp(1.42*max((q-2.)/11.,0)**1.7); sub=1 if i<3 else 6; wd=s.world(i); o=0
            for j in range(sub):
                z=zoom(i+((j+.5)/sub-.5)*.8 if sub>1 else i); m=grow(s.m,z,s.W,s.H)[...,None]; sh=grow(s.shade,z,s.W,s.H)[...,None]; o=o+(grow(s.w0,z,s.W,s.H)*m+wd*(.35+.65*sh)*(1-m))/sub
            if i<9:                                                  # the colours are blown off from the muzzle on
                d=np.hypot(s.xx-985,(s.yy-1120)/1.1); n=cv2.remap(s.n,(s.xx*.13)%255,(s.yy*.13+i*9)%255,cv2.INTER_LINEAR); R=60+1500*(i/8.)**1.25; q=(d-R)/(46+R*.05)+.55*n; w=st(.7,-.7,q)[...,None]; e=np.exp(-(q/.8)**2)[...,None]*st(0,1.5,i); c=grow(s.f0,zoom(i),s.W,s.H) if i>2 else s.f0; o=c*(1-w)+o*w; o=o*(1-.7*e)+GOLD*e*.85
            f=math.exp(-i/1.6)*np.exp(-np.hypot(s.xx-985,s.yy-1010)/330.)[...,None]; o=o*(1-.55*f)+f*GOLD*.95; return o
        if i<HIT+CUT:
            o=s.rings(s.world(i),i); f=np.exp(-abs(i-HIT+.5)/1.5)*.55; o=o*(1-f)+f*np.float32([1.12,1.02,.95])*1.05
            if i>=HIT: o=s.petals(o,i-HIT)
            return o
        raise IndexError
    def petals(s,o,k):
        p=f'{s.wall}/{k:03d}.npz'
        if not os.path.exists(p): return o
        z=np.load(p); a=fit(z['a'].astype(np.float32)/255.,s.W,s.H)[...,None]; return o*(1-a)+fit(z['c'].astype(np.float32),s.W,s.H)
if __name__=='__main__':
    d,a,b,sp=sys.argv[1],*map(int,sys.argv[2:5]); sc=float(sys.argv[5]) if len(sys.argv)>5 else 1.; kw={}
    if len(sys.argv)>6: kw=dict(ridge=sys.argv[6],wall=sys.argv[7])
    os.makedirs(d,exist_ok=True); c=C3(int(1920*sc),int(1080*sc),**kw)
    for i in range(a,b,sp):
        if os.path.exists(f'{d}/{i:04d}.png'): continue
        t=time.time(); f=c.frame(i); cv2.imwrite(f'{d}/{i:04d}.png',(srgb(f)+.5).clip(0,255).astype(np.uint8)[...,::-1],[16,1]); print(i,'%.2fs'%(time.time()-t),flush=True)
