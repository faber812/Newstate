"""Film frames 0..~245: island -> white world -> the game. python intro.py out_dir from to step [scale]"""
import sys,os,math,cv2,time,numpy as np; sys.path[:0]=['projects/film02','.','projects/film02/lab/t']
from fall import view,rays,pix,carpos,ring,ground,campath,LAND,G0; from studio.video import frames
D='projects/film02/tmp/dive/'; SR='projects/drop01/src.mp4'; GOLD=np.float32([1.9,1.18,.42]); VIO=np.float32([.95,.22,1.75])
lin=lambda a:(np.clip(a,0,255)/255.)**2.2
def srgb(a): a=np.where(a>.72,.72+.28*(1-np.exp(-(a-.72)/.28)),a); return np.clip(a,0,1)**(1/2.2)*255
def rd(p):
    q=p.replace('/dive/w/','/dive/wn/').replace('/bul/r/','/bul/rn/').replace('/dune/r/','/dune/rn/')[:-3]+'npy'   # the nick without its shadow, the bullet with the right name
    if q[:-3]!=p[:-3] and os.path.exists(q): return np.load(q).astype(np.float32)
    if p.endswith('.exr') and not os.path.exists(p) and os.path.exists(p[:-3]+'npy'): return np.load(p[:-3]+'npy').astype(np.float32)
    if not os.path.exists(p): return None
    if p.endswith('.png'): return lin(cv2.imread(p)[...,::-1].astype(np.float32))
    import OpenEXR; return OpenEXR.File(p).channels()['ViewLayer.Combined'].pixels[...,:3].astype(np.float32)
def st(a,b,x): x=np.clip((x-a)/(b-a),0,1); return x*x*(3-2*x)
class Intro:
    def __init__(s,W=1920,H=1080,live=30): s.W,s.H=W,H; s.live=[f.copy() for f in frames(SR,1920,1080,0,live,fps=60)]; rng=np.random.default_rng(2); n=cv2.GaussianBlur(np.tile(rng.standard_normal((256,256)).astype(np.float32),(3,3)),(0,0),5)[256:512,256:512].copy(); s.n=n/n.std()
    def size(s,a): return a if a.shape[1]==s.W else cv2.resize(a,(s.W,s.H),interpolation=cv2.INTER_AREA if a.shape[1]>s.W else cv2.INTER_CUBIC)
    def dist(s,k,div=4):
        """metres on the ground from the car for every pixel; above the horizon it goes on growing. Small, then enlarged."""
        w,h=s.W//div,s.H//div; o,d=rays(k,w,h); g=G0+(.0 if k<150 else .0); z=d[...,2]; n=np.linalg.norm(d,axis=-1); e=z/n; t=(g-o[2])/np.where(z<-1e-4,z,-1e-4); x=o[0]+d[...,0]*t; y=o[1]+d[...,1]*t; c=carpos(k); r=np.hypot(x-c[0],y-c[1]); far=3000.*np.exp(np.clip((e+.0011)/.085,0,5)); r=np.where((z<-1e-4)&(r<3000),r,far); a=np.arctan2(y-c[1],x-c[0]); return r.astype(np.float32),a.astype(np.float32)
    def wave(s,k,R,soft=.10,sub=6,sh=.55,wob=.05):
        """inside mask and edge light of a round wave with radius R(k), blurred over the open shutter"""
        M=0;E=0
        for j in range(sub):
            q=k+((j+.5)/sub-.5)*sh; r,a=s.dist(q); Rq=max(R(q),1e-3); n=cv2.remap(s.n,((a/math.pi*.5+.5)*255).astype(np.float32),np.full_like(a,(q*1.7)%255),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP); u=np.log(np.maximum(r,.05)/Rq)+wob*n; M=M+st(soft,-soft,u); E=E+np.exp(-(u/(soft*.9))**2)
        up=lambda a:cv2.resize(a,(s.W,s.H),interpolation=cv2.INTER_CUBIC); return np.clip(up(M/sub),0,1)[...,None],np.clip(up(E/sub),0,1)[...,None]
    def trail(s,k,R):
        """light just behind the wave"""
        r,a=s.dist(k); u=np.log(np.maximum(R(k),1e-3)/np.maximum(r,.05)); return cv2.resize(np.where(u>0,np.exp(-u/.30),0).astype(np.float32),(s.W,s.H),interpolation=cv2.INTER_CUBIC).clip(0,1)[...,None]
    def marker(s,o,k,op):
        """his ring and name on the coloured map, before the white world takes over"""
        if op<=0: return o
        c=carpos(k); f=2; w,h=s.W,s.H; L=np.zeros((h,w),np.float32); T=np.zeros((h,w),np.float32); alt=view(k)['alt']; a=np.linspace(0,2*math.pi,160,endpoint=False)
        for ph,amp in ((None,1.),((k-62)/34.,.7),((k-45)/34.,.7)):
            R=ring(max(k,96)) if ph is None else alt*(.04+.16*(ph%1)); 
            if ph is not None: 
                if k<62: continue
                amp*=(1-ph%1)**1.5
            else: R*=max(alt/1330,1.)
            p=pix(k,np.stack([c[0]+R*np.cos(a),c[1]+R*np.sin(a),a*0+G0+20],1),w,h); q=np.zeros((h,w),np.uint8); cv2.polylines(q,[np.round(p*16).astype(np.int32)],True,255,max(int(round(w/480*(1. if ph is None else .6))),1),cv2.LINE_AA,4); L=np.maximum(L,q.astype(np.float32)/255*amp)
        g=cv2.GaussianBlur(L,(0,0),w/150)*2.2+cv2.GaussianBlur(L,(0,0),w/420)*1.2; return o*(1-np.clip(L*op,0,1)[...,None]*.75)+(L[...,None]*VIO*1.25+g[...,None]*VIO*.55)*op
    def frame(s,k):
        up=rd(D+f'u/{k:04d}.png') if k<119 else None; wh=rd(D+f'w/{k:04d}.exr') if k>=98 else None; o=None
        if up is not None: o=s.size(up); o=s.marker(o,k,st(52,64,k)*st(103,98,k))
        if wh is not None:
            wh=s.size(np.clip(wh,0,8)); wh=wh*1.16
            if o is None: o=wh
            else:
                Rw=lambda q:10*math.exp(6.4*np.clip((q-98)/17.,0,1.2)**.9); m,e=s.wave(k,Rw,soft=.13); o=o*(1-m)+wh*m; e=e*st(97,100,k)*(1-st(112,117,k)); o=o*(1-.5*e)+e*(GOLD*.55+VIO*.75)+cv2.GaussianBlur(e,(0,0),s.W/60)[...,None]*VIO*.35
        i=k-LAND
        if i>=0:
            gm=lin(s.size(s.live[i]).astype(np.float32))
            if o is None or i>=25: o=gm
            else:
                Rg=lambda q:ring(q) if q<LAND+8 else ring(LAND+8)*math.exp((q-LAND-8)*.82); m,e=s.wave(k,Rg,soft=.022,wob=0.,sub=5,sh=.5); g=s.trail(k,Rg); f=math.exp(-i/2.2)*.30; gm=gm*(1+.55*g)+g*VIO*.30; gm=gm*(1-f)+f*.9; o=o*(1-m)+gm*m; e=e*st(6,12,i)*(1-st(21,25,i)); o=o*(1-.8*e)+e*np.float32([.86,.13,1.])*.9
        return np.clip(srgb(o)+.5,0,255).astype(np.uint8)
if __name__=='__main__':
    d,a,b,stp=sys.argv[1],*map(int,sys.argv[2:5]); sc=float(sys.argv[5]) if len(sys.argv)>5 else 1.; os.makedirs(d,exist_ok=True); I=Intro(int(1920*sc),int(1080*sc)); T=time.time(); n=0
    for k in range(a,b,stp): f=I.frame(k); cv2.imwrite(f'{d}/{k:04d}.png',f[...,::-1],[16,1]); n+=1; print(k,'%.2fs'%((time.time()-T)/n),flush=True)
