"""One kill that blooms. BloomShot(...).frame(i) -> finished 1920x1080 picture of output frame i after the kill."""
import sys,math,numpy as np,cv2,os; sys.path[:0]=['projects/film02','.']
from studio.raster import Scene,lens; from studio.bloom import Field,Burst,ease
import depth as dp
lin=lambda a:(np.asarray(a,np.float32)/255)**2.2
srgb=lambda a:np.clip(a,0,1)**(1/2.2)*255
VIO=((.42,.07,.95),(.16,.01,.50)); MAG=((.80,.10,.72),(.30,.01,.34)); GOLD=(.95,.56,.05)
def pull(a,k,cx=.5,cy=.53):
    """a long shutter while the lens flies through the petals: two passes of 7 along the lines out of the middle"""
    if k<.004: return a
    h,w=a.shape[:2]
    for r in (k,k/7):
        o=np.zeros_like(a)
        for j in range(7): q=math.exp(r*(j/6-.5)); o+=cv2.warpAffine(a,np.float32([[q,0,w*cx*(1-q)],[0,q,h*cy*(1-q)]]),(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        a=o/7
    return a
def near(k): return float(np.interp(k,[-17,-9,-3,2,9,15],[0,.75,1,1,.8,.45]))
def over(o,wall,k,cut=26):
    """lays frame k of a petal wall (k = 0 is the first frame after its cut, number cut of the wall) over a picture. The petals right at the lens are out of focus and drawn out by their speed"""
    p=f'{wall}/{cut+k:03d}.npz'
    if not os.path.exists(p): return np.clip(o,0,255).astype(np.uint8)
    z=np.load(p); H,W=o.shape[:2]; c,a=z['c'].astype(np.float32),z['a'].astype(np.float32)/255; q=near(k); L=np.dstack([c,a])
    if q>0: L=cv2.GaussianBlur(pull(L,.15*q),(0,0),.3+5.2*q*L.shape[1]/1920)
    L=L if L.shape[1]==W else cv2.resize(L,(W,H),interpolation=cv2.INTER_AREA if L.shape[1]>W else cv2.INTER_LINEAR); c,a=L[...,:3],L[...,3:]; return np.clip(srgb(lin(np.clip(o,0,255))*(1-a)+(1-np.exp(-1.34*c/np.maximum(a,1e-3)))*1.06*a),0,255).astype(np.uint8)
class BloomShot:
    """dir: slow-motion frames %06d.png; src: source second of each; G: tracked world, z = 0 on the ground, (0,0) = the enemy"""
    def __init__(s,dir,src,G,sun,grow=.50,turn=1.25,burst=1.98,cut=2.4,speed=14.,radius=22.,hud=None,keep=(),light=1.,haze=(.985,.985,1.0),hz=.68,seed=3,colour=VIO,alt=MAG,white=((.88,.87,.92),(.66,.56,.84)),field=None,eye_t=None,stay=None,wall=None,K=12,density=(24,15,5),amb=1.,scale=1.,fix=None,exposure=1.):
        s.stay,s.wall,s.solid=stay,wall,None; s.dir,s.src,s.G,s.keep,s.hud,s.t=dir,src,G,keep,hud,dict(grow=grow,turn=turn,burst=burst,cut=cut); s.K=K; s.hz=hz; s.fix=fix; s.exposure=exposure; s.W,s.H=int(1920*scale),int(1080*scale); s.haze=np.array(haze,np.float32); s.light=light
        s.sc=Scene(s.W,s.H,sun=sun,sun_rgb=np.array((1.45,1.33,1.12))*light,sky_rgb=np.array((.36,.41,.50))*light*amb,gnd_rgb=np.array((.17,.16,.10))*light*amb,shadow=(3072,15.)); n=int(cut*60)-1; e=np.array([G.cam(src[i])[0] for i in range(0,n+1,6)]); s.eye1=G.cam(src[n])[0]; s.R1=G.cam(src[n])[1]
        def thin(x,y): d=np.min([np.hypot(x-c[0],y-c[1]) for c in e],0); return np.interp(d,[0,5,9,14,30],[1,1,density[1]/density[0],density[2]/density[0],density[2]/density[0]*.6])
        s.F=Field((0,0,0),radius,flowers=density[0],grass=32,seed=seed,t_grow=grow,speed=speed,t_turn=turn,turn_speed=speed*.95,colour=colour,alt=alt,white=white,thin=thin,keep=field,size=(.36,.60)); s.sc.c0=np.array([0,-3.,0],np.float32)
        h=s.F.heads(); d=np.hypot(*(h[:,:2]-s.eye1[:2]).T); f=s.R1[2]; ah=(h-s.eye1)@f; h=h[(ah>1.5)&(d<13)]; s.B=Burst(h,s.eye1,f,burst,n=4200,colour=colour,second=GOLD,reach=cut-burst-.02,late=.12,share=.06); s.B2=Burst(h,s.eye1,f,burst-.45,n=160,colour=colour,second=GOLD,reach=1.3,late=.5,share=.2,seed=9,spread=2.4)
    def base(s,i): return cv2.resize(cv2.imread(f'{s.dir}/{i:06d}.png'),(1920,1080),interpolation=cv2.INTER_CUBIC)[...,::-1]
    def off(s,f):
        """the world without its interface (s.w0) and how much of a new world shows through the interface (s.T1). stay: dict of boxes: plain (left as they are), white, red (lettering)"""
        g=f.astype(np.float32); T0=s.hud.T; w=((g-s.hud.C)/T0[...,None]).clip(0,255); m=cv2.GaussianBlur(np.maximum(s.hud.bad.astype(np.float32),(T0<.45)*1.),(0,0),1.4)[...,None]; w=w*(1-m)+g*m; T=T0**1.4*(1-m[...,0])+m[...,0]
        if s.solid is None: s.solid=np.zeros((1080,1920),np.float32); [s.solid.__setitem__((slice(y0,y1),slice(x0,x1)),1.) for x0,y0,x1,y1 in s.stay.get('solid',())]; s.solid=cv2.GaussianBlur(s.solid,(0,0),.8)
        T=T*(1-s.solid)
        for x0,y0,x1,y1 in s.stay.get('plain',()): w[y0:y1,x0:x1]=g[y0:y1,x0:x1]; T[y0:y1,x0:x1]=1
        for k in ('white','red'):
            for x0,y0,x1,y1 in s.stay.get(k,()): q=g[y0:y1,x0:x1]; m=np.clip((q.min(-1)-118)/45,0,1) if k=='white' else np.clip((q[...,0]-q[...,1:].max(-1)-45)/40,0,1); m=cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3),np.uint8)),(0,0),.8); T[y0:y1,x0:x1]*=1-m
        s.w0,s.T1=w,T.astype(np.float32); return w
    def depth(s,i,f,full,step=4,slow=46):
        """metres of the frame. While the time almost stands every fourth frame is measured, the others lie between two of them"""
        if i<slow or s.stay is None: return dp.metric(s.G,f,full)[0]
        def key(k):
            p=s.dir.rstrip('/')+f'/../z/{k:04d}.npy'; k=min(k,len(s.src)-1)
            if k in s._z: return s._z[k]
            if os.path.exists(p): z=np.load(p).astype(np.float32)
            else: os.makedirs(os.path.dirname(p),exist_ok=True); z=dp.metric(s.G,s.base(k),s.G.cam(s.src[k]))[0].astype(np.float32); np.save(p[:-4]+f'.{os.getpid()}.npy',z.astype(np.float16)); os.replace(p[:-4]+f'.{os.getpid()}.npy',p)
            s._z={**{a:b for a,b in s._z.items() if abs(a-k)<=12},k:z}; return z
        if not hasattr(s,'_z'): s._z={}
        step=step if i<60 else 12; a=i//step*step; u=(i-a)/step; return key(a) if u==0 else key(a)*(1-u)+key(a+step)*u
    def frame(s,i):
        t=i/60; W,H=s.W,s.H; f=s.base(i); g=float(ease((t-s.t['grow'])/.5)); small=lambda a,m=cv2.INTER_AREA:a if W==1920 else cv2.resize(a,(W,H),interpolation=m)
        if t<s.t['grow']-.15: return small(f).astype(np.uint8)
        for x0,y0,x1,y1 in (s.stay or {}).get('plate',()):           # the caption's own dark plate goes on under all its letters
            q=f[y0:y1,x0:x1].astype(np.float32); a=np.zeros((1080,1920),np.float32); a[y0:y1,x0:x1]=1; r=cv2.GaussianBlur(np.maximum(np.clip((q[...,0]-q[...,1:].max(-1)-30)/45,0,1),np.clip((q.min(-1)-125)/50,0,1)),(0,0),1.); f=f.astype(np.float32); f[y0:y1,x0:x1]=q*(1-.58*g*(1-r[...,None]))
        f=np.asarray(f).clip(0,255).astype(np.uint8)
        full=s.G.cam(s.src[i]); iz=s.depth(i,f,full); clean=f if s.hud is None else s.off(f) if s.stay is not None else s.hud(f,float(ease((t-s.t['grow']+.05)/.40)),s.keep); ground=np.zeros((1080,1920),np.float32)
        if s.fix is not None: clean,iz,ground=s.fix(t,np.asarray(clean,np.float32),iz,ground,float(ease((t-s.t['grow']+.05)/.40)))
        clean,iz,ground=small(clean),small(iz.astype(np.float32),cv2.INTER_LINEAR),small(ground,cv2.INTER_LINEAR); cam=s.G.cam(s.src[i],W,H); cam2=s.G.cam(s.src[min(i+1,len(s.src)-1)],W,H)
        C,R,fx,fy,cx,cy=cam; yy,xx=np.mgrid[0:H,0:W].astype(np.float32); D=np.stack([(xx+.5-cx)/fx,(yy+.5-cy)/fy,np.ones_like(xx)],-1)@R.astype(np.float32); z=1/np.maximum(iz,1e-3); h=C[2]+D[...,2]*z; tol=.12+.035*z; solid=np.clip((h-tol)/.12,0,1)*(1-ground); gz=np.where(D[...,2]<-.01,-C[2]/np.minimum(D[...,2],-1e-3),1e3); zs=np.where(solid>.5,iz,0).astype(np.float32)
        v,n,c=s.F.at(t,C); parts=[]
        if len(v): parts.append((v,s.sc.light(v,n,c,C,back=.6)))
        for B in ((s.B2,) if s.wall else (s.B2,s.B)):
            q=B.at(t,t+1/75)
            if len(q[0]): parts.append((q[0],s.sc.light(q[0],q[1],q[2],C,cast=False),q[3]))
        w=lin(clean)
        if parts:
            col,cov,zb=s.sc.frame(parts,lens(cam,s.K*(2 if t>s.t['burst']-.02 and not s.wall else 1),.016,9.,cam2),zs)
            giz=np.where(solid<.5,1/np.clip(gz,.1,1e3),iz).astype(np.float32); sh=cv2.resize(cv2.GaussianBlur(s.sc.ground(giz,cam),(0,0),1.2),(W,H)); on=np.clip(1-solid,0,1)*np.clip(1-(gz-14)/12,0,1)*g; w=w*(1-on*(1-sh)*.62)[...,None]; ao=cv2.resize(cv2.GaussianBlur(cv2.resize(cov,(480,270)),(0,0),7),(W,H)); w=w*(1-.38*on*ao)[...,None]
            # light mist by real depth, over the game and the flowers alike
            sz=np.where(ground>.5,gz,np.minimum(z,90)).astype(np.float32); sz=cv2.GaussianBlur(np.clip(sz,.5,90),(0,0),2.*W/1920); zz=np.where(zb>0,1/np.maximum(zb,1e-3),sz); m=lambda d:(s.hz*g*(1-np.exp(-np.maximum(d-7.,0)/26.)))[...,None]; fz=m(np.minimum(zz,90)); bz=m(np.minimum(sz,90)); A=cov[...,None]; w=(w*(1-bz)+s.haze*bz)*(1-A)+(1-np.exp(-1.34*np.maximum(col,0)/np.maximum(A,1e-3)))*1.06*A*(1-fz)+s.haze*fz*A
        w=w*(1+(s.exposure-1+.12)*g); b=cv2.GaussianBlur(cv2.resize(np.maximum(w-.70,0),(480,270),interpolation=cv2.INTER_AREA),(0,0),9); w=w+cv2.resize(b,(W,H))*.6*g; o=srgb(w)
        if s.stay is not None: c1=small(s.w0); o=small(f)+small(s.T1,cv2.INTER_AREA)[...,None]*(o-c1)          # the interface lies over the new world
        for x0,y0,x1,y1 in s.keep:                                    # the line in the feed stays readable, then goes with the rest
            a=np.zeros((1080,1920),np.float32); a[y0+15:y1-3,x0+30:x1-22]=1; a=small(cv2.GaussianBlur(a,(0,0),3))[...,None]*float(1-ease((t-s.t['turn']-.25)/.3)); o=o*(1-a)+small(f)*a
        return over(o,s.wall,i-int(round(s.t['cut']*60))) if s.wall else o.astype(np.uint8)
