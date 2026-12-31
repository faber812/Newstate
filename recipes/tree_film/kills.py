"""The ten kills as moments of New Year's Eve. K=Kill('k3'); K.lin(s,F) = light picture for source position s at film frame F; K.frame(F) = finished sRGB picture.
python kills.py out.jpg cols width k3:20 k3:60 ...   (film frames after the kill)"""
import json,sys,os,cv2,numpy as np; sys.path[:0]=['projects/ny27','.']; from night import *; from places import PL; from tl import *; from smear import smear; from studio.video import frames
T='projects/ny27/tmp/'; GOLD=np.array([1.,.60,.27]); ICE=np.array([.55,.80,1.25]); RED=np.array([1.3,.16,.10]); GRN=np.array([.22,1.05,.34]); BLU=np.array([.22,.42,1.5]); AMB=np.array([1.25,.62,.12]); PINK=np.array([1.3,.25,.75]); ICY=np.array([.62,.86,1.25])
def tint(L,n0,cols): n=len(L.P); L.c=np.concatenate([L.c,np.array([cols[i%len(cols)] for i in range(n-n0)])]) if n>n0 else L.c
class Set(Lights):
    """bulbs in groups: number() and string() with a colour"""
    def __init__(s): super().__init__(); s.c=np.zeros((0,3)); s.g=np.zeros(0,int)
    def num(s,text,x,y,h,z=.05,power=.085,size=.021,step=.055,col=GOLD,order=(0,1)): n=len(s.P); s.number(text,x,y,h,z,step,power,size,order); tint(s,n,[col]); s.g=np.r_[s.g,np.zeros(len(s.P)-n,int)]; return s
    def line(s,pts,step=.12,sag=0.,power=.024,size=.012,cols=(GOLD,),order=(0,1),group=1):
        """through world points x,y,z"""
        n=len(s.P); Q=[]
        for a,b in zip(pts[:-1],pts[1:]): a,b=np.array(a,float),np.array(b,float); m=max(int(round(np.linalg.norm(b-a)/step)),1); t=(np.arange(m)/m)[:,None]; q=a+(b-a)*t; q[:,1]-=(sag*4*t*(1-t))[:,0]; Q.append(q)
        Q.append(np.array([pts[-1]],float)); Q=np.concatenate(Q); s.add(Q,[(i,i+1) for i in range(len(Q)-1)],power,size,np.linspace(*order,len(Q))); tint(s,n,list(cols)); s.g=np.r_[s.g,np.full(len(s.P)-n,group)]; return s
def frame_(x0,y0,x1,y1,z=.05): return [(x0,y0,z),(x0,y1,z),(x1,y1,z),(x1,y0,z)]
MIX=(RED,GOLD,GRN,GOLD,BLU,GOLD)
def build(k):
    L=Set(); o=dict(amb=.60,dusk=(.42,.62,1.),low=.30,inbox=None,sky=0.,skyc=(.10,.17,.36),snow=(-6,0,-4,6,4,6),n=2400,focus=5.,inside=1.,wave=30.,enemy=None,sky0=(0,-1),bend=0.,flat=1.,fall=1.1,ground=None,deep=-1.5,snowfloor=1.,zmin=0.,skygain=5.,cap=(660,742),grain=1.)
    if k=='k1':
        L.num('10',-.10,.04,1.45,.7,step=.062,power=.05,size=.024); o.update(enemy=(599,604),low=.25,inside=0.,deep=-40,ground=(((1.0,1.0,1.02),.028,.75,.13),((1.15,1.05,.45),.03,.5,.6),((.85,.97,1.62),.05,.30,.24)),flat=.8,snow=(-7,0,-9,7,4.2,5.),n=3200,amb=.50,dusk=(.46,.62,1.),skyc=(.30,.26,.44))
        L.line([(-7.,1.5,-3.4),(-3.6,1.45,-3.4),(-.2,1.45,-3.4),(3.2,1.45,-3.4),(6.8,1.5,-3.4)],step=.2,sag=.35,power=.05,size=.022)
    if k=='k2':
        L.num('9',7.7,.12,2.1,.06,step=.050,power=.065,size=.022); o.update(enemy=(990,529),zmin=2.1,sky=1.,inside=0.,deep=-40,ground=(((1.0,1.0,1.02),.045,.8,.15),((1.15,1.05,.45),.03,.5,.6)),skyc=(.05,.10,.24),snow=(-10,0,-.2,12,5,6),n=4200,focus=6.,amb=.62,low=.3,wave=24.)
        L.line([(x,2.62,.02) for x in np.arange(-6,12.1,1.5)],step=.15,sag=.12,power=.028,size=.014)
        for i,x in enumerate(np.arange(-5,10.5,1.7)): L.line([(x,2.75,.05),(x+.4,2.35,3.6)],step=.16,sag=.42,power=.030,size=.015,cols=(GOLD,GOLD,RED,GOLD,GOLD,GRN),order=(i/9,i/9+.1))
    if k=='k3':
        b=1.25; L.num('8',4.05,b-.42,1.95); o.update(enemy=(923,567),inbox=(-.15,1.15,2.9,2.95),snow=(-6,0,.3,8,4.5,5.2),low=.28)
        for i,x in enumerate((0,1.80)): L.line([(x-.03,b-.02,.05),(x-.03,b+1.56,.05),(x+.96,b+1.56,.05),(x+.96,b-.02,.05)],step=.105,order=(i*.3,i*.3+.5))
        L.line([(x,b+2.02,.05) for x in np.arange(-4.2,7,1.3)],sag=.16)
    if k=='k4':
        L.num('7',0.,.05,2.2,0.,step=.062,power=.12,size=.026); o.update(holes=520,enemy=(1016,548),low=.35,inside=0.,deep=-6,grain=.45,ground=(((1.2,1.0,.55),.007,.6,.62),),snow=(-8,0,-10,6,5,6.),n=3600,focus=6.5,amb=.62,skyc=(.08,.13,.30),sky=.9)
        L.line([(-9.,3.3,-3.),(-4.6,2.9,-1.5),(-.2,2.7,-.2),(4.,3.5,.8)],step=.22,sag=.45,power=.05,size=.024,cols=MIX)
    if k=='k5':
        L.num('6',1.32,.78,1.5,power=.011); o.update(enemy=(904,529),low=.30,inside=0.,snow=(-9,0,-12,4,5,3.3),n=3600,focus=5.,amb=.62,skyc=(.10,.12,.34),sky=.8,flat=3.)
        L.line([(-6.4,2.55,.05),(-4.2,2.55,.05),(-2.,2.55,.05),(.2,2.55,.05),(2.02,2.55,.05)],step=.13,sag=.2,power=.008)
    if k in ('k6','k7'):
        L.num('5' if k=='k6' else '4',1.78,.62,1.95,.05,power=.034); o.update(enemy=(967,518) if k=='k6' else (979,529),door=(.46,1.05,0.),inbox=(-.2,.0,1.1,2.4),low=-9.,snow=(-1.,0,.1,6.5,3.4,6.),n=1700,focus=5.,amb=.62,inside=.6)
        L.line([(-.06,.02,.05),(-.06,2.34,.05),(.98,2.34,.05),(.98,.02,.05)],step=.105,power=.009)
        L.line([(-.85,3.0,.06),(.5,3.0,.06),(1.85,3.0,.06),(3.2,3.0,.06),(4.55,3.0,.06),(5.9,3.0,.06)],step=.13,sag=.17,power=.011,cols=(GOLD,) if k=='k6' else MIX)
    if k=='k8':
        L.num('3',7.0,1.0,1.55,power=.013,col=ICY)
        for i,x in enumerate((-.1,3.97,7.62)): L.line([(x,.90,.05),(x,2.72,.05),(x+2.42,2.72,.05),(x+2.42,.90,.05),(x,.90,.05)],step=.115,power=.005,cols=(ICY,ICY,BLU),order=(.1+.2*i,.6+.2*i))
        o.update(enemy=(811,604),low=.30,snow=(-3,0,.2,14,4.2,5.5),n=3000,amb=.62,inbox=(-2.5,.9,13,2.7),inside=.3,ground=(((1.0,1.0,1.0),.035,.95,.22),))
    if k=='k9':
        L.num('2',-1.15,1.42,1.02,power=.017,size=.016); o.update(enemy=(979,548),low=-9.,snowfloor=0.,snow=(-4,.4,-3,1.5,3.1,3.2),n=1500,focus=3.,amb=.64)
        L.line([(-4,2.86,.05),(-3,2.86,.05),(-2,2.86,.05),(-1,2.86,.05),(-.02,2.86,.05)],step=.10,sag=.10,power=.007,size=.010)
    if k=='k10':
        L.num('1',1.98,.10,1.26,power=.095,size=.021); o.update(enemy=(1016,492),cap=(738,880),low=-9.,snowfloor=0.,snow=(-3,0,-.5,6,3.4,5.),n=1500,focus=4.,amb=.50,dusk=(.42,.60,1.))
    return L,o
KEEP=((735,820,882,1002),)                                    # the small map stays as it is
BOX=((130,436,790,700),(560,652,1370,744))                     # lines of the feed, caption of the kill
def soft(boxes,r=5):
    m=np.zeros((H,W),np.float32)
    for x0,y0,x1,y1 in boxes: m[y0:y1,x0:x1]=1
    return cv2.GaussianBlur(m,(0,0),r)
def boxes(k): return soft((BOX[0],(560,715,1370,890)) if k=='k10' else BOX)[...,None]
MMAP=soft(KEEP,1.2)[...,None]
_e=np.clip(np.hypot((np.arange(W)[None]-960)/960,(np.arange(H)[:,None]-540)/620)-.62,0,.45)/.45
def calm(f):
    b=np.maximum(f[...,2]-1.15*np.maximum(f[...,0],f[...,1]),0)*_e*.85; f=f.copy(); f[...,2]-=b; f+=(b*.18)[...,None]; return f
JUMP=(738,1891,1893,2195,2548)                            # the game jumps to another view here: no in-between pictures
def still(q):
    a=int(np.floor(q+1e-6)); return 4072. if 4072<q<4080 else float(round(q)) if a in JUMP else q     # after 4072 the recorder lost a turn of the camera
RING={1875:(447,1473),1876:(446,1482),1877:(445,1478),1878:(433,1461),1879:(417,1433),1880:(391,1419),1881:(380,1423),1882:(396,1433),1883:(423,1446),1884:(448,1460),1885:(454,1482),1886:(451,1494),1887:(450,1490),1888:(451,1480),1889:(452,1469),1890:(440,1468),1891:(433,1470)}
LENS=json.load(open(T+'lens5.json')) if os.path.exists(T+'lens5.json') else {}      # kill 5: the edge of the picture in the scope (lensfit.py)
SCOPE=1893.5                                               # kill 5: up to here the picture is the one in the scope, no wall
class Kill:
    def __init__(s,k): s.k=k; s.L,s.o=build(k); z=np.load(f'{T}pose/{k}.npz'); s.pk,s.pR,s.pt=z['k'],z['R'],z['t']; s.pc=np.array([-R.T@t for R,t in zip(s.pR,s.pt)]); s.nil=Lights(); s.nil.P=np.array([[0.,-60.,0.]]); s.nil.c=np.float32([[1,1,1]]); s.nil.I=np.zeros(1,np.float32); s.nil.r=np.float32([.01]); s.nil.E=[]; s.sn=Snow(s.o['snow'],s.o['n'],int(k[1:])+2,s.o['fall']); s.ks,s.F0=KILL[k]; s.c={}; rf=s.pose(PL[k]['ref'] if PL[k]['ref']<=s.pk[-1] else s.pk[0])[0][2]; s.sky0=(rf[0],rf[2]); s.n=next(n for n in SC if SC[n][0]<=s.F0<SC[n][1]); s.en=None; s.box=boxes(k)
    def pose(s,q):
        i=np.clip(np.searchsorted(s.pk,q,'right')-1,0,len(s.pk)-2); u=float(np.clip(q-s.pk[i],0,1)); a,b=cv2.Rodrigues(s.pR[i])[0],cv2.Rodrigues(s.pR[i+1])[0]
        if np.linalg.norm(a-b)>3: b=b*(1-2*np.pi/np.linalg.norm(b))
        R=cv2.Rodrigues(a*(1-u)+b*u)[0]; c=s.pc[i]*(1-u)+s.pc[i+1]*u; return R,-R@c
    def png(s,k):
        if k not in s.c:
            if len(s.c)>5: s.c.pop(next(iter(s.c)))
            s.c[k]=cv2.imread(f'{T}clean/{k:05d}.png')[...,::-1]
        return s.c[k]
    def pic(s,q):
        """the picture without buttons at source position q"""
        a=int(np.floor(q+1e-6)); u=q-a; n=int(round(q))
        if u<.04 or u>.96: return s.png(n)
        p=f'{T}mid/{s.k}_{int(round(q*100)):06d}.png'; g=cv2.imread(p)
        g=g[...,::-1] if g is not None else cv2.addWeighted(s.png(a),1-u,s.png(a+1),u,0); return (g*(1-s.box)+s.png(n)*s.box)
    def disp(s,q):
        a=int(np.floor(q+1e-6)); a=next(i for i in range(a,a-4,-1) if os.path.exists(f'{T}deep/{i:05d}.npy')); u=min(q-a,1.); d=np.load(f'{T}deep/{a:05d}.npy').astype(np.float32); return d if u<.04 or not os.path.exists(f'{T}deep/{a+1:05d}.npy') else d*(1-u)+np.load(f'{T}deep/{a+1:05d}.npy').astype(np.float32)*u
    def open5(s,q,d,f):
        """kill 5: under the place of the top bar the depth is wrong; beside the wall there is only sky and far trees"""
        R,t=s.pose(q); a=proj(np.array([(2.09,2.2,0),(2.09,3.4,0)]),R,t,1.)[0]; y=np.arange(540)*2.; e=a[0,0]+(y-a[0,1])*(a[1,0]-a[0,0])/(a[1,1]-a[0,1]); g=cv2.resize(f,(960,540),interpolation=cv2.INTER_AREA); right=(np.arange(960)[None]*2.>e[:,None]+4)*(1-smooth(y,250,340))[:,None]; m0=float(d.max()); lit=smooth(cv2.GaussianBlur(g.min(-1),(0,0),1.),100,128); far=np.minimum(d,.05*m0)*(1-lit); return (d*(1-right)+far*right).astype(np.float32)
    def ring(s,q):
        """kill 5: the tube of the scope; neither snow nor light on it"""
        a=int(np.floor(q+1e-6)); u=q-a; A=[RING[min(max(k,1875),1891)] for k in (a,a+1)]; l,r=[A[0][i]*(1-u)+A[1][i]*u for i in (0,1)]; c=(l+r)/2; w=(r-l)/2+30; x,y=np.arange(960)[None]*2.,np.arange(540)[:,None]*2.; e=np.hypot((x-c)/w,(y-542)/(w*1.222)); B=[LENS[str(min(max(k,1875),1891))] for k in (a,a+1)]; X,Y,W=[B[0][i]*(1-u)+B[1][i]*u for i in range(3)]; i=np.hypot((x-X)/W,(y-Y)/(W*1.13)); return ((1-smooth(e,.985,1.012))*np.maximum(smooth(e,.60,.70),smooth(i,.94,1.12))).astype(np.float32)      # the shadow round the picture in the scope stays too
    def tidy(s,f,q):
        """kill 1 stands on a plain roof: the grey strip of an old message and two small buttons go"""
        if not hasattr(s,'bd'): z=np.load(T+'band1.npz'); s.bd=1-(1-z['m'])[None]*z['r'][:,None]
        f=f.copy(); f[560:680]=np.clip(f[560:680]/np.maximum(s.bd,.3)[...,None],0,255); g=s.guard(q); a=np.zeros((130,70),np.float32); a[10:-10,8:-8]=1; a=cv2.GaussianBlur(a,(0,0),3)
        if g is not None: a=a*(1-np.clip(cv2.dilate(cv2.resize(g[459:524,307:342],(70,130)),np.ones((5,5))),0,1))
        a=a[...,None]; f[918:1048,614:684]=f[918:1048,614:684]*(1-a)+f[918:1048,326:396]*a; return f
    def white5(s,w,q,f):
        """kill 5, open view: the snow goes on to the horizon. Far away the depth is too rough for that, so the ground is what lies under the horizon and is no dark thing standing on it"""
        rw,c=w.rw,w.cam; zz=np.where(rw[...,1]<-1e-4,-c[1]/np.minimum(rw[...,1],-1e-4),1e6); px=-rw[...,1]*FY; g=cv2.GaussianBlur(cv2.resize(f.clip(0,255),(w_,h_),interpolation=cv2.INTER_AREA),(0,0),.8); l=g@LUM; m=(l.clip(0,255)).astype(np.uint8)
        ref=np.maximum(cv2.medianBlur(m,75).astype(np.float32),cv2.medianBlur(m,25).astype(np.float32)); thing=1-smooth(l/(ref+4),.60,.78); thing=np.maximum(thing,smooth(g[...,1]-g[...,0],3,12)*(1-smooth(l,95,118))); thing=cv2.GaussianBlur(cv2.dilate(thing.astype(np.float32),np.ones((3,3))),(0,0),.8)
        lawn=smooth((g[...,0]+g[...,1])/2/(g[...,2]+6),1.22,1.45)*smooth(l,70,100); k=np.maximum(smooth(px,2,7),smooth(px,-16,-9)*lawn)*(1-thing)
        e,_=proj(s.enemy(q)[None],w.R,w.t,w.z); x,y=(u_-e[0,0])/20,(v_-e[0,1])/34; warm=smooth((g[...,0]+g[...,1])/2/(g[...,2]+6),1.10,1.24)*(1-smooth(g[...,0]/(g[...,1]+6),1.18,1.34)); k=k*(1-(1-smooth(np.hypot(x,y),.8,1.25))*(1-warm)); Zw=np.where(np.abs(rw[...,2])>1e-5,-c[2]/np.where(np.abs(rw[...,2])>1e-5,rw[...,2],1),-1); Q=c[0]+rw[...,0]*Zw; wall=((Zw>0)&(Q<2.02+.12)).astype(np.float32)*(1-np.maximum(warm*(smooth(Q,1.78,1.86) if q<1897 else smooth(Q,1.99,2.03)),smooth(Q,2.06,2.12))); k=k*(1-cv2.GaussianBlur(wall,(0,0),.8))*(1-s.own(q)); n=smooth(np.where(px>0,zz,300),4.5,8.)
        k=(w.floor*(1-n)+k*n).astype(np.float32); w.floor=k; w.wall=w.wall*(1-k*n); z=np.minimum(np.where(px>1,zz,300),58); w.Z=(w.Z*(1-k*n)+z*k*n).astype(np.float32); w.P=rw*w.Z[...,None]+c; w.P[...,1]=w.P[...,1]*(1-k*n)+0.; N=w.N*(1-k)[...,None]+np.float32([0,1,0])*k[...,None]; N=np.where((n>.5)[...,None]&(k<.3)[...,None],np.float32([0,.2,.98]),N); w.N=(N/(np.linalg.norm(N,axis=-1,keepdims=True)+1e-6)).astype(np.float32); w.Zf=None; return w
    def white8(s,w,q,f):
        """kill 8: the pavement before the house by its measured plane; beyond the corner of the house only what is no dark or yellow thing"""
        rw,c=w.rw,w.cam; zz=np.where(rw[...,1]<-1e-4,-c[1]/np.minimum(rw[...,1],-1e-4),1e6); X=c[0]+rw[...,0]*zz; Z=c[2]+rw[...,2]*zz; g=cv2.GaussianBlur(cv2.resize(f.clip(0,255),(w_,h_),interpolation=cv2.INTER_AREA),(0,0),1.); l=g@LUM; no=np.maximum(1-smooth(l,42,70),smooth(g[...,0]/(g[...,2]+6),1.3,1.6)); no=cv2.morphologyEx(no.astype(np.float32),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(27,27))); Zw=np.where(np.abs(rw[...,2])>1e-5,-c[2]/np.where(np.abs(rw[...,2])>1e-5,rw[...,2],1),-1); wall=((Zw>0)&(c[0]+rw[...,0]*Zw<11.36)&(c[1]+rw[...,1]*Zw>0)).astype(np.float32); ok=(1-no)*(1-cv2.GaussianBlur(wall,(0,0),.7)); side=smooth(X,11.2,11.4)
        k=(smooth(Z,.0,.05)*(1-side)+ok*side)*(1-smooth(zz,7.5,10.5)*side)*(zz<60)*(1-s.own(q)); n=np.maximum(1-side,1-smooth(zz,7.5,10.5))*(zz<60); k=(w.floor*(1-n)+cv2.GaussianBlur(k.astype(np.float32),(0,0),.8)*n).astype(np.float32); kn=k*n
        w.floor=k; w.wall=w.wall*(1-kn); w.Z=(w.Z*(1-kn)+np.minimum(zz,58)*kn).astype(np.float32); w.P=rw*w.Z[...,None]+c; N=w.N*(1-k)[...,None]+np.float32([0,1,0])*k[...,None]; w.N=(N/(np.linalg.norm(N,axis=-1,keepdims=True)+1e-6)).astype(np.float32); w.Zf=None; return w
    def world(s,q):
        p=PL[s.k]; f=np.asarray(s.pic(q),np.float32); f=calm(f) if s.k=='k5' else s.tidy(f,q) if s.k=='k1' else wall7(f,q) if s.k=='k7' and q<2531.5 else f; R,t=s.pose(q); w=World(f,s.disp(q) if s.k!='k5' else s.open5(q,s.disp(q),f),R,t,p['z'],p['wall'],p['floor'],flat=s.o['flat'],own=s.own(q),past=s.k=='k5',holes=p.get('holes') if s.k in ('k6','k7','k8') else None,deck=p.get('deck'),thru=s.k=='k8') if s.k!='k5' or q>SCOPE else World(f,s.disp(q),*p['pose'],p['z'],None,(-7,-40,9,3.4),flat=s.o['flat'],own=s.ring(q) if q<1891.5 else None); w=s.white5(w,q,f) if s.k=='k5' and q>SCOPE and s.en is not None else s.white8(w,q,f) if s.k=='k8' else w; w.inbox=s.o['inbox']; w.sky0=s.sky0; return w
    def enemy(s,q=0):
        if s.k=='k5':                                          # one place of the man for the scope, another one for the open view
            if s.en is None: s.two=[(np.median(w.P[y//2-4:y//2+5,x//2-4:x//2+5].reshape(-1,3),0),w.cam) for w,(x,y) in ((s.world(1878),(904,529)),(s.world(1899),(1110,490)))]
            s.en,c=s.two[int(q>SCOPE)]; s.D=float(np.linalg.norm(s.en-c)); return s.en
        if 'door' in s.o:                                      # the man is far behind a door: the evening comes out of the door and runs over the wall and the floor
            if s.en is None: R,t=s.pose(s.ks); s.en=np.array(s.o['door'],float); s.D=float(np.linalg.norm(s.en+R.T@t))
            return s.en
        if s.en is None: w=s.world(max(s.ks,int(s.pk[0]))); x,y=s.o['enemy']; s.en=np.median(w.P[y//2-4:y//2+5,x//2-4:x//2+5].reshape(-1,3),0); s.D=float(np.linalg.norm(s.en-w.cam))
        return s.en
    def guard(s,q):
        """the man himself, cut out beforehand (guard.py): no snow on him"""
        a=int(np.floor(q+1e-6)); u=q-a; g=[cv2.imread(f'{T}guardm/{k:05d}.png',0) for k in (a,a+1)]
        if g[0] is None: return None
        m=g[0].astype(np.float32)/255; m=m*(1-u)+g[1].astype(np.float32)/255*u if g[1] is not None else m; return cv2.GaussianBlur(smooth(m,.25,.75).astype(np.float32),(0,0),.9)
    def own(s,q):
        """the creator himself or the weapon at his eye (own.py): never under snow, bulbs behind him are hidden"""
        a=int(np.floor(q+1e-6)); u=q-a; g=[cv2.imread(f'{T}own/{k:05d}.png',0) for k in (a,a+1)]
        if g[0] is None: return None
        m=g[0].astype(np.float32)/255; m=m*(1-u)+g[1].astype(np.float32)/255*u if g[1] is not None else m; return cv2.GaussianBlur(smooth(m,.25,.75).astype(np.float32),(0,0),.9)
    def levels(s,t):
        """how far every bulb is on, t = film frames since the kill"""
        a=np.where(s.L.g==0,8+s.L.o*26,14+s.L.o*30) if s.k!='k5' else np.where(s.L.g==0,35+s.L.o*20,38+s.L.o*24); x=np.clip((t-a)/3.,0,1); return x*(1+.9*np.exp(-np.maximum(t-a-2,0)/5.))*(x>0)
    def reach(s,w,d):
        """distance the evening has to run to every pixel: the far country comes late, the sky last, from the skyline up"""
        D=s.D; d=np.where(d>D,D*(1+.6*(1-np.exp(-np.maximum(d-D,0)/(5*D)))),d); e=np.clip(w.rw[...,1]/np.linalg.norm(w.rw,axis=-1),0,.5)/.5; return (d*(1-w.sky)+D*(1.6+.95*e)*w.sky).astype(np.float32)
    def lin(s,q,F):
        t=F-s.F0; o=s.o; en=s.enemy(q); w=s.world(q); d=s.reach(w,np.linalg.norm(w.P-en,axis=-1)); r=s.D*1.9*(max(t,0)/o['wave'])**1.5; sh=.10*s.D+.25; we=1-smooth(d,r-sh,r); lv=s.levels(t)*s.out(F)
        we=we*s.fade(F); g,E=night(w,s.L if s.k!='k5' or q>SCOPE else s.nil,lv if s.k!='k5' or q>SCOPE else lv[:1]*0,we,amb=o['amb'],dusk=o['dusk'],snow=1.,low=o['low'],inside=o['inside'],sky=o['sky'],skyc=o['skyc'],ground=o['ground'],deep=o['deep'],floor=o['snowfloor'],zmin=o['zmin'],skygain=o['skygain'],grain=o['grain'],guard=s.guard(q),fill=o.get('holes',0))
        ed=np.exp(-((d-r+sh*.4)/(sh*.22))**2)*(1-.85*w.sky)*(1-smooth(t,o['wave']*.9,o['wave']*1.5))*(t>0); h=(1.1 if s.k=='k8' else 2.4)*np.exp(-max(t,0)/2.6)*(t>=0)
        if s.k=='k5' and q<1891.5: ed=ed*(1-s.ring(q))
        if ed.max()>.02: g=g+up2(ed.astype(np.float32))[...,None]*(w.f*2.2+.05)*np.float32([.62,.85,1.3])
        if h>.02: g=g*(1+h*(.35 if s.k not in ('k5','k6','k7','k9','k10') else .16))+w.f*up2((h*3.2*s.D**2*.05/(np.linalg.norm(w.P-en,axis=-1)**2+s.D**2*.02)).astype(np.float32))[...,None]*np.float32([1.2,.92,.66])
        g=g+snowfall(w,s.sn,s.clock(F),s.L if s.k!='k5' or q>SCOPE else s.nil,lv if s.k!='k5' or q>SCOPE else lv[:1]*0,o['amb'],lambda P:(np.linalg.norm(P-en,axis=1)<r)*float(s.fade(F)),focus=o['focus']); return g
    def clock(s,F): return (src(s.n,F)-s.ks)/60*1.0+4+(F-s.F0)/60*.22        # flakes fall with the game's time and never stand quite still
    def out(s,F): return 1. if s.k not in ('k6','k7','k9') else float(1-smooth(F,EVE[s.k][1]-24,EVE[s.k][1]-13))      # the bulbs go out
    def fade(s,F): return 1. if s.k not in ('k6','k7','k9') else float(1-smooth(F,EVE[s.k][1]-19,EVE[s.k][1]-3))    # and the day comes back
    def finish(s,g,F,q=None):
        q=src(s.n,F) if q is None else q; o=out(tone(bloom(g))); f0=orig(int(round(q))).astype(np.float32); f0=unblock(f0,round(q),True) if s.k=='k10' and q<4047.5 else f0; m=f0.max(-1); b=cv2.GaussianBlur(m,(0,0),13); a=smooth(m,118,175)*smooth(m-b,10,42)*s.box[...,0]*(1-straw(f0) if s.k=='k4' else 1.); pl=plate(a,s.k,q)[...,None]
        if s.k=='k7' and q<2531.5: a,pl=one7(f0,a,pl,q)
        on=np.clip(pl/.3,0,1); o=(o*(1-on)+cv2.GaussianBlur(o,(0,0),11)*on)*(1-pl); a=a[...,None]; o=o*(1-a)+np.maximum(f0,o)*a; return o*(1-MMAP)+f0*MMAP
    def frame(s,F):
        q=still(src(s.n,F)); v=speed(s.n,F)
        if v>1.25:                                             # a fast piece on a join: the shutter stays open over the real frames
            a,b=q-.3*v,q+.3*v; hi=span(s)[1]; b=min(b,hi-1.01); a=max(min(a,b-.5),span(s)[0]); L={}
            def lk(k):
                if k not in L: L[k]=s.lin(float(k),F)
                return L[k]
            return s.finish(smear(a,b,lk,lambda k:s.png(k)),F,q)
        o=s.finish(s.lin(q,F),F,q); e=EVE[s.k][1]; x=float(smooth(F,e-13,e-1)) if s.k in ('k6','k7','k9') else 0.; return o*(1-x)+orig(int(round(q)))*x if x>0 else o
CAP=dict(k1=(602,1318),k2=(520,1402),k3=(594,1326),k4=(583,1336),k5=(693,1228),k6=(603,1320),k7=(567,1361),k8=(620,1300),k9=(741,1185),k10=(655,1265))
ROWS=dict(k1=1,k2=1,k3=3,k4=2,k5=1,k6=3,k7=3,k8=3,k9=3,k10=3)
REFS=dict(k1=(404,),k2=(736,),k3=(1240,),k4=(1567,),k5=(1935,),k6=(2208,),k7=(2500,2560),k8=(3480,),k9=(3755,),k10=(4062,))
_l={}
def letters(r,k):
    """mask of the bright letters on the source frame r"""
    if (r,k) not in _l: f0=orig(r).astype(np.float32); m=f0.max(-1); b=cv2.GaussianBlur(m,(0,0),13); _l[r,k]=smooth(m,118,175)*smooth(m-b,10,42)*boxes(k)[...,0]*(1-straw(f0) if k=='k4' else 1.)
    return _l[r,k]
def straw(f): h=np.maximum(f[...,0],f[...,1])+1e-3; return cv2.GaussianBlur((smooth(1-f[...,2]/h,.06,.13)*(1-smooth(np.abs(f[...,0]-f[...,1])/h,.12,.22))*(1-smooth(h,200,216))).astype(np.float32),(0,0),.6)      # dry grass and stones are no letters
_7={}
def seven():
    """kill 7: another player's line lies over the creator's one for a second. His own line stands alone a little later at the same place"""
    if not _7:
        R=[orig(r)[650:760].astype(np.float32) for r in range(2533,2547,2)]; M=np.median(np.stack([smooth(f.max(-1),118,175)*smooth(f.max(-1)-cv2.GaussianBlur(f.max(-1),(0,0),13),10,42) for f in R]),0).astype(np.float32); M[:,:715]=0; M[:,1205:]=0; _7['a']=M; _7['c']=np.median(np.stack(R),0).astype(np.float32)
    return _7
def one7(f0,a,pl,q):
    """the other line goes with the shot, the creator's own comes up alone on its strip"""
    z=seven(); go=1-float(smooth(q,2466,2468.4)); up=float(smooth(q,2467.,2470.5)); A=a.copy(); A[655:750,540:1390]*=go; Y=slice(650,760); A[Y]=np.maximum(A[Y],z['a']*up); f0[Y]=f0[Y]*(1-z['a'][...,None]*up)+z['c']*z['a'][...,None]*up
    m=np.zeros((H,W),np.float32); m[660:742,695:1223]=.64; m[660:742,567:1361]=np.maximum(m[660:742,567:1361],.64*go); m=cv2.GaussianBlur(m,(0,0),1.6)[...,None]; p=pl.copy(); p[640:760]=m[640:760]; return A,p
def shown(a,k,q):
    """how clearly the caption stands in the picture, 0..1"""
    y0,y1=(738,880) if k=='k10' else (660,742); x0,x1=CAP[k]; z=0.
    if k=='k7' and q>2551: x0,x1=(695,1223)
    for r in REFS[k]:
        L=letters(r,k)[y0+6:y1-6,x0:x1]; n=a[y0+6:y1-6,x0:x1]; i=L>.6; j=cv2.dilate(L.astype(np.float32),np.ones((9,9)))<.1; z=max(z,float(smooth(n[i].mean()-n[j].mean(),.22,.62))) if i.sum()>50 else z
    return z
_s={}
def steady(k,q):
    """the game lets its caption blink while it comes up; the strip behind it comes once, softly, and stays"""
    if k not in _s:
        p=f'{T}cap_{k}.npz'
        if not os.path.exists(p):
            n=next(n for n in SC if SC[n][0]<=KILL[k][1]<SC[n][1]); a,b=int(src(n,EVE[k][0])),int(np.ceil(src(n,EVE[k][1]-1)))+1; z=np.array([shown(letters(r,k),k,r) for r in range(a,b+1)]); w=np.array([z[max(i-4,0):i+5].max() for i in range(len(z))]); w=np.array([w[max(i-4,0):i+5].min() for i in range(len(w))]); w=np.maximum(w,np.array([z[max(i-1,0):i+3].max() for i in range(len(z))])); w=np.convolve(np.pad(w,2,'edge'),np.ones(5)/5,'valid'); np.savez(p+'.tmp.npz',a=a,z=z,w=w); os.replace(p+'.tmp.npz',p)
        d=np.load(p); _s[k]=(int(d['a']),d['w'])
    a,w=_s[k]; return float(np.interp(q-a,np.arange(len(w)),w))
def plate(a,k,q):
    """dark strips behind the letters: the caption and the lines of the feed. a = mask of letters, k kill, q source position"""
    m=np.zeros((H,W),np.float32); y0,y1=(738,880) if k=='k10' else (660,742); x0,x1=CAP[k]
    if k=='k7' and q>2531: x0,x1=(695,1223)
    m[y0:y1,x0:x1]=.64*steady(k,q)
    for y in (475,555,635)[:ROWS[k]]:
        f=(a[y-13:y+14,140:790]>.35).sum(0)>=2; c=np.where(f)[0]
        if len(c)<60 or f[14:150].mean()<.35: continue
        c=np.split(c,np.where(np.diff(c)>62)[0]+1)[0]
        if c[-1]-c[0]<170: continue
        m[y-27:y+27,140:140+c[-1]+22]=np.maximum(m[y-27:y+27,140:140+c[-1]+22],.56)
    return cv2.GaussianBlur(m,(0,0),1.6)
def span(K): a,b=EVE[K.k]; q=[src(K.n,F) for F in (a,b-1)]; return int(np.floor(q[0])),int(np.ceil(q[1]))
from bar import wall7,unblock
_o={}; _g=[None,0]
def orig(k):
    """source frame k; one reader runs along with the scene instead of a new search for every frame"""
    k=int(k)
    if k not in _o:
        if _g[0] is None or not 0<=k-_g[1]<=30:
            if _g[0] is not None: _g[0].close()
            _g[:]=[frames('projects/ny27/src.mp4',1920,1080,k/60-.004,None,fps=60),k]
        while _g[1]<=k: f=next(_g[0]).copy(); _o[_g[1]]=f; _g[1]+=1
        for q in sorted(_o)[:-14] if len(_o)>14 else []:
            if q!=k: _o.pop(q)
    return _o[k]
def nocompass(f):
    f=np.array(f,np.float32) if f.dtype!=np.float32 else f.copy()
    for x0,y0,x1,y1 in ((620,0,1310,128),(1400,425,1450,485)):
        c=f[y0:y1,x0:x1]; m=cv2.medianBlur(c.clip(0,255).astype(np.uint8),31).astype(np.float32); m=cv2.GaussianBlur(m,(0,0),3); k=smooth(np.abs(c-m).max(-1),7,16); k=cv2.GaussianBlur(cv2.dilate(k.astype(np.float32),np.ones((5,5))),(0,0),1.2)[...,None]; e=np.zeros(c.shape[:2],np.float32); e[(12 if y0 else 0):-12,12:-12]=1; k=k*cv2.GaussianBlur(e,(0,0),5)[...,None]; f[y0:y1,x0:x1]=c*(1-k)+m*k
    return f
if __name__=='__main__':
    import time; O=[]; c,w=int(sys.argv[2]),int(sys.argv[3]); KK={}
    for a in sys.argv[4:]:
        k,t=a.split(':'); K=KK.setdefault(k,Kill(k)); z=time.time(); F=K.F0+int(t); q=src(K.n,F); g=K.frame(F); print(a,'%.1fs'%(time.time()-z),'mean',g.mean().round(1),'enemy',K.en.round(1),'dist %.1f'%K.D,flush=True); g=cv2.resize(g[...,::-1].clip(0,255).astype(np.uint8),(w,w*9//16),interpolation=cv2.INTER_AREA); cv2.putText(g,f'{a} s{q:.1f}',(8,w*9//16-8),0,.7,(0,255,255),2); O.append(g)
    while len(O)%c: O.append(O[0]*0)
    cv2.imwrite(sys.argv[1],np.vstack([np.hstack(O[i:i+c]) for i in range(0,len(O),c)]),[1,90])
