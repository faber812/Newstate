"""The kill effects that live in the recorded picture. Kill(name, W, H).frame(k) -> linear picture of film frame k (or None when there is nothing to do).
Clock: film frames after the hit."""
import sys,os,math,numpy as np,cv2; sys.path[:0]=['projects/film02','.']
from pulse import *; from pulse import fill,gb; from film import SC,KILL,src,times,scene; from follow import AT; from unhud import Unhud; from studio.video import frames
SRC='projects/drop01/src.mp4'; BASE='projects/film02/tmp/base'
SP=dict(
 c2=dict(near=2.5,far=300.,ks=(502,571),un=(430,470,506,520,545,565),mask=1,own=((148,452,640,508,518),),off=((730,776,1190,900),(925,700,1130,800),(0,500,90,556))),
 c4=dict(near=1.6,far=26.,ks=(1126,1227)),
 c5=dict(near=2.0,far=260.,ks=(1440,1503)),
 c6=dict(near=1.6,far=16.,ks=(1754,1797),un=(1700,1740,1757,1770,1790),hb=.85,hold=1783.5,red=.12,mask=1,outline='c6b',lift=2.9,own=((148,452,556,508,1762),(733,668,1206,744,1767))),
 c7=dict(near=2.0,far=120.,ks=(2050,2079),un=(1900,1980,2050,2060,2070),red=.05),
 c9=dict(near=1.8,far=400.,ks=(2440,2473),un=(2300,2380,2445,2455,2468),red=.05,mask=1,ref=2466,sky=24,low=232,own=((716,668,1222,746,2451),),off=((136,440,640,512),(136,512,640,604),(926,664,1290,752),(545,210,820,290)),hill=((136,640,440),(940,1068,0),(1640,1876,700)),real=((770,300),(1640,300),(1600,800),(1390,800),(1330,640),(1060,565),(900,535),(800,535))),
 c10=dict(near=1.6,far=400.,ks=(2620,2691),un=(2530,2580,2645,2660,2675,2686),sky=30,lum=72),
 c11=dict(near=1.2,far=600.,ks=(2868,2931),un=(2760,2830,2873,2890,2920),red=.062,sky=44,lum=122,own=((640,668,1284,746,2877),)),
 c12=dict(near=1.2,far=400.,ks=(3070,3131),un=(2965,3010,3050,3075,3100,3125),sky=44,lum=122),
 c13=dict(near=1.2,far=600.,ks=(3340,3431),un=(3200,3300,3345,3380,3420),red=.062,sky=44,glass=62,lum=122,line=1,own=((148,452,582,508,3351),(670,668,1252,746,3353))))
def soft(f):
    """the recorder's blocks in the dark parts, before the dark is lifted"""
    y=cv2.GaussianBlur(f.astype(np.float32).mean(-1),(0,0),3); w=np.clip((74-y)/44,0,1)[...,None]; b=cv2.bilateralFilter(f,9,11,5); b=cv2.bilateralFilter(b,9,8,6); return (f*(1-w)+b.astype(np.float32)*w)
class Game:
    """the recorded picture of a film frame: whole source frames straight from the recording, the others from tmp/base"""
    def __init__(s): s.p=-1; s.it=None
    def raw(s,n):
        if s.it is None or not 0<=n-s.p<=40:
            if s.it is not None: s.it.close()
            s.it=frames(SRC,1920,1080,max(n/60-.004,0),None,fps=60); s.p=n-1
        while s.p<n: s.f=next(s.it); s.p+=1
        return s.f
    def at(s,k):
        q=src(k)
        if q[0]=='x':
            p=f'{BASE}/fix/{q[1]:05d}.png'                              # the recorder repeated a frame: drawn anew
            return cv2.imread(p)[...,::-1].copy() if os.path.exists(p) else s.raw(q[1]).copy()
        if q[0]=='m': a=s.raw(q[1]).astype(np.float32); return ((a+s.raw(q[2]))/2+.5).astype(np.uint8)
        p=f'{BASE}/{scene(k)}/{int(k):06d}.png' if k==int(k) else f'{BASE}/{scene(k)}/h/{int(k*2):06d}.png'; im=cv2.imread(p)
        if im is None: return s.raw(int(round(q[1]))).copy()
        return im[...,::-1].copy()
def spos(k):
    n=scene(k); f,o=times(n); j=int(k-f[0]); u=k-int(k); return float(o[j]*(1-u)+(o[j+1] if j+1<len(o) else 2*o[j]-o[j-1])*u)
class Kill:
    def __init__(s,n,W=1920,H=1080):
        s.n,s.W,s.H=n,W,H; p=SP[n]; s.p=p; s.g=Game(); a,b=p['ks']; s.D=Deep(range(a,b),near=p['near'],far=p['far'],cache=n); s.k0=KILL[n]
        if 'ref' in p: q=1/np.maximum(s.D.iz(p['ref']),1e-3); x,y=[int(v/2) for v in AT(n,p['ref'])]; p['dist']=float(np.percentile(q[y-6:y+7,x-6:x+7],35))
        if 'un' in p: s.U=Unhud([next(frames(SRC,1920,1080,k/60-.004,1,fps=60)).copy() for k in p['un']]); m=cv2.GaussianBlur((s.U.T<.985).astype(np.float32),(0,0),2); s.hm=s.fit(1-.88*m); h=cv2.resize((s.U.T<.975).astype(np.float32),(960,540),interpolation=cv2.INTER_AREA); h=cv2.morphologyEx((h>.3).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); s.hole=cv2.GaussianBlur(cv2.dilate(h,np.ones((5,5),np.uint8)).astype(np.float32),(0,0),1.2); s.hole[:,:]=np.where(s.keepout(),0,s.hole)
    def keepout(s):
        """the weapon's own place and the man in front are the world, not the interface"""
        yy,xx=np.mgrid[0:540,0:960]; return (np.abs(xx-480)<150)&(yy>200)&(yy<345)
    def hudT(s):
        if not hasattr(s,'_T'): z=np.load('projects/film02/tmp/hud.npz'); t=cv2.resize(z['T'].astype(np.float32),(s.W,s.H),interpolation=cv2.INTER_AREA); s._T=np.clip((t-.35)/.6,.12,1)[...,None]
        return s._T
    def mask(s,k):
        x=spos(k)
        if s.n=='c2' and x<517: from thrown import fly; return s.fit(np.clip(fly(x)[1],0,1))[...,None]
        if s.p.get('outline'): return s.outline(x)
        a=[int(q[:5]) for q in sorted(os.listdir(f'projects/film02/tmp/mask/{s.n}'))]; f=lambda j:cv2.imread(f'projects/film02/tmp/mask/{s.n}/{j:05d}.png',0).astype(np.float32)/255; fade=float(np.clip((a[-1]+4-x)/4,0,1)); lo=max([q for q in a if q<=x+.01],default=a[0]); hi=min([q for q in a if q>=x-.01],default=a[-1]); u=0 if lo==hi else (x-lo)/(hi-lo); m=f(lo)*(1-u)+(f(hi)*u if u else 0); m=cv2.GaussianBlur(m,(0,0),1.); return np.clip(cv2.resize(m,(s.W,s.H),interpolation=cv2.INTER_LINEAR)*1.15,0,1)[...,None]*fade
    def outline(s,x):
        """the enemy between two hand-cleaned key frames: both outlines moved to where he is now, then the mean of their distances to the edge, so there is always one clean man"""
        d=f"projects/film02/tmp/mask/{s.p['outline']}/"
        if not hasattr(s,'_ol'):
            s._ol={}
            for q in sorted(os.listdir(d)):
                m=(cv2.imread(d+q,0)>127).astype(np.uint8); e=cv2.distanceTransform(m,cv2.DIST_L2,5)-cv2.distanceTransform(1-m,cv2.DIST_L2,5); yy,xx=np.nonzero(m[:372]); s._ol[int(q[:5])]=(e.astype(np.float32),np.float32([np.median(xx),yy.min()]))
        a=sorted(s._ol); fade=float(np.clip((a[-1]+4-x)/4,0,1)); x=min(max(x,a[0]),a[-1]); lo=max(q for q in a if q<=x); hi=min(q for q in a if q>=x); u=0 if lo==hi else (x-lo)/(hi-lo); (A,p),(B,q)=s._ol[lo],s._ol[hi]; c=p*(1-u)+q*u; mv=lambda e,d:cv2.warpAffine(e,np.float32([[1,0,d[0]],[0,1,d[1]]]),(960,540),borderMode=cv2.BORDER_REPLICATE); e=mv(A,c-p)*(1-u)+mv(B,c-q)*u
        return cv2.resize(np.clip(e/1.6+.5,0,1),(s.W,s.H),interpolation=cv2.INTER_LINEAR)[...,None]*fade
    def pick(s,k,w,g):
        """the enemy alone: his outline where there is one, else what differs from the ground round the point of the hit"""
        if s.p.get('mask'): return s.mask(k)
        q=s.W/1920; d=np.abs(g-gb(g,30*q)).max(-1); d=cv2.GaussianBlur(cv2.dilate(st(12,34,d).astype(np.float32),np.ones((3,3),np.uint8)),(0,0),1.3*q); return (np.exp(-(w.u/s.p['red'])**6)*d)[...,None]
    def own(s,k,f):
        """how much of the recording's own picture stays: the plates of the kill in the feed and in the middle"""
        x=spos(k); a=np.zeros((1080,1920),np.float32)
        for x0,y0,x1,y1,t in s.p.get('own',()):
            q=float(np.clip((x-t)/3,0,1))
            if q>0: a[y0:y1,x0:x1]=q
        return s.fit(cv2.GaussianBlur(a,(0,0),1.6))[...,None]
    def still(s,k,f):
        """near its own joins the recording zooms and the interface slides: the plates of the kill are taken from the last steady frame"""
        while spos(k)>s.p.get('hold',1e9): k-=1; f=None
        return s.g.at(k) if f is None else f
    def plates(s):
        """where the interface is (960x540): all of it, and the parts nothing can be seen through"""
        if not hasattr(s,'_vm'):
            z=np.load('projects/film02/tmp/hud.npz'); a=(cv2.resize(z['fill'],(960,540),interpolation=cv2.INTER_NEAREST)>0).astype(np.uint8); t=cv2.resize(z['T'].astype(np.float32),(960,540),interpolation=cv2.INTER_AREA); b=((cv2.GaussianBlur(t,(0,0),4)<.60)&(a>0)).astype(np.uint8)
            for x0,y0,x1,y1 in ((684,700,934,1080),(924,836,1188,1080),(468,922,700,1080))+s.p.get('off',()): b[y0//2:y1//2,x0//2:x1//2]=1
            E=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n)); s._vm=cv2.dilate(a|b,E(9)).astype(np.float32); s._vs=cv2.dilate(b,E(7)).astype(np.float32); q=s.U.T; g=np.hypot(cv2.Sobel(cv2.GaussianBlur(q,(0,0),1.2),cv2.CV_32F,1,0),cv2.Sobel(cv2.GaussianBlur(q,(0,0),1.2),cv2.CV_32F,0,1)); e=cv2.GaussianBlur(cv2.dilate(st(.015,.07,g).astype(np.float32),E(7)),(0,0),2.); s.hm=s.fit(1-.92*np.clip(e+s.p.get('hb',.35)*cv2.GaussianBlur((q<.985).astype(np.float32),(0,0),2),0,1).astype(np.float32))
            up=lambda m:cv2.resize(m,(s.W,s.H),interpolation=cv2.INTER_LINEAR); s._va=up(cv2.GaussianBlur(s._vs,(0,0),2.5))[...,None]
        return s._vm
    def hill(s,B):
        """a hill whose lower half lies under the interface: the crest with the enemy stays the real one, below it the hill goes on as smooth snow. Its skyline is read from the sky, and carried on where a panel or the man hides it"""
        m=cv2.medianBlur((s._sky>.5).astype(np.uint8),5)>0; T=np.where(m.all(0),540,np.argmin(m,0)).astype(np.float32); X=np.arange(960,dtype=np.float32); lim=lambda v:float(np.clip(v,-.32,.32)); at=lambda x:float(np.median(T[max(x-3,0):x+4]))
        for x0,x1,y0 in s.p['hill']:
            x0//=2; x1//=2; b1=at(min(x1+10,955)); kb=lim((at(min(x1+34,956))-b1)/max(min(x1+34,956)-x1-10,8))
            while x0<x1-60 and T[x0+2]<y0/2-3: x0+=2                       # as long as the panel does not reach the skyline it is still the real one
            a=at(x0-8); ka=lim((a-at(x0-32))/24); L=x1-x0+18; t=np.clip((X-(x0-8))/L,0,1); y=a*(1+2*t)*(1-t)**2+L*ka*t*(1-t)**2+b1*t*t*(3-2*t)+L*kb*t*t*(t-1); T=np.where((X>=x0-8)&(X<=x1+10),y,T)
        T=cv2.GaussianBlur(np.pad(T,24,'edge')[None],(0,0),2.)[0,24:-24]; q=s.W/1920; y=np.interp((np.arange(s.W)+.5)/s.W*960,X+.5,T)*2; d=np.arange(s.H,dtype=np.float32)[:,None]/q-y[None].astype(np.float32)
        b=cv2.resize(B,(960,540),interpolation=cv2.INTER_AREA) if s.W!=960 else B; k=s._sky>.97; k[:60]=False; sky=np.median(b[k],0) if k.sum()>400 else np.float32([.9,.92,.98]); g=st(-60,640,d)[...,None]; o=np.float32([.975,.977,.995])*(1-g)+np.float32([.745,.745,.83])*g; o=o*(1-.40*np.exp(-((d-1.5)/2.2)**2))[...,None]; h=np.clip(.5-d*q,0,1)[...,None]; o=o*(1-h)+sky*h
        w=np.zeros((540,960),np.float32); cv2.fillPoly(w,[np.int32(s.p['real'])//2],1.); w=cv2.resize(cv2.GaussianBlur(w,(0,0),13.),(s.W,s.H),interpolation=cv2.INTER_LINEAR); dx=np.abs(np.arange(s.W)/q-1004)[None]; w=np.where(d<0,np.exp(-(dx/62)**4)*np.clip(-d/6,0,1)*st(-190,-90,d),w)[...,None].astype(np.float32)
        c=np.zeros((s.H,s.W),np.float32)                                    # the crosshair goes too
        for x0,y0,x1,y1 in ((858,534,896,552),(1026,534,1062,552),(952,440,968,486),(952,612,968,656),(938,520,982,562),(902,478,938,514)): c[int(y0*q):int(y1*q),int(x0*q):int(x1*q)]=1
        c=cv2.GaussianBlur(c,(0,0),2.2*q)[...,None]*st(4,12,d)[...,None]; B=B*(1-c)+cv2.GaussianBlur(cv2.medianBlur(B.astype(np.float32),5) if q<.6 else cv2.resize(cv2.medianBlur(cv2.resize(B,(960,540),interpolation=cv2.INTER_AREA).astype(np.float32),5),(s.W,s.H),interpolation=cv2.INTER_LINEAR),(0,0),9*q)*c
        n=np.random.default_rng(1).normal(0,.0035,(s.H,s.W,1)).astype(np.float32); return np.clip(o+n,0,1.1)*(1-w)+B*w
    def melt(s,B):
        """in the paper world there is no interface: under the solid panels the ground goes on, its light from around them, its grain from beside them"""
        s.plates()
        if 'hill' in s.p: return s.hill(B)
        b=cv2.resize(B,(960,540),interpolation=cv2.INTER_AREA) if s.W!=960 else B; h=s._vs; f=np.dstack([fill(b[...,i].astype(np.float32),h) for i in range(3)]); f=cv2.GaussianBlur(f,(0,0),2.5); f=f if s.W==960 else cv2.resize(f,(s.W,s.H),interpolation=cv2.INTER_LINEAR); q=s.W/1920; g=s.grain(B); y=np.arange(s.H,dtype=np.float32)[:,None,None]/q; return B*(1-s._va)+np.clip(f+g*(s.p.get('grain',.85)*st(640,690,y)),0,1.1).astype(np.float32)*s._va
    def grain(s,B):
        """the fine texture of the ground for places that have none, from the first of a few shifts whose source has no interface in it"""
        q=s.W/1920; g=B-gb(B,16*q)
        if not hasattr(s,'_gw'):
            c=1-cv2.dilate(s._vm,np.ones((9,9),np.uint8)); c[:300]=0; c[515:]=0
            for x0,y0,x1,y1,t in s.p.get('own',()): c[y0//2-4:y1//2+4,x0//2-4:x1//2+4]=0
            left=np.ones_like(c); s._gw=[]
            for dx,dy in ((250,0),(-210,0),(380,0),(140,-60),(-130,-60),(250,-85),(-250,-110),(330,-150),(-330,-150),(90,-190),(-90,-190),(170,95),(260,105),(60,120),(340,110),(120,150)):
                w=np.roll(c,(-dy,-dx),(0,1)); w=cv2.GaussianBlur(cv2.erode(w,np.ones((9,9),np.uint8)),(0,0),2.)*left; left=left-w; s._gw.append((dx,dy,w if s.W==960 else cv2.resize(w,(s.W,s.H),interpolation=cv2.INTER_LINEAR)))
        o=np.zeros_like(g)
        for dx,dy,w in s._gw: o+=np.roll(g,(-int(round(dy*2*q)),-int(round(dx*2*q))),(0,1))*w[...,None]
        return o
    def fit(s,a): return a if a.shape[1]==s.W else cv2.resize(a,(s.W,s.H),interpolation=cv2.INTER_AREA)
    def sky(s,f):
        """grey or blue and joined to the top edge: the sky of the desert scenes (the depth takes its clouds for something near)"""
        c=cv2.resize(s.U(f).clip(0,255).astype(np.uint8),(480,270),interpolation=cv2.INTER_AREA).astype(np.int16); yy,xx=np.mgrid[0:270,0:480]; m=(c[...,0]-c[...,2]<np.where((xx>=34)&(xx<178)&(yy<110),s.p.get('glass',s.p['sky']),s.p['sky']))&(yy<s.p.get('low',178))&(c.max(-1)>s.p.get('lum',0))&~((c.max(-1)<75)&(np.abs(xx-222)<48)&(yy>92)); m=cv2.medianBlur(m.astype(np.uint8),7); m=s.line(m) if s.p.get('line') else m; n,l=cv2.connectedComponents(m); top=set(np.unique(l[0:3]))-{0}; m=np.isin(l,list(top)).astype(np.uint8); n,l=cv2.connectedComponents(1-m); bot=set(np.unique(l[200:])); m=np.where(np.isin(l,list(bot)),m,1).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); return np.clip(cv2.GaussianBlur(cv2.resize(m.astype(np.float32),(960,540),interpolation=cv2.INTER_LINEAR),(0,0),2.)*1.6-.3,0,1)
    def line(s,m,x0=34,x1=178,y1=110):
        """behind the two cartridge buttons the skyline is read from below, single columns that stick to a button are smoothed away"""
        from scipy.ndimage import median_filter,uniform_filter1d
        q=m[:y1,x0:x1]>0; r=uniform_filter1d(q.astype(np.float32),5,axis=0,mode='nearest')>.99; y=np.where(r.any(0),y1-1-np.argmax(r[::-1],0)+3,0); y=median_filter(y,31,mode='nearest'); m=m.copy(); yy=np.arange(y1)[:,None]; m[:y1,x0:x1]=np.where(yy<y[None],1,m[:y1,x0:x1]*(yy<y[None])); return m
    def ground(s,iz,sky=None):
        """depth without the interface: a button is not a thing in the world. The ground is stretched over its place like a skin (the sky is no ground)"""
        m=s.plates(); E=np.ones((5,5),np.uint8); d=cv2.resize(iz.astype(np.float32),(240,135),interpolation=cv2.INTER_AREA); q=cv2.dilate((cv2.resize(m,(240,135),interpolation=cv2.INTER_AREA)>.04).astype(np.uint8),E); q=q if sky is None else q|(cv2.resize(sky,(240,135),interpolation=cv2.INTER_AREA)>.02).astype(np.uint8); o=fill(d,q.astype(np.float32)); q=q>0
        for _ in range(90): o=np.where(q,cv2.blur(o,(3,3)),d)
        a=cv2.GaussianBlur(cv2.dilate(m,np.ones((15,15),np.uint8)),(0,0),3.5); return iz*(1-a)+cv2.resize(o.astype(np.float32),(960,540),interpolation=cv2.INTER_CUBIC)*a
    def world(s,k,f,at=None):
        x=np.clip(spos(k),s.D.ks[0],s.D.ks[-1]); iz=s.D.iz(x); m=s.sky(f) if 'sky' in s.p else None
        if s.n in ('c2','c6','c9'): iz=s.ground(iz,m)
        s._sky=m
        if m is not None: iz=iz.astype(np.float32)*(1-m)+m/900.
        return World(iz,f,at or AT(s.n,x),s.p.get('dist'),s.W,s.H,flat=s.p.get('flat',2.6))
    def bend(s,o,w,R,px=9.):
        """the picture gives way at the front"""
        e=edge(w,R,.05)[...,0]; u=cv2.GaussianBlur(w.u,(0,0),6*s.W/1920); gx,gy=cv2.Sobel(u,cv2.CV_32F,1,0,ksize=3),cv2.Sobel(u,cv2.CV_32F,0,1,ksize=3); q=np.hypot(gx,gy)+1e-5; d=cv2.GaussianBlur(e*px*s.W/1920,(0,0),2*s.W/1920); yy,xx=np.mgrid[0:s.H,0:s.W].astype(np.float32); return cv2.remap(o,xx-gx/q*d,yy-gy/q*d,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    def white(s,k,R1,R2,f=None,red=1.,g1=GOLD,g2=GOLD):
        """R1: front that turns the world to paper, R2: front that brings the colours back"""
        f=s.g.at(k) if f is None else f
        if s.n=='c2' and R1>0 and spos(k)<517: from thrown import fly; p,q=fly(spos(k)); f=(f*(1-q[...,None])+p+.5).clip(0,255).astype(np.uint8)   # the game forgets to draw him
        o=lin(s.fit(soft(f) if 'lift' in s.p else f).astype(np.float32)); o=night(o,s.p['lift']) if 'lift' in s.p else o
        if R1<=0: return o
        w=s.world(k,f); full=lambda m,R:m+(1-m)*float(st(1.65,2.35,R)); m1=full(front(w,R1,sh=1),R1); m2=full(front(w,R2,sh=7),R2) if R2>0 else 0.; m=m1*(1-m2); e1=edge(w,R1,sh=1); e2=edge(w,R2,sh=7) if R2>0 else 0.*e1
        if m.max()>.004:
            g=s.fit(s.U(f)).astype(np.float32); B=s.melt(clay(w,g,s.hm)*1.04); r=s.pick(k,w,g)*red; lum=B.mean(-1,keepdims=True); h=gb(r[...,0],26*s.W/1920)[...,None]; B=B*(1-.42*np.clip(h*1.3,0,1)*np.float32([0,1,.9])); B=B*(1-r)+r*(.22+1.0*lum)*RED; o=o*(1-m)+B*m
        o=s.bend(o,w,R1); 
        if R2>0: o=s.bend(o,w,R2)
        L=.35+.65*o.mean(-1,keepdims=True)
        for e,R,c,h in ((e1,R1,g1,1),(e2,R2,g2,.9)):
            if R<=0: continue
            a=float(st(0,.12,R)*(1-st(1.7,2.3,R)))*h; o=o*(1-.62*e*a)+c*e*L*a; o=o+tail(w,R)*VIO*.085*a
        o=bloom(o,.80,.45); a=s.own(k,f)*float(st(.6,1.3,R1)); return o*(1-a)+lin(s.fit(s.still(k,f)).astype(np.float32))*a
def v(i,a,T,end=1.75):
    """radius of a front that starts at frame a and has reached the lens after about T frames"""
    x=(i-a)/T; return 0. if x<=0 else end*x**1.15
    # night scenes ------------------------------------------------------------------------------------------------
def light(K,k,waves,lift=2.7,lift2=4.2,hold=1.,f=None):
    """waves: (first frame, frames to the lens, colour, power, decay in frames). A front runs from the enemy, what it has passed stands in the light of the shot"""
    f=K.g.at(k) if f is None else f; x=lin(K.fit(soft(f)).astype(np.float32)); W=[q for q in waves if k>q[0]]
    if not W: return night(x,lift)
    w=K.world(k,f); lo,hi=night(x,lift),night(x,lift2); T=K.hudT(); alb=.05+.95*hi; o=lo; add=0; E=0
    for a,n,col,pw,dec in W:
        R=v(k,a,n); age=np.maximum((k-a)-n*(np.maximum(w.u,0)/1.75)**(1/1.15),0); m=front(w,R,sh=a%9)[...,0]; e=edge(w,R,sh=a%9); z=float(st(0,.10,R)*(1-st(1.8,2.6,R))); g=np.exp(-age/dec)*m; add=add+(alb*col)*(pw*g/(1+(w.u/.42)**2)*(.22+.78*w.nl))[...,None]; E=E+e*z*col*(.10+.5*hi.mean(-1,keepdims=True)); up=(m*(hold+(1-hold)*np.exp(-age/dec)))[...,None]; o=o+(hi-o)*up*.8
    o=o+(add+E)*T; R=v(k,W[-1][0],W[-1][1]); return bloom(K.bend(o,w,R),.75,.55)
def dawn(K,k,R,f=None,lift=3.0):
    """behind the front the night is over: a low sun behind the enemy, a morning sky"""
    f=K.g.at(k) if f is None else f; x=lin(K.fit(soft(f)).astype(np.float32)); a=night(x,lift)
    if R<=0: return a
    w=K.world(k,f); W,H=K.W,K.H; T=K.hudT(); g=x@np.float32([.2126,.7152,.0722]); c=cv2.GaussianBlur(x,(0,0),1.5*W/1920); teal=np.clip((c[...,1]-1.7*c[...,0])/(c[...,1]+.004)*3.2,0,1)*np.clip((c[...,1]-.022)/.020,0,1); yy,xx=np.mgrid[0:H,0:W].astype(np.float32); ex,ey=[v*W/1920 for v in AT(K.n,np.clip(spos(k),*K.D.ks[::len(K.D.ks)-1]))]; hor=ey-.02*H
    sky=teal*st(.02,-.05,(yy-hor)/H); sky=cv2.GaussianBlur(sky,(0,0),1.2*W/1920); h=np.clip((hor-yy)/(.62*H),0,1)[...,None]; top,low=np.float32([.20,.40,.86]),np.float32([1.12,.62,.34]); q=low*(1-h)**1.6+top*(1-(1-h)**1.6); d=np.hypot(xx-ex,(yy-hor)/1.15)/W; sun=np.exp(-(d/.055)**2)[...,None]*np.float32([1.6,1.25,.7])+np.exp(-d/.16)[...,None]*np.float32([.85,.48,.18]); cl=(g/(gb(g,50*W/1920)+1e-3))[...,None]; S=q*np.clip(.55+.45*cl,.6,1.5)+sun
    y=a@np.float32([.2126,.7152,.0722]); alb=(a*np.float32([1.45,1.0,.74]))/(gb(y,60*W/1920)[...,None]*1.7+.055); alb=alb*.55; day=np.clip(alb,0,1.2)*(np.float32([1.9,1.28,.70])*(.35+.95*w.nl)[...,None]*1.5+np.float32([.62,.66,.86])); haze=np.clip((w.z/w.ze-.9)/2.2,0,1)[...,None]*.55; day=day*(1-haze)+np.float32([.98,.66,.46])*haze
    b=day*(1-sky[...,None])+S*sky[...,None]; b=b+np.exp(-d/.22)[...,None]*np.float32([.30,.17,.06]); b=a*(1-T)+b*T; m=front(w,R,sh=3); m=m+(1-m)*float(st(1.65,2.35,R)); e=edge(w,R,sh=3)*float(st(0,.1,R)*(1-st(1.9,2.6,R))); o=a*(1-m)+b*m; o=o*(1-.5*e)+GOLD*e*(.35+.6*o.mean(-1,keepdims=True)); return bloom(K.bend(o,w,R),.80,.5)
def warning(f,sky):
    """the warning of the red zone (960x540): what is behind it is read from both sides of it, a tree in front of the sky stays. Gives the sky and how much of the sign itself is seen"""
    m=np.zeros((540,960),np.float32); m[88:130,371:587]=1; cv2.circle(m,(479,70),42,1,-1); g=cv2.resize(f,(960,540),interpolation=cv2.INTER_AREA).astype(np.float32); X=np.arange(960,dtype=np.float32)
    row=lambda x0,x1:np.median(sky[:,x0:x1],1); a,b=row(318,368),row(592,642); l=a[:,None]+(b-a)[:,None]*np.clip((X-368)/224,0,1)[None]; t=cv2.morphologyEx((g.max(-1)<66).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)).astype(np.float32); t[88:130]*=0; m1=cv2.GaussianBlur(m,(0,0),1.2); s=sky*(1-m1)+l*(1-cv2.GaussianBlur(t,(0,0),.8))*m1
    c=np.zeros_like(m); cv2.circle(c,(479,66),50,1,-1); red=np.clip((g[...,2]-np.maximum(g[...,1],g[...,0])-26)/70,0,1)*cv2.GaussianBlur(c,(0,0),5); p=np.zeros_like(m); p[89:129,372:586]=1; cv2.fillPoly(p,[np.int32([[479,50],[499,86],[459,86]])],1.); return s,np.maximum(cv2.GaussianBlur(p,(0,0),.8),red)
def dusk(K,k,R,f=None):
    """behind the front it is evening: a huge pale sun on the skyline behind the enemy, a rose sky, the last light over the sand"""
    f=K.g.at(k) if f is None else f; a=lin(K.fit(f).astype(np.float32))
    if R<=0: return a
    w=K.world(k,f); W,H=K.W,K.H; q=W/1920; T=K.hudT(); up=lambda x:x if x.shape[1]==W else cv2.resize(x,(W,H),interpolation=cv2.INTER_LINEAR); x=spos(k); sky=K._sky.copy(); sky,sign=warning(f,sky); ex,ey=AT(K.n,np.clip(x,K.D.ks[0],K.D.ks[-1])); yy,xx=np.mgrid[0:H,0:W].astype(np.float32); yy/=q; xx/=q; sky,sign=up(sky)[...,None],up(sign)[...,None]; y=a@np.float32([.2126,.7152,.0722]); n=int(46*q)|1; r=y/(gb(cv2.dilate(y,np.ones((n,n),np.uint8)),14*q)+1e-3); sky=sky*np.maximum(st(.20,.55,r)[...,None],sign)      # thin branches are no sky
    hx,hy=ex+6.,ey-118.; h=np.clip((hy+60-yy)/620.,0,1)[...,None]; top,mid,low=np.float32([.62,.36,.50]),np.float32([.90,.50,.44]),np.float32([1.05,.62,.30]); S=np.where(h<.45,low+(mid-low)*(h/.45),mid+(top-mid)*((h-.45)/.55)); d=np.hypot(xx-hx,(yy-hy)); r=178.; disc=np.clip((r-d)/1.6+.5,0,1)[...,None]; glow=np.exp(-np.maximum(d-r*.86,0)/150.)[...,None]*np.float32([.75,.44,.16])+np.exp(-np.maximum(d-r*.95,0)/34.)[...,None]*np.float32([.45,.32,.12]); S=S+glow; S=S*(1-disc)+np.float32([1.75,1.48,1.02])*disc
    y=a@np.float32([.2126,.7152,.0722]); b0=gb(y,70*q)[...,None]; t=a/(b0*.72+.055); t=(t*.74+.26*(t@np.float32([.2126,.7152,.0722]))[...,None])**1.12; near=np.exp(-np.abs(xx-hx)/(150.+np.maximum(yy-hy,0)*.55))[...,None]*st(-20,60,yy-hy)[...,None]; g=t*(np.float32([.41,.222,.188])*(.60+.58*w.nl[...,None])+np.float32([.62,.30,.10])*near*(.35+.9*w.nl[...,None])); far=np.clip((w.z/w.ze-.55)/1.9,0,1)[...,None]*.55; g=g*(1-far)+(np.float32([.92,.50,.30])+.35*near*np.float32([1.,.6,.25]))*far
    b=g*(1-sky)+S*sky; b=b+np.exp(-d/330.)[...,None]*np.float32([.20,.105,.035]); b=a*(1-T)*.9+b*T; b=b*(1-sign)+a*sign; m=front(w,R,sh=3); m=m+(1-m)*float(st(1.65,2.35,R)); e=edge(w,R,sh=3)*float(st(0,.1,R)*(1-st(1.9,2.6,R))); o=a*(1-m)+b*m; o=o*(1-.5*e)+GOLD*e*(.35+.6*o.mean(-1,keepdims=True)); o=bloom(K.bend(o,w,R),.92,.38); z=K.own(k,f)*float(st(.6,1.3,R)); return o*(1-z)+a*z
def shock(K,k,R,col=GOLD,f=None,flash=0.):
    """only the air and the light at the front, the world stays as it is"""
    f=K.g.at(k) if f is None else f; o=lin(K.fit(f).astype(np.float32))
    if R<=0: return o
    w=K.world(k,f); a=float(st(0,.12,R)*(1-st(1.7,2.4,R)))
    if a<=0: return o
    e=edge(w,R,.028)*a; t=tail(w,R,.16)*a; o=o*(1+.9*t*col/col.max()); o=o*(1-.4*e)+col*e*(.25+.75*o.mean(-1,keepdims=True)); return bloom(K.bend(o,w,R,16.),.82,.45)
def fx(K,k):
    """what happens at film frame k of a scene with a kill"""
    n,i=K.n,k-K.k0
    if n=='c2': return K.white(k,v(i,-.5,20),0.)
    if n=='c4': return light(K,k,[(1404,17,VIO*1.0,3.2,16.),(1440,17,MAG*.95,3.2,16.),(1476,20,GOLD*1.0,2.3,60.)])
    if n=='c5': return dawn(K,k,v(i,-.5,26))
    if n=='c6': return K.white(k,v(i,-.5,14),0.)
    if n=='c7': return shock(K,k,v(i,-.5,17),np.float32([1.9,.95,1.25]))
    if n=='c10': return shock(K,k,v(i,-.5,30))
    if n=='c9': return K.white(k,v(i,-.5,20),0.)
    if n=='c11': return shock(K,k,v(i,-.5,24)) if i<36 else shock(K,k,v(i,35.5,24),VIO*1.05)
    if n=='c12': return shock(K,k,v(i,-.5,18))
    if n=='c13': return dusk(K,k,v(i,-.5,30))
if __name__=='__main__':
    import time; n,d=sys.argv[1],sys.argv[2]; sc=float(sys.argv[3]); os.makedirs(d,exist_ok=True); K=Kill(n,int(1920*sc),int(1080*sc))
    for a in sys.argv[4:]:
        q=[int(x) for x in a.split(':')]
        for k in range(*q) if len(q)>1 else q:
            t=time.time(); o=fx(K,k); cv2.imwrite(f'{d}/{k:06d}.png',(srgb(o)+.5).clip(0,255).astype(np.uint8)[...,::-1],[16,1]); print(k,'%.2fs'%(time.time()-t),flush=True)
