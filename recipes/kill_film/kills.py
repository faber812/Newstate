"""The kill effects that live in the recorded picture. Kill(name, W, H).frame(k) -> linear picture of film frame k (or None when there is nothing to do).
Clock: film frames after the hit."""
import sys,os,math,numpy as np,cv2; sys.path[:0]=['projects/film02','.']
from pulse import *; from pulse import fill,gb; from film import SC,KILL,src,times,scene; from follow import AT; from unhud import Unhud; from studio.video import frames
SRC='projects/drop01/src.mp4'; BASE='projects/film02/tmp/base'
SP=dict(
 c2=dict(near=2.5,far=300.,ks=(502,571),un=(430,470,506,520,545,565),mask=1,own=((148,452,640,508,518),(764,784,1178,880,541))),
 c4=dict(near=1.6,far=26.,ks=(1126,1227)),
 c5=dict(near=2.0,far=260.,ks=(1440,1503)),
 c6=dict(near=1.6,far=16.,ks=(1754,1797),un=(1700,1740,1757,1770,1790),red=.12,mask=1,lift=2.9,own=((148,452,556,508,1762),(733,668,1206,744,1767))),
 c7=dict(near=2.0,far=120.,ks=(2050,2079),un=(1900,1980,2050,2060,2070),red=.05),
 c9=dict(near=1.8,far=400.,ks=(2440,2473),un=(2300,2380,2445,2455,2468),red=.05,mask=1,ref=2466,sky=24,low=232,own=((716,668,1222,746,2451),)),
 c10=dict(near=1.6,far=400.,ks=(2620,2691),un=(2530,2580,2645,2660,2675,2686),sky=30,lum=72),
 c11=dict(near=1.2,far=600.,ks=(2868,2931),un=(2760,2830,2873,2890,2920),red=.062,sky=44,lum=122,own=((640,668,1284,746,2877),)),
 c12=dict(near=1.2,far=400.,ks=(3070,3131),un=(2965,3010,3050,3075,3100,3125),sky=44,lum=122),
 c13=dict(near=1.2,far=600.,ks=(3340,3431),un=(3200,3300,3345,3380,3420),red=.062,sky=44,lum=122,line=1,own=((148,452,582,508,3351),(670,668,1252,746,3353))))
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
        a=[int(q[:5]) for q in sorted(os.listdir(f'projects/film02/tmp/mask/{s.n}'))]; f=lambda j:cv2.imread(f'projects/film02/tmp/mask/{s.n}/{j:05d}.png',0).astype(np.float32)/255; fade=float(np.clip((a[-1]+4-x)/4,0,1)); lo=max([q for q in a if q<=x+.01],default=a[0]); hi=min([q for q in a if q>=x-.01],default=a[-1]); u=0 if lo==hi else (x-lo)/(hi-lo); m=f(lo)*(1-u)+(f(hi)*u if u else 0); m=cv2.GaussianBlur(m,(0,0),1.); return np.clip(cv2.resize(m,(s.W,s.H),interpolation=cv2.INTER_LINEAR)*1.15,0,1)[...,None]*fade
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
    def fit(s,a): return a if a.shape[1]==s.W else cv2.resize(a,(s.W,s.H),interpolation=cv2.INTER_AREA)
    def sky(s,f):
        """grey or blue and joined to the top edge: the sky of the desert scenes (the depth takes its clouds for something near)"""
        c=cv2.resize(s.U(f).clip(0,255).astype(np.uint8),(480,270),interpolation=cv2.INTER_AREA).astype(np.int16); yy,xx=np.mgrid[0:270,0:480]; m=(c[...,0]-c[...,2]<s.p['sky'])&(yy<s.p.get('low',178))&(c.max(-1)>s.p.get('lum',0))&~((c.max(-1)<75)&(np.abs(xx-222)<48)&(yy>92)); m=cv2.medianBlur(m.astype(np.uint8),7); m=s.line(m) if s.p.get('line') else m; n,l=cv2.connectedComponents(m); top=set(np.unique(l[0:3]))-{0}; m=np.isin(l,list(top)).astype(np.uint8); n,l=cv2.connectedComponents(1-m); bot=set(np.unique(l[200:])); m=np.where(np.isin(l,list(bot)),m,1).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); return np.clip(cv2.GaussianBlur(cv2.resize(m.astype(np.float32),(960,540),interpolation=cv2.INTER_LINEAR),(0,0),2.)*1.6-.3,0,1)
    def line(s,m,x0=34,x1=178,y1=110):
        """behind the two cartridge buttons the skyline is read from below, single columns that stick to a button are smoothed away"""
        from scipy.ndimage import median_filter,uniform_filter1d
        q=m[:y1,x0:x1]>0; r=uniform_filter1d(q.astype(np.float32),5,axis=0,mode='nearest')>.99; y=np.where(r.any(0),y1-1-np.argmax(r[::-1],0)+3,0); y=median_filter(y,31,mode='nearest'); m=m.copy(); yy=np.arange(y1)[:,None]; m[:y1,x0:x1]=np.where(yy<y[None],1,m[:y1,x0:x1]*(yy<y[None])); return m
    def world(s,k,f,at=None):
        x=np.clip(spos(k),s.D.ks[0],s.D.ks[-1]); iz=s.D.iz(x)
        if 'sky' in s.p: m=s.sky(f); iz=iz.astype(np.float32)*(1-m)+m/900.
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
            g=s.fit(s.U(f)).astype(np.float32); B=clay(w,g,s.hm)*1.04; r=s.pick(k,w,g)*red; lum=B.mean(-1,keepdims=True); h=gb(r[...,0],26*s.W/1920)[...,None]; B=B*(1-.42*np.clip(h*1.3,0,1)*np.float32([0,1,.9])); B=B*(1-r)+r*(.22+1.0*lum)*RED; o=o*(1-m)+B*m
        o=s.bend(o,w,R1); 
        if R2>0: o=s.bend(o,w,R2)
        L=.35+.65*o.mean(-1,keepdims=True)
        for e,R,c,h in ((e1,R1,g1,1),(e2,R2,g2,.9)):
            if R<=0: continue
            a=float(st(0,.12,R)*(1-st(1.7,2.3,R)))*h; o=o*(1-.62*e*a)+c*e*L*a; o=o+tail(w,R)*VIO*.085*a
        o=bloom(o,.80,.45); a=s.own(k,f)*float(st(.6,1.3,R1)); return o*(1-a)+lin(s.fit(f).astype(np.float32))*a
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
    if n=='c11': return K.white(k,v(i,-.5,24),v(i,36,22),g2=VIO)
    if n=='c12': return shock(K,k,v(i,-.5,18))
    if n=='c13': return K.white(k,v(i,-.5,24),0.)
if __name__=='__main__':
    import time; n,d=sys.argv[1],sys.argv[2]; sc=float(sys.argv[3]); os.makedirs(d,exist_ok=True); K=Kill(n,int(1920*sc),int(1080*sc))
    for a in sys.argv[4:]:
        q=[int(x) for x in a.split(':')]
        for k in range(*q) if len(q)>1 else q:
            t=time.time(); o=fx(K,k); cv2.imwrite(f'{d}/{k:06d}.png',(srgb(o)+.5).clip(0,255).astype(np.uint8)[...,::-1],[16,1]); print(k,'%.2fs'%(time.time()-t),flush=True)
