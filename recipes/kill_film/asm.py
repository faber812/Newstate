"""Film frame k -> finished picture. python asm.py out_dir from to step [scale]  (PNG, to look at) | python asm.py seg N... (36-frame pieces tmp/seg/NNN.mp4)"""
import sys,os,time,math,json,numpy as np,cv2; sys.path[:0]=['projects/film02','.']
import film as FM
from film import SC,KILL,B,END,scene
from kills import Kill,Game,fx,lin,srgb,bloom,night,st,spos,front,edge,tail,GOLD,VIO,MAG
W0,H0=1920,1080; T='projects/film02/tmp/'; BACK=3845                              # from BACK on the fall runs backwards
WAVE={B(25):('c2','c3',GOLD,8),B(43):('c4','c5',VIO,8),B(61):('c6','c7',GOLD,8),B(81):('c9','c10',GOLD,9),B(93):('c11','c12',VIO,9),B(107):('c13',None,GOLD,10)}   # cut -> outgoing scene, incoming, colour of the edge, half length
WHIP={B(33):('c3','c4',1),B(75):('c8','c9',-1),B(99):('c12','c13',1)}; ZOOM={B(86):('c10','c11')}; SUN={B(52):('c5','c6')}
class Film:
    def __init__(s,W=W0,H=H0): s.W,s.H=W,H; s.K={}; s.G={}; s.I=None; s.C=None
    def fit(s,a): return a if a.shape[:2]==(s.H,s.W) else cv2.resize(a,(s.W,s.H),interpolation=cv2.INTER_AREA if a.shape[1]>s.W else cv2.INTER_CUBIC)
    def kill(s,n):
        if n not in s.K:
            if len(s.K)>1: s.K.pop(next(iter(s.K)))
            s.K[n]=Kill(n,s.W,s.H)
        return s.K[n]
    def png(s,p): return cv2.imread(p)[...,::-1]
    def pic(s,k,n):
        """linear picture of scene n at film frame k, effects of its own kill included"""
        if n in ('c4','c5','c6') or n not in ('c1','c3','c8') and k>=KILL[n]:
            o=fx(s.kill(n),k)
            if o is not None: return o
        if n not in s.G:
            if len(s.G)>2: s.G.pop(next(iter(s.G)))
            s.G[n]=Game()
        return lin(s.fit(s.G[n].at(k)).astype(np.float32))
    def intro(s,k):
        if s.I is None: from intro import Intro; s.I=Intro(s.W,s.H)
        return s.I.frame(k)
    def bend(s,o,w,R): return Kill.bend(s,o,w,R,12.)
    def wave(s,k,c):
        """the front of the outgoing scene's last kill brings the next place. Both run at half speed under it, so nothing is lost"""
        a,b,col,h=WAVE[c]; i=k-(c-h); ka=c-h+i/2; K=s.kill(a); o=s.pic(ka,a); n=s.pic(c+i/2,b) if b else lin(s.intro(198-2*(k-BACK)).astype(np.float32)); f=K.g.at(ka); w=K.world(ka,f); t=(i+.5)/(2*h); R=.02+2.3*t**1.55; m=front(w,R,sh=5); q=float(st(.86,1.,t)); m=m*(1-q)+q; e=edge(w,R,sh=5)*float(1-st(.80,.98,t)); g=tail(w,R,.16)*float(1-st(.7,1.,t)); n=n*(1+.7*g*col/col.max()); o=o*(1-m)+n*m; o=o*(1-.65*e)+col*e*(.35+.65*o.mean(-1,keepdims=True)); return bloom(s.bend(o,w,R),.80,.45)
    def slide(s,a,x,v,roll=0.):
        """picture moved by x widths with the blur of an open shutter; mirrored at the edges"""
        W,H=s.W,s.H; M=cv2.getRotationMatrix2D((W/2,H/2),roll,1+abs(roll)*.012); M[0,2]+=x*W; o=cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101); L=int(abs(v)*W)|1
        if L>2: o=cv2.blur(o,(L,1),borderType=cv2.BORDER_REFLECT_101); o=cv2.blur(o,(max(L//3,1)|1,1),borderType=cv2.BORDER_REFLECT_101)
        return o
    def whip(s,k,c):
        a,b,d=WHIP[c]; h0,h1=8,9; i=k-c; P=2.9
        if i<0: u=(i+.5+h0)/h0; x=-d*.80*u**P; v=.80*P*u**(P-1)/h0; return s.slide(s.pic(k,a),x,v*.75,d*2.2*u**P)
        u=1-(i+.5)/h1; x=d*.80*u**P; v=.80*P*u**(P-1)/h1; return s.slide(s.pic(k,b),x,v*.75,-d*2.2*u**P)
    def zoom(s,k,c):
        """the lens shoots forward through the last picture into the next place"""
        a,b=ZOOM[c]; h0,h1=9,11; i=k-c; W,H=s.W,s.H
        def one(p,z0,z1,cx,cy,n):
            o=0
            for j in range(n): z=math.exp(math.log(z0)+(math.log(z1)-math.log(z0))*(j+.5)/n); o=o+cv2.warpAffine(p,np.float32([[z,0,cx*(1-z)],[0,z,cy*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
            return o/n
        def pull(p,z0,z1,cx,cy):
            """an open shutter along the zoom: two passes of 7, the second one fills the steps of the first"""
            q=(z1/z0)**(1/7); return p if abs(z1/z0-1)<1e-3 and abs(z0-1)<1e-3 else one(one(p,z0,z1,cx,cy,7),1/math.sqrt(q),math.sqrt(q),cx,cy,7) if abs(math.log(z1/z0))>.02 else one(p,z0,z1,cx,cy,3)
        cx,cy=W*.5,H*.44
        if i<0: f=lambda q:math.exp(1.75*max(q+h0,0)**2.4/h0**2.4); return pull(s.pic(k,a),f(i),f(i+.8),cx,cy)
        f=lambda q:math.exp(.42*max(1-q/h1,0)**2.4); return pull(s.pic(k,b),f(i),f(i+.8),cx,cy)
    def sun(s,k,c):
        """the sun that rose at the kill floods the lens, the room comes out of the light"""
        a,b=SUN[c]; h0,h1=16,18; i=k-c; o=s.pic(k,a if i<0 else b); W,H=s.W,s.H; u=(i+1+h0)/h0 if i<0 else max(1-(i+.5)/h1,0); yy,xx=np.mgrid[0:H,0:W].astype(np.float32); from follow import AT; x,y=[q*W/1920 for q in AT('c5',np.clip(spos(min(k,c-1)),1440,1502))]; d=np.hypot(xx-x,(yy-y)/1.15)/W; r=.05+1.35*u**2.2; g=np.exp(-(d/r)**1.35)[...,None]*u**1.3; L=np.float32([1.35,1.02,.66])*g*1.25+np.float32([.35,.16,.05])*g**.45*u; return bloom(o*(1-np.clip(g*.75,0,1))+L,.85,.4)
    def flash(s,o,f,col=(1.25,.92,.55)): return o*(1-f)+np.float32(col)*f
    def dune(s,i):
        from intro import rd
        a=rd(T+f'dune/r/{i:04d}.exr'); o=s.fit(np.clip(a,0,8)); o=bloom(o,.95,.35); return o
    def at(s,k):
        if k<246: return s.intro(k)
        if k>=3920: return s.fit(s.png(T+f'out/u/{k:04d}.png')).astype(np.uint8)
        if k>=B(107)+10: return s.intro(198-2*(k-BACK))
        if 541<=k<685:
            i=k-541; p=T+f'c1/o/{i:06d}.png' if i>=26 else T+f'c1/f/{i:06d}.png'; return s.fit(s.png(p)).astype(np.uint8)
        if 1009<=k<1098:
            if s.C is None: from c3 import C3; s.C=C3(s.W,s.H)
            from looks import srgb as sg; return (sg(s.C.frame(k-1009))+.5).clip(0,255).astype(np.uint8)
        o=None
        for D,f,a,b in ((WAVE,s.wave,None,None),(WHIP,s.whip,8,9),(ZOOM,s.zoom,9,11),(SUN,s.sun,16,18)):
            for c,q in D.items():
                if c-(a or q[3])<=k<c+(b or q[3]): o=f(k,c)
        if 2557<=k<2629:
            i=k-2557; o=s.dune(max(i,1)) if i else s.pic(k,'c8'); f=.55 if i==0 else .75*math.exp(-(i-1)/2.6); o=s.flash(o,f); j=i-69
            if j>=0: o=s.flash(o,(.10,.28,.55)[min(j,2)],(1.35,1.12,.78))
        if o is None: o=s.pic(k,scene(k))
        if 2629<=k<2650: o=s.flash(o,.72*math.exp(-(k-2629)/4.2),(1.30,1.08,.76))
        if 1098<=k<1127:
            if s.C is None: from c3 import C3; s.C=C3(s.W,s.H)
            o=s.C.petals(o,k-1081)
        u=srgb(o); from bloomshot import over
        if 685<=k<705: return over(u,T+'wall/a',k-685)
        if 2445<=k<2505 and os.path.isdir(T+'wall/mag'): return over(u,T+'wall/mag',k-2485,40)
        if 3309<=k<3349 and os.path.isdir(T+'wall/drop'): return over(u,T+'wall/drop',k-3313,15)
        return (u+.5).clip(0,255).astype(np.uint8)
if __name__=='__main__':
    if sys.argv[1]=='seg':
        from studio.video import Writer; F=Film(); os.makedirs(T+'seg',exist_ok=True)
        for a in sys.argv[2:]:
            n=int(a); p=T+f'seg/{n:03d}'
            if os.path.exists(p+'.mp4') and not os.environ.get('FORCE'): continue
            t=time.time(); w=Writer(p+f'.{os.getpid()}.tmp.mp4',W0,H0,60)
            for k in range(n*36,min(n*36+36,END)): w(F.at(k))
            w.close(); os.replace(p+f'.{os.getpid()}.tmp.mp4',p+'.mp4'); print('seg',n,'%.1fs'%(time.time()-t),flush=True)
    else:
        d,a,b,sp=sys.argv[1],*map(int,sys.argv[2:5]); sc=float(sys.argv[5]) if len(sys.argv)>5 else 1.; os.makedirs(d,exist_ok=True); F=Film(int(W0*sc),int(H0*sc))
        for k in range(a,b,sp):
            if os.path.exists(f'{d}/{k:06d}.png') and os.environ.get('SKIP'): continue
            t=time.time(); f=F.at(k); cv2.imwrite(f'{d}/{k:06d}.png',f[...,::-1],[16,1]); print(k,'%.2fs'%(time.time()-t),flush=True)
