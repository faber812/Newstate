"""Film frame k -> finished picture. python asm.py out_dir from to step [scale]  (PNG, to look at) | python asm.py seg N... (36-frame pieces tmp/seg/NNN.mp4)"""
import sys,os,time,math,json,numpy as np,cv2; sys.path[:0]=['projects/film02','.']
import film as FM
from film import SC,KILL,B,END,scene
from kills import Kill,Game,fx,lin,srgb,bloom,night,st,spos,front,edge,tail,GOLD,VIO,MAG
W0,H0=1920,1080; T='projects/film02/tmp/'; ENDING=os.environ.get('ENDING','en'); BACK=3845                              # from BACK on the fall runs backwards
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
        """the bullet over the dunes; at the hit (72) a star at his head and rings in the air, at the end the sun floods the lens"""
        from intro import rd
        from dune2d import pixel,HEADP
        a=rd(T+f'dune3/r/{i:04d}.exr'); o=s.fit(np.clip(a,0,8)); j=i-72; W,H=s.W,s.H
        if j>=0:
            x,y=[v*W/1920 for v in pixel(min(i,73),HEADP)]; yy,xx=np.mgrid[0:H,0:W].astype(np.float32); dx,dy=(xx-x)*1920/W,(yy-y)*1920/W; r=np.sqrt(dx*dx+dy*dy)+1e-3; D=np.zeros_like(r); G=np.zeros_like(r)
            for b in (0,5):
                t=(j+.5-b)/16.
                if not 0<t<1: continue
                R=26+1150*t**.72; w=16+46*t; q=(r-R)/w; e=np.exp(-q*q); k=(1-t)**1.3; D+=k*8*e*q*1.6; G+=k*.22*(np.exp(-((q-.5)*1.6)**2)-.6*np.exp(-((q+.6)*1.6)**2))
            u=np.clip((pixel(min(i,87),HEADP-np.float64([0,0,1.45]))[1]*W/1920-6-yy)*1920/W/64,0,1); u=u*u*(3-2*u); D*=u; G*=.3+.7*u      # the wave is in the air: the ground does not bend
            if D.any(): k=W/1920; o=cv2.remap(o,(xx-dx/r*D*k).astype(np.float32),(yy-dy/r*D*k).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)*(1+G[...,None])
            f=math.exp(-j/2.1); g=(np.exp(-(r/(34+26*j))**1.2)+.8*np.exp(-np.abs(dy)/(3.2+j))*np.exp(-np.abs(dx)/(230+40*j)))[...,None]*f; o=o+g*np.float32([2.6,2.1,1.5])
        o=bloom(o,.95,.35); z=i-80
        if z>0:                                                      # the light of the sun grows over everything
            x,y=[v*W/1920 for v in pixel(i,None)]; yy,xx=np.mgrid[0:H,0:W].astype(np.float32); d=np.hypot(xx-x,(yy-y)/1.2273)/W; u=(z/8.)**1.6; o=o+np.exp(-(d/(.06+.62*u))**1.5)[...,None]*u*np.float32([1.9,1.5,.95])
        return o
    def label7(s,o,k):
        """kill 7: the line in the feed and the caption stay on top of the petals until those have filled the picture. The caption's letters come from capfix.py"""
        w=float(st(2429,2438,k)); q=float(1-st(2473,2483,k)); f=s.kill('c7').g.at(k).astype(np.float32); o=s.up(o)
        if not hasattr(s,'_c7'): z=np.load(T+'cap/c7.npz'); a=np.zeros((1080,1920),np.float32); a[int(z['y0']):int(z['y0'])+z['a'].shape[0],int(z['x0']):int(z['x0'])+z['a'].shape[1]]=z['a']; s._c7=a
        def lay(o,p,box,a):
            x0,y0,x1,y1=box; m=np.zeros((1080,1920),np.float32); m[y0:y1,x0:x1]=1; m=cv2.GaussianBlur(m,(0,0),.9)[...,None]*a; return o*(1-m)+p*m
        if w>0: P=cv2.GaussianBlur(f[640:770,690:1240],(0,0),9)*.34+np.float32([10,9,8]); p=f.copy(); p[640:770,690:1240]=P; A=s._c7[...,None]; p=p*(1-A)+np.float32([238,233,216])*A; o=lay(o,p,(720,668,1202,744),w*q)
        if k>=2445: o=lay(o,f,(140,446,520,512),q)
        return (s.fit(o)+.5).clip(0,255).astype(np.uint8)
    def lay(s,o,p,box,a):
        """the box of picture p on top of o"""
        x0,y0,x1,y1=box; m=np.zeros((1080,1920),np.float32); m[y0:y1,x0:x1]=1; m=cv2.GaussianBlur(m,(0,0),.9)[...,None]*a; return o*(1-m)+p*m
    def caption(s,o,k,n,a,b):
        """kills 1 and 2: the recorder smeared the caption over the minimap. The same words (caps12.py) on the dark plate of the game, on top of everything from a to b"""
        w=float(st(a,a+7,k)*(1-st(b,b+9,k)))
        if w<=0: return o
        o=s.up(o)
        if not hasattr(s,'_c12'): s._c12=np.load(T+'cap/c12.npz')
        def put(z,q,cy):
            h,wd=z.shape; M=np.float32([[q/4,0,960-wd*q/8],[0,q/4,cy-26.6*q]]); return cv2.warpAffine(cv2.GaussianBlur(z,(0,0),1.6),M,(1920,1080),flags=cv2.INTER_AREA)[...,None]
        A=put(s._c12[n],.92,858); R=put(s._c12['red'],.92,815); hw=int(s._c12[n].shape[1]*.92/8+24); box=(960-hw,795,960+hw,881); p=o.copy(); r=(slice(box[1]-20,box[3]+20),slice(box[0]-20,box[2]+20)); p[r]=cv2.GaussianBlur(o[r],(0,0),9)*.30+np.float32([11,10,9]); p=p*(1-R)+np.float32([238,74,66])*R; p=p*(1-A)+np.float32([240,235,220])*A; return s.lay(o,p,box,w)
    def label11(s,o,k):
        """kill 11: the line in the feed and the caption stay on top of the petals"""
        q=float(st(3311,3318,k)*(1-st(3345,3354,k))); f=s.G['c11'].at(min(k,3343)).astype(np.float32) if 'c11' in s.G else s.kill('c11').g.at(min(k,3343)).astype(np.float32); o=s.lay(s.up(o),f,(640,668,1284,746),q); return s.lay(o,f,(148,446,664,508),q*float(st(3316,3320,k)))
    def up(s,o): return o.astype(np.float32) if o.shape[1]==1920 else cv2.resize(o.astype(np.float32),(1920,1080),interpolation=cv2.INTER_CUBIC)
    def at(s,k):
        if k<246: return s.intro(k)
        if k>=3920: return s.fit(s.png(T+f'out/{ENDING}/{k:04d}.png')).astype(np.uint8)
        if k>=B(107)+10: return s.intro(198-2*(k-BACK))
        if 541<=k<685:
            i=k-541; q=lambda i:s.png(T+f'c1/o/{i:06d}.png' if i>=26 else T+f'c1/f/{i:06d}.png'); o=s.caption(q(i),k,'c1',572,667); o=s.lay(s.up(o),s.up(q(76)),(148,452,652,508),float(st(608,617,k)*(1-st(667,674,k)))) if k>608 else o; return (s.fit(o)+.5).clip(0,255).astype(np.uint8)
        if 1009<=k<1098:
            if s.C is None: from c3 import C3; s.C=C3(s.W,s.H)
            from looks import srgb as sg; return (sg(s.C.frame(k-1009))+.5).clip(0,255).astype(np.uint8)
        o=None
        for D,f,a,b in ((WAVE,s.wave,None,None),(WHIP,s.whip,8,9),(ZOOM,s.zoom,9,11),(SUN,s.sun,16,18)):
            for c,q in D.items():
                if c-(a or q[3])<=k<c+(b or q[3]): o=f(k,c)
        if 2557<=k<2645:
            i=k-2557; o=s.dune(max(i,1)) if i else s.pic(k,'c8'); f=.55 if i==0 else .75*math.exp(-(i-1)/2.6); o=s.flash(o,f) if f>.004 else o; j=i-85
            if j>=0: o=s.flash(o,(.12,.30,.55)[min(j,2)],(1.35,1.12,.78))
        if o is None: o=s.pic(k,scene(k))
        if 1990<=k<2010: o=s.flash(o,.80*math.exp(-(k-1990)/4.6),(.98,.93,.86))      # out of the flash grenade's white as softly as into it
        if 2645<=k<2663: o=s.flash(o,.70*math.exp(-(k-2645)/3.4),(1.30,1.08,.76))
        if 1098<=k<1127:
            if s.C is None: from c3 import C3; s.C=C3(s.W,s.H)
            o=s.C.petals(o,k-1081)
        u=srgb(o); from bloomshot import over
        if 685<=k<705: return over(u,T+'wall/a',k-685)
        if 2429<=k<2505:
            if k>=2445: u=over(u,T+'wall/mag',k-2485,40)
            return s.label7(u,k) if k<2483 else (u+.5).clip(0,255).astype(np.uint8)
        if 3298<=k<3355:
            u=over(u,T+'wall/drop',k-3313,15) if k<3349 else u; return (s.fit(s.label11(u,k))+.5).clip(0,255).astype(np.uint8)
        if 868<=k<930: u=s.fit(s.caption(u,k,'c2',869,917))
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
