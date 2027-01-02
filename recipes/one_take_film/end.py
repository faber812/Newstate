"""The closing picture: the lit sign of the opening seen again, a cinema board over it and one in the grass before it.
end.py still out.jpg cols w F... | run part/n [F0 F1]  -> f/F.jpg (with the interface) and end/p/F.jpg (without, for the flight before it)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/bad05','projects/edit04','.']
import sign6,cam1,sign3d
from sign6 import srgb,lin,Sign5,Scene,noise2,XC,YC,GZ,WID,CAP,U,W,H,RY
from scipy.spatial import Delaunay
from fontTools.ttLib import TTFont
from endmap import A,B,BEAT,OUT,FA,FE
D='/home/user/Newstate/projects/bad05/'; cam=cam1.cam; SUN=(-.62,-.50,.60); sm=lambda u:(lambda v:v*v*(3-2*v))(float(np.clip(u,0,1)))
def font(name,wght,wdth):
    p=f'/home/user/Newstate/projects/edit04/cl/archivo_{name}.ttf'
    if not os.path.exists(p):
        from fontTools.varLib.instancer import instantiateVariableFont
        instantiateVariableFont(TTFont('projects/bad05/lab/fonts/Archivo.ttf'),{'wght':wght,'wdth':wdth}).save(p)
font('board',820,92)
def glyph(c,cap):
    """filled letter as triangles in metres, its left edge at 0; -> triangles (n,3,2), width"""
    ol=sign3d.outline('board',c,.07/cap); P=np.concatenate(ol); x0,x1=P[:,0].min(),P[:,0].max(); R=300; m=np.zeros((int(1.4*R),int((x1-x0+.3)*R)),np.uint8); cv2.fillPoly(m,[np.int32((p-[x0-.15,-.2])*R) for p in ol],1); T=Delaunay(P).simplices; c_=P[T].mean(1); u=((c_-[x0-.15,-.2])*R).astype(int); T=T[m[u[:,1],u[:,0]]>0]; return (P[T]-[x0,0])*cap,(x1-x0)*cap
def quad(a,b,c,d): return np.float32([[a,b,c],[a,c,d]])
def grid(x0,x1,z0,z1,y,s):
    nx,nz=max(int((x1-x0)/s),1),max(int((z1-z0)/s),1); x=np.linspace(x0,x1,nx+1); z=np.linspace(z0,z1,nz+1); o=[]
    for i in range(nx):
        for j in range(nz): o.append(quad((x[i],y,z[j]),(x[i+1],y,z[j]),(x[i+1],y,z[j+1]),(x[i],y,z[j+1])))
    return np.concatenate(o)
def board(text,cap,track,h,dep,width=None,leg=0.,rim=.26,bs=.50,br=.085):
    """metres, centred on x, z from the ground: -> parts [(v,n,colour,glow)], bulb places"""
    x=0; L=[]
    for c in text:
        if c==' ': x+=cap*.46; continue
        t,w=glyph(c,cap); L.append((t,x)); x+=w+track*cap
    tw=x-track*cap; w=width or tw+2*(rim+.5*cap); z0,z1=leg,leg+h; f=-dep/2; V=[];N=[];C=[];G=[]
    def add(v,n,c,g=(0,0,0)): v=np.float32(v); V.append(v); N.append(np.broadcast_to(np.float32(n),v.shape).copy()); C.append(np.broadcast_to(np.float32(c),v.shape).copy()); G.append(np.broadcast_to(np.float32(g),v.shape).copy())
    p=grid(-w/2+rim,w/2-rim,z0+rim,z1-rim,f,.45); add(p,(0,-1,0),(.40,.385,.35)); q=p; ex=np.minimum(np.minimum(q[...,0]+w/2-rim,w/2-rim-q[...,0])/.8,np.minimum(q[...,2]-z0-rim,z1-rim-q[...,2])/.45); k=.80+.20*np.clip(ex,0,1); G[-1]=(k[...,None]*np.float32([.66,.60,.45])).astype(np.float32)
    zl=(z0+z1)/2-cap/2
    for t,xx in L: v=np.stack([t[...,0]+xx-tw/2,np.full(t.shape[:2],f-.05),t[...,1]+zl],-1); add(v,(0,-1,0),(.010,.008,.010))
    red=(.30,.012,.016); dk=(.060,.056,.056); fr=f-.16          # frame that stands out before the panel
    for a,b,c,d in ((-w/2,w/2,z1-rim,z1),(-w/2,w/2,z0,z0+rim),(-w/2,-w/2+rim,z0+rim,z1-rim),(w/2-rim,w/2,z0+rim,z1-rim)): add(grid(a,b,c,d,fr,.5),(0,-1,0),red)
    add(quad((-w/2+rim,fr,z1-rim),(w/2-rim,fr,z1-rim),(w/2-rim,f,z1-rim),(-w/2+rim,f,z1-rim)),(0,0,-1),red); add(quad((-w/2+rim,fr,z0+rim),(w/2-rim,fr,z0+rim),(w/2-rim,f,z0+rim),(-w/2+rim,f,z0+rim)),(0,0,1),red)
    for s in (-1,1): add(quad((s*(w/2-rim),fr,z0+rim),(s*(w/2-rim),fr,z1-rim),(s*(w/2-rim),f,z1-rim),(s*(w/2-rim),f,z0+rim)),(-s,0,0),red); add(quad((s*w/2,fr,z0),(s*w/2,fr,z1),(s*w/2,dep/2,z1),(s*w/2,dep/2,z0)),(s,0,0),dk)
    add(quad((-w/2,fr,z1),(w/2,fr,z1),(w/2,dep/2,z1),(-w/2,dep/2,z1)),(0,0,1),dk); add(quad((-w/2,fr,z0),(w/2,fr,z0),(w/2,dep/2,z0),(-w/2,dep/2,z0)),(0,0,-1),dk); add(grid(-w/2,w/2,z0,z1,dep/2,1.5),(0,1,0),dk)
    if leg>0:
        for s in (-1,1):
            x_=s*w*.34; r=.10
            for a,b,n in (((x_-r,-r),(x_+r,-r),(0,-1,0)),((x_+r,-r),(x_+r,r),(1,0,0)),((x_-r,r),(x_-r,-r),(-1,0,0))): add(quad((a[0],a[1],-.1),(b[0],b[1],-.1),(b[0],b[1],z0),(a[0],a[1],z0)),n,dk)
    # bulbs along the frame
    a,b=w-rim,h-rim; P=2*(a+b); n=int(round(P/bs)); t=np.arange(n)/n*P; bx=np.where(t<a,t-a/2,np.where(t<a+b,a/2,np.where(t<2*a+b,a/2-(t-a-b),-a/2))); bz=np.where(t<a,b/2,np.where(t<a+b,b/2-(t-a),np.where(t<2*a+b,-b/2,-b/2+(t-2*a-b)))); bp=np.stack([bx,np.full(n,fr),bz+(z0+z1)/2],-1); return V,N,C,G,bp,w,br
def turned(v,a): c,s=np.cos(a),np.sin(a); return v@np.float32([[c,-s,0],[s,c,0],[0,0,1]]).T
_ph,_th=np.meshgrid(np.linspace(0,np.pi,6),np.linspace(0,2*np.pi,9),indexing='ij'); _P=np.stack([np.sin(_ph)*np.cos(_th),-np.cos(_ph),np.sin(_ph)*np.sin(_th)],-1); BALL=np.concatenate([np.stack([_P[:-1,:-1],_P[1:,:-1],_P[1:,1:]],2).reshape(-1,3,3),np.stack([_P[:-1,:-1],_P[1:,1:],_P[:-1,1:]],2).reshape(-1,3,3)]).astype(np.float32)
# where the boards stand: centre (units), turn, sizes (metres)
TOP=dict(text='THANKS FOR WATCHING',cap=1.24,track=.17,h=1.92,dep=.45,width=32.6); LOW=dict(text='FOLLOW FOR MORE',cap=.90,track=.14,h=1.40,dep=.30,leg=.30,rim=.18,bs=.38,br=.058); LP=(.17,1.98,np.radians(21))
class End(Sign5):
    def __init__(s,K=8):
        super().__init__(K); s.T=s.C=None; nb=s.nb; V=[s.V];N=[s.N];C=[s.Col];E=[s.em]; n0=len(s.V); g=np.zeros(n0,int); od=np.full(n0,-1); od[nb:]=s.bo[s.bulb][:,1]; Gp=[g];Od=[od]; s.rect=[]
        for i,(q,(ox,oy,a),z) in enumerate(((TOP,(XC,YC,0.),CAP*U+.10),(LOW,LP,0.))):
            v,n,c,e,bp,w,br=board(**q); v,n,c,e=(np.concatenate(k) for k in (v,n,c,e)); m=len(BALL); bv=(BALL[None]*br+bp[:,None,None]).reshape(-1,3,3).astype(np.float32); v=np.concatenate([v,bv]); n=np.concatenate([n,np.tile(BALL,(len(bp),1,1))]); c=np.concatenate([c,np.full((m*len(bp),3,3),.34,np.float32)*np.float32([1,.93,.80])]); e=np.concatenate([e,np.ones((m*len(bp),3,3),np.float32)*np.float32([2.3,1.42,.46])]); o=np.full(len(v),-1); o[len(v)-m*len(bp):]=np.repeat(np.arange(len(bp)),m)
            rust=noise2(v[...,0]+40*i,v[...,2]+9)[...,None]; c=c*(.80+.30*rust); v=turned(v,a)+np.float32([0,0,z]); n=turned(n,a); V.append((v/U+np.float32([ox,oy,GZ-.02 if i==0 else GZ])).astype(np.float32)); N.append(n.astype(np.float32)); C.append(c.astype(np.float32)); E.append(e.astype(np.float32)); Gp.append(np.full(len(v),i+1)); Od.append(o); s.rect.append((ox,oy,a,w/U,(z+q.get('leg',0))/U,(z+q.get('leg',0)+q['h'])/U))
        s.pan=np.concatenate([(c.max((1,2))>.2)&(e.max((1,2))>.2)&(e.max((1,2))<.9) for c,e in zip(C,E)]); s.pan[:n0]=False; s.V,s.N,s.Col,s.em=(np.ascontiguousarray(np.concatenate(k)) for k in (V,N,C,E)); s.gp=np.concatenate(Gp); s.od=np.concatenate(Od); s.sc.half=5.2; print('boards wide %.1f and %.1f m, triangles %d'%(s.rect[0][3]*U,s.rect[1][3]*U,len(s.V)))
    def level(s,F):
        pu=.28*sum(np.exp(-(F-B(b))/7.) for b in range(104,112) if F>=B(b)-.5); off=1.
        if F>=OUT-.5: d=F-OUT; off=.45 if d<2.5 else 1.15 if d<4.5 else .18 if d<7 else .6 if d<8.5 else 0.
        def up(b):
            d=F-B(b)
            return 0. if d<-.5 else 1.35 if d<1.5 else .5 if d<3.5 else 1.15 if d<6 else 1.+pu*.35
        return (1.+pu)*off,up(107)*off,up(108)*off
    def draw(s,F,o,boards=True):
        """o: the field without the interface, recorded moment A(F)"""
        k=A(F); C,R,f=cam(k); c=(np.float32(C),np.float32(R),f,f*RY,W/2,H/2); lv=np.float32(s.level(F)); keep=np.ones(len(s.V),bool) if boards else s.gp==0; v=s.V[keep]; lit=s.sc.light(v.copy(),s.N[keep].copy(),s.Col[keep].copy(),C,back=.1,bias=.012); lit=np.ascontiguousarray(lit)
        u=(F-24)/(BEAT/4); od=s.od[keep]; w=np.where(od>=0,1-.95*np.clip(1-np.abs((od-u)%4-2),0,1),1.).astype(np.float32)*lv[s.gp[keep]]; lit[...,:3]+=s.em[keep]*w[:,None,None]
        C2,R2,f2=cam(A(min(F+.5,FE))); cs=[]
        for i in range(s.K): q=(i+.5)/s.K; cs.append((np.float32(C+(C2-C)*q),np.float32(R+(R2-R)*q),f,f*RY,W/2,H/2))
        
        pm=np.zeros((H,W),np.float32)
        if boards: q=lit.copy(); q[...,:3]=s.pan[keep][:,None,None]; pm=(s.sc.frame([(v,q)],cs[::4],np.zeros((H,W),np.float32),soft=1.0005)[0][...,0]).copy()
        col,cov,zb=s.sc.frame([(v,lit)],cs,np.zeros((H,W),np.float32),soft=1.0005); a=cov.copy(); y,x=np.mgrid[0:H,0:W].astype(np.float32); d=np.stack([(x+.5-W/2)/f,(y+.5-H/2)/(f*RY),np.ones((H,W),np.float32)],-1)@np.float32(R)
        # feet in the grass: blades of the field in front of whatever stands on the ground
        dp=1/np.maximum(cv2.dilate(zb,np.ones((3,3),np.uint8)),1e-4); X=C[0]+d[...,0]*dp; Z=C[2]+d[...,2]*dp; q=X*U*150; nr=np.clip((3.0-(C[1]*0+dp))/.6,0,1)*1.; h=(np.maximum(s.blade[((q+(Z-GZ)*260).astype(int))%4096]*.10,s.blade[((q*1.31+900-(Z-GZ)*340).astype(int))%4096]*.075)+.010)*(1-.45*nr); ft=np.clip((Z-(GZ+h))/.010+.5,0,1); ft=np.where(Z>GZ+.2,1,ft); a*=ft; px=srgb(col/np.maximum(cov,1e-4)[...,None])[...,::-1]
        # the ground: shade of the sign's foot, shadow of the low board, light of both
        tg=(GZ-C[2])/np.minimum(d[...,2],-1e-3); gy=C[1]+d[...,1]*tg; gx=C[0]+d[...,0]*tg; gr=(d[...,2]<-1e-3)&(tg>0)&(tg<14); L=lin(o[...,::-1]); sp=np.where(gr&(gy<YC)&(gy>-1),np.exp(-np.maximum(YC-gy,0)/1.5)*np.exp(-np.maximum(np.abs(gx-XC)-WID/2+.35,0)/.9),0); yb=np.abs(np.where(a>.5,Z,9)-(GZ+.13)).argmin(0); pr=(s.gp0cov if hasattr(s,'gp0cov') else cov)[yb,np.arange(W)]; pr=cv2.GaussianBlur(pr[None].astype(np.float32),(0,0),3); sh=1-.42*np.exp(-np.maximum(YC-gy,0)/.16)*(sp>0)*pr
        if boards:
            S_=np.float32(SUN)/np.linalg.norm(SUN); ox,oy,an,w_,z0,z1=s.rect[1]; n=np.array([np.sin(an),-np.cos(an)]); r=np.array([np.cos(an),np.sin(an)]); t=((ox-gx)*n[0]+(oy-gy)*n[1])/(S_[0]*n[0]+S_[1]*n[1]); ux=(gx+t*S_[0]-ox)*r[0]+(gy+t*S_[1]-oy)*r[1]; uz=t*S_[2]; e=.012; box=np.clip((w_/2-np.abs(ux))/e+.5,0,1)*np.clip((uz-z0)/e+.5,0,1)*np.clip((z1-uz)/e+.5,0,1)*(t>0)*gr; leg=sum(np.clip((.1/U-np.abs(ux-q*w_*.34))/(e*.5)+.5,0,1) for q in (-1,1))*np.clip((z0-uz)/e+.5,0,1)*(t>0)*gr; sh=sh*(1-.52*np.clip(box+leg,0,1)*(1-.0*t))
            dl=np.hypot(gx-ox,gy-oy); fr=np.clip(((gx-ox)*n[0]+(gy-oy)*n[1])/.25+.1,0,1); s2=np.exp(-dl/.55)*fr*gr*lv[2]; L=L*(1+s2[...,None]*np.float32([.42,.30,.10]))
        L=L*sh[...,None]*(1+sp[...,None]*lv[0]*np.float32([.48,-.10,-.08])); bg=srgb(L)[...,::-1]; out=bg*(1-a[...,None])+px*a[...,None]
        if lv.max()>0:
            em=np.clip(col-np.float32([.25,.05,.05]),0,None)*a[...,None]*min(lv.max(),1.3); em=np.minimum(em,2.2)*(1-.90*np.clip(pm,0,1))[...,None]; em=cv2.resize(em,(W//4,H//4),interpolation=cv2.INTER_AREA); hl=sum(cv2.GaussianBlur(em,(0,0),q)*w for q,w in ((1.6,.16),(6,.10),(24,.07))); hl=cv2.resize(hl,(W,H),interpolation=cv2.INTER_LINEAR); out=srgb(lin(out[...,::-1])+hl)[...,::-1]
        s.cover=a; return out
_E=None
def picture(F,K=8):
    """(finished, without the interface)"""
    global _E
    from foot import frame; import drv
    if _E is None: _E=End(K)
    o=cv2.imread(D+f'end/m/{F}.png').astype(np.float32); b=1-sm((F-3616)/9); p=_E.draw(F,o,b>0)
    if 0<b<1: p=p*b+_E.draw(F,o,False)*(1-b)
    rec=frame(int(round(min(A(F),168)))); q=p.copy(); y0,y1,x0,x1=16,82,622,1304; c=_E.cover[y0:y1,x0:x1]*b
    if c.max()>0:          # the compass stays above the board: its glass strip and its white letters
        r=rec[y0:y1,x0:x1].min(-1); m=cv2.medianBlur(np.clip(r,0,255).astype(np.uint8),41).astype(np.float32); l=np.clip((r-m-10)/np.maximum(236-m,30),0,1); g=np.zeros((y1-y0,x1-x0),np.float32); g[2:-2,4:-4]=1; g=cv2.GaussianBlur(g,(0,0),.8)*.42; t=q[y0:y1,x0:x1]; n=t*(1-g[...,None])+g[...,None]*np.float32([120,112,112]); n=n*(1-l[...,None])+250*l[...,None]; q[y0:y1,x0:x1]=t*(1-c[...,None])+n*c[...,None]
    return drv.put(q,rec),p
if __name__=='__main__':
    import time
    if sys.argv[1]=='still':
        c,w=map(int,sys.argv[3:5]); O=[]
        for F in map(int,sys.argv[5:]): t=time.time(); q=np.clip(picture(F)[0],0,255).astype(np.uint8); print(F,'%.1f s'%(time.time()-t)); q=cv2.resize(q,(w,w*9//16),interpolation=cv2.INTER_AREA); cv2.putText(q,str(F),(8,w*9//16-10),0,.8,(0,255,255),2); O.append(q)
        while len(O)%c: O.append(O[0]*0)
        cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[i:i+c]) for i in range(0,len(O),c)]),[1,92])
    else:
        p,n=(int(v) for v in sys.argv[2].split('/')); F0,F1=(int(v) for v in sys.argv[3:5]) if len(sys.argv)>4 else (FA,FE); os.makedirs(D+'end/p',exist_ok=True)
        for F in range(F0+p,F1,n):
            a,b=picture(F); w=[1,97,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111]
            if F>=3400: cv2.imwrite(D+f'f/{F:05d}.jpg',np.clip(a,0,255).astype(np.uint8),w)
            if F<3412: cv2.imwrite(D+f'end/p/{F}_n.jpg',np.clip(b,0,255).astype(np.uint8),w); cv2.imwrite(D+f'end/p/{F}.jpg',np.clip(a,0,255).astype(np.uint8),w)
        print('ENDDONE',p,flush=True)
