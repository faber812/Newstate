"""The creator's name as a big lit sign that stands in the field behind the car.  python sign6.py still out.jpg k ... | run a b
S=Sign5(); S.draw(k,picture)   k = frame of the recording (168-236); world units of scam.py (1 = 6.5 m)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/bad05','projects/edit04','.']
from fontTools.ttLib import TTFont
from scipy.spatial import Delaunay
from studio.raster import Scene
from scam import cam,proj,RY
U=6.5; D='/home/user/Newstate/projects/bad05/'; W,H=1920,1080
TXT=os.environ.get('NICK','NICK'); XC,YC,WID,CAP,GZ=-1.25,4.2,4.75,1.02,-.345
def srgb(x): x=np.clip(x,0,1); return np.where(x<=.0031308,x*12.92,1.055*np.power(np.maximum(x,1e-8),1/2.4)-.055)*255
def lin(c): c=np.asarray(c,np.float32)/255; return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
def font():
    p='/home/user/Newstate/projects/edit04/cl/archivo_sign.ttf'
    if not os.path.exists(p):
        from fontTools.varLib.instancer import instantiateVariableFont
        f=TTFont('projects/bad05/lab/fonts/Archivo.ttf'); print({a.axisTag:(a.minValue,a.maxValue) for a in f['fvar'].axes}); instantiateVariableFont(f,{'wght':900,'wdth':108}).save(p)
    return p
def mesh(c,cap,dep):
    """metres; x right, y depth (front at -dep), z up; kind 0 face 1 edge 2 side; e = distance from the letter's edge"""
    import sign3d; sign3d._f['sign']=mesh.f=getattr(mesh,'f',None) or TTFont(font()); step=.10/cap; ol=sign3d.outline('sign',c,step) if c!='Q' else q_up(sign3d,step); P=np.concatenate(ol); x0,x1=P[:,0].min(),P[:,0].max(); R=420; m=np.zeros((int(1.3*R),int((x1-x0+.3)*R)),np.uint8); cv2.fillPoly(m,[np.int32((p-[x0-.15,-.15])*R) for p in ol],255); ch=.030; dt=cv2.distanceTransform(m,cv2.DIST_L2,5)/R
    def val(a,p): u=(p-[x0-.15,-.15])*R; return a[np.clip(u[:,1].astype(int),0,a.shape[0]-1),np.clip(u[:,0].astype(int),0,a.shape[1]-1)]
    N=[];I=[]; rows=[]
    for d0,sp in ((.082,.072),):          # rows of bulbs along the edge
        cs,_=cv2.findContours((dt>d0).astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)
        for q in cs:
            q=q[:,0].astype(np.float64)/R+[x0-.15,-.15]; l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.r_[q,q[:1]],axis=0),axis=1))]
            if l[-1]<sp*3: continue
            k=int(round(l[-1]/sp)); u=np.arange(k)/k*l[-1]; qq=np.r_[q,q[:1]]; rows.append(np.stack([np.interp(u,l,qq[:,0]),np.interp(u,l,qq[:,1])],-1))
    mesh.rows=[(r-[x0,0])*cap for r in rows]
    for p in ol:
        t=np.roll(p,-1,0)-np.roll(p,1,0); n=np.stack([t[:,1],-t[:,0]],-1); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9; s=1 if (val(m,p+n*.012)>0).mean()<.5 else -1; N.append(n*s); I.append(p-n*s*ch)
    g=.14/cap; gx,gy=np.meshgrid(np.arange(x0,x1,g),np.arange(-.05,1.05,g)); gp=np.stack([gx.ravel()+(gy.ravel()/g%2)*g*.25,gy.ravel()],-1); gp=gp[val(dt,gp)>ch+g*.45]; pts=np.concatenate(I+[gp]); T=Delaunay(pts).simplices; cen=pts[T].mean(1); T=T[val(dt,cen)>ch*.6]; V=[];Q=[];K=[];E=[]; d=dep/cap; rec=.34/cap
    tri=pts[T]; V.append(np.stack([tri[...,0],np.full(tri.shape[:2],-d+rec),tri[...,1]],-1)); Q.append(np.broadcast_to(np.float32([0,-1,0]),V[-1].shape)); K.append(np.zeros(len(tri),int)); E.append(val(dt,tri.reshape(-1,2)).reshape(-1,3))
    for p,i,n in zip(ol,I,N):
        p2,i2,n2=(np.roll(a,-1,0) for a in (p,i,n)); z=lambda a,y:np.stack([a[:,0],np.full(len(a),y),a[:,1]],-1); nn=lambda a,f:np.stack([a[:,0]*(1-abs(f)),np.full(len(a),-f),a[:,1]*(1-abs(f))],-1)
        for a,b,c_,e,na,nb,kk in ((z(i,-d+rec),z(i2,-d+rec),z(i2,-d),z(i,-d),nn(-n,.1),nn(-n2,.1),1),(z(i,-d),z(i2,-d),z(p2,-d),z(p,-d),nn(n,1.),nn(n2,1.),1),(z(p,-d),z(p2,-d),z(p2,d),z(p,d),nn(n,0),nn(n2,0),2)):
            V+=[np.stack([a,b,c_],1),np.stack([a,c_,e],1)]; Q+=[np.stack([na,nb,nb],1),np.stack([na,nb,na],1)]; K+=[np.full(len(a),kk)]*2; E+=[np.zeros((len(a),3))]*2
    V=np.concatenate(V).astype(np.float32); V[...,0]-=x0; V*=cap; return V,np.concatenate(Q).astype(np.float32),np.concatenate(K),np.concatenate(E).astype(np.float32),(x1-x0)*cap
def q_up(sign3d,step): return sign3d.outline('sign','Q',step)
F0=168; B=lambda b:24+31.90735*b
def on(k):
    """how bright the sign burns: dark until the word, two flickers, then on, a little more on every beat"""
    F=k-F0
    if F<23.5: return 0.
    for a,v in ((24.5,1.35),(26.5,.85),(28.5,.22),(30.5,1.2)):
        if F<a: return v
    return 1.+.28*sum(np.exp(-(F-B(b))/7.) for b in (1,2) if F>=B(b)-.5)
def noise2(x,z):
    r=np.random.default_rng(8); o=0
    for f,a in ((.35,1.),(.9,.7),(2.3,.5)):
        for _ in range(4): t=r.uniform(0,6.28); o=o+a*np.sin(f*(x*np.cos(t)+z*np.sin(t))*3+r.uniform(0,6.28))
    return np.clip(.5+o/9,0,1).astype(np.float32)
def chase(bo,k):
    """two dark bulbs in five run along the letters, one place every quarter beat"""
    u=(k-F0-24)/(31.90735/4); q=(bo[:,1]-u)%4; return (1-.95*np.clip(1-np.abs(q-2),0,1)).astype(np.float32)
class Sign5:
    def __init__(s,K=8):
        s.K=K; L=[];RW=[]
        for c in TXT: L.append(mesh(c,CAP*U,.50)); RW.append(mesh.rows)
        gap=.10*CAP*U; tot=sum(l[4] for l in L)+gap*4; k=WID*U/tot; print('natural width %.2f of %.2f'%(tot/U,WID)); x=0; s.L=[]; s.bp=[];s.bo=[]
        for c,(v,n,kd,e,w),rw in zip(TXT,L,RW):
            for r in rw: b=np.stack([r[:,0]*k+x-WID*U/2,np.full(len(r),-.50+.34-.07),r[:,1]],-1)/U+[XC,YC,GZ-.02]; s.bp.append(b); s.bo.append(np.stack([np.full(len(b),len(s.L)),np.arange(len(b))],-1))
            v=v*np.float32([k,1,1]); v[...,0]+=x-WID*U/2; x+=(w+gap)*k; v=v/U+np.float32([XC,YC,GZ-.02]); s.L.append((c,v,n,kd,e))
        s.sc=Scene(W,H,sun=(-.62,-.50,.60),sun_rgb=(1.30,1.16,.95),sky_rgb=(.46,.50,.62),gnd_rgb=(.34,.27,.14),shadow=(2048,4.5)); s.sc.c0=np.float32([XC,YC,.2]); z=[np.load(D+f'trk/p0/hud{i}.npz') for i in (0,1)]; s.T=[a['T'].astype(np.float32) for a in z]; s.C=[a['C'].astype(np.float32) for a in z]
        for T in s.T: T[T>.93]=1
        s.T[1][500:645,1180:1402]=1; s.C[1][500:645,1180:1402]=0
        yy,xx=np.mgrid[0:H,0:W]; keep=np.zeros((H,W),bool)
        for cx,cy,rx,ry in ((625,315,41,47),(1205,381,39,46),(1085,505,45,26),(1092,597,40,46),(1655,466,66,70),(1555,596,54,62),(1725,622,58,76)): keep|=((xx-cx)/rx)**2+((yy-cy)/ry)**2<1
        keep[500:675,1180:1445]=True; s.T[0][~keep]=1; s.C[0][~keep]=0; q=slice(330,432),slice(1160,1252); s.T[0][q]=s.T[1][q]; s.C[0][q]=s.C[1][q]
        r=np.random.default_rng(4); t=np.zeros(4096,np.float32)
        for _ in range(900): a=r.integers(0,4096); w_=r.integers(2,7); h_=r.uniform(.2,1)**1.6; xs=np.arange(-w_,w_+1); t[(a+xs)%4096]=np.maximum(t[(a+xs)%4096],h_*(1-np.abs(xs)/(w_+1)))
        s.blade=t; s.gone=set(); s.last=None
        V=[];N=[];C=[];s.em=[];s.own=[]
        for j,(c,v,n,kd,e) in enumerate(s.L):
            col=np.zeros(v.shape,np.float32); col[kd==0]=[.30,.012,.016]; col[kd==1]=[.30,.012,.016]; col[kd==2]=[.060,.056,.056]
            rim=(kd==1)&(np.abs(n[...,1]).min(1)>.9); col[rim]=[.62,.60,.58]; rust=noise2(v[...,0]*U,v[...,2]*U)[...,None]; col=col*(.72+.45*rust)
            bp=np.concatenate([q for q,o in zip(s.bp,s.bo) if o[0,0]==j]); from scipy.spatial import cKDTree
            dd,_=cKDTree(bp[:,[0,2]]).query(v[...,[0,2]].reshape(-1,2),k=4); I=(1/(1+(dd*U/.30)**2)**1.6).sum(-1).reshape(v.shape[:2]); glow=np.zeros(v.shape,np.float32); q=(kd==0)|((kd==1)&~rim); glow[q]=(I[...,None]*np.float32([.40,.011,.011])+np.clip(I-1.05,0,3)[...,None]*np.float32([.16,.050,.010]))[q]; V.append(v);N.append(n);C.append(col);s.em.append(glow);s.own.append(np.full(len(v),j))
        # the bulbs themselves
        ph,th=np.meshgrid(np.linspace(0,np.pi,6),np.linspace(0,2*np.pi,9),indexing='ij'); P=np.stack([np.sin(ph)*np.cos(th),-np.cos(ph),np.sin(ph)*np.sin(th)],-1); tr=np.concatenate([np.stack([P[:-1,:-1],P[1:,:-1],P[1:,1:]],2).reshape(-1,3,3),np.stack([P[:-1,:-1],P[1:,1:],P[:-1,1:]],2).reshape(-1,3,3)]).astype(np.float32); bp=np.concatenate(s.bp); bo=np.concatenate(s.bo); m=len(tr); s.nb=sum(map(len,V)); s.bulb=np.repeat(np.arange(len(bp)),m); s.bo=bo; V.append((tr[None]*.105/U+bp[:,None,None]).reshape(-1,3,3).astype(np.float32)); N.append(np.tile(tr,(len(bp),1,1))); C.append(np.full((m*len(bp),3,3),.34,np.float32)*np.float32([1,.93,.80])); s.em.append(np.ones((m*len(bp),3,3),np.float32)*np.float32([2.3,1.42,.46])); s.own.append(np.repeat(bo[:,0],m)); print('bulbs',len(bp))
        s.V,s.N,s.Col,s.em,s.own=(np.ascontiguousarray(np.concatenate(a)) for a in (V,N,C,s.em,s.own))
    def draw(s,k,o,skip=()):
        C,R,f=cam(k); c=(np.float32(C),np.float32(R),f,f*RY,W/2,H/2); g=on(k); keep=~np.isin(s.own,list(skip)); v=s.V[keep].copy(); lit=s.sc.light(v,s.N[keep].copy(),s.Col[keep].copy(),C,back=.1,bias=.012); lit=np.ascontiguousarray(lit); w=np.ones(len(s.own),np.float32); ch=chase(s.bo,k); w[s.nb:]=ch[s.bulb]; lit[...,:3]+=(s.em*w[:,None,None])[keep]*g
        C2,R2,f2=cam(min(k+.25,230.) if k<=230 else k); cs=[]
        for i in range(s.K): u=(i+.5)/s.K; cs.append((np.float32(C+(C2-C)*u),np.float32(R+(R2-R)*u),f,f*RY,W/2,H/2))
        col,cov,zb=s.sc.frame([(v,lit)],cs,np.zeros((H,W),np.float32),soft=1.0005); a=cov.copy()
        # feet in the grass: blades of the field in front of the letters
        y,x=np.mgrid[0:H,0:W].astype(np.float32); d=np.stack([(x+.5-W/2)/f,(y+.5-H/2)/(f*RY),np.ones((H,W),np.float32)],-1)@np.float32(R); t=(YC-C[1])/np.maximum(d[...,1],1e-3); X=C[0]+d[...,0]*t; Z=C[2]+d[...,2]*t; q=X*U*150; h=np.maximum(s.blade[((q+(Z-GZ)*260).astype(int))%4096]*.10,s.blade[((q*1.31+900-(Z-GZ)*340).astype(int))%4096]*.075)+.010; ft=np.clip((Z-(GZ+h))/.010+.5,0,1); ft=np.where(Z>GZ+.2,1,ft); a*=ft; px=srgb(col/np.maximum(cov,1e-4)[...,None])[...,::-1]
        # the sign's light on the grass before it
        tg=(GZ-C[2])/np.minimum(d[...,2],-1e-3); gy=C[1]+d[...,1]*tg; gx=C[0]+d[...,0]*tg; L=lin(o[...,::-1]); sp=np.where((d[...,2]<-1e-3)&(tg>0)&(gy<YC)&(gy>0),np.exp(-np.maximum(YC-gy,0)/1.5)*np.exp(-np.maximum(np.abs(gx-XC)-WID/2+.35,0)/.9),0); yb=np.abs(Z-(GZ+.13)).argmin(0); pr=cov[yb,np.arange(W)]; pr=cv2.GaussianBlur(pr[None].astype(np.float32),(0,0),3); sh=1-.42*np.exp(-np.maximum(YC-gy,0)/.16)*(sp>0)*pr; sp=sp*max(0,1-len(skip)/2)
        L=L*sh[...,None]*(1+sp[...,None]*g*np.float32([.48,-.10,-.08])); bg=srgb(L)[...,::-1]
        T,Cc=s.T[0 if k<208 else 1],s.C[0 if k<208 else 1]
        if 208<=k<=230:          # the gauge: whatever is bright stays on top
            T=T.copy(); q=o[500:645,1180:1402]; al=np.zeros(q.shape[:2],bool); al[12:140,4:60]=1; al[48:98,62:144]=1; al[94:142,76:222]=1; ba=np.zeros_like(al); ba[92:142,76:222]=1; hi=((q.min(-1)>165)&al)|((q[...,2]>190)&(q[...,0]<90)&ba); hi=cv2.GaussianBlur(cv2.dilate(hi.astype(np.uint8),np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.8); T[500:645,1180:1402]=np.minimum(T[500:645,1180:1402],1-np.clip(hi,0,1)*.98); Cc=Cc.copy(); Cc[500:645,1180:1402]=np.where(hi[...,None]>.3,q,Cc[500:645,1180:1402])
        out=bg*(1-a[...,None])+(px*T[...,None]+Cc)*a[...,None]
        if g>0:          # a small halo in the air
            em=np.clip(col-np.float32([.25,.05,.05]),0,None)*a[...,None]*g; em=cv2.resize(em,(W//4,H//4),interpolation=cv2.INTER_AREA); hl=sum(cv2.GaussianBlur(em,(0,0),q)*w for q,w in ((1.6,.16),(6,.12),(24,.10))); hl=cv2.resize(hl,(W,H),interpolation=cv2.INTER_LINEAR); out=srgb(lin(out[...,::-1])+hl*(T[...,None]*.6+.4))[...,::-1]
        s.a=a; return out
POST={231:[[(.49,0),(.672,.035),(.690,.10),(.694,.16),(.676,1),(1,1),(1,0)]],232:[[(.634,0),(.612,1),(.912,1),(.957,0)]],233:[[(.583,0),(.566,1),(.905,1),(.957,0)]],234:[[(.10,0),(.405,.062),(.432,.125),(.441,.30),(.4405,1),(.772,1),(.797,.18),(.815,0)],[(.797,.18),(.83,.115),(1,.115),(1,0),(.80,0)]],235:[[(0,0),(0,.160),(.32,.185),(.356,.23),(.376,.33),(.3765,1),(.734,1),(.737,.30),(.762,.225),(1,.245),(1,0)]],236:[[(0,0),(0,.235),(.285,.255),(.322,.31),(.3395,.40),(.3395,1),(.714,1),(.718,.38),(.745,.285),(1,.30),(1,0)]]}
def post(k):
    m=np.zeros((H,W),np.uint8)
    for p in POST.get(k,[]): cv2.fillPoly(m,[np.int32(np.float32(p)*[W,H]*16)],255,cv2.LINE_AA,4)
    return cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),.9)
def gone(k):
    """letters that a post of the car has covered whole before frame k"""
    g=set()
    for q in range(231,k):
        m=post(q)
        for j,(c,v,*_) in enumerate(_S.L):
            p=proj(v.reshape(-1,3)[::7],q); p=p[(p[:,0]>0)&(p[:,0]<W)&(p[:,1]>0)&(p[:,1]<H)]
            if len(p)==0 or m[p[:,1].astype(int),p[:,0].astype(int)].mean()>.975: g.add(j)
    return g
_S=None
def picture(k,f):
    global _S
    from banner import clean
    if _S is None: _S=Sign5()
    f=clean(k,f) if k<208 else f.astype(np.float32)
    if k<=230: return _S.draw(k,f)
    g=gone(k)
    if len(g)==5 or k>=234: return f
    o=_S.draw(k,f,g); m=post(k)[...,None]; return o*(1-m)+f*m
if __name__=='__main__':
    from sheet import rd
    import time
    if sys.argv[1]=='still':
        O=[]
        for k in map(int,sys.argv[3:]):
            for i,f in rd(k,k+1,1,1920,1080): t=time.time(); o=np.clip(picture(k,f.copy()),0,255).astype(np.uint8); print(k,'%.1fs'%(time.time()-t),'gone',sorted(gone(k)) if k>230 else ''); O.append(cv2.resize(o,(960,540),interpolation=cv2.INTER_AREA))
        if len(O)%2: O.append(O[0]*0)
        cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[j:j+2]) for j in range(0,len(O),2)]),[1,91])
    else:
        a,b=map(int,sys.argv[2:4])
        for k,f in rd(a,b,1,1920,1080): o=picture(k,f.copy()); cv2.imwrite(D+f'f/{k-168:05d}.jpg',np.clip(o,0,255).astype(np.uint8),[1,97,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111]); print(k,flush=True)
        print('SIGNDONE',flush=True)
