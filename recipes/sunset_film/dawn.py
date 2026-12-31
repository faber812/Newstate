"""The closing: first sunrise of 2027 over the winter island, film frames 3480..3840.
python dawn.py still out.jpg cols w F F ... | piece F0 F1"""
import sys,math,os,subprocess,json; sys.path[:0]=['projects/ny27/at','.']
import cv2,numpy as np; cv2.setNumThreads(1)
from numba import njit,prange
from studio import world as WD; from studio.world import _bil,_cl,_shade,_sky,_ign,DEEP; from studio.raster import Scene,_lit
from letters import Face,solid,fine,frost; from hill import AZ,PC,TD,NF,Z0,LW,D as DV,R as RV
import at as AT; from base import ss
W,H=1920,1080; LAB=os.path.expanduser(os.environ.get('LAB','projects/ny27/lab/')); F0,F1=3480,3840
@njit(parallel=True,fastmath=True,cache=True)
def ground(acc,sk,iz,W,H,cams,h,cl,A,B,half,L,cm,haze,seed,zt,zs,buf,bh,c0,S,U,V,shk):
    """the island with two baked lights: A in the sun, B in the shade; the sun comes down the hills to height zt; the sign throws its shadow"""
    nh=h.shape[0]; ch=nh/(2*half); zmax=560.; K=cams.shape[0]; ox5=5.588238*(seed%64); Lz=max(L[2],.05); bn=buf.shape[0]; k0=bn/(2*bh)
    for r in prange(H):
        for c in range(W):
            R=G=B_=SK=0.; n0=_ign(c+ox5,r+ox5); iz[r,c]=0.
            for s in range(K):
                q=cams[s]; jx=((s*.754877+n0)%1.)-.5; jy=((s*.569840+n0*7.)%1.)-.5; px=(c+.5+jx-W*.5)*q[12]; py=-(r+.5+jy-H*.5)*q[12]
                dx=q[3]+px*q[6]+py*q[9]; dy=q[4]+px*q[7]+py*q[10]; dz=q[5]+px*q[8]+py*q[11]; il=1/math.sqrt(dx*dx+dy*dy+dz*dz); dx*=il; dy*=il; dz*=il; ox,oy,oz=q[0],q[1],q[2]
                if dz>-1.5e-3 and oz+dz*2500>330:
                    cr,cg,cb=_sky(dx,dy,dz,L); R+=cr; G+=cg; B_+=cb; SK+=1; continue
                dzz=min(dz,-1.5e-4); t=0.; k=1/(max(-dz,0.)+1.35*math.sqrt(1-dz*dz)); tend=min(-oz/dzz,60000.); hh=0.
                for _ in range(110):
                    gx=(ox+dx*t+half)*ch; gy=(half-oy-dy*t)*ch
                    if t>=tend: break
                    hh=_bil(h,gx,gy,nh) if (0<=gx<nh and 0<=gy<nh) else 0.; gap=oz+dz*t-max(hh,0.)
                    if gap<.35+t*2e-4: break
                    t+=max(gap*k,.5+t*1e-4)
                if hh<=.3: t=tend
                t=min(t,tend)
                if dz>-1.5e-3 and hh<=.3: cr,cg,cb=_sky(dx,dy,dz,L); R+=cr; G+=cg; B_+=cb; SK+=1; continue
                x,y,z=ox+dx*t,oy+dy*t,oz+dz*t; foot=t*q[12]/max(-dz,.22)**.7
                if s==K//2: iz[r,c]=1/(t*(dx*q[3]+dy*q[4]+dz*q[5]))
                lod=math.log2(max(foot/(2*half/A[0].shape[0]),1.))+jx*.9+.05; l=min(max(int(lod+.5),0),6); M=A[l]; N=B[l]; n=M.shape[0]; u=(x+half)/(2*half)*n-.5; v=(half-y)/(2*half)*n-.5
                ed=max(abs(x),abs(y))-half*.90; out=min(max(ed/(half*.10),0.),1.); out=out*out*(3-2*out); u=min(max(u,0.),n-1.001); v=min(max(v,0.),n-1.001); i,j=int(v),int(u); fy,fx=v-i,u-j; w00,w01,w10,w11=(1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy
                w=(z-zt+zs)/(2*zs); w=min(max(w,0.),1.); w=w*w*(3-2*w)
                if w>0 and shk>0 and z>.6: w*=1-shk*(1-_lit(buf,bn,k0,c0,S,U,V,x,y,z,3.))
                dt=0.
                if z>.6: dt=.10*_cl(cl,x/210,y/170,1)*math.exp(-foot/.9)+.07*_cl(cl,y/47,x/53,1)*math.exp(-foot/.35)+.05*_cl(cl,x/640,y/700,1)
                f=(1500-z)/Lz; sh=1-.42*_shade(cm,x+L[0]*f,y+L[1]*f); C=(0.,0.,0.); e=[0.,0.,0.]
                for a in range(3):
                    p=(M[i,j,a]*w00+M[i,j+1,a]*w01+M[i+1,j,a]*w10+M[i+1,j+1,a]*w11)/65535.; o=(N[i,j,a]*w00+N[i,j+1,a]*w01+N[i+1,j,a]*w10+N[i+1,j+1,a]*w11)/65535.; p=p*p*4; o=o*o*4; e[a]=(o+(p-o)*w*sh)*(1+dt)
                cr,cg,cb=e[0],e[1],e[2]; cr+=(DEEP[0]-cr)*out; cg+=(DEEP[1]-cg)*out; cb+=(DEEP[2]-cb)*out
                if z<.6:
                    w1=_cl(cl,x/9000,y/6500,1); w2=_cl(cl,y/260,x/310,1)*math.exp(-foot/.35)+.35*_cl(cl,x/1900,y/1500,1)*math.exp(-foot/2.6)+.22*w1; vz=-dz; hx,hy,hz=L[0]-dx,L[1]-dy,L[2]-dz; il=1/math.sqrt(hx*hx+hy*hy+hz*hz); hx*=il; hy*=il; hz*=il; hz=max(hz,1e-3)
                    sg=.0135*min(max(1+.07*w1,.6),1.4); P=math.exp(-(1-hz*hz)/(hz*hz)/sg)/(3.1416*sg*hz**4); fh=1-min(max(-(dx*hx+dy*hy+dz*hz),0.),1.); sp=min((.02+.98*fh**5)*P/(4*max(vz,.10)),1.5)*max(1+.5*w2,.1)*sh*.62
                    fr=.02+.55*(1-vz)**5; kr,kg,kb=_sky(dx,dy,max(-dz,.06)+.05,L); g=(.55+.45*sh)*(1+.10*w1); cr*=g; cg*=g; cb*=g; cr+=(kr*.85-cr)*fr+sp*L[14]; cg+=(kg*.85-cg)*fr+sp*L[15]; cb+=(kb*.85-cb)*fr+sp*L[16]
                od=haze*t*1900./max(oz,1.)*(1-math.exp(-oz/1900.)); a=1-math.exp(-od); kr,kg,kb=_sky(dx,dy,0.,L); R+=cr+(kr*.92-cr)*a; G+=cg+(kg*.92-cg)*a; B_+=cb+(kb*.92-cb)*a
            acc[r,c,0]=R/K; acc[r,c,1]=G/K; acc[r,c,2]=B_/K; sk[r,c]=SK/K
def fir(seed):
    """one snowy fir, 1 high: a dark cone inside, drooping boughs with snow of their own"""
    r=np.random.default_rng(seed); T=[]; C=[]; dark=np.float32([.012,.024,.028]); snow=np.float32([.72,.76,.84]); rad=lambda z:.215*(1-z)**.86+.008
    for z0,z1 in ((.03,.35),(.35,.68),(.68,1.)):
        for j in range(8):
            a,b=2*math.pi*j/8,2*math.pi*(j+1)/8; p=lambda t,z:(math.cos(t)*rad(z)*.62,math.sin(t)*rad(z)*.62,z)
            for q in ((p(a,z0),p(b,z0),p(b,z1)),(p(a,z0),p(b,z1),p(a,z1))): T.append(q); C.append([dark]*3)
    for i in range(15):
        z=.06+.89*(i/14.)**.95; m=9 if i<5 else 7 if i<10 else 5
        for j in range(m):
            a=2*math.pi*(j+r.random()*.8)/m; zz=z+r.normal(0,.014); l=rad(z)*r.uniform(.78,1.22); w=l*r.uniform(.30,.46); c_,s_=math.cos(a),math.sin(a); dz=-l*r.uniform(.30,.62); P=lambda x,y,h:(x*c_-y*s_,x*s_+y*c_,h); b=P(l*.25,0,zz+.03); t=P(l,0,zz+dz); L_=P(l*.66,w,zz+dz*.86-.008); R_=P(l*.66,-w,zz+dz*.86-.008); q=r.uniform(.10,.95)*(.55+.45*z); mix=lambda k:dark*1.6*(1-k)+snow*k
            T.append((b,L_,t)); C.append([mix(q*.75),mix(q*.18),mix(q*.62)]); T.append((b,t,R_)); C.append([mix(q*.75),mix(q*.62),mix(q*.18)])
    T=np.float32(T); C=np.float32(C); N=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); N/=np.linalg.norm(N,axis=1)[:,None]+1e-9; N=N*np.sign(N[:,2:3]+1e-6); ce=T.mean(1); o=np.stack([ce[:,0],ce[:,1],0*ce[:,0]],1); o/=np.linalg.norm(o,axis=1)[:,None]+1e-6; N=N*.45+o*.55+np.float32([0,0,.35]); return T,np.repeat(N[:,None],3,1).astype(np.float32),C
def wood(h):
    r=np.random.default_rng(31); ch=2048/8192.; n=60000; a=r.uniform(150,1400,n); u=r.uniform(-1000,1000,n); p=np.array([-460.,900.])+DV*a[:,None]+RV*u[:,None]; H_=lambda x,y:cv2.remap(h,((x+4096)*ch-.5).astype(np.float32).reshape(200,-1),((4096-y)*ch-.5).astype(np.float32).reshape(200,-1),cv2.INTER_LINEAR).ravel()
    z=H_(p[:,0],p[:,1]); su=(p-PC)@TD; sv=(p-PC)@NF; slope=np.hypot((H_(p[:,0]+6,p[:,1])-H_(p[:,0]-6,p[:,1]))/12,(H_(p[:,0],p[:,1]+6)-H_(p[:,0],p[:,1]-6))/12); rs=np.random.default_rng(8); nz=cv2.GaussianBlur(rs.random((256,256)).astype(np.float32),(0,0),3.6); nz=(nz-nz.mean())/nz.std(); q=cv2.remap(nz,((p[:,0]+2000)/13.).astype(np.float32).reshape(200,-1)%255,((p[:,1]+2000)/13.).astype(np.float32).reshape(200,-1)%255,cv2.INTER_LINEAR).ravel()
    mid=np.exp(-((su-20)/250.)**4)*np.clip((sv-10)/50.,0,1); den=np.clip(.10+1.1*(q-.15),.012,1)*(1-.975*mid); den[(np.abs(su)<LW/2+14)&(sv<70)&(sv>-90)]=0; den*=np.clip(1.6-slope,0,1); ok=(r.random(n)<den*.85)&(z>4); cam0=PC-DV*575; ok&=np.hypot(*(p-cam0).T)>205
    for F in (F0,3570,F1): pass
    k=camera(F0,_z0); c=WD.camera(k,W); k2=WD.camera(camera(F1,_z0),W); vis=np.zeros(n,bool)
    for cc in (c,k2): v=np.concatenate([p,(z+6)[:,None]],1)-cc[:3]; d=v@cc[3:6]; x=v@cc[6:9]/np.maximum(d,1)/cc[12]; vis|=(d>60)&(np.abs(x)<1080)
    ok&=vis; p,z=p[ok],z[ok]; m=len(p); O=[]
    s_=r.uniform(9.,20.,m); ya=r.uniform(0,6.283,m); w_=r.uniform(.85,1.2,m); kind=r.integers(0,5,m); V,NN,CC=[],[],[]
    for g in range(5):
        T,N,C=fir(g+3); i=np.where(kind==g)[0]; c_,sn=np.cos(ya[i])[:,None,None],np.sin(ya[i])[:,None,None]; S_=s_[i][:,None,None]; w=w_[i][:,None,None]
        V.append(np.stack([(T[None,...,0]*c_-T[None,...,1]*sn)*S_*w+p[i,0][:,None,None],(T[None,...,0]*sn+T[None,...,1]*c_)*S_*w+p[i,1][:,None,None],T[None,...,2]*S_+z[i][:,None,None]-.5],-1).reshape(-1,3,3)); x=N[None,...,0]*c_-N[None,...,1]*sn; NN.append(np.stack([x,N[None,...,0]*sn+N[None,...,1]*c_,np.broadcast_to(N[None,...,2],x.shape)],-1).reshape(-1,3,3)); CC.append(np.broadcast_to(C[None],(len(i),*C.shape)).reshape(-1,3,3)*r.uniform(.8,1.15,len(i)).repeat(len(T))[:,None,None])
    V,NN,CC=[np.concatenate(q).astype(np.float32) for q in (V,NN,CC)]; print(m,'trees',len(V),'triangles'); return V,NN,CC
_z0=None
class Isle:
    def __init__(s):
        r=lambda d,i:np.asarray(np.load(f'{LAB}world_{d}/mip{i}.npy',mmap_mode='r')); s.A=tuple(r('sun',i) for i in range(7)); s.B=tuple(r('shade',i) for i in range(7)); s.h=np.load(LAB+'world_sun/h.npy'); s.cl=np.load(LAB+'world_sun/cloud.npy'); s.vol=np.load(LAB+'world_sun/vol.npy')
# ---------------------------------------------------------------- the sign on the hill
FO=LAB+'fonts/Archivo.ttf'; K_=LW/60.; RED=(.60,.040,.028)
def sign():
    f=Face(FO,wght=760,wdth=108); g=Face(FO,wght=860,wdth=88); b,wb=f.line('OF 2027',.05); a,wa=g.line('FIRST SUNRISE',.085); hb,ha=60./wb,60./wa; gap=.18*ha+.9; B=solid(b,hb,0,0,2.3,RED,snow=.7,seed=2); A=solid(a,ha,0,hb+gap,1.9,RED,snow=.5,seed=3)
    lo,hi=B[0][...,0].min(1),B[0][...,0].max(1); o=np.argsort(lo); e=[]
    for q in o:
        if e and lo[q]<=e[-1][1]+.05: e[-1][1]=max(e[-1][1],float(hi[q]))
        else: e.append([float(lo[q]),float(hi[q])])
    zero=sum(e[3])/2; print('rows %.0f and %.0f m, letters of the lower row at'%(ha*K_,hb*K_),[[round(x,1) for x in q] for q in e],'zero at',round(zero,1))
    v,n,c=[np.concatenate([A[i],B[i]]) for i in range(3)]; k=n[:,0,2]>-.9; v,n,c=fine(v[k],n[k],c[k],.9); c=frost(v,n,c,(hb+gap*.5,hb+gap+ha)); side=(np.abs(n[...,2:3])<.5)&((c.max(-1)-c.min(-1))[...,None]>.1); c=np.where(side,c*.50,c).astype(np.float32); T=np.array([*TD,0.]); N=np.array([*NF,0.]); U=np.array([0,0,1.])
    g_=lambda p:((p[...,:1]-30.)*T+p[...,1:2]*U+p[...,2:3]*N); return (g_(v)*K_+np.array([*PC,Z0-1.5])).astype(np.float32),(n[...,:1]*T+n[...,1:2]*U+n[...,2:3]*N).astype(np.float32),c,(np.array([*PC,Z0-1.5])+(zero-30)*K_*T+hb*K_*.5*U)
_S=None
def ready():
    global _S
    if _S is None:
        v,n,c,z=sign(); el=math.radians(5.); a=math.radians(AZ); sun=(math.sin(a)*math.cos(el),math.cos(a)*math.cos(el),math.sin(el)); s=Scene(W,H,sun=sun,sun_rgb=(5.2,2.9,1.25),sky_rgb=(.46,.42,.60),gnd_rgb=(.42,.36,.50),shadow=(4096,LW*.62)); s.c0=np.float32([*PC,Z0+60]); eye=np.array([*(PC-DV*600),250.]); lit=s.light(v,n,c,eye,bias=2.2,back=.05); sk=lit.copy(); sh=np.empty_like(lit); from studio.raster import shade; shade(v,n,c,s.S,np.zeros(3,np.float32),s.sky,s.gnd,np.float32(eye),0.,sh); I=Isle(); globals().__setitem__('_z0',z); tv,tn,tc=wood(I.h); tl=np.empty((len(tv),3,6),np.float32); shade(tv,tn,tc,s.S,s.sun_rgb*.30,s.sky*1.05,s.gnd*.9,np.float32(eye),.35,tl); hi=np.clip((tv[...,2:3]-205)/40,0,1); far=np.linalg.norm(np.concatenate([tv,v])-np.float32([*(PC-DV*640),250.]),axis=-1)[...,None]; _S=(s,np.concatenate([tv,v]),np.concatenate([tl[...,:3]+tl[...,3:]*hi,lit[...,:3]]),np.concatenate([tl[...,:3],sh[...,:3]]),z,I,far.astype(np.float32),len(tv))
    return _S
# ---------------------------------------------------------------- time
def sun_el(F): t=(F-F0)/60.; return float(np.interp(t,[0,1.2,3.33,6.],[-1.05,-.35,1.75,2.35])) if False else -1.05+2.85*ss(t,-.6,4.1)+.10*max(t-3.4,0)
def camera(F,z):
    t=(F-F0)/60.; d=575+235*math.exp(-t/1.9); ec=1.75-2.6*(1-ss(t,-.4,3.3)); lat=-150*(1-ss(t,-.8,3.45)); p=z[:2]-DV*d+RV*lat; alt=z[2]-d*math.tan(math.radians(ec)); to=PC+TD*(7+10*ss(t,0,3.4))-p; yaw=math.degrees(math.atan2(to[0],to[1])); return dict(x=float(p[0]),y=float(p[1]),alt=float(alt),pitch=.2-1.6*(1-ss(t,-.4,3.3)),yaw=yaw,fov=62.)
PRE=dict(hs=(1.55,.70,.36),hf=(.66,.44,.62),ze=(.15,.21,.50),cs=(1.15,.52,.40),ca=(.40,.34,.52)); POST=dict(hs=(2.2,1.15,.46),hf=(.92,.62,.70),ze=(.20,.34,.76),cs=(1.42,.84,.48),ca=(.48,.42,.60))
def look(F):
    u=float(ss(F,3540,3700)); e=sun_el(F); k={a:tuple(np.array(PRE[a])*(1-u)+np.array(POST[a])*u) for a in PRE}; k['sun']=(AZ,e); L=WD.look(k); v=float(ss(e,-.75,.7)); L[14:17]*=.30+.70*v; return L,e,v
rng=np.random.default_rng(4); FL=rng.random((900,3)); FS=rng.random((900,3))
def flakes(F,sx,sy):
    P=[]
    for dq in (-.28,.28):
        t=(F-F0+dq)/60.; p=FL*np.array([44.,26.,40.])+np.array([.6,.9,-1.1])*t*1.2+np.stack([.35*np.sin(t*1.2+FS[:,0]*6.3),.18*np.sin(t*1.7+FS[:,1]*6.3),0*t+FS[:,1]*0],1); p=p%np.array([44.,26.,40.])-np.array([22.,13.,0.]); P.append(p)
    a,b=P; z0,z1=a[:,2]+1.6,b[:,2]+1.6; f=1600.; q=np.stack([960+f*a[:,0]/z0,540+f*a[:,1]/z0,960+f*b[:,0]/z1,540+f*b[:,1]/z1,z0,.8+1.8*FS[:,2]**4,np.clip((42-z0)/8,0,1)],1); ok=np.abs(q[:,0]-q[:,2])+np.abs(q[:,1]-q[:,3])<60; return q[ok&(q[:,0]>-40)&(q[:,0]<W+40)&(q[:,1]>-40)&(q[:,1]<H+40)].astype(np.float32)
EXPO=.60
def lines():
    """the last words on the snow in the shade: (mask, soft shadow, colour picture, first frame)"""
    from PIL import Image,ImageDraw,ImageFont; O=[]
    for txt,size,axes,track,y,c0,c1,f in (('THANKS FOR WATCHING',40,(640,104),.20,838,(1.,.97,.93),(1.,.97,.93),3690),(os.environ.get('NICK','XZ'),112,(900,118),.055,926,(1.,.20,.09),(1.,.62,.12),3702),('FOLLOW FOR MORE',40,(640,104),.20,1012,(1.,.97,.93),(1.,.97,.93),3714)):
        k=3; F_=ImageFont.truetype(FO,size*k); F_.set_variation_by_axes([axes[0],axes[1]]) if [a_['name'] for a_ in F_.get_variation_axes()][0] in (b'Weight','Weight') else F_.set_variation_by_axes([axes[1],axes[0]]); X=[0.]
        for i,ch in enumerate(txt): X.append(X[-1]+F_.getlength(ch)+track*size*k)
        w=X[-1]-track*size*k; im=Image.new('L',(W*k,int(size*2.4)*k)); d=ImageDraw.Draw(im); [d.text((W*k/2-w/2+x,im.height/2),ch,255,font=F_,anchor='lm') for x,ch in zip(X,txt)]
        a=cv2.resize(np.array(im),(W,int(size*2.4)),interpolation=cv2.INTER_AREA).astype(np.float32)/255; m=np.zeros((H,W),np.float32); y0=int(y-a.shape[0]/2); y1=min(y0+a.shape[0],H); m[y0:y1]=a[:y1-y0]; sh=cv2.GaussianBlur(m,(0,0),size*.22)*.55; g=np.clip((np.arange(W)-(W/2-w/2/k))/(w/k),0,1)[None,:,None]; col=np.float32(c0)*(1-g)+np.float32(c1)*g; O.append((m[...,None],sh[...,None],col.astype(np.float32),f))
    return O
_L=None
def lettered(g,F):
    global _L
    if F<3690: return g
    if _L is None: _L=lines()
    for m,sh,c,f in _L:
        u=float(ss(F,f,f+20))
        if u>0: g=g*(1-sh*u*.55); g=g*(1-m*u)+c**1.6*m*u*.92
    return g
def frame(F,moments=6,K=4,clouds=.16):
    s,v,ls,la,z,I,far,nt=ready(); L,e,vis=look(F); cams=[camera(F+((k+.5)/K-.5)*.55,z) for k in range(K)]; C=np.stack([WD.camera(c,W) for c in cams]); cm=WD._cover(I.cl,clouds,900.+14*(F-F0)/60.,np.zeros((0,4),np.float32)); g=np.empty((H,W,3),np.float32); sk=np.empty((H,W),np.float32); iz=np.empty((H,W),np.float32); hz=5.5e-5; zt=float(330-420*ss(F,3575,3715))
    ground(g,sk,iz,W,H,C,I.h,I.cl,I.A,I.B,4096.,L,cm,hz,F,zt,55.,s.buf,s.half,s.c0,s.S,s.U,s.V,.92)
    w,h=W//3,H//3; c=np.empty((h,w,4),np.float32); WD._clouds(c,w,h,C,cm,I.vol,L,hz,900.+14*(F-F0)/60.,F,3.); c=cv2.resize(cv2.GaussianBlur(c,(0,0),1.1),(W,H),interpolation=cv2.INTER_CUBIC); c[...,3]=1-(1-c[...,3])*sk; g=np.maximum(g*c[...,3:]+c[...,:3]*sk[...,None],0)
    k=camera(F,z); q=WD.camera(k,W).astype(np.float64); d=np.array(WD.sun_dir(AZ,e),np.float64); zf=d@q[3:6]; f=1/q[12]; sx,sy=W/2+f*(d@q[6:9])/zf,H/2-f*(d@q[9:12])/zf
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32); r=np.hypot(xx-sx,yy-sy); RS=22.; disc=(1-ss(r,RS-1.2,RS+1.2))*sk*np.clip(c[...,3]*1.3-.1,0,1); hot=float(ss(e,-.6,1.4)); sc=np.float32([9.,4.6,1.5])*(1-hot)+np.float32([11.,8.2,4.6])*hot; hal=(np.exp(-r/46.)*.9+np.exp(-r/170.)*.42)*(.35+.65*vis); sky=sk*c[...,3]
    g+=disc[...,None]*sc+(hal*sky)[...,None]*np.float32([1.5,.82,.34])
    cv=[]
    for i in range(moments): c_=WD.camera(camera(F+((i+.5)/moments-.5)*.55,z),W).astype(np.float32); cv.append((c_[:3],np.stack([c_[6:9],-c_[9:12],c_[3:6]]),1/c_[12],1/c_[12],W/2,H/2))
    u=float(ss(e,-.55,.9)); fog=np.array(WD._sky(q[3],q[4],.02,L),np.float32)*.92; air=1-np.exp(-6e-5*far); col,cov,_=s.frame([(v,(la+(ls-la)*u)*(1-air)+fog*air)],cv,iz); cov=cov[...,None]; g=g*(1-cov)+col
    # beams of the sun between the letters
    m=cv2.resize(sky*(1-cov[...,0]),(480,270),interpolation=cv2.INTER_AREA); X,Y=sx/4,sy/4; dd=np.hypot(xx[:270,:480]-X,yy[:270,:480]-Y); a=(m*(np.exp(-dd/16)*1.5+np.exp(-dd/52)*.5)).astype(np.float32)
    for i in range(7): t=1-.50*.55**i; a=.5*a+.5*cv2.warpAffine(a,np.float32([[t,0,X*(1-t)],[0,t,Y*(1-t)]]),(480,270),flags=cv2.INTER_LINEAR)*1.04
    a=cv2.resize(cv2.GaussianBlur(a,(0,0),1.3),(W,H),interpolation=cv2.INTER_LINEAR); g+=a[...,None]*np.float32([1.7,.92,.40])*(.25+1.15*vis)
    g*=EXPO; M=np.zeros((H,W),np.float32); AT.strew(flakes(F,sx,sy),M,-999.,-999.,1.,1.); M=M[...,None]*.85; near=np.exp(-r/420.)[...,None]; g=g*(1-M)+M*(np.float32([.62,.55,.66])*(1-near)+np.float32([1.25,.98,.66])*near)
    lum=g@np.float32([.2126,.7152,.0722]); g=np.maximum(lum[...,None]+(g-lum[...,None])*1.12,0); b=cv2.resize(g,(480,270),interpolation=cv2.INTER_AREA); y=b@np.float32([.2126,.7152,.0722]); b=b*ss(y,.45,1.2)[...,None]; b=np.minimum(b,4.); G=0
    for sg,am in ((2.5,.20),(9,.20),(28,.20),(70,.20)): G=G+cv2.GaussianBlur(b,(0,0),sg)*am
    g=lettered(g,F)
    return AT.fin(np.ascontiguousarray(g.astype(np.float32)),np.ascontiguousarray(cv2.resize(G,(W,H),interpolation=cv2.INTER_LINEAR).astype(np.float32)),1.,AT.VIG[...,0],np.roll(AT.GR[F%5],(F*37%H,F*91%W),(0,1)),AT.TONE)
if __name__=='__main__':
    import time
    if sys.argv[1]=='still':
        O=[]; c,w=int(sys.argv[3]),int(sys.argv[4])
        for F in map(int,sys.argv[5:]): t=time.time(); o=frame(F); print(F,'%.1fs'%(time.time()-t),flush=True); cv2.imwrite(f'projects/ny27/at/t/d{F}.png',o[...,::-1]); g=cv2.resize(o[...,::-1],(w,int(w*9/16)),interpolation=cv2.INTER_AREA); cv2.putText(g,str(F),(8,24),0,.7,(0,255,255),2); O.append(g)
        while len(O)%c: O.append(O[0]*0)
        cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[i:i+c]) for i in range(0,len(O),c)]),[1,90])
    else:
        a,b=int(sys.argv[2]),int(sys.argv[3]); o=f'projects/ny27/at/pc/{a:05d}.mkv'; p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','60','-i','-','-c:v','libx264','-preset','ultrafast','-crf','9','-pix_fmt','yuv444p','-threads','1',o+'.tmp.mkv'],stdin=subprocess.PIPE)
        for F in range(a,b): p.stdin.write(frame(F).tobytes())
        p.stdin.close(); p.wait(); os.replace(o+'.tmp.mkv',o)
