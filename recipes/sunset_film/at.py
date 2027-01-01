"""The film frame by frame. python at.py still out.jpg cols w F F F ... | python at.py piece F0 F1 (writes pc/F0.mkv)"""
import sys,os,math; sys.path[:0]=['projects/ny27/at']; from base import *; from clock import *; from cap7 import fix as one_caption; from numba import njit; import bright
T_='projects/ny27/at/t/'; FX,FY=990.,1210.; TRK=np.load(T_+'trk.npy'); HUD=np.load('projects/ny27/tmp/hud.npz')['T'].astype(np.float32); HUD=cv2.resize(1-HUD,(W,H)); HUDM=cv2.GaussianBlur(ss(HUD,.10,.34).astype(np.float32),(0,0),1.); PANO=np.load(T_+'sky.npy')
# ---------------------------------------------------------------- light of the evening
TM=dict(#    shadows           lights          sky above       horizon         cloud light     cloud shade     sun             glow          expo contr bloom snow
 gold =((.78,.88,1.24),(1.27,.97,.72),(.28,.50,1.02),(1.35,.88,.50),(1.40,.90,.56),(.66,.52,.62),(3.4,2.2,1.1),(1.,.80,.56),1.08,1.,.20,(1.15,1.05,.95)),
 pink =((.82,.78,1.24),(1.22,.93,.98),(.34,.42,1.02),(1.38,.74,.66),(1.42,.72,.70),(.62,.46,.68),(3.4,1.6,1.1),(1.,.70,.74),1.04,1.,.20,(1.15,1.0,1.05)),
 viol =((.72,.74,1.28),(1.12,.92,1.18),(.26,.30,.94),(1.22,.60,.88),(1.30,.58,.90),(.48,.38,.72),(3.0,1.2,1.2),(.90,.68,1.),1.02,1.,.20,(1.05,1.0,1.12)),
 blue =((.50,.78,1.34),(.82,.98,1.28),(.14,.28,.80),(.74,.80,1.26),(.90,.84,1.22),(.34,.40,.74),(1.0,.8,1.2),(.70,.82,1.),1.04,1.,.20,(1.0,1.05,1.15)),
 night=((.42,.72,1.36),(.72,.95,1.36),(.07,.15,.52),(.42,.56,1.12),(.56,.68,1.12),(.18,.25,.56),(0.,0.,0.),(.64,.80,1.),1.07,1.,.20,(.95,1.02,1.18)),
 dawn =((1.04,.94,.88),(1.34,1.03,.66),(.36,.55,1.00),(1.50,1.02,.58),(1.60,1.08,.68),(.72,.58,.68),(3.6,2.4,1.3),(1.,.78,.48),1.44,1.,.34,(1.2,1.1,1.0)))
for _k,_v in TM.items(): TM[_k]=tuple(tuple(np.float32(_v[i])/float(np.float32(_v[i])@LUM)) for i in (0,1))+_v[2:]      # a tint never takes light away
def pal(d):
    """weights {time: part} -> one row of numbers"""
    s=sum(d.values()); q=sum(np.concatenate([np.atleast_1d(np.float32(x)) for x in TM[n]])*(v/s) for n,v in d.items()).astype(np.float32); return np.concatenate([q,np.zeros(34-len(q),np.float32)])
#  from this film frame on (the change starts at the kill and runs outwards from the enemy)
STEP=[(0,dict(gold=1))]+[(KILL[k],d) for k,d in dict(k1=dict(gold=.62,pink=.38),k2=dict(pink=1.),k3=dict(pink=.35,viol=.65),k4=dict(viol=1),k5=dict(viol=.55,blue=.45),k6=dict(viol=.18,blue=.82),k7=dict(blue=1),k8=dict(blue=.5,night=.5),k9=dict(night=1),k10=dict(dawn=1)).items()]
# scene: horizon (source frame, y), sun (source frame, x, y) or None, frost, snow in the air, farthest flake, sky on/off, indoor shafts
SC=dict(A=dict(hor=378,sun=((0,378,1235,120),(412,700,430,300)),sky=(222,824),snow=0.,far=26.),C=dict(hor=1190,sun=None,sky=(860,1256),snow=.50,far=7.),D=dict(hor=1535,sun=((0,1535,905,335),),sky=(1303,1660),snow=.60,far=9.),
 E=dict(hor=1905,sun=((0,2020,1180,335),),sky=(1714,2045),snow=.62,far=10.),F=dict(hor=2300,sun=None,sky=None,snow=0.,far=9.,shaft=(.42,.90)),G=dict(hor=3300,sun=None,sky=None,snow=.6,far=7.,shaft=(.45,.88)),H=dict(hor=3528,sun=None,sky=(3526,3712),snow=.6,far=8.,shaft=(-.40,.90)))
# height of the horizon in the picture, read by eye at these source frames; between them the skyline's own motion counts
HZ=dict(A={58:-900,230:-420,300:201,340:329,378:250,410:-5,440:243,466:228,482:232,500:228,516:210,524:-25,560:-200,640:-200,656:-30,664:45,672:215,684:262,700:342,730:322,760:85,794:75,814:100,823:105},
 C={875:60,1010:150,1190:330,1250:60,1300:60},D={1303:255,1318:262,1340:268,1360:268,1390:300,1410:300,1430:320,1460:460,1490:458,1535:372,1560:300,1590:-60,1630:30,1641:40},
 E={1675:240,1716:240,1740:262,1770:355,1800:362,1830:508,1845:503,1905:262,1930:365,1960:385,1990:395,2025:385,2044:385},H={3526:330,3590:340,3610:190,3630:105,3650:190,3670:320,3690:405,3700:395,3712:460})
_cm=np.load(T_+'cam.npz'); YAW,PIT,FLAT=_cm['yaw'],_cm['pit'],_cm['flat']; HZ={n:(np.array(sorted(d)),np.array([-math.atan((540-d[k])/FY)-PIT[k] for k in sorted(d)])) for n,d in HZ.items()}
def ang(A,q): i=int(q); u=q-i; i2=min(i+1,len(A)-1); return A[min(i,len(A)-1)]*(1-u)+A[i2]*u
def view(n,q):
    """azimuth of the middle and height of the middle over the horizon, radians"""
    a=float(ang(YAW,q)-YAW[SC[n]['hor']])
    if n not in HZ or (n=='H' and q>3712): return a,float(-math.atan(120/FY)+ang(FLAT,q))
    return a,float(ang(PIT,q)+np.interp(q,*HZ[n]))
def sunat(n,q):
    s=SC[n]['sun']
    if s is None: return None
    s=[x for x in s if q>=x[0]][-1]; a,t=view(n,s[1]); return a+math.atan((s[2]-960)/FX),t+math.atan((540-s[3])/FY)
# ---------------------------------------------------------------- source frames, the living blur
class Get:
    def __init__(s,n=6): s.c={}; s.g={}; s.f={}; s.n=n      # n pictures are read in one go
    def __call__(s,k):
        if k not in s.c:
            a=max(k-2,0)
            for i,f in enumerate(rd(a,min(a+s.n,4162))): s.c[a+i]=one_caption(f,a+i).copy()
            for j in [j for j in s.c if j<k-4 or j>k+s.n+2]: s.c.pop(j)
        return s.c[k]
    def grey(s,k):
        if k not in s.g: s.g[k]=cv2.resize(cv2.cvtColor(s(k),cv2.COLOR_RGB2GRAY),(960,540),interpolation=cv2.INTER_AREA); [s.g.pop(j) for j in list(s.g) if abs(j-k)>5]
        return s.g[k]
    def flow(s,k):
        if k not in s.f: s.f[k]=DIS.calc(s.grey(k),s.grey(k+1),None); [s.f.pop(j) for j in list(s.f) if abs(j-k)>4]
        return s.f[k]
DIS=cv2.DISOpticalFlow_create(1); LUT=np.power(np.arange(256)/255.,2.2).astype(np.float32)
@njit(cache=True,fastmath=True)
def shutter(im,V,st,sh,hw,lut,out,ex,ey):
    """average of the picture along its own motion; standing things (st) neither smear nor are smeared over"""
    h,w=im.shape[:2]
    for y in range(h):
        for x in range(w):
            vx,vy=V[y,x,0]+ex,V[y,x,1]+ey; L=math.sqrt(vx*vx+vy*vy)*2*hw; a=st[y,x]
            if (L<1.3 and abs(sh)*math.sqrt(vx*vx+vy*vy)<.3) or a>.985:
                for c in range(3): out[y,x,c]=lut[im[y,x,c]]
                continue
            n=int(min(max(4,L/3.2),34)); r=g=b=0.; W_=1e-6
            for i in range(n):
                s=sh+((i+.5)/n*2-1)*hw; px=min(max(x-vx*s,0.),w-1.001); py=min(max(y-vy*s,0.),h-1.001); ix,iy=int(px),int(py); u,v=px-ix,py-iy; q=1.02-st[iy,ix]
                a0,a1,a2,a3=(1-u)*(1-v)*q,u*(1-v)*q,(1-u)*v*q,u*v*q; p0,p1,p2,p3=im[iy,ix],im[iy,ix+1],im[iy+1,ix],im[iy+1,ix+1]
                r+=a0*lut[p0[0]]+a1*lut[p1[0]]+a2*lut[p2[0]]+a3*lut[p3[0]]; g+=a0*lut[p0[1]]+a1*lut[p1[1]]+a2*lut[p2[1]]+a3*lut[p3[1]]; b+=a0*lut[p0[2]]+a1*lut[p1[2]]+a2*lut[p2[2]]+a3*lut[p3[2]]; W_+=q
            out[y,x,0]=r/W_*(1-a)+lut[im[y,x,0]]*a; out[y,x,1]=g/W_*(1-a)+lut[im[y,x,1]]*a; out[y,x,2]=b/W_*(1-a)+lut[im[y,x,2]]*a
CAPW=dict(k1=312,k2=402,k3=304,k4=336,k5=224,k6=316,k7=378,k8=300,k9=190,k10=262); CAPY=dict(k10=(830,872))      # half width of every kill's caption
def caption(get,F):
    """letters of the kill's caption (bright thin strokes that stand still), full size, or None"""
    K=[k for k,v in KILL.items() if v+(12 if k!='k7' else -26)<=F<v+119 and k in CAPW and src(v)[1]==src(F)[1]]
    if not K: return None
    w=CAPW[K[-1]]+8; y0,y1=CAPY.get(K[-1],(682,722)); x0,x1=960-w,960+w; k=int(round(src(F)[0])); g=np.minimum.reduce([get(j)[y0:y1,x0:x1].min(-1) for j in (max(k-1,0),k,min(k+1,4161))]).astype(np.uint8)
    t=cv2.subtract(g,cv2.morphologyEx(g,cv2.MORPH_OPEN,np.ones((11,11),np.uint8))); m=((t>34)&(g>104)).astype(np.uint8); m=cv2.dilate(m,EL(9)).astype(np.float32); M=np.zeros((H,W),np.float32); M[y0:y1,x0:x1]=m; M[y0-8:y1+8,x0-8:x1+8]=cv2.GaussianBlur(M[y0-8:y1+8,x0-8:x1+8],(0,0),1.6); return M
def strip(F):
    """where the dark strip of the kill's caption lies (it opens in the first frames after the kill and is gone after 112)"""
    M=np.zeros((H,W),np.float32)
    for k,v in KILL.items():
        t=F-v+(32 if k=='k7' else 0)
        if k in CAPW and src(v)[1]==src(F)[1] and 0<=F-v+(32 if k=='k7' else 0) and F-v<114 and k!='k10': w=min((CAPW[k]+42)*min(t/8.,1.),700); M[665:736,int(960-w):int(960+w)]=max(float(M[700,960]),float(ss(t,1,8)*(1-ss(F-v,108,113))))
    return cv2.GaussianBlur(M,(0,0),2.) if M.any() else M
FIRST=(58,825,1303,1663,2045,3525)       # first frame of every take of the recording
def feed(get,F):
    """(plates of the kill feed, their letters), full size, or None: the lines keep their dark ground and their own colours whatever lies behind them"""
    k=int(round(src(F)[0])); y0,y1,x0,x1=436,640,128,800; g=np.minimum.reduce([get(j)[y0:y1,x0:x1].max(-1) for j in (max(k-1,0),k,min(k+1,4161))]).astype(np.uint8)
    t=cv2.subtract(g,cv2.morphologyEx(g,cv2.MORPH_OPEN,np.ones((13,13),np.uint8))); m=((t>30)&(g>112)).astype(np.uint8); r=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,45),np.uint8)); r=cv2.morphologyEx(r,cv2.MORPH_OPEN,np.ones((13,3),np.uint8)); n,lb,st,_=cv2.connectedComponentsWithStats(r); P=np.zeros_like(r)
    for i in range(1,n):
        x,y,w,h,a=st[i]
        if w>170 and 14<h<46 and x<60 and a>.5*w*h and m[y:y+h,x:x+w].mean()>.16: P[max(y+h//2-19,0):y+h//2+20,14:min(x+w+20,x1-x0)]=1
    if not P.any(): return None
    A=np.zeros((H,W),np.float32); L=np.zeros((H,W),np.float32); A[y0:y1,x0:x1]=cv2.GaussianBlur(P.astype(np.float32),(0,0),2.5); L[y0:y1,x0:x1]=cv2.GaussianBlur(cv2.dilate(m&P,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.8); return A,L
def plate(get,F,q,n):
    """light picture for source position q with an open shutter"""
    k=int(round(q)); sh=q-k; lo,hi=[(a,b) for a,b,s,r,m in SEG if a<=F<b][0]; k0=[int(s) for a,b,s,r,m in SEG if a<=F<b][0]; im=calm(get,k); a=k>0 and k not in FIRST; b=k+1<4162 and k+1 not in FIRST
    f1=get.flow(k) if b else None; f0=get.flow(k-1) if a else None; V=(f0+f1)*.5 if f0 is not None and f1 is not None else f1 if f1 is not None else f0
    m=np.hypot(V[...,0],V[...,1]); big=cv2.blur(m,(61,61)); d=np.zeros((540,960),np.float32); g=get.grey(k)
    for j in (k-1,k+1):
        if 0<=j<4162: d=np.maximum(d,cv2.absdiff(g,get.grey(j)).astype(np.float32))
    lit=np.minimum.reduce([cv2.resize(get(j),(960,540),interpolation=cv2.INTER_AREA).max(-1) for j in (max(k-1,0),k,min(k+1,4161))]); d=cv2.blur(d,(3,3)); st=np.maximum(1-ss(d,3.,9.),ss(cv2.blur(lit,(2,2)).astype(np.float32),140,175))*ss(big,1.5,4.); st=np.maximum(st,0).astype(np.float32); V=cv2.resize(V*2,(W,H),interpolation=cv2.INTER_LINEAR); S=np.maximum(cv2.resize(st,(W,H)),HUDM).astype(np.float32); get.cap=caption(get,F)
    if get.cap is not None: S=np.maximum(S,get.cap)
    get.feed=feed(get,F)
    if get.feed is not None: S=np.maximum(S,get.feed[1])
    ex=ey=0.
    for c,(dx,dy) in WHIP.items():
        if c<=F<c+6: e=(1-(F-c)/6.)**2; ex,ey=dx*e,dy*e
    out=np.empty((H,W,3),np.float32); shutter(im,V,S,sh,0. if 199.5<q<221.6 else SHUT(F),LUT,out,ex,ey); return im,out      # the parachute's painted face stays sharp while the camera flies through it
WHIP={1520:(-120.,10.)}
from clock import CUTS
SHUT=lambda F: .12+.40*max([0.]+[1-min(abs(F+.5-c)/7.,1.) for c in CUTS if c<3500])
def calm(get,k):
    """the game's banner flashes white for two frames after the last kill; under the glow it would be a bar of light"""
    im=get(k)
    if k not in (4042,4043): return im
    m=np.zeros((H,W),np.float32); m[748:878,690:1340]=1; m=cv2.GaussianBlur(m,(0,0),5.)[...,None]; z=get(4041).astype(np.float32)
    if k==4043: z=(z+get(4044).astype(np.float32))*.5
    return np.clip(im*(1-m)+z*m+.5,0,255).astype(np.uint8)
# ---------------------------------------------------------------- colour
@njit(cache=True,fastmath=True)
def _s(x,a,b): t=(x-a)/(b-a); t=0. if t<0 else 1. if t>1 else t; return t*t*(3-2*t)
@njit(cache=True,fastmath=True)
def paint(l,A,SK,FR,DS,Rw,tw,p0,p1,cam,sun,pano,calm,out):
    """l light picture, A how much of a pixel is sky, p0 -> p1 the light before and after, wave = (x,y,radius,soft)"""
    h,w=l.shape[:2]; pw=pano.shape[1]; ph=pano.shape[0]; p=np.empty(34,np.float32)
    for y in range(h):
        el=cam[1]+math.atan((540.-y)/1210.)
        for x in range(w):
            r,g,b=l[y,x,0],l[y,x,1],l[y,x,2]
            u,cr_=1.,0.
            if Rw>0:
                z=DS[y,x]/Rw; u=1-_s(z,.55,1.); tp=38.*(max(DS[y,x]/.8-.25,0.)/13.5)**(1/1.9)-1; dt=tw-tp; cr_=(math.exp(-(dt/1.7)**2) if dt<0 else math.exp(-dt/6.5))*max(1-tp/38.,0.)      # lights up as the front comes and fades slowly behind it
            for i in range(34): p[i]=p0[i]+(p1[i]-p0[i])*u
            if calm>0:                                        # the zone paints the edges of the picture blue: make dusk of it
                e=b-1.3*max(r,g)
                if e>0: b-=e*calm; r+=e*calm*.20; g+=e*calm*.13
            R,G,B=math.sqrt(max(r,0)),math.sqrt(max(g,0)),math.sqrt(max(b,0)); mx=max(R,G,B); mn=min(R,G,B); c=mx-mn; L=.30*R+.59*G+.11*B; f=FR[y,x,0]*p[30]*(1-_s(c/(mx+1e-5),.80,.95)*_s(mx,.6,.9))
            if f>0:
                q=FR[y,x,2]+(L-FR[y,x,2])*.58; q=q+(.40*_s(q,.08,.42)+.14)*(1-q); r+=((q*.965)**2-r)*f; g+=((q*.985)**2-g)*f; b+=((q*1.02)**2-b)*f
            ol=FR[y,x,1]*(1-f)                                  # olive plaster turns to warm sandstone
            r*=1+.05*ol; g*=1-.16*ol; b*=1+.42*ol
            Y=.2126*r+.7152*g+.0722*b; k=_s(math.sqrt(Y),.10,.80); m=min((Y/.20+1e-4)**(p[25]-1.),2.)*p[24]
            sat=max(_s(c/(mx+.05),.45,.8)*_s(mx,.12,.3)*.55,(_s(c/(mx+.04),.16,.42)*_s(mx,.05,.16)*.62 if R>B else 0.))*(1-f)              # strong colours of things keep themselves
            tr=p[0]+(p[3]-p[0])*k; tg=p[1]+(p[4]-p[1])*k; tb=p[2]+(p[5]-p[2])*k; R=r*m*(tr+(1.05-tr)*sat); G=g*m*(tg+(1.-tg)*sat); B=b*m*(tb+(1.-tb)*sat)
            y2=.2126*R+.7152*G+.0722*B; R=y2+(R-y2)*1.10; G=y2+(G-y2)*1.10; B=y2+(B-y2)*1.10
            a=A[y,x]
            if a>.003:
                az=cam[0]+math.atan((x-960.)/990.); e=max(el,0.); t=1-math.exp(-e/.16); cr=p[9]*(1-t)+p[6]*t; cg=p[10]*(1-t)+p[7]*t; cb=p[11]*(1-t)+p[8]*t
                fx=((az+cam[2])/(2*math.pi))%1.*pw; fy=min(max((e*180/math.pi-.7)/46*ph,0.),ph-1.001); ix,iy=int(fx),int(fy); uu,vv=fx-ix,fy-iy; ix=min(ix,pw-1); jx=(ix+1)%pw
                D=(pano[iy,ix,0]*(1-uu)+pano[iy,jx,0]*uu)*(1-vv)+(pano[iy+1,ix,0]*(1-uu)+pano[iy+1,jx,0]*uu)*vv; Q=(pano[iy,ix,1]*(1-uu)+pano[iy,jx,1]*uu)*(1-vv)+(pano[iy+1,ix,1]*(1-uu)+pano[iy+1,jx,1]*uu)*vv
                D*=.88*_s(e,.0,.05); sg=0.
                if sun[2]>0:
                    da=(az-sun[0]+math.pi)%(2*math.pi)-math.pi; an=math.hypot(da,e-sun[1]); sg=math.exp(-an/.20)*.55+math.exp(-(an/.075)**2)*.8; near=math.exp(-an/.45)
                else: near=.25
                s_=min(Q*1.15,1.); lr=p[12]*(.55+.75*near); lg=p[13]*(.55+.75*near); lb=p[14]*(.55+.75*near)
                cr+=(lr*(1-s_)+p[15]*s_-cr)*D; cg+=(lg*(1-s_)+p[16]*s_-cg)*D; cb+=(lb*(1-s_)+p[17]*s_-cb)*D
                if sun[2]>0:
                    dk=1-_s(an,.018,.024); cr+=p[18]*(sg*.42+dk*2.); cg+=p[19]*(sg*.42+dk*2.); cb+=p[20]*(sg*.42+dk*2.)
                cr*=.62; cg*=.62; cb*=.62; R+=(cr*min(l[y,x,0]/SK[y,x,0],1.6)-R)*a; G+=(cg*min(l[y,x,1]/SK[y,x,1],1.6)-G)*a; B+=(cb*min(l[y,x,2]/SK[y,x,2],1.6)-B)*a
            if cr_>.01: q=1+cr_*p[33]; R=R*q+.05*cr_*p[33]*p[3]; G=G*q+.05*cr_*p[33]*p[4]; B=B*q+.05*cr_*p[33]*p[5]
            out[y,x,0]=max(R,0.); out[y,x,1]=max(G,0.); out[y,x,2]=max(B,0.)
def rime(l,k):
    """(rime, olive plaster) for every pixel"""
    g=np.sqrt(cv2.resize(l,(960,540),interpolation=cv2.INTER_AREA)); O=[]
    for sg in (1.5,5.):
        q=cv2.GaussianBlur(g,(0,0),sg); mx,mn=q.max(-1),q.min(-1); c=mx-mn+1e-5; R,G,B=q[...,0],q[...,1],q[...,2]; hu=60*np.where(mx==R,(G-B)/c,np.where(mx==G,2+(B-R)/c,4+(R-G)/c)); sa=c/(mx+1e-5)
        O.append(ss(hu,43.,56.)*(1-ss(hu,122.,140.))*ss(sa,.07,.21)*k if sg<2 else ss(hu,28.,38.)*(1-ss(hu,56.,68.))*ss(sa,.22,.42))
    O.append(cv2.GaussianBlur(g@np.float32([.30,.59,.11]),(0,0),4.)); return cv2.resize(np.dstack(O).astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR)
EDGE=np.load(T_+'edge.npy'); EL=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n)); HUD5=cv2.resize(HUDM,(960,540),interpolation=cv2.INTER_AREA)>.15
def skyof(l,n,q,th):
    """(where the sky is, colour of the old sky)"""
    s=SC[n]['sky']
    if s is None or not s[0]<=q<=s[1]: return None
    g=np.sqrt(cv2.resize(l,(960,540),interpolation=cv2.INTER_AREA)); mx,mn=g.max(-1),g.min(-1); L=g@np.float32([.3,.59,.11]); b=cv2.GaussianBlur(g,(0,0),3.); yh=540-math.tan(-th)*FY; y=np.arange(540,dtype=np.float32)*2; reg=(1-ss(y,yh-14,yh+46))[:,None]*np.ones((1,960),np.float32)
    core=(L>(.52 if n=='E' else .60))&((mx-mn)/(mx+.02)<(.42 if n=='E' else .24))&(reg>.5)
    if n=='E':
        e=EDGE[int(q)]
        x=np.arange(960)[None]*2.; core&=(b[...,2]-b[...,1])>.004
        if e[0]>-900: core&=x>e[0]+(e[1]-e[0])*y[:,None]/800+4
    else: core&=(b[...,2]-b[...,0])>.006
    c=core.astype(np.uint8); c=cv2.morphologyEx(c,cv2.MORPH_OPEN,EL(3)); near=cv2.blur(c.astype(np.float32),(81,81)); up=(y<yh-70)[:,None]; c[((HUD5&(near>.22))|((L>.74)&((mx-mn)/(mx+.02)<.14)&(near>(.03 if n=='D' else .22))))&up]=1; c=cv2.morphologyEx(c,cv2.MORPH_CLOSE,EL(9)); n_,lb,st,_=cv2.connectedComponentsWithStats(c); keep=st[:,4]>260; keep[0]=False; c=keep[lb].astype(np.uint8)
    if n=='D':      # the pale reflection inside the lens is sky as well: grow over even, colourless ground that touches it
        al=((L>.64)&((mx-mn)/(mx+.02)<.08)&(np.abs(cv2.GaussianBlur(L,(0,0),1.)-cv2.GaussianBlur(L,(0,0),4.))<.022)&up)|(c>0); n_,lb=cv2.connectedComponents(al.astype(np.uint8)); cnt=np.bincount(lb[c>0],minlength=n_); cnt[0]=0; c=(cnt>260)[lb].astype(np.uint8); c=cv2.morphologyEx(c,cv2.MORPH_CLOSE,EL(9))
    w=cv2.resize((core&(c>0)).astype(np.float32),(240,135),interpolation=cv2.INTER_AREA); z=cv2.resize(l,(240,135),interpolation=cv2.INTER_AREA); w=np.where(w>.8,w,0).astype(np.float32); B=lambda v:cv2.GaussianBlur(v,(0,0),14); d=B(w)+1e-5; S_=np.stack([B(z[...,i]*w)/d for i in range(3)],-1); S_=np.where(d[...,None]>2e-3,S_,np.float32([.50,.53,.55])); S_=cv2.resize(S_.astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR)
    m=cv2.GaussianBlur(cv2.dilate(c,EL(7)).astype(np.float32),(0,0),1.8)*reg
    if n=='E':
        if e[0]>-900: m=m*ss(x-(e[0]+(e[1]-e[0])*y[:,None]/800),0.,6.)
    return cv2.resize(m.astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR),S_
# ---------------------------------------------------------------- snow in the air
rng=np.random.default_rng(7); NF=9000; FL=rng.random((NF,3)); FS=rng.random((NF,4)); BX=np.array([26.,13.,26.])
SPD=np.clip(cv2.GaussianBlur(cv2.medianBlur(np.nan_to_num(TRK[:,3]).astype(np.float32)[None],5),(0,0),9)[0]*1500,0,5.5)
CAMZ=np.zeros((4162,3))
for k in range(1,4162):
    v=SPD[k-1]; a=YAW[k]-YAW[SC['A' if k<825 else 'C' if k<1303 else 'D' if k<1663 else 'E' if k<2045 else 'F' if k<2690 else 'G' if k<3525 else 'H']['hor']]; d=np.array([math.sin(a)*v,0,math.cos(a)*v])/60.
    if k<206: d=np.array([0.,-5.2,1.2])/60.
    CAMZ[k]=CAMZ[k-1]+d
def flakes(F,q,n,kill):
    """camera-space ends of every streak: x0,y0,x1,y1,depth,size,shine"""
    R=[]; tt=F/60.
    for dq in (-.28,.28):
        t=tt+dq/60; qq=min(max(q+dq,0),4161); c=np.array([ang(CAMZ[:,i],qq) for i in range(3)]); w=np.array([.45,-.95,-.2]); p=FL*BX+w*t+np.stack([.30*np.sin(t*1.3+FS[:,0]*6.3),.12*np.sin(t*1.9+FS[:,1]*6.3),.30*np.cos(t*1.1+FS[:,2]*6.3)],1)
        p=(p-c+BX/2)%BX-BX/2; a,th=view(n,qq); p=p if kill is None else p+blow(p,kill,dq,n,qq); ca,sa=math.cos(a),math.sin(a); X=p[:,0]*ca-p[:,2]*sa; Z=p[:,0]*sa+p[:,2]*ca; ct,st=math.cos(th),math.sin(th); Y=p[:,1]*ct-Z*st; Z=p[:,1]*st+Z*ct; R.append((X,Y,Z))
    (X0,Y0,Z0),(X1,Y1,Z1)=R; ok=(Z0>.45)&(Z1>.45)&(np.abs(X1-X0)<3)&(np.abs(Y1-Y0)<3)&(Z0<SC[n]['far']); x0,y0=960+FX*X0/np.maximum(Z0,.3),540-FY*Y0/np.maximum(Z0,.3); x1,y1=960+FX*X1/np.maximum(Z1,.3),540-FY*Y1/np.maximum(Z1,.3); ok&=(np.maximum(x0,x1)>-60)&(np.minimum(x0,x1)<W+60)&(np.maximum(y0,y1)>-60)&(np.minimum(y0,y1)<H+60)
    fade=(1-ss(Z0,SC[n]['far']*.8,SC[n]['far'])); return np.stack([x0,y0,x1,y1,Z0,.40+2.1*FS[:,3]**6,fade],1)[ok].astype(np.float32)
def blow(p,kill,dq,n,q):
    """the shot drives the snow away from the man who falls"""
    k,F0,t=kill; t=t+dq; z=ZE[k]; k0=KSRC[k]; a,th=view(n,k0); v=np.array([(KPOS[k][0]-960)/FX*z,(540-KPOS[k][1])/FY*z,z]); ct,st=math.cos(th),math.sin(th); v=np.array([v[0],v[1]*ct+v[2]*st,-v[1]*st+v[2]*ct]); ca,sa=math.cos(a),math.sin(a); e=np.array([v[0]*ca+v[2]*sa,v[1],-v[0]*sa+v[2]*ca])+np.array([CAMZ[k0,i]-ang(CAMZ[:,i],q) for i in range(3)]); d=p-e; r=np.sqrt((d**2).sum(1))+.05; return d/r[:,None]*(2.4*np.exp(-r/2.2)*(1-math.exp(-max(t,0)/6.))*math.exp(-max(t,0)/45.))[:,None]
@njit(cache=True,fastmath=True)
def strew(P,A,cx,cy,rx,ry):
    h,w=A.shape
    for i in range(len(P)):
        x0,y0,x1,y1,z,s,fd=P[i]; r=.0056*990/z*s; c=.0056*990*abs(1/z-1/4.5); R=math.sqrt(r*r+c*c)+.35; al=min(1.,(r+.30)**2/(R*R))*.96*fd; dx,dy=x1-x0,y1-y0; L=math.hypot(dx,dy); al*=min(1.,(2.2*R)/(2.2*R+L*.55)); mx,my=(x0+x1)/2,(y0+y1)/2
        if z>2.6:
            e=math.hypot((mx-cx)/rx,(my-cy)/ry)
            if e<1.: al*=.12
        if al<.012: continue
        q=R+1.5; X0,X1=int(max(min(x0,x1)-q,0)),int(min(max(x0,x1)+q,w-1)); Y0,Y1=int(max(min(y0,y1)-q,0)),int(min(max(y0,y1)+q,h-1)); L2=L*L+1e-6
        for y in range(Y0,Y1+1):
            for x in range(X0,X1+1):
                t=((x-x0)*dx+(y-y0)*dy)/L2; t=0. if t<0 else 1. if t>1 else t; e=math.hypot(x-x0-t*dx,y-y0-t*dy)
                if e<R+.8: v=al*(1-_s(e,R*.25,R+.8))*(1-min(L/12.,1.)*.85*(2*t-1)**2); A[y,x]=1-(1-A[y,x])*(1-v)
# ---------------------------------------------------------------- light in the air
def glow(l,p,k=1.):
    s=cv2.resize(l,(480,270),interpolation=cv2.INTER_AREA); y=s@LUM; b=s*ss(y,.80,1.6)[...,None]; g=0
    for sg,a in ((3,.34),(10,.36),(30,.42),(72,.42)): g=g+cv2.GaussianBlur(b,(0,0),sg)*a
    return g*p[21:24]*float(p[26])*k
def rays(sk,x,y,col,k):
    """light of the low sun between the trees"""
    m=cv2.resize(sk,(480,270),interpolation=cv2.INTER_AREA); yy,xx=np.mgrid[0:270,0:480].astype(np.float32); d=np.hypot(xx-x/4,(yy-y/4)); a=(m*np.exp(-d/70)).astype(np.float32); X,Y=x/4,y/4
    for i in range(6): s=1-.42*.55**i; M=np.float32([[s,0,X*(1-s)],[0,s,Y*(1-s)]]); a=.5*a+.5*cv2.warpAffine(a,M,(480,270),flags=cv2.INTER_LINEAR)*1.0
    a=cv2.GaussianBlur(a,(0,0),1.6); return cv2.resize(a,(W,H),interpolation=cv2.INTER_LINEAR)[...,None]*np.float32(col)*k
def shaft(l,d,col,k):
    """beams of light that fall in through the windows"""
    s=cv2.resize(l,(480,270),interpolation=cv2.INTER_AREA); y=s@LUM; a=ss(y,.62,1.0).astype(np.float32); a[:7]=0; a=a*(1-cv2.resize(HUDM,(480,270)))
    for i in range(6): t=5.*2**i; M=np.float32([[1,0,d[0]*t],[0,1,d[1]*t]]); a=.52*a+.52*cv2.warpAffine(a,M,(480,270))
    a=cv2.GaussianBlur(a,(0,0),2.2); return cv2.resize(a,(W,H),interpolation=cv2.INTER_LINEAR)[...,None]*np.float32(col)*k
_v=np.hypot((np.arange(W)[None]-960)/1100,(np.arange(H)[:,None]-540)/660); VIG=(1-.20*ss(_v,.62,1.25)).astype(np.float32)[...,None]; GR=[rng.normal(0,1,(H,W)).astype(np.float32) for _ in range(5)]
def finish(l,F,p):
    x=l*VIG; x=np.where(x>.60,.60+.40*(1-np.exp(-(x-.60)/.40)),x); y=np.power(np.clip(x,0,1),1/2.2,dtype=np.float32)*255; g=np.roll(GR[F%5],(F*37%H,F*91%W),(0,1)); return np.clip(y+(g*1.5)[...,None]+.5,0,255).astype(np.uint8)
RIME=(.40,.48,.56,.66,.76,.82,.86,.90,.93,.94,.94)      # winter comes a little closer with every kill
LIFT=dict(A=(.90,.12),C=(1.34,-.36),D=(1.10,-.20),E=(.92,.02),F=(1.24,-.14),G=(1.18,-.14),H=(1.24,-.16))
CX=np.concatenate([[0],np.cumsum(TRK[:,1])]); CY=np.concatenate([[0],np.cumsum(TRK[:,2])]); _uu,_vv=np.meshgrid((np.arange(960)*2+.5-960)/FX,(np.arange(540)*2+.5-540)/FY)
_ST=T_+'steady.npz'; STEADY=np.load(_ST) if os.path.exists(_ST) else None      # made by steady.py
def far(kn,q,A):
    """how far every pixel lies from the hit, 1 = the way from the camera to the enemy"""
    k=int(round(q)); f=f'projects/ny27/tmp/deep/{k:05d}.npy'
    while not os.path.exists(f) and k>KSRC[kn]: k-=1; f=f'projects/ny27/tmp/deep/{k:05d}.npy'
    st=STEADY[kn]; e0,m0=STEADY[kn+'e']; v=lambda j:float(np.interp(j,st[:,0],st[:,1])); d=0.; n_=0
    for j in (k-1,k,k+1):      # three pictures one after the other, laid on top of each other: the depth stops trembling
        g=f'projects/ny27/tmp/deep/{j:05d}.npy'
        if j!=k and (not os.path.exists(g) or j<KSRC[kn] or not any(a<=min(j,k) and max(j,k)<b for a,b in zip([58,825,1303,1663,2045,3525],[825,1303,1663,2045,3525,4163]))): continue
        w=np.load(g).astype(np.float32)/v(j); w=w if j==k else cv2.warpAffine(w,np.float32([[1,0,(CX[k]-CX[j])/2],[0,1,(CY[k]-CY[j])/2]]),(960,540),borderMode=cv2.BORDER_REPLICATE); d=d+w; n_+=1
    d=cv2.GaussianBlur(d/n_,(0,0),2.); x=min(max(KPOS[kn][0]+CX[k]-CX[KSRC[kn]],40),W-41); y=min(max(KPOS[kn][1]+CY[k]-CY[KSRC[kn]],40),H-41); Z=(e0+.02*m0)/(np.maximum(d,0)+.02*m0); X=_uu*Z; Y=_vv*Z; ex,ey=(x-960)/FX,(y-540)/FY; o=np.sqrt((X-ex)**2+(Y-ey)**2+(Z-1)**2); o=np.minimum(o,9.).astype(np.float32); o=cv2.resize(o,(W,H),interpolation=cv2.INTER_LINEAR)
    if A is not None: yy=np.arange(H,dtype=np.float32)[:,None]; o=o*(1-A)+A*(6.+5.*np.clip((y-yy)/900,0,1))
    return o
WAVE=38
ICON=np.zeros((H,W,1),np.float32); ICON[420:705,318:500]=1; ICON=cv2.GaussianBlur(ICON,(0,0),14.)[...,None]
#  scene: gamma of the large light (below 1 = dark places come up), clarity
OPEN=dict(A=(.94,.14),C=(.50,.12),D=(.66,.07),E=(.94,.14),F=(.78,.14),G0=(.58,.14),G=(1.0,.16),H=(.72,.14))      # G0: the dark room before the jump out of the window
def light(F):
    """(light before the kill, after it, frames since, number of the step, gamma and clarity)"""
    i=max(j for j,(a,_) in enumerate(STEP) if a<=F); p1=pal(STEP[i][1]); p0=pal(STEP[i-1][1]) if i else p1.copy(); q,n=src(F); g,c=OPEN['G0' if n=='G' and F<2599 else n]
    if n=='G': u=float(ss(q,3108,3136)); g=.60+(g-.60)*u          # the dark house, then the pale wall outside
    if n=='H': g+=(.58-g)*float(ss(F,3176,3212))          # the room with the stairs is darker than the corridor before it
    if F>=KILL['k10']: g+=(.56-g)*float(ss(F,KILL['k10'],KILL['k10']+34))
    p1[30]=RIME[i]; p0[30]=RIME[max(i-1,0)]; return p0,p1,F-STEP[i][0],i,np.float32([g,c])
ZE=dict(k1=3.6,k2=7.,k3=5.,k4=6.,k5=30.,k8=5.)
DIM=.62; _sx=np.abs(np.arange(W)-961.); _sy=np.abs(np.arange(H)-850.5); STRIP=(.86*(1-ss(_sx,268.,322.))[None]*(1-ss(_sy,20.,25.))[:,None]).astype(np.float32); CAP10=None
def words(l,q):
    import sign; o=sign.put(l,q,HUDM).astype(np.float32); return o,sign.OUT[0].astype(np.float32),sign.OUT[1]
def frame(F,get):
    q,n=src(F); sc=SC[n]; im,l=plate(get,F,q,n); wd=words(l,q) if n=='A' and q<204.4 else None; l=wd[0] if wd else l; p0,p1,t,i,tone=light(F); a,th=view(n,q); kn=[k for k,v in KILL.items() if v<=F]; kn=kn[-1] if kn else None; hit=i>0 and kn is not None and KILL[kn]==STEP[i][0]
    r_=skyof(l,n,q,th); A,SK=r_ if r_ is not None else (None,None); su=sunat(n,q); sun=np.float32([su[0],su[1],1.]) if su else np.float32([0,0,0]); out=np.empty_like(l); D,Rw=ZERO,-1.
    if hit and t<WAVE: D=far(kn,q,A); Rw=.25+13.5*((t+1)/WAVE)**1.9
    close=float(ss(q,204,213)) if n=='A' and q<219.6 else 0.; p0[24]*=1-.06*close; p1[24]*=1-.06*close      # its white face fills the picture: less light, less glow
    p0[33]=p1[33]=dict(A=.34,C=.50,D=.30,E=.30,F=.26,G=.10,H=.26 if kn=='k9' else .40)[n]*float(1-ss(t,WAVE*.6,WAVE)) if Rw>0 else 0.; fr=rime(wd[1] if wd else l,1.)
    if A is not None: a2=cv2.resize(A,(960,540),interpolation=cv2.INTER_AREA); nr=np.clip(cv2.blur(a2,(21,21))*9,0,1)*(1-a2); fr[...,0]=np.maximum(fr[...,0],cv2.resize(cv2.GaussianBlur(cv2.dilate(cv2.resize(fr[...,0],(960,540),interpolation=cv2.INTER_AREA),EL(13))*nr,(0,0),.8),(W,H),interpolation=cv2.INTER_LINEAR))
    if wd: fr[...,:2]*=1-wd[2][...,None]      # no frost and no coloured edge round the letters
    if n=='F':      # the rooms keep their colours, only the grass and trees behind the panes are white
        z=cv2.resize(l,(960,540),interpolation=cv2.INTER_AREA); g=np.sqrt(cv2.GaussianBlur(z,(0,0),1.5)); mx=g.max(-1); w=ss((mx-g.min(-1))/(mx+1e-5),.17,.28)*(mx>.42); w[290:]=0; w[:300,40:400]*=(np.mgrid[0:300,40:400][0]<205)
        if 2555<q<2660: w[150:300,535:650]=0
        fr[...,0]*=cv2.resize(np.maximum(cv2.GaussianBlur(w.astype(np.float32),(0,0),1.2),cv2.resize(ss(cv2.GaussianBlur(cv2.resize(z,(480,270),interpolation=cv2.INTER_AREA)@LUM,(0,0),3.),.30,.50).astype(np.float32),(960,540))),(W,H),interpolation=cv2.INTER_LINEAR); fr[...,1]=0
    if n=='G' and q<3200: fr[...,:2]*=1-ICON*float(1-ss(q,3170,3200))      # the sprint sign keeps its orange
    if n=='H' and q>3733: ru=float(ss(q,3733,3762)); fr[...,0]*=1-ru*(1-ss(cv2.GaussianBlur(cv2.resize(l,(480,270),interpolation=cv2.INTER_AREA)@LUM,(0,0),2.),.30,.55).repeat(4,0).repeat(4,1))      # the yard keeps its frost until the wall hides it
    if get.cap is not None: fr[...,:2]*=1-get.cap[...,None]      # letters are not frost
    if n=='H' and q>4050 and get.cap is not None:      # the last caption lies over the small map: its own letters (median over the time it stands there) on a dark strip, as the game draws behind the others
        global CAP10
        if CAP10 is None: CAP10=np.load(T_+'cap10.npy')
        l*=(1-STRIP*float(ss(q,4054,4062)))[...,None]; m=(CAP10*float(ss(q,4057,4064)))[...,None]; l=l*(1-m)+m*np.float32([.50,.50,.49])
    if get.feed is not None: A_,L_=get.feed; fr[...,:2]*=1-A_[...,None]; l*=(1-A_*(1-L_)*DIM)[...,None]
    N=np.empty_like(l); KP=strip(F); KP=KP if get.feed is None else np.maximum(KP,get.feed[0]); bright.sdr(bright.dezone(l,.93 if n=='E' else .5) if n in 'CE' else l,bright.HLG,bright.T02,bright.T09,N); ga,gb=bright.base(N)
    Tg,Tr,cl=bright.tables(tone); bright.paint(l,N,ga,gb,Tg,Tr,bright.T22,bright.T45,cl,dict(A=1.20,C=1.12,D=1.10,E=1.0,F=1.14,G=1.14,H=1.10)[n],KP,A if A is not None else ZERO,SK if SK is not None else l,fr,D,Rw,float(t),p0,p1,np.float32([a,th,dict(A=.3,C=2.,D=2.6,E=3.4,F=0,G=0,H=4.6)[n]]),sun,PANO,out); u=min(t/WAVE,1.) if i else 1.; p=p0+(p1-p0)*u
    x=y=None
    if su: x=960+FX*math.tan(su[0]-a) if abs(su[0]-a)<1.2 else None; y=540-FY*math.tan(su[1]-th) if abs(su[1]-th)<1.2 else None
    if x is not None and y is not None and -700<x<W+700 and -500<y<H+300 and A is not None: out+=rays(A,x,y,p[18:21],.20)
    if 'shaft' in sc and not (n=='H' and q<3712) and not (n=='G' and q>3150): out+=shaft(out,sc['shaft'],p[21:24],(.50+(.2*u if F>=KILL['k10'] else 0))*(1.-float(ss(np.float32(q),3122.,3149.)) if n=='G' else 1.))      # the beam fades as the camera comes up to the window, it does not go out
    pop=math.exp(-t/7.) if hit else 0.
    if sc['snow'] and not (1839<=q<1893) and not (n=='G' and q<3160) and not (n=='H' and q>3722):      # none in front of the dark tube of the scope
        P=flakes(F,q,n,(kn,KILL[kn],F-KILL[kn]) if kn in ZE and n==src(KILL[kn])[1] and F-KILL[kn]<90 else None); M=np.zeros((H,W),np.float32); strew(P,M,880.,900.,150.,300.); M=M[...,None]*sc['snow']*(1-float(ss(q,3694,3722)) if n=='H' else 1-float(ss(q,1833.5,1839)) if n=='E' and q<1839 else float(ss(q,1892,1905)) if n=='E' else 1.); out=out*(1-M)+M*np.float32(p[27:30])*.92
    return bright.fin(out,cv2.resize(glow(out,p,(1+.9*pop)*(1-.7*close)),(W,H),interpolation=cv2.INTER_LINEAR).astype(np.float32),1+.12*pop,bright.TAB,.13,HUDM,BUF)
BUF=np.empty((H,W,3),np.float32)
ZERO=np.zeros((H,W),np.float32); _x=np.arange(4096)/1023.; _x=np.where(_x>.60,.60+.40*(1-np.exp(-(_x-.60)/.40)),_x); TONE=(np.clip(_x,0,1)**(1/2.2)*255).astype(np.float32)
@njit(cache=True,fastmath=True)
def fin(l,g,k,vig,gr,tab):
    h,w=vig.shape; o=np.empty((h,w,3),np.uint8)
    for y in range(h):
        for x in range(w):
            v=vig[y,x]*1023.; n=gr[y,x]*1.0+.5
            for c in range(3):
                i=min((l[y,x,c]*k+g[y,x,c])*v,4094.); j=int(i); t=tab[j]+(tab[j+1]-tab[j])*(i-j)+n; o[y,x,c]=0 if t<0 else 255 if t>255 else int(t)
    return o
if __name__=='__main__':
    import time; get=Get()
    if sys.argv[1]=='still':
        O=[]; c,w=int(sys.argv[3]),int(sys.argv[4])
        for F in map(int,sys.argv[5:]):
            t=time.time(); o=frame(F,get); print(F,src(F),'%.1fs'%(time.time()-t),flush=True); cv2.imwrite(f'{T_}f{F}.png',o[...,::-1]); g=cv2.resize(o[...,::-1],(w,int(w*9/16)),interpolation=cv2.INTER_AREA); cv2.putText(g,str(F),(8,24),0,.7,(0,255,255),2); O.append(g)
        while len(O)%c: O.append(O[0]*0)
        cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[i:i+c]) for i in range(0,len(O),c)]),[1,90])
    else:
        a,b=int(sys.argv[2]),int(sys.argv[3]); get=Get(b-a+6); os.makedirs('projects/ny27/at/pc',exist_ok=True); o=f'projects/ny27/at/pc/{a:05d}.mkv'; p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','60','-i','-','-c:v','libx264','-preset','ultrafast','-crf','9','-pix_fmt','yuv444p','-threads','1',o+'.tmp.mkv'],stdin=subprocess.PIPE)
        for F in range(a,b): p.stdin.write(frame(F,get).tobytes())
        p.stdin.close(); p.wait(); os.replace(o+'.tmp.mkv',o)
