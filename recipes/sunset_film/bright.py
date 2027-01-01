"""The bright look: the HDR recording turned into normal video, light of the hour as a tint that costs no brightness, dark places lifted without haze, crisp edges."""
import math,cv2,numpy as np
from numba import njit
W,H=1920,1080; LUM=np.float32([.2126,.7152,.0722]); _n=2048
def _hlg():
    s=np.minimum((np.arange(_n+2)*1.1/_n)**(2/2.2),1.); a,b,c=.17883277,.28466892,.55991073; return np.where(s<=.5,s*s/3,(np.exp((s-c)/a)+b)/12).astype(np.float32)
HLG=_hlg(); _t=np.arange(4098)/4096.; T02=((_t*1.1)**.8).astype(np.float32); T09=((_t*1.1)**1.8334).astype(np.float32); T22=((_t*1.3)**2.2).astype(np.float32); T45=((_t*1.3)**.9090909).astype(np.float32)
@njit(cache=True,fastmath=True,inline='always')
def _tab(T,x,k):
    u=x*k; i=int(u); i=0 if i<0 else 4096 if i>4096 else i; return T[i]+(T[i+1]-T[i])*(u-i)
@njit(cache=True,fastmath=True)
def _sh(x): return x if x<.5 else .5+.5*(1-math.exp(-(x-.5)/.56))
@njit(cache=True,fastmath=True)
def sdr(l,T,T02,T09,out):
    """recorded HLG light (kept as signal**2.2) -> light of a normal picture; the reference white stands at 235, what is brighter rolls off softly"""
    h,w=l.shape[:2]; n=len(T)-2; K=n/1.1
    for y in range(h):
        for x in range(w):
            u=math.sqrt(max(l[y,x,0],0.))*K; i=min(int(u),n); r=T[i]+(T[i+1]-T[i])*(u-i)
            u=math.sqrt(max(l[y,x,1],0.))*K; i=min(int(u),n); g=T[i]+(T[i+1]-T[i])*(u-i)
            u=math.sqrt(max(l[y,x,2],0.))*K; i=min(int(u),n); b=T[i]+(T[i+1]-T[i])*(u-i)
            k=4.926*_tab(T02,math.sqrt(math.sqrt(.2627*r+.6780*g+.0593*b+1e-7)),4096/1.1); r*=k; g*=k; b*=k
            R=max(1.660491*r-.587641*g-.072850*b,0.); G=max(-.124550*r+1.132900*g-.008349*b,0.); B=max(-.018151*r-.100579*g+1.118730*b,0.)
            m=max(R,G,B)
            if m>.5: q=_sh(m)/m; R=.5*(R*q+_sh(R)); G=.5*(G*q+_sh(G)); B=.5*(B*q+_sh(B))
            out[y,x,0]=_tab(T09,math.sqrt(R),4096/1.1); out[y,x,1]=_tab(T09,math.sqrt(G),4096/1.1); out[y,x,2]=_tab(T09,math.sqrt(B),4096/1.1)
def base(n,r=13,eps=.0035):
    """the large light of the picture without its texture (guided filter): numbers a,b with base = a*v+b, v = the brightness as the eye sees it"""
    v=np.power(np.maximum(cv2.resize(n,(480,270),interpolation=cv2.INTER_AREA)@LUM,0),1/2.2).astype(np.float32); k=(2*r+1,2*r+1); m=cv2.blur(v,k); s=np.maximum(cv2.blur(v*v,k)-m*m,0); a=s/(s+eps); b=m-a*m
    return [cv2.resize(cv2.blur(q,k),(W,H),interpolation=cv2.INTER_LINEAR) for q in (a,b)]
_r=np.hypot((np.arange(240)[None]-119.5)/120,(np.arange(135)[:,None]-67)/67.5); _q=np.clip((_r-.58)/.42,0,1); EDGEW=(_q*_q*(3-2*_q)).astype(np.float32)
def dezone(l,k):
    """blue edges of the zone -> the ground and the sky that lie under them (a smooth gain, so the codec's blocks do not show)"""
    s=cv2.GaussianBlur(cv2.resize(l,(240,135),interpolation=cv2.INTER_AREA),(0,0),3.); m=np.maximum(s[...,0],s[...,1]); g=np.minimum(1.,(m*1.12+.006)/(s[...,2]+1e-5)); w=EDGEW*k*(1-g); up=1+2.1*w; G=np.dstack([up*1.02,up*1.0,up*(1-w)]).astype(np.float32); return l*cv2.resize(cv2.GaussianBlur(G,(0,0),2.),(W,H),interpolation=cv2.INTER_LINEAR)
@njit(cache=True,fastmath=True)
def _s(x,a,b): t=(x-a)/(b-a); t=0. if t<0 else 1. if t>1 else t; return t*t*(3-2*t)
@njit(cache=True,fastmath=True)
def paint(l,N,ga,gb,Tg,Tr,T22,T45,cl,sb,KP,A,SK,FR,DS,Rw,tw,p0,p1,cam,sun,pano,out):
    """l the recording (for the masks), N the same as normal video, KP strips of the interface that keep their own dark ground, Tg, Tr = tables of what becomes of the large light and of its texture, cl clarity, sb strength of the colours, A how much of a pixel is sky, p0 -> p1 the light before and after the kill"""
    h,w=l.shape[:2]; pw=pano.shape[1]; ph=pano.shape[0]; pm=np.empty(34,np.float32); p=p1; K2=4096/1.3
    for y in range(h):
        el=cam[1]+math.atan((540.-y)/1210.)
        for x in range(w):
            r,g,b=N[y,x,0],N[y,x,1],N[y,x,2]
            u,cr_=1.,0.
            if Rw>0:
                z=DS[y,x]/Rw; u=1-_s(z,.55,1.); tp=38.*(max(DS[y,x]/.8-.25,0.)/13.5)**(1/1.9)-1; dt=tw-tp; cr_=(math.exp(-(dt/1.7)**2) if dt<0 else math.exp(-dt/6.5))*max(1-tp/38.,0.)
                if u>=.999: p=p1
                elif u<=.001: p=p0
                else:
                    for i in range(34): pm[i]=p0[i]+(p1[i]-p0[i])*u
                    p=pm
            # dark places up, texture kept
            v=_tab(T45,math.sqrt(.2126*r+.7152*g+.0722*b+1e-6),K2); v0=v; bs=min(max(ga[y,x]*v+gb[y,x],.01),1.); kp=KP[y,x]; nb=_tab(Tg,bs,4096.); nb+=(bs-nb)*kp; d=_tab(Tr,bs,4096.); d+=(1+cl-d)*kp; q=min(max(nb+(v-bs)*d,nb*.12),1.06); m=_tab(T22,q,K2)/_tab(T22,v,K2)*p[24] if v>.01 else p[24]; r*=m; g*=m; b*=m; v=q
            mx=max(r,g,b); mn=min(r,g,b); c=mx-mn; sa=c/(mx+1e-4); f=FR[y,x,0]*p[30]*(1-kp)
            if f>0:                                           # hoarfrost sits on the lit blades and leaves, the gaps between them keep their colour and their dark
                f*=.30+.70*_s(v0-bs,-.05,.12); q=min(max(.20+.80*nb+(v0-bs)*1.45,.05),1.); q=_tab(T22,q,K2); r+=(q*.9458-r)*f; g+=(q*.9781-g)*f; b+=(q*1.0221-b)*f
            ol=FR[y,x,1]*(1-f)*.6; r*=1+.04*ol; g*=1-.10*ol; b*=1+.30*ol
            k=_s(v,.10,.78); sat=_s(sa,.50,.85)*(1-f)*.72     # strong colours of things keep themselves
            tr=p[0]+(p[3]-p[0])*k; tg=p[1]+(p[4]-p[1])*k; tb=p[2]+(p[5]-p[2])*k; R=r*(tr+(1.-tr)*sat); G=g*(tg+(1.-tg)*sat); B=b*(tb+(1.-tb)*sat); y2=.2126*R+.7152*G+.0722*B; z=sb*(1-kp)+kp; R=y2+(R-y2)*z; G=y2+(G-y2)*z; B=y2+(B-y2)*z
            a=A[y,x]
            if a>.003:
                az=cam[0]+math.atan((x-960.)/990.); e=max(el,0.); t=1-math.exp(-e/.16); cr=p[9]*(1-t)+p[6]*t; cg=p[10]*(1-t)+p[7]*t; cb=p[11]*(1-t)+p[8]*t
                fx=((az+cam[2])/(2*math.pi))%1.*pw; fy=min(max((e*180/math.pi-.7)/46*ph,0.),ph-1.001); ix,iy=int(fx),int(fy); uu,vv=fx-ix,fy-iy; ix=min(ix,pw-1); jx=(ix+1)%pw
                D=(pano[iy,ix,0]*(1-uu)+pano[iy,jx,0]*uu)*(1-vv)+(pano[iy+1,ix,0]*(1-uu)+pano[iy+1,jx,0]*uu)*vv; Q=(pano[iy,ix,1]*(1-uu)+pano[iy,jx,1]*uu)*(1-vv)+(pano[iy+1,ix,1]*(1-uu)+pano[iy+1,jx,1]*uu)*vv
                D*=.88*_s(e,.0,.05); sg=0.
                if sun[2]>0:
                    da=(az-sun[0]+math.pi)%(2*math.pi)-math.pi; an=math.hypot(da,e-sun[1]); sg=math.exp(-an/.20)*.55+math.exp(-(an/.075)**2)*.8; near=math.exp(-an/.45)
                else: near=.25
                s_=min(Q*1.15,1.); lr=p[12]*(.62+.66*near); lg=p[13]*(.62+.66*near); lb=p[14]*(.62+.66*near)
                cr+=(lr*(1-s_)+p[15]*s_-cr)*D; cg+=(lg*(1-s_)+p[16]*s_-cg)*D; cb+=(lb*(1-s_)+p[17]*s_-cb)*D
                if sun[2]>0:
                    dk=1-_s(an,.018,.024); cr+=p[18]*(sg*.34+dk*2.); cg+=p[19]*(sg*.34+dk*2.); cb+=p[20]*(sg*.34+dk*2.)
                R+=(cr*min(l[y,x,0]/SK[y,x,0],1.6)-R)*a; G+=(cg*min(l[y,x,1]/SK[y,x,1],1.6)-G)*a; B+=(cb*min(l[y,x,2]/SK[y,x,2],1.6)-B)*a
            if cr_>.01: q=1+cr_*p[33]; R=R*q+.05*cr_*p[33]*p[3]; G=G*q+.05*cr_*p[33]*p[4]; B=B*q+.05*cr_*p[33]*p[5]
            out[y,x,0]=max(R,0.); out[y,x,1]=max(G,0.); out[y,x,2]=max(B,0.)
def tables(tone):
    """tone = (gamma of the large light: below 1 brings dark places up, clarity)"""
    b=np.maximum(np.arange(4098)/4096.,1e-3); g,c=float(tone[0]),float(tone[1]); return (b**g).astype(np.float32),(b**(.7*(g-1))*(1+c)).astype(np.float32),c
_x=np.arange(4097)/2048.; _x=np.where(_x>.74,.74+.26*(1-np.exp(-(_x-.74)/.30)),_x); TAB=(np.clip(_x,0,1)**(1/2.2)).astype(np.float32)
@njit(cache=True,fastmath=True)
def fin(l,g,k,tab,sharp,keep,buf):
    """light -> 8 bit, edges sharpened where there is room for it (contrast adaptive), letters of the interface left alone"""
    h,w=l.shape[:2]; o=np.empty((h,w,3),np.uint8)
    for y in range(h):
        for x in range(w):
            for c in range(3):
                i=min(max((l[y,x,c]*k+g[y,x,c])*2048.,0.),4095.); j=int(i); buf[y,x,c]=tab[j]+(tab[j+1]-tab[j])*(i-j)
    for y in range(h):
        y0=max(y-1,0); y1=min(y+1,h-1)
        for x in range(w):
            x0=max(x-1,0); x1=min(x+1,w-1); a,b,d,e,m=buf[y0,x,1],buf[y,x0,1],buf[y,x1,1],buf[y1,x,1],buf[y,x,1]; lo=min(a,b,d,e,m); hi=max(a,b,d,e,m); q=-math.sqrt(max(min(lo,1-hi)/(hi+1e-4),0.))*sharp*(1-keep[y,x]); n=1/(1+4*q); z=((x*7+y*13)%16/16.)*.9+.05
            for c in range(3): t=((buf[y0,x,c]+buf[y,x0,c]+buf[y,x1,c]+buf[y1,x,c])*q+buf[y,x,c])*n*255+z; o[y,x,c]=0 if t<0 else 255 if t>255 else int(t)
    return o
