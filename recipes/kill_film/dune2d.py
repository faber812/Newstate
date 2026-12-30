"""Camera and bullet of dune2.py, pixels, without Blender (made from its source)."""
import os,math,numpy as np
from fall import pchip
D=96.; N=90; SUN=np.array([-.026,1.,.088]); SUN/=np.linalg.norm(SUN); SR=.112; SPIN=float(os.environ.get('SPIN',188)); HIT=72
def ground(x,y):
    """dunes with sharp crests; a low corridor for the bullet, the last crest carries the man"""
    x,y=np.asarray(x,float),np.asarray(y,float); out=0.
    for L,A,an,ph in ((46,3.6,.42,.3),(27,1.5,-.35,1.9),(13,.45,.15,4.1)):
        c,s=math.cos(an),math.sin(an); u=(y*c+x*s)/L+ph+.35*np.sin((x*c-y*s)/L*1.3+ph*2)+.16*np.sin((x*c-y*s)/L*3.1+ph); f=u-np.floor(u); out=out+A*np.where(f<.70,(f/.70)**1.6,((1-f)/.30)**1.15)
    side=np.clip((np.abs(x)-1.5)/16.,0,1)**1.1; out=out*(.10+.90*side)*np.clip(1-(y-D+18)/30.,.0,1)-.35*(1-side)
    crest=2.7*np.exp(-np.maximum(D+1.2-y,0)**1.35/42.)*np.where(y>D+1.2,np.exp(-((y-D-1.2)/6.5)**1.4*1.0) if True else 1,1)*np.exp(-(np.abs(x+3)/34.)**2.2); far=np.where(y>D+30,2.2*np.sin(x/61.+y/90.)*np.sin(y/47.),0.)-np.clip((y-D-6)/40,0,1)*4.
    return out+crest+far
def g1(x,y): return float(ground(x,y))
HEAD=np.array([0.,D-.18,g1(0,D)+1.42]); P0=np.array([0.,2.,1.55])
def by(i): return float(pchip(np.array([-4,0,12,24,33,37,44,54,64,72,80,100],float),np.array([.6,2.0,8.6,16.2,23.2,28.0,42,64,84,D-.50,D+14,D+50],float),i))
def bul(i):
    y=by(i); u=(y-2.)/(HEAD[1]-2.); p=P0+(HEAD-P0)*u; p[2]+=.55*math.sin(math.pi*min(max(u,0),1))*.4; q=by(i+.5); u2=(q-2.)/(HEAD[1]-2.); p2=P0+(HEAD-P0)*u2; p2[2]+=.55*math.sin(math.pi*min(max(u2,0),1))*.4; d=p2-p; d/=np.linalg.norm(d); return p,d
def cy(i): return float(pchip(np.array([-4,0,12,24,31,36,41,48,58,66,72,80,92],float),np.array([3.35,4.25,9.95,17.0,21.85,26.4,31.2,39.6,55.0,69.2,78.6,82.4,84.0],float),i))
def cx(i): return float(pchip(np.array([-4,0,12,24,31,36,44,52,58,66,72,80,92],float),np.array([1.0,.95,.86,.79,.78,.88,1.75,2.45,2.25,1.30,.62,.42,.36],float),i))
def ease(a,b,x): x=min(max((x-a)/(b-a),0),1); return x*x*(3-2*x)
def lens(i): return math.exp(float(pchip(np.array([-4,0,20,33,40,52,64,72,80,92],float),np.log(np.array([1050,1020,960,800,840,1500,2300,2850,3000,3060],float)),i)))
def cam(i):
    b,_=bul(i); y=cy(i); x=cx(i); p=np.array([x,y,1.50+.10*ease(2,30,i)*(1-ease(34,60,i))+.22*ease(36,60,i)]); p[2]=max(p[2],g1(x,y)+.45)
    k=ease(42,60,i); t=b+np.array([0,.25,.0]); m=np.array([0.,D,g1(0,D)+1.05]); a=t-p; e=m-p; a=a/np.linalg.norm(a)*(1-k)+e/np.linalg.norm(e)*k; yaw=math.atan2(a[0],a[1]); pit=math.atan2(a[2],math.hypot(a[0],a[1])); f=lens(i)
    ox=-120*(1-ease(24,38,i))-60*ease(38,46,i)*(1-k); oy=40*(1-ease(30,40,i)); yaw-=math.atan(ox/f); pit+=math.atan(oy/(f*1.2273)); r=math.radians(-6*(1-ease(4,34,i))+5*ease(30,37,i)*(1-ease(40,62,i)))
    fw=np.array([math.sin(yaw)*math.cos(pit),math.cos(yaw)*math.cos(pit),math.sin(pit)]); rt=np.array([math.cos(yaw),-math.sin(yaw),0]); up=np.cross(rt,fw); rt,up=rt*math.cos(r)+up*math.sin(r),up*math.cos(r)-rt*math.sin(r); return p,np.stack([rt,up,-fw],1),f
HEADP=HEAD+np.array([0,0,.02])
def pixel(i,P):
    """where a point of the world (None: the middle of the sun) is in the 1920x1080 picture"""
    p,R,f=cam(i); q=(np.asarray(P,float)-p) if P is not None else np.array([SUN[0],SUN[1],SUN[2]]); v=q@R; return 960+f*v[0]/-v[2],540-f*1.2273*v[1]/-v[2]
