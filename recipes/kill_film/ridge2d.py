"""Camera and bullet of ridge.py, pixels, without Blender (made from its source)."""
import math,numpy as np
def pchip(x,y,q):
    h=np.diff(x); d=np.diff(y)/h; m=np.zeros(len(x)); m[0],m[-1]=d[0],d[-1]
    for i in range(1,len(x)-1): m[i]=0 if d[i-1]*d[i]<=0 else (3*(h[i]+h[i-1]))/((2*h[i]+h[i-1])/d[i-1]+(h[i]+2*h[i-1])/d[i])
    i=int(np.clip(np.searchsorted(x,q)-1,0,len(x)-2)); t=(q-x[i])/h[i]; return (2*t**3-3*t*t+1)*y[i]+(t**3-2*t*t+t)*h[i]*m[i]+(-2*t**3+3*t*t)*y[i+1]+(t**3-t*t)*h[i]*m[i+1]
D0=120.; EYE=5.2; F0=2850.; F1=1120.; END=87
def ground(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float); h=-.075*x+.22*np.sin(x*.11+y*.05)*np.sin(y*.071+.6)*np.clip((D0+6-y)/40,0,1)+.05*np.sin(x*.9+1.3*np.sin(y*.31))*np.sin(y*.77); e=np.maximum(y-(D0+1.6+.6*np.sin(x*.23)),0); h=h-.10*e**1.55; hill=26*np.exp(-((x+190)/70)**2-((y-330)/90)**2)+15*np.exp(-((x-260)/80)**2-((y-420)/70)**2); return np.maximum(h+hill*(y>150),-46.)
SPIN=150.; HEAD=np.array([-.02,D0-.16,float(ground(0,D0))+1.40])                                     # where the bullet goes
KI=np.array([0,4,10,18,28,38,48,57,64,69,72,88],float); DI=np.array([120,119,104,68,41,26,16.6,10.6,7.2,4.7,3.4,2.75])
def lens(i): u=min(max((i-3)/15.,0),1); u=u*u*(3-2*u); return math.exp(math.log(F0)*(1-u)+math.log(F1)*u)
def cam(i):
    """position, rotation (columns right, up, back), focal length in pixels"""
    d=math.exp(float(pchip(KI,np.log(DI),i))); u=min(1-(d-3.4)/(120-3.4),1.); q=min(1-(math.log(d/3.4)/math.log(120/3.4)),1.); y=D0-d; g=float(ground(0,y)); h=EYE*(1-u)**.8+1.18*(1-(1-u)**.8)+1.1*math.sin(math.pi*min(q*1.25,1))*(1-u)**.3*.55; x=-.35*math.sin(math.pi*q)+.34*q**3
    p=np.array([x,y,max(g,0)*0+h]); f=lens(i); w=min(max((i-3)/20.,0),1); w=w*w*(3-2*w)
    a=np.array([0,D0,.62+.55*q**2])-p; yaw=math.atan2(a[0],a[1]); pit=math.atan2(a[2],math.hypot(a[0],a[1]))
    ox,oy=(1002-960)*(1-w)+w*(-150-20*q),(553-540)*(1-w)+w*(-95+55*q)                   # where the man stands in the picture (from the middle)
    yaw-=math.atan(ox/f); pit+=math.atan(oy/(f*1.2273)); r=math.radians(3.5*math.sin(math.pi*min(q*1.1,1))); fw=np.array([math.sin(yaw)*math.cos(pit),math.cos(yaw)*math.cos(pit),math.sin(pit)]); rt=np.array([math.cos(yaw),-math.sin(yaw),0]); up=np.cross(rt,fw); rt,up=rt*math.cos(r)+up*math.sin(r),up*math.cos(r)-rt*math.sin(r); return p,np.stack([rt,up,-fw],1),f
def bul(i):
    """base of the bullet, direction, scale; it leaves from under the lens, keeps ahead of it and is in the head at 72"""
    p,R,f=cam(i); rt,up,fw=R[:,0],R[:,1],-R[:,2]; s=.52; a=min(max((i-5)/13.,0),1); a=1-(1-a)**2.2; u=min(max((i-56)/16.,0),1); u=u*u*(3-2*u); k=F1/f
    z=(.80+.42*a)*max(f/F1,1.); X=(250*(1-a)+235*a)/f*z; Y=-(560*(1-a)+215*a)/(f*1.2273)*z; q=p+fw*z+rt*X+up*Y; d=HEAD-q; d/=np.linalg.norm(d); tip=HEAD+d*.02; q=q*(1-u)+(tip-d*s)*u; d=HEAD-q; d/=np.linalg.norm(d)
    t=math.radians(17*(1-u)); c=np.cross([0,0,1.],d); c/=np.linalg.norm(c); e=d*math.cos(t)-c*(-math.sin(t)); e=e/np.linalg.norm(e); return q,e,s
def pix(P,i):
    p,R,f=cam(i); q=(np.asarray(P)-p)@R; return 960+f*q[0]/-q[2],540-f*1.2273*q[1]/-q[2],-q[2]
def bulpix(i):
    q,d,s=bul(i); x,y,z=pix(q+np.asarray(d)*s*.45,i); return x,y
