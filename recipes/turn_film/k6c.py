"""Sixth kill, third step: the picture.  From the hit on the colour leaves the world, outwards from the enemy over the real surfaces; only blood, the enemy and his own red stay.  When the enemy goes up in light the colour comes back.
python k6c.py out_dir part parts a b [every]    source frames"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from wash import E3
from sheet import rd
from k6a import en
D='projects/edit04/cl/K6/'; G=lambda m,s: cv2.GaussianBlur(m.astype(np.float32),(0,0),s); ss=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1))
HITF,BACK=2724,2812.5
def reds(K):
    """how much a pixel is true red (blood, sleeves, the red words), 0..1; orange and brown stay out"""
    h=cv2.cvtColor(np.clip(K,0,1).astype(np.float32),cv2.COLOR_BGR2HSV); H=np.where(h[...,0]>180,h[...,0]-360,h[...,0]); return ss(.42,.66,h[...,1])*(1-ss(7,14,np.abs(H+3)))*ss(.10,.24,h[...,2])
def cyan(K):
    h=cv2.cvtColor(np.clip(K,0,1).astype(np.float32),cv2.COLOR_BGR2HSV); return ss(.30,.55,h[...,1])*(1-ss(18,32,np.abs(h[...,0]-168)))*ss(.30,.5,h[...,2])
def ramp(l): l=np.clip(l,0,1); return np.stack([l*l*.20,l*l*.13,np.clip(.10+l*1.45,0,1)],-1)
def ink(K,gun):
    """high key black and white: paper, and the drawing of the real surfaces"""
    L=K@np.array([.114,.587,.299],np.float32); Lm=G(L,26); a=np.clip(.84+(L-Lm)*1.30+np.minimum(Lm-.52,0)*1.12+np.maximum(Lm-.52,0)*.6,0,1); b=np.clip(.03+1.0*L**1.18,0,1); I=a*(1-gun)+b*gun; return L,I
_tx=np.load(D+'text.npz')['m2']
def line2(A,gun,k):
    t=float(ss(2747,2755,k))
    if t<=0: return A
    pl=np.zeros((1080,1920),np.float32); pl[834:868,752:990]=1; pl=cv2.GaussianBlur(pl,(0,0),sigmaX=9,sigmaY=2.2)*(1-gun)*t; A=A*(1-.74*pl[...,None]); m=np.zeros((1080,1920),np.float32); m[700:920,700:1240]=_tx; m[:,990:]=0; m=m*t; return A*(1-m[...,None])+.97*m[...,None]
def frame(k,f,tau_out=None,tau_in=None):
    w=cv2.imread(D+f'v_{k:05d}.png').astype(np.float32)/255; z=np.load(D+f'm_{k:05d}.npz'); gun=G(cv2.imread(D+f'g_{k:05d}.png',0)>127,1.3); e=G((z['en']>127),1.1) if 'en' in z else np.zeros((1080,1920),np.float32); F=f.astype(np.float32)/255
    # on his gun and in the caption the recorded pixels stay; only the left end of the second line lies over the small map, there its letters are laid again over the cleaned road
    cap=np.zeros((1080,1920),np.float32); q=float(ss(2738,2742,k)); cap[(770 if k<2804 else 738):823,722:1215]=q; cap[823:872,1085:1195]=q*float(ss(2747,2755,k)); cap=G(cap,2.5); src=w*(1-np.maximum(gun,cap)[...,None])+F*np.maximum(gun,cap)[...,None]
    v_=src.max(-1); q_=(v_-src.min(-1))/np.maximum(v_,.02); e=e*(1-gun*ss(.45,.62,v_)*(1-ss(.22,.38,q_))); x0,y0,x1,y1=en(k); L,I=ink(src,gun); R=reds(src); R=np.maximum(R,0); far=np.ones_like(R); far[:, :]=1; top=np.arange(1080)[:,None]; side=np.ones_like(R)
    # roofs and bushes carry no red of their own; the feed line keeps its signs
    zone=np.zeros_like(R); cy=(y0+y1)/2; cx=(x0+x1)/2; zone=np.exp(-(((np.arange(1920)[None]-cx)/330)**4+((top-cy)/230)**4)); R=R*np.maximum(np.maximum(zone,gun),cap); R=G(R,.7)
    C=cyan(src)*np.exp(-(((np.arange(1920)[None]-cx)/170)**4+((top-cy+30)/210)**4))*ss(2802,2808,k)
    P=np.repeat(I[...,None],3,2)*np.array([1.,.996,.988],np.float32); A=P*(1-R[...,None])+ramp(L*1.25+.05)*R[...,None]; A=A*(1-e[...,None])+ramp(L*1.5+.06)*e[...,None]; A=A*(1-C[...,None])+src*C[...,None]; A=line2(A,gun,k)
    return np.clip(A,0,1),F,gun
_t={}
def tau(ref,k):
    """when the front reaches a pixel, 0..1: farther along the ground and across the picture = later; the gun last.  Taken from one picture and carried to frame k by the camera's own turn"""
    if ref not in _t:
        d=np.load(D+f'd_{ref:05d}.npy').astype(np.float32); z=np.load(D+f'm_{ref:05d}.npz'); m=(z['en']>127) if ref<2815 else None; x0,y0,x1,y1=en(ref); cx,cy=(x0+x1)/2,(y0+y1)/2; de=float(np.median(d[m])) if m is not None and m.sum()>50 else float(np.median(d[int(cy)+40:int(cy)+60,int(cx)+60:int(cx)+120])); u=np.log((d+.12)/(de+.12)); r=np.hypot((np.arange(1920)[None]-cx)/1150,(np.arange(1080)[:,None]-cy)/1150); t=np.sqrt(r*r+(.42*u)**2); t=t/np.percentile(t,99); _t[ref]=np.clip(t,0,1.05).astype(np.float32); print('enemy at',de)
    Ha,Hb=np.load(D+f'H_{ref:05d}.npy'),np.load(D+f'H_{k:05d}.npy'); M=Hb@np.linalg.inv(Ha) if (ref<2746)==(k<2746) else np.eye(3); return cv2.warpPerspective(_t[ref],M,(1920,1080),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def go(x): return 1.22*(1-(1-np.clip(x,0,1))**1.5)-.06
def final(k,f):
    """the finished picture of source frame k"""
    if k<HITF or k>=2831: return f
    A,F,gun=frame(k,f); L=F@np.array([.114,.587,.299],np.float32); fine=(L-G(L,9))*.10
    if k<HITF+15: t=tau(2732,k)+fine+gun*.18; q=go((k-HITF+1)/13.); m=ss(0,.11,q-t); b=np.exp(-((q-t-.045)/.045)**2)*ss(-.06,.05,q)*(1-ss(1.05,1.16,q)); O=F*(1-m[...,None])+A*m[...,None]; O=O+(1-O)*(b*.85*(1-gun*.5))[...,None]
    elif k<BACK: O=A
    else:
        t=tau(2816,k)+fine+gun*.18; q=go((k-BACK+1)/15.); m=ss(0,.13,q-t); b=np.exp(-((q-t-.05)/.055)**2)*(1-ss(1.05,1.16,q)); O=A*(1-m[...,None])+F*m[...,None]; c=np.array([.86,.92,.30],np.float32); O=O*(1-.62*b[...,None])+(c*(.45+.75*L[...,None]))*.62*b[...,None]+.20*b[...,None]
    return np.clip(O*255,0,255).astype(np.uint8)
if __name__=='__main__':
    o,i,n,a,b=sys.argv[1],*map(int,sys.argv[2:6]); st=int(sys.argv[6]) if len(sys.argv)>6 else 1; K=list(range(a,b,st)); K=K[len(K)*i//n:len(K)*(i+1)//n]; os.makedirs(o,exist_ok=True)
    for k in K: f=next(rd(k,k+1,1,1920,1080))[1]; cv2.imwrite(f'{o}/{k:05d}.png',final(k,f),[cv2.IMWRITE_PNG_COMPRESSION,1]); print(k,end=' ',flush=True)
