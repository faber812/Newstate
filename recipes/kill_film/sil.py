"""The outline of the enemy, so that he alone turns red in the white world. python sil.py scene [from to]  -> tmp/mask/<scene>/NNNNN.png (1920x1080) for every source frame; sil.py look out.jpg scene:frame ..."""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/film02','.']
from studio.video import frames; from unhud import Unhud; from follow import AT
SRC='projects/drop01/src.mp4'
# (source frame, shift of the middle from the tracked point, width, height of the box round him), read off by eye, straight lines between
BOX=dict(
 c2=[(502,-55,-30,262,172),(508,-12,-8,262,172),(514,-3,-3,268,176),(526,-2,2,268,172),(532,17,5,268,172),(541,50,2,268,170),(542,-12,-4,60,40),(544,-12,-4,60,40),(550,46,-6,52,36),(553,60,-8,50,34)],
 c9=[(2440,0,6,74,112),(2473,0,6,74,112)],
 c11=[(2868,-5,0,150,92),(2872,-5,0,150,92),(2878,-10,0,132,84),(2884,0,-5,122,84),(2890,12,-16,112,84),(2896,-15,20,112,84),(2902,-30,28,100,74),(2908,0,-3,86,60)],
 c13=[(3340,18,15,84,96),(3344,18,15,84,96),(3350,30,15,84,96),(3356,45,15,84,100),(3362,92,75,86,96),(3368,125,38,84,84),(3374,112,25,84,84),(3380,75,20,84,80),(3386,35,10,84,76),(3392,12,0,96,70),(3398,15,0,96,70),(3412,18,0,96,70)])
def box(n,k): q=np.array(BOX[n],float); return [float(np.interp(k,q[:,0],q[:,i])) for i in (1,2,3,4)]
UN=dict(c2=(430,470,506,520,545,565),c9=(2300,2380,2445,2455,2468),c11=(2760,2830,2873,2890,2920),c13=(3200,3300,3345,3380,3420))
def cut(im,x,y,w,h):
    """GrabCut on an enlarged piece round him"""
    R=int(max(w,h)*1.15); z=min(3.,380/(2*R)); p=cv2.copyMakeBorder(im,R,R,R,R,cv2.BORDER_REPLICATE); x,y=int(round(x)),int(round(y)); c=cv2.resize(p[y:y+2*R,x:x+2*R],None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC); H=c.shape[0]; m=np.full((H,H),cv2.GC_BGD,np.uint8); yy,xx=np.mgrid[0:H,0:H]; dx,dy=(xx/z-R)/(w/2),(yy/z-R)/(h/2); m[np.maximum(np.abs(dx),np.abs(dy))<1]=cv2.GC_PR_BGD; m[dx*dx+dy*dy<.42]=cv2.GC_PR_FGD; b=np.zeros((1,65)); f=np.zeros((1,65)); cv2.grabCut(c[...,::-1].copy(),m,None,b,f,5,cv2.GC_INIT_WITH_MASK); a=((m==1)|(m==3)).astype(np.uint8); a=cv2.morphologyEx(a,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); n,l,st,_=cv2.connectedComponentsWithStats(a)
    if n>1: k=1+int(np.argmax(st[1:,4])); keep=[j for j in range(1,n) if st[j,4]>st[k,4]*.12]; a=np.isin(l,keep).astype(np.uint8)
    a=cv2.resize(a.astype(np.float32),(2*R,2*R),interpolation=cv2.INTER_AREA); o=np.zeros(p.shape[:2],np.float32); o[y:y+2*R,x:x+2*R]=a; return o[R:-R,R:-R]
class Sil:
    def __init__(s,n): s.n=n; s.U=Unhud([next(frames(SRC,1920,1080,k/60-.004,1,fps=60)).copy() for k in UN[n]])
    def __call__(s,f,k): x,y=AT(s.n,k); dx,dy,w,h=box(s.n,k); return cut(s.U(f).clip(0,255).astype(np.uint8),x+dx,y+dy,w,h)
if __name__=='__main__':
    if sys.argv[1]=='look':
        S={}; O=[]
        for a in sys.argv[3:]:
            n,k=a.split(':'); k=int(k); S.setdefault(n,None); S[n]=S[n] or Sil(n); f=next(frames(SRC,1920,1080,k/60-.004,1,fps=60)).copy(); m=S[n](f,k); x,y=[int(v) for v in AT(n,k)]; r=int(max(box(n,k)[2:])*.8+20); x+=int(box(n,k)[0]); y+=int(box(n,k)[1]); p=lambda q:cv2.copyMakeBorder(q,r,r,r,r,cv2.BORDER_CONSTANT)[y:y+2*r,x:x+2*r]; c=cv2.resize(p(f)[...,::-1],(320,320),interpolation=cv2.INTER_CUBIC); q=cv2.resize(p(m),(320,320),interpolation=cv2.INTER_CUBIC); d=c.copy(); cs,_=cv2.findContours((q>.5).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(d,cs,-1,(0,0,255),2); g=c.mean(-1,keepdims=True); w=(g*.35+160)*(1-q[...,None])+q[...,None]*(g*.9+30)*np.float32([.12,.08,1]); t=np.vstack([d,w.clip(0,255).astype(np.uint8)]); cv2.putText(t,a,(6,22),0,.65,(0,255,255),2); O.append(t)
        cv2.imwrite(sys.argv[2],np.hstack(O),[1,90])
    else:
        n=sys.argv[1]; from kills import SP; a,b=map(int,sys.argv[2:4]) if len(sys.argv)>3 else (BOX[n][0][0],BOX[n][-1][0]+1); s=Sil(n); d=f'projects/film02/tmp/mask/{n}'; os.makedirs(d,exist_ok=True); M={}
        for i,f in enumerate(frames(SRC,1920,1080,a/60-.004,b-a,fps=60)): M[a+i]=s(f,a+i)
        for k in M:                                              # calm over time: the mean of the neighbours, moved onto this frame's point
            o=0; W=0; x,y=[AT(n,k)[i]+box(n,k)[i] for i in (0,1)]
            for j,q in ((-2,.5),(-1,.9),(0,1.2),(1,.9),(2,.5)):
                if k+j in M: u,v=[AT(n,k+j)[i]+box(n,k+j)[i] for i in (0,1)]; o=o+q*cv2.warpAffine(M[k+j],np.float32([[1,0,x-u],[0,1,y-v]]),(1920,1080)); W+=q
            cv2.imwrite(f'{d}/{k:05d}.png',(np.clip((o/W-.32)/.36,0,1)*255).astype(np.uint8),[16,3])
        print(n,len(M),'masks')
