"""Camera over the tiles for the whole bunker scene.  Points all over the place (walls, ceiling, crates: their distance from the depth picture, measured
against the floor) are followed from picture to picture and move the camera; the pattern of the tiles only takes the drift out.   python tile6.py -> trk/tile6.npz"""
import sys,time; sys.path[:0]=['projects/bad05','.']
from tile4 import *
import tile3,foot
from tile2 import planefit
from scipy.optimize import least_squares
H2,W2=540,960
ST=((foot.T<.97)|(foot.OP>.5)).astype(np.uint8); ST[0:86]=1; ST[990:1080,120:1030]=1
def boxes(k):
    """texts and the man: where the picture is not the place at this frame"""
    B=[(130,440,700,510),(40,520,330,665),(150,640,262,765),(1040,470,1140,585),(900,480,1020,620),(700,800,1250,1060),(430,930,560,1045),(1290,905,1510,1045)]
    if k>5318: B.append((130,520,700,665))
    if 5262<k<5376 or k>5378: B.append((550,645,1370,755))
    if k<5140: B.append((1150,590,1430,650))
    if 5138<k<5160: B.append((1130,320,1480,470))
    if 5160<k<5272: B.append((1060,500,1560,580))
    if 5250<k<5290: B.append((1060,310,1300,580))
    if 5316<k<5342: B.append((1060,310,1300,580))
    if k>5336: B.append((1160,570,1470,670))
    return B
def hud(k):
    m=ST.copy()
    for x0,y0,x1,y1 in boxes(k): m[y0:y1,x0:x1]=1
    return (cv2.resize(cv2.dilate(m,np.ones((9,9),np.uint8)),(W2,H2),interpolation=cv2.INTER_AREA)>0)
yy,xx=np.mgrid[0:H2,0:W2]
def floor6(k,d,h):
    """floor of the frame without interface and without the man"""
    lo=(~h)&(yy>200); lo[:,280:515]&=yy[:,280:515]<265; q,n=planefit(d,lo); f=q[0]*(xx/480.-1)+q[1]*(yy/270.-1)+q[2]; m=((np.abs(d-f)<.02+.02*f)&(f>.02)).astype(np.uint8); m=cv2.erode(cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)),np.ones((5,5),np.uint8)); return (m>0)&~h
def calib(d,m,p):
    y,x=np.nonzero(m); i=np.linspace(0,len(y)-1,min(len(y),6000)).astype(int); y,x=y[i],x[i]; t=world((x+.5)*2.,(y+.5)*2.,p)[2]; o=(t>0)&(t<40); A=np.stack([d[y,x][o],np.ones(o.sum())],1); b=1/t[o]; w=np.ones(len(b))
    for _ in range(8): c=np.linalg.lstsq(A*w[:,None],b*w,rcond=None)[0]; r=A@c-b; s=1.5*np.median(np.abs(r))+1e-5; w=1/np.sqrt(1+(r/(2*s))**2)
    return c
def points(q,d,m,c,p):
    """the followed points of a picture in the world of the tiles"""
    xi,yi=np.round(q[:,0]).astype(int).clip(0,W2-1),np.round(q[:,1]).astype(int).clip(0,H2-1); u,v=(q[:,0]+.5)*2.,(q[:,1]+.5)*2.; t=1/np.clip(d[yi,xi]*c[0]+c[1],.008,2.); tf=world(u,v,p)[2]; fl=m[yi,xi]&(tf>0)&(tf<40); t=np.where(fl,tf,t)
    x=(u-960)/K0[0]; y=(v-540)/K0[1]; yaw,pitch,cx,cy,h=p; C,Sn=np.cos(pitch),np.sin(pitch); cw,sw=np.cos(yaw),np.sin(yaw); a=x*t; g=-y*t; b=t*C+g*Sn; z=-t*Sn+g*C+h; return cx+a*cw+b*sw,cy-a*sw+b*cw,z,fl
def lk(a,b,m,n=1100):
    q=cv2.goodFeaturesToTrack(a,n,.003,7,mask=m.astype(np.uint8)*255,blockSize=5)
    if q is None: return np.zeros((0,2)),np.zeros((0,2))
    w=dict(winSize=(21,21),maxLevel=4,criteria=(3,40,.01)); r,s,_=cv2.calcOpticalFlowPyrLK(a,b,q,None,**w); z,s2,_=cv2.calcOpticalFlowPyrLK(b,a,r,None,**w); ok=(s[:,0]>0)&(s2[:,0]>0)&(np.hypot(*(z-q)[:,0].T)<.5); return q[ok,0].astype(float),r[ok,0].astype(float)
HP=[1.81,1.70,.03]      # the camera stands on a circle round the man: height = a + b*sin(pitch)
def hres(q): return (q[4]-HP[0]-HP[1]*np.sin(q[1]))/HP[2]
def move(p,XYZ,B,dp):
    X,Y,Z=XYZ; s=np.array([.08,.05,.3,.3,.06])
    def f(d): u,v,_=image(X,Y,Z,p+d); return np.r_[np.nan_to_num(np.r_[u*.5-.5-B[:,0],v*.5-.5-B[:,1]],nan=99.),(d-dp)/s*.5,hres(p+d)*2.]
    r=least_squares(f,dp,loss='cauchy',f_scale=.5,x_scale=np.array([.01,.01,.1,.1,.1]),max_nfev=60); e=np.abs(f(r.x)[:-6]); return p+r.x,np.median(e),(e<1).mean()
def pull(C,g,m,p,far,pr,step=2,it=8):
    """the pattern: worth 150 measurements against what the points said"""
    n=int((m[::step,::step]).sum()); return solve(C,g,m.astype(np.uint8),p,it,step,far,tuple(v/np.sqrt(max(n,150)/150.) for v in pr),hp=(HP[0],HP[1],HP[2]/np.sqrt(max(n,150)/150.)))
if __name__=='__main__':
    t0=time.time(); G={k:cv2.cvtColor(small(x),cv2.COLOR_BGR2GRAY) for k,x in rd(A0,A1,1,1920,1080)}; gray=lambda k:G[k].astype(np.float32); Z={}
    z=np.load(P+'trk/tile.npz'); c=z['cell']; Cs=[pad(blur(c,2.5)),pad(blur(c,.8))]; k0=5380; p0=z['p'][k0-A0]; R={}
    def dat(k):
        if k not in Z: d=np.load(P+f'dp/{k}.npy').astype(np.float32); h=hud(k); Z[k]=(d,h,floor6(k,d,h))
        return Z[k]
    p0,r,n=solve(Cs[1],gray(k0),dat(k0)[2].astype(np.uint8),p0,20,2,16.); R[k0]=(p0,r,n,0.,0,1.); PR=(.002,.002,.02,.02,.01)
    def go(ks,p,far):
        dp=np.zeros(5); b=ks[0]-(ks[1]-ks[0])
        for k in ks:
            d,h,m=dat(b); man=np.zeros_like(h); man[265:,275:520]=True; A,B=lk(G[b],G[k],~h&~man&(d>.004)); cc=calib(d,m,p); X,Y,T,fl=points(A,d,m,cc,p); q,e,good=move(p,(X,Y,T),B,.7*dp); mk=dat(k)[2]; q1,_,_=pull(Cs[0],cv2.GaussianBlur(gray(k),(0,0),1.5),mk,q,far,PR,3); q1,r,n=pull(Cs[1],gray(k),mk,q1,far,PR); dp=q1-p; p=q1; b=k; R[k]=(p,r,n,e,len(X),good)
            if k%12==0: print(k,np.degrees(p[:2]).round(2),p[2:].round(3),'left %.1f n %d | points %d err %.2f good %.2f floor %d | pulled'%(r,n,len(X),e,good,fl.sum()),((q1-q)*[57.3,57.3,1,1,1]).round(3),'%.0fs'%(time.time()-t0),flush=True)
    go(list(range(k0+1,A1)),p0,18.); go(list(range(k0-1,A0-1,-1)),p0,20.); K=np.arange(A0,A1); np.savez(P+'trk/tile6.npz',K=K,cell=c,**{n:np.array([R[k][i] for k in K]) for i,n in enumerate(('p','r','n','e','m','good'))}); print('TRACKED %.0fs'%(time.time()-t0))
