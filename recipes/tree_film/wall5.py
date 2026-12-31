"""Kill 5: the creator steps out from behind the wall. A game camera never rolls: per picture only turn, tilt and place are solved,
from far scenery (turn, tilt), the texture of the wall and its right edge (place). python wall5.py -> tmp/pose/k5.npz (old one: k5_old.npz)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/ny27','.']; from fx import proj,Kmat; from scipy.signal import savgol_filter; from scipy.optimize import least_squares
T='projects/ny27/tmp/'; K=Kmat(1.); Ki=np.linalg.inv(K); src=T+'pose/k5_old.npz'; src=src if os.path.exists(src) else T+'pose/k5.npz'; z=np.load(src); pk,R0,t0=z['k'],z['R'].copy(),z['t'].copy(); bi=lambda k:int(np.searchsorted(pk,k)); REF=1910; A,B=1899,1958
hud=cv2.dilate(cv2.resize(np.load(T+'hud.npz')['fill'],(960,540),interpolation=cv2.INTER_NEAREST),np.ones((5,5),np.uint8))
for x0,y0,x1,y1 in [(130,440,620,520),(680,655,1240,745),(520,330,860,440),(780,440,1130,600),(0,0,330,1080),(330,0,560,230),(300,480,440,720),(1180,140,1560,260),(1700,0,1920,1080),(0,0,1920,60)]: hud[y0//2:y1//2,x0//2:x1//2]=255
im={}
def I(k):
    if k not in im: im[k]=cv2.resize(cv2.imread(f'{T}clean/{k:05d}.png'),(960,540),interpolation=cv2.INTER_AREA)
    return im[k]
GK,GX=[1899,1908,1920,1931,1938,1945,1951,1957],[923,1079,1222,1138,1049,951,842,702]; GS=[0,-.005,-.02,-.02,-.013,-.01,.01,.01]   # measured on a grid
def edge(k):
    x,s=float(np.interp(k,GK,GX)),float(np.interp(k,GK,GS)); f=cv2.GaussianBlur(cv2.cvtColor(I(k),cv2.COLOR_BGR2LAB).astype(np.float32),(0,0),1.); P_=[]
    for y in range(70,300,5):
        c=x+s*(y*2-400); a,b=int((c-34)/2),int((c+34)/2); r=f[y-2:y+3].mean(0); g=np.array([np.linalg.norm((r[u-5:u].mean(0)-r[u+1:u+6].mean(0))*[1,2,2]) for u in range(a,b)]); u=int(np.argmax(g))
        if 0<u<len(g)-1: P_.append((y*2,(a+u+.5)*2,g[u]))
    P_=np.array(P_)
    for _ in range(8):
        c=np.polyfit(P_[:,0]-400,P_[:,1],1,w=P_[:,2]); e=np.abs(np.polyval(c,P_[:,0]-400)-P_[:,1]); keep=e<max(2.5,2*np.median(e))
        if keep.all(): break
        P_=P_[keep]
    return c[1],c[0],len(P_)
E_={k:edge(k) for k in range(A,B+1)}; print('edge',{k:(int(E_[k][0]),round(float(E_[k][1]),3),E_[k][2]) for k in range(A,B+1,3)})
f=R0[bi(REF)][2]; P0=np.r_[np.arctan2(f[0],-f[2]),np.arcsin(f[1]),-R0[bi(REF)].T@t0[bi(REF)]]
def RT(p):
    f=np.array([np.sin(p[0])*np.cos(p[1]),np.sin(p[1]),-np.cos(p[0])*np.cos(p[1])]); r=np.array([np.cos(p[0]),0,np.sin(p[0])]); R=np.array([r,np.cross(f,r),f]); return R,-R@p[2:]
print('no-roll pose against the first one (degrees)',np.degrees(np.arccos((np.trace(RT(P0)[0]@R0[bi(REF)].T)-1)/2)).round(2))
def lift(p,xy): R,t=RT(p); d=(np.c_[xy,np.ones(len(xy))]@Ki.T)@R; c=p[2:]; s=-c[2]/d[:,2]; return c+d*s[:,None],s>0
yy=np.array([100,250,400,550,700.]); e=E_[REF]; XE=float(np.median(lift(P0,np.c_[e[0]+e[1]*(yy-400),yy])[0][:,0])); print('edge at x = %.2f m'%XE,lift(P0,np.c_[e[0]+e[1]*(yy-400),yy])[0].round(2)[:,:2].tolist())
D=cv2.DISOpticalFlow_create(2); cl=cv2.createCLAHE(3.,(8,8)); gr={}
def Gr(k):
    if k not in gr: gr[k]=cl.apply(cv2.cvtColor(I(k),cv2.COLOR_BGR2GRAY))
    return gr[k]
XX,YY=np.meshgrid(np.arange(960)*2.,np.arange(540)*2.); rng=np.random.default_rng(1)
def sets(k,n):
    a,c=Gr(k),Gr(n); f=D.calc(a,c,None); b=D.calc(c,a,None); ed=E_[k][0]+E_[k][1]*(YY-400); base=(hud==0); o=cv2.imread(f'{T}own/{k:05d}.png',0)
    if o is not None: base&=cv2.dilate(o,np.ones((11,11)))<60
    tex=cv2.GaussianBlur(np.hypot(cv2.Sobel(a,cv2.CV_32F,1,0),cv2.Sobel(a,cv2.CV_32F,0,1)),(0,0),1.5); r=[]
    for m,n_ in ((base&(XX<ed-16)&(YY<760),1500),(base&(XX>ed+24)&(YY<395),900)):
        m=m&(tex>np.percentile(tex[m],55)); ys,xs=np.where(m); j=rng.permutation(len(ys))[:n_]; p=np.c_[xs[j],ys[j]].astype(float); q=p+f[ys[j],xs[j]]; qi=np.clip(q.round().astype(int),0,[959,539]); back=q+b[qi[:,1],qi[:,0]]; ok=np.linalg.norm(back-p,axis=1)<1.; r+=[p[ok]*2,q[ok]*2]
    return r
P_={REF:P0}; info=[]
for d,end in ((1,B),(-1,A)):
    k=REF; v=np.zeros(5)
    while k!=end:
        n=k+d; wp,wq,fp,fq=sets(k,n); p=P_[k]; X,ok=lift(p,wp); X,wq=X[ok],wq[ok]; Rk,_=RT(p); dirs=(np.c_[fp,np.ones(len(fp))]@Ki.T)@Rk; e=E_[n]
        def res(u):
            R,t=RT(u); a=(X@R.T+t)@K.T; a=a[:,:2]/a[:,2:]; b=dirs@R.T@K.T; b=b[:,:2]/b[:,2:]; g=(np.c_[np.full(5,XE),np.linspace(.4,3.,5),np.zeros(5)]@R.T+t)@K.T; g=g[:,:2]/g[:,2:]
            return np.r_[(a-wq).ravel()/np.sqrt(len(X)),(b-fq).ravel()/np.sqrt(len(fq)),(g[:,0]-(e[0]+e[1]*(g[:,1]-400)))/np.sqrt(5)*1.5,(u-p-v)[2:]*2.]
        s=least_squares(res,p+v,loss='soft_l1',f_scale=.15); v=.6*(s.x-p)+.4*v; P_[n]=s.x; r=res(s.x); m=len(X)*2; info.append((n,len(X),len(fq),round(float(np.linalg.norm(r[:m])),2),round(float(np.linalg.norm(r[m:m+2*len(fq)])),2),round(float(np.linalg.norm(r[m+2*len(fq):-3])),2))); k=n
for i in info[::6]: print(i)
ks=np.array(sorted(P_)); V=np.array([P_[k] for k in ks]); V=savgol_filter(V,7,2,axis=0)
for k in ks[::4]: print(k,V[k-A].round(2),end=' ')
print(); R,t=R0.copy(),t0.copy()
for k in range(pk[0],pk[-1]+1):
    if k<A:
        u=V[0].copy(); want=np.interp(k,[1894,1895,1896,1897,1898,1899],[615,748,812,857,893,925]); lo,hi=-9.,12.
        for _ in range(40):
            u[2]=(lo+hi)/2; r_,t_=RT(u); a=proj(np.array([(XE,1.8,0)]),r_,t_,1.)[0][0,0]; lo,hi=(u[2],hi) if a>want else (lo,u[2])
    elif k>B: u=V[-1]
    else: u=V[k-A]
    R[bi(k)],t[bi(k)]=RT(u)
if not os.path.exists(T+'pose/k5_old.npz'): os.rename(T+'pose/k5.npz',T+'pose/k5_old.npz')
np.savez(T+'pose/k5.npz',k=pk,R=R,t=t); O=[]
for q in (1894,1896,1912,1920,1928,1935,1942,1949,1953,1958):
    f=cv2.imread(f'{T}clean/{q:05d}.png'); i=bi(q)
    for x in np.arange(XE-3,XE+.01,.5):
        a=proj(np.array([(x,.2,0),(x,3.2,0)]),R[i],t[i],1.)[0]; cv2.line(f,tuple(np.int32(np.clip(a[0],-4000,6000))),tuple(np.int32(np.clip(a[1],-4000,6000))),(0,0,255) if abs(x-XE)<.01 else (0,200,255),3)
    for y in np.arange(.2,3.3,.5):
        a=proj(np.array([(XE-3,y,0),(XE,y,0)]),R[i],t[i],1.)[0]; cv2.line(f,tuple(np.int32(np.clip(a[0],-4000,6000))),tuple(np.int32(np.clip(a[1],-4000,6000))),(0,200,255),3)
    f=cv2.resize(f,(960,540),interpolation=cv2.INTER_AREA); cv2.putText(f,str(q),(8,40),0,1,(0,255,255),2); O.append(f)
cv2.imwrite(T+'w5.jpg',np.vstack([np.hstack(O[i:i+2]) for i in range(0,10,2)]),[1,88])
