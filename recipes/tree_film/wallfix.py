"""Kill 8, end of the scene: the camera turns fast past a window, points seen through the glass pull the track away. Here only the wall itself counts:
its homography from picture to picture, held by window corners measured on three frames. -> tmp/pose/k8.npz (old one kept as k8_old.npz)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/ny27','.']; from fx import proj,Kmat; from scipy.signal import savgol_filter
T='projects/ny27/tmp/'; K=Kmat(1.); Ki=np.linalg.inv(K); b=np.load(T+'pose/k8_b.npz'); X=np.load(T+'pose/win3.npy'); HO=((.02,1.0,2.2,2.62),(4.09,1.0,6.27,2.62),(7.80,1.02,9.98,2.60))
M={3472:[(696,455),(1205,411),(665.6,102),(1229,99.6)],3496:[(320,578),(1040,553),(217.7,115.8),(1048.6,115)],3514:[(218,828),(1175,786),(81.4,246),(1207.5,237.7)]}
def pnp(P,g=None):
    n,rv,tv,er=cv2.solvePnPGeneric(X,P,K,None,flags=cv2.SOLVEPNP_IPPE); i=0; r,t=cv2.solvePnPRefineLM(X,P,K,None,rv[i],tv[i]); return cv2.Rodrigues(r)[0],t[:,0]
bi=lambda k:int(np.searchsorted(b['k'],k)); G={}
def G_(R,t): return K@np.c_[R[:,0],R[:,1],t]                      # wall (x,y,1) -> picture
S=np.diag([.5,.5,1.]); hud=cv2.resize(np.load(T+'hud.npz')['fill'],(960,540),interpolation=cv2.INTER_NEAREST); hud=cv2.dilate(hud,np.ones((5,5),np.uint8))
for x0,y0,x1,y1 in [(130,440,790,700),(560,655,1370,745),(620,0,1310,128)]: hud[y0//2:y1//2,x0//2:x1//2]=255
im={}
def I(k):
    if k not in im: im[k]=cv2.resize(cv2.imread(f'{T}clean/{k:05d}.png',0),(960,540),interpolation=cv2.INTER_AREA)
    return im[k]
gx_,gy_=np.meshgrid(np.arange(960)*2.+.5,np.arange(540)*2.+.5); PX=np.stack([gx_,gy_,np.ones_like(gx_)],-1)
def mask(k,g):
    """pixels that show the wall itself: every pixel is taken back onto the wall"""
    q=PX@np.linalg.inv(g).T; w=q[...,2]; x=q[...,0]/np.where(np.abs(w)>1e-9,w,1e-9); y=q[...,1]/np.where(np.abs(w)>1e-9,w,1e-9); m=(w>0)&(x>3.)&(x<11.2)&(y>.35)&(y<3.6)
    for h in HO[1:]: m&=~((x>h[0])&(x<h[2])&(y>h[1])&(y<h[3]))
    m=m.astype(np.uint8)*255; o=cv2.imread(f'{T}own/{k:05d}.png',0); m[cv2.dilate(o,np.ones((9,9)))>60]=0; m[hud>0]=0; return m
D=cv2.DISOpticalFlow_create(2)
def go(k,n,g):
    """homography of the wall from picture k to n (full size)"""
    a,c=I(k),I(n); m=mask(k,g); f=D.calc(a,c,None); gx=cv2.GaussianBlur(np.hypot(cv2.Sobel(a,cv2.CV_32F,1,0),cv2.Sobel(a,cv2.CV_32F,0,1)),(0,0),1.5); ys,xs=np.where((m>0)&(gx>np.percentile(gx[m>0],72))); j=np.random.default_rng(0).permutation(len(ys))[:6000]; p=np.float32(np.c_[xs[j],ys[j]]); q=p+f[ys[j],xs[j]]; H,inl=cv2.findHomography(p,q,cv2.RANSAC,1.5); r=float(inl.mean())
    cc=0.                                              # flow of 6000 points on edges of the wall is enough, ECC took minutes
    return np.linalg.inv(S)@(H/H[2,2])@S,r,cc
cor=lambda g:np.array([(lambda v:v[:2]/v[2])(g@np.array([x,y,1.])) for x,y,_ in X])
C={}; keys=[3462,3472,3496,3514]; Gk={3462:G_(b['R'][bi(3462)],b['t'][bi(3462)])}
for k in M: Gk[k]=G_(*pnp(np.array(M[k],float)))
for a,c in zip(keys,keys[1:]+[3519]):
    fw={a:Gk[a]}
    for k in range(a,c): H,r,cc=go(k,k+1,fw[k]); fw[k+1]=H@fw[k]; print(k+1,'%.2f %.3f'%(r,cc),end='  ')
    if c in Gk:
        bw={c:Gk[c]}
        for k in range(c,a,-1): H,r,cc=go(k,k-1,bw[k]); bw[k-1]=H@bw[k]
        print('\n',a,c,'forward meets the hand-made corners within',np.linalg.norm(cor(fw[c])-cor(Gk[c]),axis=1).round(1),'backward',np.linalg.norm(cor(bw[a])-cor(Gk[a]),axis=1).round(1))
        for k in range(a,c+1): u=(k-a)/(c-a); u=u*u*(3-2*u); C[k]=cor(fw[k])*(1-u)+cor(bw[k])*u
    else:
        for k in range(a,c+1): C[k]=cor(fw[k])
print(); print('3484 corners',C[3484].round(0).tolist(),'measured BL 14,634 BR 768,459 bar 751,107')
R,t=b['R'].copy(),b['t'].copy()
for k in range(3462,3520): R[bi(k)],t[bi(k)]=pnp(C[k])
i0=bi(3462); rv=np.array([cv2.Rodrigues(r)[0][:,0] for r in R]); cam=np.array([-r.T@q for r,q in zip(R,t)])
for j in range(1,len(rv)):
    if np.linalg.norm(rv[j]-rv[j-1])>3: rv[j]*=1-2*np.pi/np.linalg.norm(rv[j])
rv[i0-4:]=savgol_filter(rv,9,2,axis=0)[i0-4:]; cam[i0-4:]=savgol_filter(cam,9,2,axis=0)[i0-4:]; R=np.array([cv2.Rodrigues(v)[0] for v in rv]); t=np.array([-R[j]@cam[j] for j in range(len(R))])
if not os.path.exists(T+'pose/k8_old.npz'): os.rename(T+'pose/k8.npz',T+'pose/k8_old.npz')
np.savez(T+'pose/k8.npz',k=b['k'],R=R,t=t)
for k in (3440,3455,3462,3468,3472,3478,3484,3490,3496,3508,3519): print(k,cam[bi(k)].round(2),end=' ')
