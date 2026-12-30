import cv2,numpy as np
from scipy.optimize import minimize
from studio.video import frames
S='projects/film02/lab/t/'; src='projects/drop01/src.mp4'
F={2069+i:f for i,f in enumerate(frames(src,1920,1080,2069/60-.004,12,fps=60))}
X0,Y0,X1,Y1=640,640,1290,1078
def hp(f,s=9):
    g=cv2.GaussianBlur(f.astype(np.float32).mean(-1),(0,0),1.); g=g-cv2.GaussianBlur(g,(0,0),s); return g/(20+cv2.GaussianBlur(np.abs(g),(0,0),s))
ref=hp(F[2071]); m=np.zeros((1080,1920),bool); m[700:1070,690:1230]=1; m[690:750,960:1230]=0
yy,xx=np.mgrid[Y0:Y1,X0:X1].astype(np.float32); cx,cy=960.,800.
def warp(f,p,interp=cv2.INTER_LINEAR):
    a,b,tx,ty=p; x=xx+a*(xx-cx)-b*(yy-cy)+tx; y=yy+b*(xx-cx)+a*(yy-cy)+ty; return cv2.remap(f,x.astype(np.float32),y.astype(np.float32),interp,borderMode=cv2.BORDER_REFLECT)
R=ref[Y0:Y1,X0:X1]; M=m[Y0:Y1,X0:X1]
g77=np.array([.0523,.0376,.0523*(960-606),0.]); O=[]; A=0; W=0
def fit(n,p0):
    q=hp(F[n]); s=np.array([.01,.01,6.,6.]); f=lambda v:-np.corrcoef(warp(q,p0+v*s)[M],R[M])[0,1]; best=None
    for v0 in ([0,0,0,0],[.5,0,1,0],[-.5,0,-1,0],[0,.5,0,1],[0,-.5,0,-1],[0,0,1,1],[0,0,-1,-1]):
        r=minimize(f,v0,method='Nelder-Mead',options=dict(maxiter=160,xatol=.01,fatol=1e-4)); best=r if best is None or r.fun<best.fun else best
    return p0+best.x*s,-best.fun
p=np.zeros(4)
for n in range(2072,2080):
    p,c=fit(n,p); print(n,'corr %.2f'%c,p.round(3)); w=warp(F[n].astype(np.float32),p,cv2.INTER_CUBIC); np.save(S+f'cap7_{n}.npy',w.astype(np.float32)); c=w.clip(0,255).astype(np.uint8)[...,::-1].copy()[30:130]; cv2.putText(c,str(n),(6,24),0,.8,(0,255,255),2); O.append(c)
cv2.imwrite(S+'cap7a.jpg',cv2.resize(np.vstack([np.hstack(O[i:i+2]) for i in range(0,8,2)]),None,fx=1.4,fy=1.4,interpolation=cv2.INTER_CUBIC),[1,92])
