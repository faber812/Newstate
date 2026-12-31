"""How the camera turns between source frames k and k+1: shift a,b and growth s of the far picture (full-size pixels). python track.py k0 k1"""
import sys; sys.path[:0]=['projects/ny27/at']; from base import *
a,b=int(sys.argv[1]),int(sys.argv[2]); w,h=480,270; D=cv2.DISOpticalFlow_create(1); D.setFinestScale(1); yy,xx=np.mgrid[8:h-8:6,8:w-8:6]; ok=~((xx>150)&(xx<262)&(yy>140)); ok&=~((yy<26)&(xx>150)&(xx<330)); ok&=~((yy>236)); X=(xx[ok]-w/2.)/w; Y=(yy[ok]-h/2.)/h; yi,xi=yy[ok],xx[ok]; up=(yi<150)*1.+.35
R=[]; P=None
for i,f in enumerate(rd(a,min(b+1,4162),w,h)):
    g=cv2.cvtColor(f,cv2.COLOR_RGB2GRAY)
    if P is not None:
        F=D.calc(P,g,None)[yi,xi]; q=np.array([np.median(F[:,0]),np.median(F[:,1]),0.])
        for _ in range(8):
            rx=F[:,0]-q[0]-q[2]*X*w; ry=F[:,1]-q[1]-q[2]*Y*h; e=np.hypot(rx,ry); W_=up/(1+(e/1.2)**2); A=np.zeros((3,3)); B=np.zeros(3)
            for J,r in ((np.stack([np.ones_like(X),0*X,X*w]),F[:,0]),(np.stack([0*X,np.ones_like(X),Y*h]),F[:,1])): A+=(J*W_)@J.T; B+=(J*W_)@r
            q=np.linalg.solve(A+np.eye(3)*1e-6,B)
        e=np.hypot(F[:,0]-q[0]-q[2]*X*w,F[:,1]-q[1]-q[2]*Y*h); R.append((a+i-1,q[0]*4,q[1]*4,q[2],float(np.mean(e<1.5)),float(np.abs(g.astype(int)-P).mean())))
    P=g
np.save(f'projects/ny27/at/t/trk_{a:05d}.npy',np.array(R)); print(a,b,len(R))
