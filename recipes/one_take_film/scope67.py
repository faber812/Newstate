"""The sight comes up on one car and already shows the next fight in its glass; then the bridge round it changes too.  -> f/01744..01766"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from sheet import rd
P='/home/user/Newstate/projects/bad05/'; F0,F1,OA,OB,B0=1744,1767,1290,1843,3603; C=(960,508); yy,xx=np.mgrid[0:1080,0:1920].astype(np.float32); D=np.hypot(xx-C[0],yy-C[1]); sm=lambda u:(lambda v:v*v*(3-2*v))(np.clip(u,0,1))
A={k:f.copy() for k,f in rd(F0+OA,F1+OA,1,1920,1080)}; B={k:f.copy() for k,f in rd(B0,F1+OB,1,1920,1080)}
# the sight's hole in every picture: the dark ring's place from the settled picture, moved
ref=cv2.cvtColor(A[3050 if 3050 in A else max(A)],cv2.COLOR_BGR2GRAY) if 0 else cv2.cvtColor(A[3046],cv2.COLOR_BGR2GRAY)
body=np.uint8((D>330)&(D<470)&(yy>70)&(yy<900))*255
import numpy.linalg as nl
def place(k):
    g=cv2.cvtColor(A[k],cv2.COLOR_BGR2GRAY); s=cv2.SIFT_create(4000,contrastThreshold=.01); ka,da=s.detectAndCompute(ref,cv2.dilate(body,None)); kb,db=s.detectAndCompute(g,None); m=cv2.BFMatcher().knnMatch(da,db,k=2); m=[a for a,b in m if a.distance<.8*b.distance]
    if len(m)<8: return None
    p=np.float32([ka[a.queryIdx].pt for a in m]); q=np.float32([kb[a.trainIdx].pt for a in m]); M,i=cv2.estimateAffinePartial2D(p,q,ransacReprojThreshold=4); return M,int(i.sum())
O=[]; last=None
for F in range(F0,F1):
    k=F+OA; a=A[k].astype(np.float32); b=B[max(B0,F+OB)].astype(np.float32); r=place(k); M=r[0] if r and r[1]>=8 else last; last=M; g=cv2.cvtColor(A[k],cv2.COLOR_BGR2GRAY); v=np.zeros((1080,1920),np.float32)
    if M is not None:
        c=M@np.array([C[0],C[1],1.]); sc=np.hypot(M[0,0],M[1,0]); hole=((xx-c[0])**2+(yy-c[1])**2<(268*sc)**2); t=np.uint8((cv2.GaussianBlur(g,(0,0),2)>26)&hole)*255; t=cv2.morphologyEx(t,cv2.MORPH_OPEN,np.ones((9,9),np.uint8)); cn,_=cv2.findContours(t,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cn=[q for q in cn if cv2.contourArea(q)>900]
        if cn: h=cv2.convexHull(np.vstack(cn)); z=np.zeros((1080,1920),np.uint8); cv2.fillPoly(z,[h],255); v=cv2.GaussianBlur(z.astype(np.float32)/255,(0,0),5); v=v*np.clip((268*sc-np.hypot(xx-c[0],yy-c[1]))/6+.5,0,1)
        print(F,k,'centre',c.round(0),'scale %.3f'%sc,'inliers',r[1] if r else None,'seen %.2f'%(v.sum()/(np.pi*268**2)),flush=True)
    full=sm((F-1745.5)/3); inner=np.clip((270-D)/5+.5,0,1); w=v*(1-full)+np.maximum(v,inner)*full; dark=sm((cv2.GaussianBlur(w,(0,0),12)-.35)/.5)*(1-full)+full; o=a*(1-w[...,None])+b*w[...,None]*dark[...,None]
    u=(F-1756.5)/9; R=268+1000*np.clip(u,0,1)**1.35; i=np.clip((R-D)/70+.5,0,1) if u>0 else np.zeros_like(D); i=i*i*(3-2*i); o=o*(1-i[...,None])+b*i[...,None]; o=np.clip(o,0,255).astype(np.uint8); cv2.imwrite(P+f'f/{F:05d}.jpg',o,[1,97,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111])
    if F%2==0 or F<1750: q=cv2.resize(o,(640,360),interpolation=cv2.INTER_AREA); cv2.putText(q,str(F),(8,350),0,.8,(0,255,255),2); O.append(q)
while len(O)%4: O.append(O[0]*0)
cv2.imwrite(P+'tmp/s67.jpg',np.vstack([np.hstack(O[i:i+4]) for i in range(0,len(O),4)]),[1,90])
