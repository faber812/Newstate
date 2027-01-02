"""The closing place without interface, zone and player.  Shape: the mesh of frame 4196.  Pictures: one plate per wanted view, every pixel from the frame that shows it best.
python hill2.py A   (view of 4196, wide)   |   python hill2.py B   (view of 4444, behind him)   -> cl/hA.npz / cl/hB.npz (im 3840x2160 BGR, inv, hole), tmp/hA.jpg"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from place import Place,RY
import mesh,hill
from pm import smooth
W,H=1920,1080; P=Place('s9'); Z=np.load('projects/edit04/cl/h196.npz')
def far():
    """inverse distance of frame 4196 with the sky and everything that is no thing taken out"""
    a=Z['inv'].copy(); sk=Z['sky'].copy(); ns=~sk
    for x0,y0,x1,y1 in ((0,0,960,90),(1040,0,W,330),(0,0,520,330),(1100,0,1660,420),(1540,320,1660,540),(1660,330,1720,360)):
        ns[y0:y1,x0:x1]=0
    ns[330:560,1655:1830]|=~sk[330:560,1655:1830]; ns[270:310,640:830]=0; ns[460:505,200:380]=ns[505:506,200:380]; ns[440:500,1310:1440]&=np.arange(440,500)[:,None]>=470; a[~ns]=0; return a,~ns
NB=[b for b in hill.BOX if b not in ((40,440,640,640),(440,0,1380,140),(1580,395,1690,525),(1690,530,1790,625))]
_see=((hill.T<.55)|(np.abs(cv2.Laplacian(cv2.GaussianBlur(hill.T,(0,0),1.2),cv2.CV_32F))>.05)).astype(np.uint8)
def bad(k):
    """what must not be taken from frame k: labels, buttons, the player, the gun"""
    m=_see.copy()
    for x0,y0,x1,y1 in NB+[(600,0,1380,92),(1120,60,1300,140),(610,895,695,1065),(1640,950,1810,1065),(1835,550,1920,640),(1590,395,1680,525)]: m[y0:y1,x0:x1]=1
    if k<4300: m[435:505,120:600]=1; m[505:600,60:600]=1 if k!=4196 else 0; m[240:310,530:990]=1
    else: m[430:552,40:640]=1; m[640:752,690:1232]=1; m[552:640,40:(640 if k>4396 else 130)]=1
    if 4196<=k<=4204:
        if k>=4199: m[(760 if k<4202 else 690):,(1000 if k<4202 else 920):1340]=1
        m[290:420,1270:1370]=1; m[420:500,1300:1332]=1          # the pin on the hill
    else: m[585:,470:1000]=1
    if k==4196: m[540:610,1715:1785]=1; m[330:780,1655:1830]&=0; m[540:600,1720:1740]=1; m[540:600,1752:1785]=1
    return cv2.dilate(m,np.ones((7,7),np.uint8))
def plate(K,D,inv,tau):
    """every donor laid into the wanted view -> pictures, weights, how much veil lay there, distances of their cameras"""
    n=len(D); im=np.zeros((n,2160,3840,3),np.uint8); wt=np.zeros((n,H,W),np.float32); C,R,f=P.cam(K); x,y=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5); iv=np.maximum(inv,1/4000.); ray=np.stack([(x-W/2)/f,(y-H/2)/(f*RY),np.ones_like(x)],-1).astype(np.float32); X=(ray/iv[...,None])@R.astype(np.float32)+C.astype(np.float32); gP,gU=mesh.grid(cv2.resize(A0,(960,540),interpolation=cv2.INTER_NEAREST),*P.cam(4196)); ok=cv2.resize(A0,(960,540),interpolation=cv2.INTER_NEAREST)>0
    def one(i):
        k=D[i]; g,a=hill.frame(k); B=bad(k)|hill.spots(g); Ck,Rk,fk=P.cam(k); q=(X-Ck.astype(np.float32))@Rk.T.astype(np.float32); zz=q[...,2]; z=np.maximum(zz,.05); u=(W/2+fk*q[...,0]/z-.5).astype(np.float32); v=(H/2+fk*RY*q[...,1]/z-.5).astype(np.float32); zb,_,_=mesh.draw(gP,ok,gU,Ck,Rk,fk,960,540,jump=1.15); zb=cv2.resize(zb,(W,H),interpolation=cv2.INTER_LINEAR); qs=cv2.remap(zb,u,v,cv2.INTER_LINEAR); hid=(qs>1.12/z+.0005)
        b=cv2.remap(B.astype(np.float32),u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=1); va=cv2.remap(a,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); ok2=(u>=1)&(u<=W-2)&(v>=1)&(v<=H-2)&(zz>.05); u4=cv2.resize(u,(3840,2160),interpolation=cv2.INTER_LINEAR)*2+.5; v4=cv2.resize(v,(3840,2160),interpolation=cv2.INTER_LINEAR)*2+.5; im[i]=cv2.remap(g,u4,v4,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        size=np.clip(fk/np.maximum(z,.05)/(f*np.maximum(iv,1e-4)),.1,1.3)          # how large the thing stands there against the wanted view
        wt[i]=ok2*(b<.02)*np.exp(-7*va)*(1-.99*hid)*np.exp(-np.linalg.norm(Ck-C)/tau)*size
    from concurrent.futures import ThreadPoolExecutor
    cv2.setNumThreads(1); list(ThreadPoolExecutor(3).map(one,range(n))); return im,wt
def median(im,wt):
    n=len(im); out=np.zeros(im.shape[1:],np.uint8)
    def st(y):
        w=np.stack([cv2.resize(wt[i,y//2:y//2+60],(3840,120),interpolation=cv2.INTER_LINEAR) for i in range(n)]); w=np.where(w>=.3*w.max(0,keepdims=True),w,0); x=im[:,y:y+120]
        for c in range(3): o=np.argsort(x[...,c],0,kind='stable'); xs=np.take_along_axis(x[...,c],o,0); ws=np.cumsum(np.take_along_axis(w,o,0),0); j=(ws>=ws[-1:]*.5).argmax(0); out[y:y+120,...,c]=np.take_along_axis(xs,j[None],0)[0]
    from concurrent.futures import ThreadPoolExecutor
    list(ThreadPoolExecutor(3).map(st,range(0,2160,120))); return out
def even(im,wt,ref):
    """every donor gets the slow colours of the reference, so no patches show"""
    r=cv2.resize(ref,(480,270),interpolation=cv2.INTER_AREA).astype(np.float32)
    for i in range(len(im)):
        w=(cv2.resize(wt[i],(480,270),interpolation=cv2.INTER_AREA)>.002).astype(np.float32); d=(cv2.resize(im[i],(480,270),interpolation=cv2.INTER_AREA).astype(np.float32)-r)*w[...,None]; g=cv2.GaussianBlur(w,(0,0),14); d=cv2.GaussianBlur(np.clip(d,-60,60),(0,0),14)/(g+.02)[...,None]; d=cv2.resize(d,(3840,2160),interpolation=cv2.INTER_LINEAR); im[i]=np.clip(im[i].astype(np.float32)-d,0,255).astype(np.uint8)
A0,SK=far()
def dusk(o,sky):
    """what is left of the violet on ground and trees: no blue above green there"""
    from zone import EDGE
    e=cv2.resize(EDGE,(o.shape[1],o.shape[0]),interpolation=cv2.INTER_LINEAR); x=o.astype(np.float32); m=np.maximum(x[...,1],x[...,2]*.92); k=e*(1-cv2.resize(sky.astype(np.float32),(o.shape[1],o.shape[0]),interpolation=cv2.INTER_LINEAR)); cap=m*1.06+4; x[...,0]=x[...,0]+(np.minimum(x[...,0],cap)-x[...,0])*k; gy=x[...,1]; x[...,2]=x[...,2]+(np.minimum(x[...,2],gy*1.12+4)-x[...,2])*k; return np.clip(x,0,255).astype(np.uint8)
if __name__=='__main__':
    w=sys.argv[1]
    if w=='A': K=4196; D=[4158,4166,4174,4182,4190,4194,4196,4197,4198,4199,4200,4202,4204,4378,4384,4390,4402,4414,4426,4438,4450,4462]; inv,sky=A0,SK; tau=9.
    else:
        K=4444; D=[4174,4190,4196,4197,4198,4200,4384,4396,4402,4408,4414,4420,4426,4432,4438,4444,4450,4456,4462]; gP,gU=mesh.grid(A0,*P.cam(4196)); inv,_,_=mesh.draw(gP,A0>0,gU,*P.cam(K),jump=1.12); i2,_,_=mesh.draw(gP,A0>0,gU,*P.cam(K),jump=60.); inv=np.where(inv>0,inv,i2); sky=inv<=0; tau=3.
    im,wt=plate(K,D,inv,tau); med=median(im,wt); even(im,wt,med); med=median(im,wt); tot=wt.max(0); i=D.index(K); own=im[i]; wo=wt[i]; good=(wo>(.02 if w=='A' else .10)).astype(np.float32); good[sky>0]*=0; e=cv2.GaussianBlur(cv2.erode(good,np.ones((9,9),np.uint8)),(0,0),3); e=cv2.resize(e,(3840,2160),interpolation=cv2.INTER_LINEAR)[...,None]; out=np.clip(own*e+med*(1-e),0,255).astype(np.uint8); out=dusk(out,sky)
    np.savez('projects/edit04/cl/h'+w+'0.npz',im=out,inv=inv.astype(np.float32),sky=sky,tot=tot.astype(np.float16)); v=cv2.resize(out,(W,H),interpolation=cv2.INTER_AREA); v2=v.copy(); v2[tot<.0006]=(255,0,255); cv2.imwrite('projects/edit04/tmp/h'+w+'.jpg',np.vstack([v,v2]),[1,90]); print('holes %.3f'%(tot<.0006).mean())
