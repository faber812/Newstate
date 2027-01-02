"""The valley without holes: soft clean sky, ground filled with its own texture.  -> cl/val2.npz im (scale 1: u=x+X0, v=y+Y0 in the picture of frame 1716), tmp/v3.jpg"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from pm import smooth,one
z=np.load('projects/edit04/cl/valley.npz'); im=z['im'][:,1100:6300]; h,w=im.shape[0]//2,im.shape[1]//2; a=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32); hole=(cv2.resize((im.max(-1)<6).astype(np.float32),(w,h),interpolation=cv2.INTER_AREA)>.02).astype(np.uint8); hole=cv2.morphologyEx(hole,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); hole=cv2.dilate(hole,np.ones((7,7),np.uint8)); X0=(1100-1500)/2; Y0=-250
# sky: bright, bluish or white, joined to the top
b,g,r=cv2.split(a); sky=((b>150)&(b>=r-6)&(g>135)&((b-r)>-4)|(hole>0)).astype(np.uint8); sky[int(1330/2):]=0; n,l,s,c=cv2.connectedComponentsWithStats(cv2.morphologyEx(sky,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))); m=np.isin(l,np.unique(l[0])[np.unique(l[0])>0]).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
known=((m>0)&(hole==0)).astype(np.float32); known[:int(620/2)]*=0      # the top holds marks of the interface
d=cv2.distanceTransform(m,cv2.DIST_L2,5); kk=known*(d>3)
def nc(x,k,s): return cv2.GaussianBlur(x*k[...,None],(0,0),s),cv2.GaussianBlur(k,(0,0),s)
A,K=nc(a,kk,7.); B,L=nc(a,kk,60.); far=smooth(a,(kk<.5).astype(np.uint8)); far=cv2.GaussianBlur(far,(0,0),40.); wide=np.where((L>.02)[...,None],B/np.maximum(L,1e-3)[...,None],far); wide=cv2.GaussianBlur(wide,(0,0),25.); near=np.where((K>.3)[...,None],A/np.maximum(K,1e-3)[...,None],wide); kw=cv2.GaussianBlur((K>.6).astype(np.float32),(0,0),20.)[...,None]; s2=wide*(1-kw)+near*kw
# deeper blue upwards, as in the game's sky
y=np.arange(h)[:,None,None]/h; up=np.clip((.36-y)/.36,0,1)**1.2; s2=s2*(1-.55*up)+np.float32([226,188,132])*.55*up
yy=np.arange(h)[:,None,None].astype(np.float32); mix=np.clip((d-3)/14,0,1)[...,None]*(m>0)[...,None]*np.clip((546-yy)/44,0,1); o=a*(1-mix)+s2*mix; o=np.where(((m>0)&(hole>0))[...,None],s2,o)
M=((hole>0)&(m==0)).astype(np.uint8); M[:int(1180/2)]=0; lo=int(2760/2); M[lo:]=1; o=o[:lo+60]; M=M[:lo+60]; F=m[:lo+60].copy(); F[M>0]=0
t0=int(1150/2); k=.5; q=o[t0:]; qs=cv2.resize(q,None,fx=k,fy=k,interpolation=cv2.INTER_AREA); Ms=(cv2.resize(M[t0:].astype(np.float32),(qs.shape[1],qs.shape[0]),interpolation=cv2.INTER_AREA)>.05).astype(np.uint8); Fs=(cv2.resize(F[t0:].astype(np.float32),(qs.shape[1],qs.shape[0]),interpolation=cv2.INTER_AREA)>.3).astype(np.uint8); Fs[Ms>0]=0
print('ground hole',Ms.mean(),qs.shape); fl=one(qs.astype(np.float32),Ms,rad=160,r=3,F=Fs); fl=fl[0] if isinstance(fl,tuple) else fl; up_=cv2.resize(np.asarray(fl,np.float32),(q.shape[1],q.shape[0]),interpolation=cv2.INTER_CUBIC); w2=cv2.GaussianBlur(cv2.dilate(M[t0:],np.ones((5,5),np.uint8)).astype(np.float32),(0,0),2.)[...,None]; o[t0:]=q*(1-w2)+up_*w2
def stamp(dst,src,flip=False,e=4):
    x0,x1,y0,y1=[int(round(v*1.0093)) for v in dst]; sx,sy=[int(round(v*1.0093)) for v in src]; p=o[sy:sy+y1-y0,sx:sx+x1-x0].copy(); p=p[:,::-1] if flip else p; yy,xx=np.mgrid[0:y1-y0,0:x1-x0]; w=np.clip(np.minimum(np.minimum(xx+1,x1-x0-xx),np.minimum(yy+1,y1-y0-yy))/e,0,1)[...,None]; o[y0:y1,x0:x1]=o[y0:y1,x0:x1]*(1-w)+p*w
stamp((340,532,735,832),(846,735)); stamp((516,760,672,806),(820,672)); stamp((546,646,800,898),(650,800),True); stamp((640,752,800,818),(700,818)); stamp((500,650,800,816),(752,803)); stamp((1830,1960,1262,1306),(1830,1322))
stamp((842,1196,1078,1236),(300,1078),True,34); stamp((960,1150,1236,1400),(300,1236),False,30)
o=np.clip(o,0,255).astype(np.uint8); np.savez('projects/edit04/cl/val3.npz',im=o,X0=X0,Y0=Y0); cv2.imwrite('projects/edit04/tmp/v3.jpg',o,[1,90]); print(o.shape,X0,Y0)
