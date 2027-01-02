"""The wall picture finished: window put in order, holes filled, openings.  -> cl/wall3.npz im (BGR), op (how open: 255 = one looks through)"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from pm import one
z=np.load('projects/edit04/cl/wallraw.npz'); im=z['im'].astype(np.float32); hole=(z['tot']==0).astype(np.uint8); h,w=hole.shape
# lower half of the window: its posts go on downwards as they are above
for a,b in ((430,762),(1058,1200),(1545,1606)):
    for y in range(566,912):
        q=(y-566)%240; s=560-q if q<120 else 440+(q-120); f=min(1,(y-566)/12.,(912-y)/10.); im[y,a:b]=im[y,a:b]*(1-f)+im[s,a:b]*f; hole[y,a:b]=0
hole[345:692,1606:1672]=1; hole[1005:1060,3940:]=1; hole[1290:,:]=np.where(hole[1290:,:]>0,1,0)
# skirting board: same along the whole wall
for y in range(1246,h):
    m=hole[y]>0
    if m.any(): src=np.where(~m)[0]; j=src[(np.searchsorted(src,np.where(m)[0])*0+np.arange(m.sum())*1)%max(len(src),1)] if len(src) else None; im[y,m]=im[y,j] if j is not None else im[y-1,m]; hole[y]=0
k=.5; s=cv2.resize(im,None,fx=k,fy=k,interpolation=cv2.INTER_AREA); M=(cv2.resize(hole.astype(np.float32),(s.shape[1],s.shape[0]),interpolation=cv2.INTER_AREA)>.02).astype(np.uint8); M=cv2.dilate(M,np.ones((3,3),np.uint8)); F=np.zeros_like(M)
for a,b,c,d in ((430,1620,230,1010),(3060,3590,230,1080)): F[int(c*k):int(d*k),int(a*k):int(b*k)]=1
F[M>0]=0; o=s.copy(); n,l,st,_=cv2.connectedComponentsWithStats(cv2.dilate(M,np.ones((9,9),np.uint8))); print('pieces',n-1,'area %.3f'%M.mean())
for i in range(1,n):
    x,y,ww,hh,_=st[i]; p=70+min(ww,hh)//2; q=slice(max(0,y-p),min(s.shape[0],y+hh+p)),slice(max(0,x-p),min(s.shape[1],x+ww+p)); mine=(l[q]==i)&(M[q]>0); r=one(o[q],M[q],110,3,F[q]); o[q]=np.where(mine[...,None],r,o[q]); M[q]=np.where(mine,0,M[q])
up=cv2.resize(o,(w,h),interpolation=cv2.INTER_CUBIC); hw=cv2.GaussianBlur(cv2.dilate(hole,np.ones((7,7),np.uint8)).astype(np.float32),(0,0),2.)[...,None]; im=im*(1-hw)+up*hw
op=np.zeros((h,w),np.uint8)
for p in ([(762,328),(1064,330),(1064,910),(762,910)],[(1198,330),(1548,330),(1550,908),(1198,908)],[(3150,308),(3527,308),(3527,974),(3143,982)]): cv2.fillPoly(op,[np.int32(p)],255,cv2.LINE_AA)
np.savez('projects/edit04/cl/wall3.npz',im=np.clip(im,0,255).astype(np.uint8),op=op); v=im.copy(); v[op>128]=v[op>128]*.6+np.float32([200,160,0])*.4; cv2.imwrite('projects/edit04/tmp/w3.jpg',cv2.resize(np.clip(v,0,255).astype(np.uint8),None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA),[1,90])
