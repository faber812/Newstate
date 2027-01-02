"""Close the ground map where no camera looked.  -> trk/p2/gfull.npz (T colour, G height on the .0125 grid of a window)"""
import cv2,numpy as np,time,sys; sys.path[:0]=['projects/bad05','.']
from pm import patch,smooth
z=np.load('projects/bad05/trk/p2/groundtex.npz'); X0,X1,Y0,Y1,CH,CT=z['box']; T=z['T'].astype(np.float32); cov=z['cov'].astype(np.uint8); G=z['G']; t=time.time()
x0,x1,y0,y1=-9.,6.,-9.,7.; a,b,c,d=[int(round(v/CT)) for v in (x0-X0,x1-X0,y0-Y0,y1-Y0)]; T=T[c:d,a:b]; cov=cov[c:d,a:b]; ex=max(0,d-int(round((Y1-Y0)/CT)))
# thin strips between buttons are not ground to trust; nor are the dark bits of cars
k=cv2.morphologyEx(cov,cv2.MORPH_OPEN,np.ones((41,41),np.uint8)); L=T.mean(-1); xx=x0+(np.arange(T.shape[1])+.5)*CT; near=xx[None]>-3.2; lo=cv2.GaussianBlur(L,(0,0),8); k=k*(1-((lo<72)&near).astype(np.uint8)); k=cv2.erode(k,np.ones((9,9),np.uint8)); bad=(1-k).astype(np.uint8)
q=cv2.resize(smooth(T,bad),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA); m=(cv2.resize(bad.astype(np.float32),(q.shape[1],q.shape[0]),interpolation=cv2.INTER_AREA)>.02).astype(np.uint8); print(q.shape,'holes %.2f'%m.mean())
r=patch(q,m,260,10); print('%.0fs'%(time.time()-t)); g=cv2.GaussianBlur(bad.astype(np.float32),(0,0),4)[...,None]; u=cv2.resize(r,(T.shape[1],T.shape[0]),interpolation=cv2.INTER_CUBIC)
# the fine grain of real ground lies on the enlarged part too
S=T[:, :]; hp=T-cv2.GaussianBlur(T,(0,0),2.2); good=k>0; ys,xs=np.where(good[200:900,300:700]); hh=hp[200:900,300:700]; tile=np.where(good[200:900,300:700][...,None],hh,0); tile=np.concatenate([tile,tile[::-1]],0); tile=np.concatenate([tile,tile[:,::-1]],1); ty,tx=np.meshgrid(np.arange(T.shape[0])%tile.shape[0],np.arange(T.shape[1])%tile.shape[1],indexing='ij'); u=u+tile[ty,tx]*.8
o=T*(1-g)+u*g; np.savez('projects/bad05/trk/p2/gfull.npz',T=np.clip(o,0,255).astype(np.uint8),box=np.array([x0,x1,y0,y1,CT])); cv2.imwrite('projects/bad05/tmp/gfull.jpg',cv2.resize(np.hstack([np.where(bad[...,None]>0,np.float32([200,0,200]),T)[::-1],o[::-1]]).clip(0,255).astype(np.uint8),None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA),[1,88])
