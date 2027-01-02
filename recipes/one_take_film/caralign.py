"""Where does my car stand at my frame 460? Moves the car cut out of his frame until it lies on my own picture of it."""
import sys,cv2,numpy as np,json; sys.path[:0]=['projects/bad05','.']
from bcar import *
from seg import film,cut
W=Duel('p2'); C,R,f=W.cam('a',460); A=film('a',460); S_=3; w,h=1920//S_,1080//S_
HUD=[(684,656,1238,746),(1046,496,1156,656),(520,790,640,924),(462,934,540,1022),(0,992,706,1080),(604,820,884,1060),(610,1020,1230,1080),(920,820,1240,936),(1100,916,1300,1060),(1290,910,1410,1052),(1406,926,1508,1046)]
H=np.ones((1080,1920),np.float32)
for x0,y0,x1,y1 in HUD: H[y0:y1,x0:x1]=0
H[:640]=0; H=cv2.resize(H,(w,h),interpolation=cv2.INTER_AREA); a=cv2.resize(A,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32); k=1190; Pt,U,V,z=points(W,k); my,his=masks(k); med=np.median(z[my>.9]); ok=(my>.5)&(z>med*.72)&(z<med*1.35); tex=film('b',k); hb=hudb(6)
lo=lambda x,s: cv2.GaussianBlur(x,(0,0),s)
def score(d,ret=False):
    dw=(P(W,460)-P(W,k-715)-off(k)+np.array(d)@R).astype(np.float32); im,zb,ub,vb=draw(Pt+dw,U,V,ok,C,R,f,tex,w,h); g=cv2.remap((1-hb).astype(np.float32),ub,vb,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*(zb>0)*(H>.95)
    if g.sum()<1200: return -1
    x=np.concatenate([lo(im.mean(-1),1.),lo(im[...,2]-im[...,0],1.)*2]); y=np.concatenate([lo(a.mean(-1),1.),lo(a[...,2]-a[...,0],1.)*2]); m=np.concatenate([g,g]); q=[]
    for X,Y in ((lo(im.mean(-1),1.2),lo(a.mean(-1),1.2)),(lo(im[...,2]-im[...,0],1.5),lo(a[...,2]-a[...,0],1.5))): mx,my_=(X*g).sum()/g.sum(),(Y*g).sum()/g.sum(); q.append(((X-mx)*(Y-my_)*g).sum()/np.sqrt((((X-mx)**2)*g).sum()*(((Y-my_)**2)*g).sum()+1e-6))
    s=q[0]+.5*q[1]+.00002*g.sum()
    return (s,im,zb,g) if ret else s
best=(-9,None)
for dz in np.arange(-1.3,.21,.15):
    for dx in np.arange(-.5,.51,.1):
        for dy in np.arange(-.3,.61,.1):
            s=score((dx,dy,dz)); best=max(best,(s,(dx,dy,dz)))
print('coarse',best); d=np.array(best[1]); st=.05
while st>.006:
    imp=False
    for i in range(3):
        for sg in (-1,1):
            e=d.copy(); e[i]+=sg*st; s=score(e)
            if s>best[0]: best=(s,tuple(e)); d=e; imp=True
    if not imp: st/=2
print('fine',best); s,im,zb,g=score(d,True); dw=P(W,460)-P(W,k-715)-off(k)+d@R; json.dump({'k':k,'d':list(map(float,d)),'dw':list(map(float,dw))},open('projects/bad05/trk/p2/caralign.json','w')); v=a.copy(); v[zb>0]=im[zb>0]; cv2.imwrite('projects/bad05/tmp/cal.jpg',cv2.resize(np.hstack([a[190:],v[190:]]).clip(0,255).astype(np.uint8),None,fx=1.5,fy=1.5),[1,90])
