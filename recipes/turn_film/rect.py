"""Flat pictures of the room's surfaces from all frames in the room.  rect(plane, frames) -> texture, how often seen
plane: o (corner), a, b (unit directions of picture right / picture down), wa, wb (size), ppu"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from place import Place,RY
from sheet import rd
Z=np.load('projects/edit04/cl/tc_plain.npz'); T=Z['T'].astype(np.float32); C=Z['C'].astype(np.float32); W,H=1920,1080
BOX=[(60,440,640,620),(30,540,330,720),(716,800,892,1045),(120,980,1340,1080),(440,0,1380,140),(900,395,1020,505),(150,640,260,770),(1580,395,1690,525),(1690,530,1790,625),(1720,950,1920,1080),(460,930,540,1030),(500,770,620,900),(920,825,1180,925),(1160,915,1500,1070),(1830,100,1910,420),(1660,0,1730,60),(1180,70,1290,140),(880,440,1040,640),(620,620,1330,760),(720,120,1200,260),(640,560,1030,1080),(1840,690,1920,760),(1330,930,1510,1040),(1260,480,1340,560)]
B0=((T<.5)|(np.abs(cv2.Laplacian(cv2.GaussianBlur(T,(0,0),1.2),cv2.CV_32F))>.06)).astype(np.uint8)
for x0,y0,x1,y1 in BOX: B0[y0:y1,x0:x1]=1
B0=cv2.dilate(B0,np.ones((7,7),np.uint8))
def clean(f): return np.clip((f.astype(np.float32)-C)/np.maximum(T,.3)[...,None],0,255).astype(np.uint8)
def rect(P,pl,frames,far=12.):
    w,h=int(pl['wa']*pl['ppu']),int(pl['wb']*pl['ppu']); X=pl['o'][None,None]+((np.arange(w)+.5)/pl['ppu'])[None,:,None]*pl['a']+((np.arange(h)+.5)/pl['ppu'])[:,None,None]*pl['b']; X=X.astype(np.float32); n=np.cross(pl['a'],pl['b']); S=[];G=[]
    for k,f in frames:
        Ck,R,fk=P.cam(k); q=(X-Ck.astype(np.float32))@R.T.astype(np.float32); z=q[...,2]; u=(W/2+fk*q[...,0]/np.maximum(z,.05)-.5).astype(np.float32); v=(H/2+fk*RY*q[...,1]/np.maximum(z,.05)-.5).astype(np.float32); ok=(z>.25)&(u>2)&(u<W-3)&(v>2)&(v<H-3); b=cv2.remap(B0.astype(np.float32),u,v,cv2.INTER_LINEAR,borderValue=1); d=np.linalg.norm(X-Ck,axis=-1); cosa=np.abs(((X-Ck)@n.astype(np.float32)))/d; g=ok*(b<.05)*cosa*fk/d/pl['ppu']; S.append(cv2.remap(clean(f),u,v,cv2.INTER_LINEAR)); G.append(np.minimum(g,1.5).astype(np.float32))
    S=np.stack(S); G=np.stack(G); out=np.zeros((h,w,3),np.uint8); tot=G.sum(0)
    for y in range(0,h,60):          # weighted median, sharp frames count more
        x=S[:,y:y+60]; g=G[:,y:y+60]; g=np.where(g>=.55*g.max(0,keepdims=True),g,0)
        for c in range(3): o=np.argsort(x[...,c],0,kind='stable'); xs=np.take_along_axis(x[...,c],o,0); ws=np.cumsum(np.take_along_axis(g,o,0),0); j=(ws>=ws[-1:]*.5).argmax(0); out[y:y+60,...,c]=np.take_along_axis(xs,j[None],0)[0]
    return out,tot
if __name__=='__main__':
    P=Place('s3'); Q=P.P; m=(Q[:,1]<13.0)&(Q[:,1]>6)&(Q[:,0]>-10)&(Q[:,0]<2.5); h,e=np.histogram(Q[m][:,2],np.arange(-4,3,.05)); print('floor / ceiling',[(round(e[q],2),int(h[q])) for q in np.argsort(-h)[:10]])
    K=[k for k in P.k if 1002<=k<=1345]; fr=[(k,next(rd(k,k+1,1,W,H))[1]) for k in K[::2]]; print(len(fr),'frames')
    a=np.radians(94.2); n=np.array([np.cos(a),np.sin(a),0]); t=np.array([n[1],-n[0],0]); o=n*13.254+t*(-10.5)+np.array([0,0,1.6]); pl=dict(o=o,a=t,b=np.array([0,0,-1.]),wa=15.,wb=5.,ppu=160); im,tot=rect(P,pl,fr); v=im.copy(); v[tot<.02]=(255,0,255); cv2.imwrite('projects/edit04/tmp/wall.jpg',v,[1,90]); print(im.shape)
