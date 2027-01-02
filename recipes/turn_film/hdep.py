"""Distances of the closing view: frame 4196 (nobody in front of the hill), the network's picture fitted to the solved points, then pulled onto them by a smooth field.  -> cl/h196.npz (inv 1920x1080, sky)"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from place import Place,RY
import dense,dep
from rot import skylow
from zone import dz
W,H=1920,1080; z_=np.load('projects/edit04/cl/tc_plain.npz')
def pull(inv,uv,w,sg=.5,gx=49,gy=28):
    """log ratio between the solved points and the map as a smooth field on a coarse grid, robust"""
    v=cv2.remap(inv,uv[:,0].astype(np.float32)[None],uv[:,1].astype(np.float32)[None],cv2.INTER_LINEAR)[0]; r=np.log(w/np.maximum(v,1e-4)); ok=np.abs(r)<.8; uv=uv[ok]; r=r[ok]
    import scipy.sparse as sp,scipy.sparse.linalg as sl
    x=uv[:,0]/W*(gx-1); y=uv[:,1]/H*(gy-1); i=np.clip(x.astype(int),0,gx-2); j=np.clip(y.astype(int),0,gy-2); a=x-i; b=y-j; n=len(r); I=np.repeat(np.arange(n),4); J=np.stack([j*gx+i,j*gx+i+1,(j+1)*gx+i,(j+1)*gx+i+1],1).ravel(); Vv=np.stack([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b],1).ravel(); A=sp.csr_matrix((Vv,(I,J)),shape=(n,gx*gy))
    Dx=sp.kron(sp.eye(gy),sp.diags([1,-2,1],[0,1,2],shape=(gx-2,gx))); Dy=sp.kron(sp.diags([1,-2,1],[0,1,2],shape=(gy-2,gy)),sp.eye(gx)); L=(Dx.T@Dx+Dy.T@Dy)*sg*n/300+sp.eye(gx*gy)*.002; ww=np.ones(n)
    for _ in range(12): q=sl.spsolve((A.T@sp.diags(ww)@A+L).tocsc(),A.T@(ww*r)); e=np.abs(A@q-r); ww=1/(1+(e/.05)**2)
    g=cv2.resize(q.reshape(gy,gx).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC); return inv*np.exp(g),np.median(np.abs(r)),np.median(e)
if __name__=='__main__':
    K=4196; P=Place('s9'); f=cv2.resize(cv2.imread(f'projects/edit04/k4/{K:05d}.jpg'),(W,H),interpolation=cv2.INTER_AREA); f=dz(f); T=z_['T'].astype(np.float32); C=z_['C'].astype(np.float32); s=np.clip((f.astype(np.float32)-C)/np.maximum(T,.3)[...,None],0,255).astype(np.uint8)
    # the big interface boxes confuse the network: fill them roughly from their edges first
    m=np.zeros((H,W),np.uint8)
    for x0,y0,x1,y1 in ((716,800,892,1045),(130,440,570,505),(530,245,985,305),(1280,290,1350,500),(1130,90,1280,130),(615,905,680,1060),(1165,905,1400,1060),(920,820,1180,925),(620,0,1330,85),(120,0,460,65),(1380,400,1470,500),(120,1000,1200,1080)): m[y0:y1,x0:x1]=255
    s=cv2.inpaint(s,m,5,cv2.INPAINT_TELEA); cv2.imwrite('projects/edit04/tmp/h196in.jpg',s,[1,90])
    d=dep.run(s[...,::-1],1036,3); d=cv2.resize(d,(W,H),interpolation=cv2.INTER_CUBIC).astype(np.float32); i=int(np.argmin(np.abs(P.k-K))); vis=np.zeros(len(P.P),bool)
    for j in np.where(np.abs(P.k-K)<=8)[0]: vis[P.vis[j]]=True
    p=P.proj(P.P,K); ok=vis&(p[:,2]>.5)&(p[:,0]>4)&(p[:,0]<W-5)&(p[:,1]>4)&(p[:,1]<H-5); p=p[ok]; print('points',len(p),'distances',np.percentile(p[:,2],[0,5,25,50,75,95,100]).round(1))
    sk=cv2.resize(skylow(cv2.resize(s,(960,540),interpolation=cv2.INTER_AREA)).astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0
    q,e=dense.fit(d,p[:,:2],p[:,2],sk); inv=np.maximum(dense.curve(d,q),1e-4); inv2,e0,e1=pull(inv,p[:,:2],1/p[:,2]); print('typical error %.1f%% -> %.1f%%'%(e0*100,e1*100)); np.savez('projects/edit04/cl/h196.npz',inv=inv2.astype(np.float32),raw=d,sky=sk)
    v=cv2.applyColorMap((np.clip(inv2*4,0,1)**.5*255).astype(np.uint8),cv2.COLORMAP_TURBO); v[sk]=v[sk]//3; o=cv2.addWeighted(s,.5,v,.5,0)
    for x,y,zz in p[::3]: cv2.circle(v,(int(x),int(y)),3,tuple(int(c) for c in cv2.applyColorMap(np.uint8([[np.clip(4/zz,0,1)**.5*255]]),cv2.COLORMAP_TURBO)[0,0]),-1); cv2.circle(v,(int(x),int(y)),4,(255,255,255),1)
    cv2.imwrite('projects/edit04/tmp/h196.jpg',np.hstack([cv2.resize(x,(960,540),interpolation=cv2.INTER_AREA) for x in (o,v)]),[1,90])
