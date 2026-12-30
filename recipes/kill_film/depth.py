"""Metric depth of a tracked frame: Depth Anything's shape, the tracked points' metres."""
import sys,numpy as np,cv2; sys.path[:0]=['projects/film02','.']
from studio import freeze
def raw(im,side=644):
    H,W=im.shape[:2]; h,w=side//14*14,int(side*W/H)//14*14; x=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255; x=((x-(.485,.456,.406))/(.229,.224,.225)).transpose(2,0,1)[None].astype(np.float32); s=freeze.session('depth'); return s.run(None,{s.get_inputs()[0].name:x})[0][0]
def guided(d,im,r=8,e=2e-4):
    g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype(np.float32)/255; b=lambda a:cv2.boxFilter(a,-1,(r,r)); mg,md=b(g),b(d); A=(b(g*d)-mg*md)/(b(g*g)-mg*mg+e); return b(A)*g+b(md-A*mg)
def fit(d,uv,iz):
    """inverse depth = a*d+b, robust"""
    q=d[np.clip(uv[:,1].astype(int),0,d.shape[0]-1),np.clip(uv[:,0].astype(int),0,d.shape[1]-1)]; A=np.stack([q,np.ones_like(q)],1); w=np.ones(len(q))
    for _ in range(25): c=np.linalg.lstsq(A*w[:,None],iz*w,rcond=None)[0]; r=np.abs(A@c-iz); s=np.median(r)*1.5+1e-6; w=1/np.sqrt(1+(r/s)**2)
    return c,np.median(r)
def metric(G,im,cam,side=644):
    """inverse depth map (1/m) of a 1920x1080 frame"""
    H,W=im.shape[:2]; d=cv2.resize(raw(im,side),(W,H),interpolation=cv2.INTER_CUBIC); q=G.proj(G.P,cam); m=(q[:,2]>.5)&(q[:,0]>5)&(q[:,0]<W-5)&(q[:,1]>5)&(q[:,1]<H-5)&(q[:,2]<80); c,e=fit(d,q[m,:2],1/q[m,2]); return c[0]*d+c[1],c,e
if __name__=='__main__':
    import c1,time; G=c1.world(); O=[]
    for t in (5.5,5.95):
        cam=G.cam(t); f=next(c1.frames(c1.SRC,1920,1080,t-.004,1,fps=60)); a=time.time(); iz,c,e=metric(G,f,cam); print(t,'%.1fs'%(time.time()-a),'fit',c,'median error in 1/m %.4f'%e); C,R,fx,fy,cx,cy=cam; yy,xx=np.mgrid[0:1080,0:1920]; z=1/np.maximum(iz,1e-3); d=np.stack([(xx+.5-cx)/fx,(yy+.5-cy)/fy,np.ones_like(xx,float)],-1)@R; h=C[2]+d[...,2]*z; v=cv2.applyColorMap(np.uint8(np.clip((h+.5)/3.5,0,1)*255),cv2.COLORMAP_TURBO); v[h<.25]=(f[h<.25][:,::-1]*.8).astype(np.uint8); O.append(np.hstack([cv2.resize(cv2.applyColorMap(np.uint8(np.clip(iz/.35,0,1)*255),cv2.COLORMAP_INFERNO),(960,540)),cv2.resize(v,(960,540))]))
    cv2.imwrite('projects/film02/lab/t/dep.jpg',np.vstack(O),[1,88])
