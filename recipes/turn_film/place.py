"""A place solved from the recording: cameras, points, upright and in metres.  P=Place('r4'); P.cam(k) -> C (world), R (world->camera, x right y down z forward), f (pixels of a 1920 wide picture).  World: x right, y ahead of the first camera, z up."""
import numpy as np,pycolmap,glob,os
from scipy.spatial.transform import Rotation as Ro, Slerp
RY=1080/884
SC={'r4':1.68,'b5':.36}          # metres per unit, from his running speed (6.2 m/s)
class Place:
    def __init__(s,name,scale=None):
        scale=SC.get(name,1.) if scale is None else scale
        D=f'projects/edit04/trk/{name}/rec'; best=None
        for d in sorted(glob.glob(D+'/*')):
            r=pycolmap.Reconstruction(d)
            if best is None or r.num_reg_images()>best.num_reg_images(): best=r
        r=best; s.rec=r; im=sorted(r.images.values(),key=lambda i:int(os.path.basename(i.name)[:5])); s.k=np.array([int(os.path.basename(i.name)[:5]) for i in im]); s.C=np.array([i.projection_center() for i in im]); s.R=np.array([i.cam_from_world().rotation.matrix() for i in im]); s.f=np.array([r.cameras[i.camera_id].params[0] for i in im]); s.cid=np.array([i.camera_id for i in im])
        Q=[(j,p) for j,p in r.points3D.items() if p.error<1.5 and p.track.length()>=3]; s.P=np.array([p.xyz for j,p in Q]); s.pid={j:i for i,(j,p) in enumerate(Q)}; s.col=np.array([p.color for j,p in Q])
        s.vis=[np.array([s.pid[q.point3D_id] for q in i.points2D if q.has_point3D() and q.point3D_id in s.pid],int) for i in im]
        X=s.R[:,0]; w,v=np.linalg.eigh(X.T@X); up=v[:,0]; up*=np.sign(-(s.R[:,1]@up).mean()); s.tilt=np.degrees(np.arcsin(np.clip(np.abs(X@up),0,1))).max()
        y=s.R[0,2]-up*(s.R[0,2]@up); y/=np.linalg.norm(y); x=np.cross(y,up); T=np.stack([x,y,up]); o=s.C[0].copy(); s.C=(s.C-o)@T.T*scale; s.P=(s.P-o)@T.T*scale; s.R=s.R@T.T; s.scale=scale
    def ang(s,i): d=s.R[i,2]; return np.degrees(np.arctan2(d[0],d[1])),np.degrees(np.arcsin(d[2]))
    def cam(s,k):
        i=int(np.clip(np.searchsorted(s.k,k,'right')-1,0,len(s.k)-2)); u=(k-s.k[i])/(s.k[i+1]-s.k[i])
        if u<=0: return s.C[i],s.R[i],s.f[i]
        if u>=1: return s.C[i+1],s.R[i+1],s.f[i+1]
        j=[max(i-1,0),i,i+1,min(i+2,len(s.k)-1)]; p=s.C[j]; C=.5*((2*p[1])+(-p[0]+p[2])*u+(2*p[0]-5*p[1]+4*p[2]-p[3])*u*u+(-p[0]+3*p[1]-3*p[2]+p[3])*u**3); R=Slerp([0,1],Ro.from_matrix(s.R[[i,i+1]]))(u).as_matrix(); return C,R,s.f[i]*(s.f[i+1]/s.f[i])**u
    def proj(s,X,k,W=1920,H=1080):
        C,R,f=s.cam(k); q=(np.atleast_2d(X)-C)@R.T; return np.stack([W/2+f*W/1920*q[:,0]/q[:,2],H/2+f*RY*H/1080*q[:,1]/q[:,2],q[:,2]],1)
if __name__=='__main__':
    import sys
    for n in sys.argv[1:]:
        P=Place(n); print(n,'pictures',len(P.k),'points',len(P.P),'largest lean %.2f deg'%P.tilt,'f',sorted(set(P.f.round(1))))
        for i in range(0,len(P.k),max(1,len(P.k)//24)): a=P.ang(i); print('  %d yaw %.1f pitch %.1f  at %s'%(P.k[i],a[0],a[1],P.C[i].round(2)),'points seen',len(P.vis[i]),'median distance %.1f'%np.median(np.linalg.norm(P.P[P.vis[i]]-P.C[i],axis=1)))
