"""World of a tracked stretch: ground plane, metres, camera for any moment.  geo.load('c1') -> G; G.cam(t) = (C,R,fx,fy,cx,cy) for a 1920x1080 picture, t in source seconds."""
import numpy as np, pycolmap, glob, os
def _slerp(A,B,u):
    from scipy.spatial.transform import Rotation as Ro, Slerp
    return Slerp([0,1],Ro.from_matrix(np.stack([A,B])))(u).as_matrix()
class Geo:
    def __init__(s,name,rec=None,smooth=0):
        d=rec or f'projects/film02/tmp/trk_{name}/rec/0'; r=pycolmap.Reconstruction(d); im=sorted([i for i in r.images.values()],key=lambda i:i.name)
        s.k=np.array([int(i.name.split('.')[0]) for i in im],float); s.C=np.array([i.projection_center() for i in im]); s.R=np.array([i.cam_from_world().rotation.matrix() for i in im]); s.f=[c.params[0] for c in r.cameras.values()][0]
        P=[p for p in r.points3D.values() if p.error<2 and p.track.length()>=3]; s.P=np.array([p.xyz for p in P]); s.col=np.array([p.color for p in P]); s.T=np.eye(3); s.o=np.zeros(3); s.scale=1.
    def frame(s,n,o,fwd,scale):
        """n: up vector in the old world, o: a point on the ground, fwd: rough forward, scale: metres per old unit"""
        z=n/np.linalg.norm(n); y=fwd-z*(fwd@z); y/=np.linalg.norm(y); x=np.cross(y,z); T=np.stack([x,y,z]); s.C=(s.C-o)@T.T*scale; s.P=(s.P-o)@T.T*scale; s.R=s.R@T.T; return s
    def cam(s,t,W=1920,H=1080):
        k=np.clip(t*60,s.k[0],s.k[-1]); i=int(np.clip(np.searchsorted(s.k,k,'right')-1,0,len(s.k)-2)); u=(k-s.k[i])/(s.k[i+1]-s.k[i])
        # cubic through neighbours for the position
        j=[max(i-1,0),i,i+1,min(i+2,len(s.k)-1)]; p=s.C[j]; C=.5*((2*p[1])+(-p[0]+p[2])*u+(2*p[0]-5*p[1]+4*p[2]-p[3])*u*u+(-p[0]+3*p[1]-3*p[2]+p[3])*u**3); R=_slerp(s.R[i],s.R[i+1],u)
        return C,R,s.f*W/1920,s.f*H/880,W/2,H/2
    def proj(s,X,cam):
        C,R,fx,fy,cx,cy=cam; q=(np.atleast_2d(X)-C)@R.T; return np.stack([cx+fx*q[:,0]/q[:,2],cy+fy*q[:,1]/q[:,2],q[:,2]],1)
