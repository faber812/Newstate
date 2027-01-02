"""Hidden places of a frame from other frames, through the solved cameras and the distances.  from donor import Scene"""
import cv2,numpy as np,glob,os
from place import Place,RY
W,Hh=1920,1080
class Scene:
    def __init__(s,name):
        s.P=Place(name); s.zk=sorted(int(os.path.basename(f)[:5]) for f in glob.glob(f'projects/edit04/trk/{name}/z/*.npy')); s.name=name; s.zc={}
        x,y=np.meshgrid(np.arange(W)+.5,np.arange(Hh)+.5); s.xy=np.stack([x-W/2,y-Hh/2],-1).astype(np.float32)
    def z(s,k):
        """inverse distance of frame k at full size; frames without their own map take the nearest one turned into place"""
        if k in s.zc: return s.zc[k]
        a=min(s.zk,key=lambda q:abs(q-k)); d=cv2.resize(np.load(f'projects/edit04/trk/{s.name}/z/{a:05d}.npy').astype(np.float32),(W,Hh),interpolation=cv2.INTER_LINEAR)
        if a!=k:          # move the map: two rounds of looking up through the guess are enough for neighbours
            o=d
            for _ in range(3): u,v,zz=s.to(k,a,o); q=cv2.remap(d,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); o=q*s.ratio(k,a,q,u,v)
            d=o
        s.zc[k]=d
        if len(s.zc)>8: s.zc.pop(next(iter(s.zc)))
        return d
    def ratio(s,k,a,inv,u,v):
        """inverse distance along a's axis -> along k's axis for the points seen at (u,v) of a"""
        Ca,Ra,fa=s.P.cam(a); Ck,Rk,fk=s.P.cam(k); r=np.stack([(u+.5-W/2)/fa,(v+.5-Hh/2)/(fa*RY),np.ones_like(u)],-1); X=(r/np.maximum(inv,1e-4)[...,None])@Ra+Ca; zk=(X-Ck)@Rk[2]; return (1/np.maximum(zk,.3)/np.maximum(inv,1e-4)).astype(np.float32)
    def to(s,k,d,inv=None,C=None,R=None,f=None):
        """where the pixels of frame k (or of a free camera) lie in frame d: u, v, distance there"""
        inv=s.z(k) if inv is None else inv; Ck,Rk,fk=s.P.cam(k) if C is None else (C,R,f); Cd,Rd,fd=s.P.cam(d); r=np.stack([s.xy[...,0]/fk,s.xy[...,1]/(fk*RY),np.ones((Hh,W),np.float32)],-1).astype(np.float32)
        M=(Rd@Rk.T).astype(np.float32); t=(Rd@(Ck-Cd)).astype(np.float32); q=r@M.T+t*inv[...,None]; zz=np.maximum(q[...,2],1e-3); return (q[...,0]/zz*fd+W/2-.5).astype(np.float32),(q[...,1]/zz*fd*RY+Hh/2-.5).astype(np.float32),q[...,2]
