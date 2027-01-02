"""The field of the two-camera fight: both solved cameras, points, upright, in metres.
W=Duel(); W.cam('a',470) -> C (world), R (world->camera; x right, y down, z forward), f (pixels at 1920x884 for a, 1080x942 window for b).  World: x right, y ahead, z up."""
import numpy as np,pycolmap,glob,os,sys
from scipy.spatial.transform import Rotation as Ro, Slerp
RY=1080/884; FB=957.; CB=(511.,483.)
class Duel:
    def __init__(s,name='duel',scale=1.,model=None):
        D=f'/home/user/Newstate/projects/bad05/trk/{name}/rec'; best=None
        for d in sorted(glob.glob(D+'/*')):
            if model is not None and os.path.basename(d)!=str(model): continue
            r=pycolmap.Reconstruction(d)
            if best is None or r.num_reg_images()>best.num_reg_images(): best=r; s.dir=d
        r=best; s.rec=r; I={'a':[],'b':[]}
        for i in r.images.values(): I[i.name[0]].append((int(os.path.basename(i.name)[:5]),i))
        s.k={};s.C={};s.R={};s.f={};s.vis={}
        Q=[(j,p) for j,p in r.points3D.items() if p.error<1.6 and p.track.length()>=3]; s.P=np.array([p.xyz for j,p in Q]); s.pid={j:i for i,(j,p) in enumerate(Q)}; s.col=np.array([p.color for j,p in Q])
        for c in 'ab':
            L=sorted(I[c],key=lambda x:x[0]); s.k[c]=np.array([x[0] for x in L]); s.C[c]=np.array([x[1].projection_center() for x in L]); s.R[c]=np.array([x[1].cam_from_world().rotation.matrix() for x in L]); s.f[c]=np.array([r.cameras[x[1].camera_id].params[0] for x in L]); s.vis[c]=[np.array([s.pid[q.point3D_id] for q in x[1].points2D if q.has_point3D() and q.point3D_id in s.pid],int) for x in L]
        X=np.concatenate([s.R[c][:,0] for c in 'ab' if len(s.R[c])]); w,v=np.linalg.eigh(X.T@X); up=v[:,0]; up*=np.sign(-(s.R['a'][:,1]@up).mean()); s.tilt=np.degrees(np.arcsin(np.clip(np.abs(X@up),0,1)))
        y=s.R['a'][0,2]-up*(s.R['a'][0,2]@up); y/=np.linalg.norm(y); x=np.cross(y,up); T=np.stack([x,y,up]); o=s.C['a'][0].copy()
        for c in 'ab':
            if len(s.R[c]): s.C[c]=(s.C[c]-o)@T.T*scale; s.R[c]=s.R[c]@T.T
        s.P=(s.P-o)@T.T*scale; s.scale=scale
    def yp(s,R): d=R[2]; return np.degrees(np.arctan2(d[0],d[1])),np.degrees(np.arcsin(d[2]))
    def cam(s,c,k):
        K,C,R,f=s.k[c],s.C[c],s.R[c],s.f[c]; i=int(np.clip(np.searchsorted(K,k,'right')-1,0,len(K)-2)); u=(k-K[i])/(K[i+1]-K[i])
        if u<=0: return C[i],R[i],f[i]
        if u>=1: return C[i+1],R[i+1],f[i+1]
        j=[max(i-1,0),i,i+1,min(i+2,len(K)-1)]; p=C[j]; c_=.5*((2*p[1])+(-p[0]+p[2])*u+(2*p[0]-5*p[1]+4*p[2]-p[3])*u*u+(-p[0]+3*p[1]-3*p[2]+p[3])*u**3); return c_,Slerp([0,1],Ro.from_matrix(R[[i,i+1]]))(u).as_matrix(),f[i]
    def proj(s,X,c,k,W=1920,H=1080):
        """a: film points 1920x1080; b: native window points 1080x942"""
        C,R,f=s.cam(c,k); q=(np.atleast_2d(X)-C)@R.T
        if c=='a': return np.stack([W/2+f*W/1920*q[:,0]/q[:,2],H/2+f*RY*H/1080*q[:,1]/q[:,2],q[:,2]],1)
        return np.stack([CB[0]+f*q[:,0]/q[:,2],CB[1]+f*q[:,1]/q[:,2],q[:,2]],1)
if __name__=='__main__':
    W=Duel(*sys.argv[1:2]); print(W.dir,'mine',len(W.k['a']),W.k['a'][[0,-1]],'his',len(W.k['b']),W.k['b'][[0,-1]],'points',len(W.P),'lean',np.percentile(W.tilt,[50,90,100]).round(2),'f',set(W.f['a'].round(1)),set(W.f['b'].round(1)))
    for c in 'ab':
        for i in range(0,len(W.k[c]),max(1,len(W.k[c])//26)): a=W.yp(W.R[c][i]); print('  ',c,W.k[c][i],'yaw %.1f pitch %.1f'%a,'at',W.C[c][i].round(2),'points',len(W.vis[c][i]))
    for a in range(440,700,10):
        b=a+715
        if W.k['a'][0]<=a<=W.k['a'][-1] and W.k['b'][0]<=b<=W.k['b'][-1]: p=W.cam('a',a)[0]; q=W.cam('b',b)[0]; print(a,b,'apart %.2f'%np.linalg.norm(p-q),'his from mine',(q-p).round(2))
