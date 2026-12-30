"""Petals that rush at the lens, cover the picture completely at the cut and fly past it into the next scene. Camera space, so it fits between any two shots.
python wall.py out_dir scale [seed] [tone]  -> 000..NNN.npz-free: premultiplied 8 bit png (bgr) + alpha; the cut is between frames CUT-1 and CUT"""
import sys,os,time,math,numpy as np,cv2; sys.path[:0]=['projects/film02','.']
from studio.raster import Scene,lens
from studio.bloom import Mesh,petal
from bloomshot import VIO,MAG,GOLD
CUT,N=26,46
WHITE=((.93,.90,.97),(.74,.60,.95)); RED=((.92,.035,.10),(.50,.0,.03)); SAK=((.99,.46,.62),(.90,.16,.40))
def mesh(L,W,seed):
    P,u,v=petal(L,W,9,7,cup=.34,droop=.42,seed=seed,teeth=0); P[...,0]*=(1-.55*np.clip((u-.55)/.45,0,1)**1.6); M=Mesh(); vein=1-.10*np.abs(np.sin(v*math.pi*3))*(1-u*.5); M.grid(P-[0,L/2,0],P,np.repeat(((.72+.28*u)*vein)[...,None],3,-1),u*0,u*0+1,np.clip(1.15-u*1.5,0,1)); return M.done()
class Wall:
    def __init__(s,W=1920,H=1080,seed=4,n=2300,tone=(VIO,MAG,WHITE),mix=(.62,.22,.12),speed=(6.5,12.),sigma=.085,origin=(0,-.55,7.),cut=CUT,lead=22,jit=(-.06,.17),body=(1.5,.5),deep=(-2,3),grow=.13,tail=0.,size=1.):
        r=np.random.default_rng(seed); s.W,s.H=W,H; s.sc=Scene(W,H,sun=(-.45,-.65,.62),sun_rgb=(1.55,1.48,1.42),sky_rgb=(.50,.50,.62),gnd_rgb=(.30,.22,.36),shadow=(64,4.)); s.cam=((0,0,0),np.array([[1,0,0],[0,0,-1.],[0,1,0]]),987*W/1920,987*1.2273*W/1920,W/2,H/2)
        s.n=n; s.v=r.uniform(*speed,n); s.tc=cut/60+r.normal(0,sigma,n)+.012; a=r.uniform(0,2*math.pi,n); q=np.sqrt(r.random(n)); s.x1=np.stack([np.cos(a)*q*1.05,np.sin(a)*q*.62],1); s.x0=np.array(origin[:2])[None]+r.normal(0,1,(n,2))*list(body); s.z0=origin[2]+r.uniform(*deep,n)
        s.ax=r.normal(0,1,(n,3)); s.ax/=np.linalg.norm(s.ax,axis=1,keepdims=True); s.w=r.uniform(3,10,n)*r.choice([-1,1],n); s.a0=r.uniform(0,6.28,n); s.sz=r.uniform(.75,1.45,n); s.tb=(cut-lead)/60+r.uniform(*jit,n); s.g=grow*np.ones(n); s.sz=s.sz*size; j=r.random(n)<tail; q=r.uniform(.06,.55,n)*j; s.tc=s.tc+q; s.tb=s.tb+q*.9; s.m=[mesh(.20,.062,k+seed) for k in range(3)]; s.k=r.integers(0,3,n); p=r.random(n); c=np.empty((n,6)); e=np.cumsum(mix)
        for i,(lo,hi) in enumerate(zip([0,*e[:-1]],e)): j=(p>=lo)&(p<hi); c[j]=np.concatenate([*map(np.array,tone[i])])
        c[p>=e[-1]]=np.array([*GOLD,*GOLD]); s.c=(c*r.uniform(.72,1.12,(n,1))).astype(np.float32)
    def verts(s,t,k,m):
        z=s.v[k]*(s.tc[k]-t)+.10; u=np.clip(1-z/s.z0[k],0,1.2)[:,None]; xy=s.x0[k]*np.maximum(1-u,0)**1.4+s.x1[k]*np.minimum(u,1)**.8+0; p=np.stack([xy[:,0],z,xy[:,1]],1); a=s.a0[k]+s.w[k]*t; x,y,zz=s.ax[k].T; c,d=np.cos(a),np.sin(a); q=1-c
        R=np.stack([np.stack([c+x*x*q,x*y*q-zz*d,x*zz*q+y*d],-1),np.stack([y*x*q+zz*d,c+y*y*q,y*zz*q-x*d],-1),np.stack([zz*x*q-y*d,zz*y*q+x*d,c+zz*zz*q],-1)],1); tv,tn,tc,ti=s.m[m]; f=lambda A:A[:,ti].reshape(-1,3,3).astype(np.float32); return f(np.einsum('nij,vj->nvi',R,tv[:,:3])*(s.sz[k]*np.clip((t-s.tb[k])/s.g[k],0,1)**.7)[:,None,None]+p[:,None]),f(np.einsum('nij,vj->nvi',R,tn))
    def frame(s,i,K=16):
        t=i/60; dt=1/90; parts=[]
        for m in range(3):
            z=s.v*(s.tc-t)+.10; k=np.where((s.k==m)&(z>.05)&(z<s.z0)&(t+dt>s.tb))[0]
            if not len(k): continue
            v,n=s.verts(t,k,m); e,_=s.verts(t+dt,k,m); tc=s.m[m][2]; ti=s.m[m][3]; mm=tc[:,5][None,:,None]; C=(tc[None,:,:3]*(s.c[k][:,None,:3]*(1-mm)+s.c[k][:,None,3:]*mm))[:,ti].reshape(-1,3,3).astype(np.float32); parts.append((v,s.sc.light(v,n,C,(0,0,0),back=.75,cast=False),e))
        if not parts: return np.zeros((s.H,s.W,3),np.float32),np.zeros((s.H,s.W),np.float32)
        col,cov,_=s.sc.frame(parts,lens(s.cam,K,.010,3.2),np.zeros((s.H,s.W),np.float32)); return col.copy(),cov.copy()
def smear(a,k,cx=.5,cy=.53,n=6):
    """a short pull towards the lens, hides the steps of the motion blur"""
    if k<=0: return a
    h,w=a.shape[:2]; o=np.zeros_like(a)
    for j in range(n): q=1+k*(j/(n-1)-.5); o+=cv2.warpAffine(a,np.float32([[q,0,w*cx*(1-q)],[0,q,h*cy*(1-q)]]),(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return o/n
KINDS=dict(a={},red=dict(tone=(RED,MAG,WHITE),mix=(.66,.17,.11),origin=(-.50,-.12,3.4),cut=17,lead=17,jit=(0,.10),body=(.17,.50),deep=(-.3,.3),speed=(11.,20.),sigma=.05,grow=.05,n=3400,size=.78,tail=.07),
 mag=dict(tone=(SAK,WHITE,MAG),mix=(.58,.30,.08),origin=(.28,.31,3.4),cut=40,lead=37,jit=(0,.22),body=(.17,.42),deep=(-.3,.3),speed=(5.4,11.),sigma=.055,grow=.07,n=3300,size=.80,tail=.05,N=62),
 drop=dict(tone=(VIO,MAG,WHITE),mix=(.44,.24,.16),origin=(.02,-.10,3.6),cut=15,lead=15,jit=(0,.07),body=(.12,.36),deep=(-.3,.3),speed=(13.,26.),sigma=.075,grow=.05,n=2500,size=.80,tail=.10,N=46))
if __name__=='__main__':
    d,sc=sys.argv[1],float(sys.argv[2]); seed=int(sys.argv[3]) if len(sys.argv)>3 else 4; st=int(sys.argv[4]) if len(sys.argv)>4 else 1; off=int(sys.argv[5]) if len(sys.argv)>5 else 0; os.makedirs(d,exist_ok=True); kind=sys.argv[6] if len(sys.argv)>6 else 'a'; kw=dict(KINDS[kind]); N=kw.pop('N',N); w=Wall(int(1920*sc),int(1080*sc),seed,**kw); T=time.time()
    for i in range(off,N,st):
        if os.path.exists(f'{d}/{i:03d}.npz'): continue
        c,a=w.frame(i,K=16); q=np.dstack([c,a]).astype(np.float32); q=smear(q,.05); np.savez_compressed(f'{d}/{i:03d}.npz',c=np.clip(q[...,:3],0,4).astype(np.float16),a=np.clip(q[...,3]*255+.5,0,255).astype(np.uint8)); print(i,'cover %.3f min %.2f'%(q[...,3].mean(),np.percentile(q[...,3],.5)),'%.1fs'%(time.time()-T),flush=True)
