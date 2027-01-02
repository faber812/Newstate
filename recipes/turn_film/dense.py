"""Distance of every pixel of solved frames, in the units of the place.  python dense.py place a:b:step ...  -> trk/place/z/f.npy (960x540 float16, distance along the view) ; python dense.py place test f
The network's picture of near and far is fitted to the solved points of the same frame."""
import sys,os,cv2,numpy as np,time; sys.path[:0]=['projects/edit04','.']
from place import Place
from sheet import rd
import dep
from rot import skylow
z_=np.load('projects/edit04/cl/tc_plain.npz'); T=cv2.resize(z_['T'].astype(np.float32),(1920,884),interpolation=cv2.INTER_AREA); C=cv2.resize(z_['C'].astype(np.float32),(1920,884),interpolation=cv2.INTER_AREA)
ZN=len(sys.argv)>1 and sys.argv[1] in ('s8','s2','s7')
if ZN: from zone import dz
def plain(f):
    if ZN: f=cv2.resize(dz(cv2.resize(f,(1920,1080),interpolation=cv2.INTER_LINEAR)),(f.shape[1],f.shape[0]),interpolation=cv2.INTER_AREA)
    return np.clip((f.astype(np.float32)-C)/np.maximum(T,.3)[...,None],0,255).astype(np.uint8)
KN=9
def basis(v,kn):
    """weights of the knots for every value (straight lines between knots, straight on outside)"""
    j=np.clip(np.searchsorted(kn,v,'right')-1,0,len(kn)-2); t=(v-kn[j])/(kn[j+1]-kn[j]); return j,t
def fit(d,uv,z,sky=None,man=None):
    """inverse distance as a smooth rising curve of the network's value, through the solved points; the sky lies at 0"""
    v=cv2.remap(d,uv[:,0].astype(np.float32)[None],uv[:,1].astype(np.float32)[None],cv2.INTER_LINEAR)[0].astype(float); w=1/z; n0=len(v); hs=sky is not None and sky.sum()>3000
    b=np.clip((np.log(np.maximum(z,.8))*4).astype(int),0,40); cnt=np.bincount(b,minlength=41); bw=np.sqrt(np.minimum(1.,60./np.maximum(cnt[b],1)))          # near and far count alike, however many points they have
    lo=float(np.median(d[sky])) if hs else float(d.min()); hi=float(np.percentile(d,99.9)); kn=lo+(hi-lo)*np.linspace(0,1,KN)**1.5
    if hs: n=80; v=np.concatenate([v,np.full(n,lo)]); w=np.concatenate([w,np.full(n,.001)]); bw=np.concatenate([bw,np.ones(n)])
    j,t=basis(v,kn); A=np.zeros((len(v),KN)); A[np.arange(len(v)),j]=1-t; A[np.arange(len(v)),j+1]+=t; h=np.diff(kn); D=np.zeros((KN-2,KN))
    for i in range(KN-2): D[i,i]=1/h[i]; D[i,i+1]=-1/h[i]-1/h[i+1]; D[i,i+2]=1/h[i+1]
    D*=h.mean(); q0=np.polyfit(v,w,1); q=np.polyval(q0,kn); W=np.ones_like(w)
    for _ in range(15):
        s_=1/np.maximum(w,.03); u_=W*s_*bw; M=np.concatenate([A*u_[:,None],D*np.sqrt((bw**2).sum())*.5]); q=np.linalg.lstsq(M,np.concatenate([w*u_,np.zeros(KN-2)]),rcond=None)[0]; r=np.abs(A@q-w)*s_; W=1/(1+(r/.10)**2)
    for i in range(1,KN): q[i]=max(q[i],q[i-1]+1e-5)
    return (kn,q),np.median(r[:n0])
def curve(d,c):
    j,t=basis(d,c[0]); return (c[1][j]*(1-t)+c[1][j+1]*t).astype(np.float32)
def one(P,k,f,side=518,th=2):
    s=plain(f); d=dep.run(s[...,::-1],side,th); d=cv2.resize(d,(960,540),interpolation=cv2.INTER_CUBIC).astype(np.float32); i=int(np.argmin(np.abs(P.k-k))); free=P.f[i]<1200; p=P.proj(P.P,k,960,540); sure=np.zeros(len(P.P),bool)
    for j in np.where(np.abs(P.k-k)<=14)[0]: sure[P.vis[j]]=True
    # points seen in the frames around this one, and whatever is close by: nothing but the player can hide that
    p=p[(sure|(p[:,2]<7.5))&(p[:,2]>.5)&(p[:,0]>4)&(p[:,0]<955)&(p[:,1]>4)&(p[:,1]<535)]
    p=p[~((p[:,0]>(325 if free else 345))&(p[:,0]<(505 if free else 630))&(p[:,1]>(285 if free else 200)))]
    sk=skylow(cv2.resize(s,(960,540),interpolation=cv2.INTER_AREA)); q,e=fit(d,p[:,:2],p[:,2],sk); inv=np.maximum(curve(d,q),1e-4); return inv,q,e,len(p),s
if __name__=='__main__':
    P=Place(sys.argv[1]); D=f'projects/edit04/trk/{sys.argv[1]}/z'; os.makedirs(D,exist_ok=True)
    if sys.argv[2]=='test':
        O=[]
        for k in map(int,sys.argv[3:]):
            for _,f in rd(k,k+1,1,1920,884):
                t=time.time(); inv,q,e,n,s=one(P,k,f); print(k,'curve',np.round(q[1],3),'typical error %.1f%%'%(e*100),n,'points  %.1fs'%(time.time()-t)); v=cv2.applyColorMap((np.clip(inv*3,0,1)**.5*255).astype(np.uint8),cv2.COLORMAP_TURBO); O.append(np.hstack([cv2.resize(s,(960,540),interpolation=cv2.INTER_AREA),v]))
        cv2.imwrite('projects/edit04/tmp/dense.jpg',np.vstack(O),[1,88])
    else:
        t=time.time(); n=0
        for r in sys.argv[2:]:
            a,b,st=map(int,r.split(':'))
            for k,f in rd(a,b,st,1920,884): inv,q,e,m,s=one(P,k,f); np.save(f'{D}/{k:05d}.npy',inv.astype(np.float16)); n+=1; print(k,'%.1f%%'%(e*100),m,end='  ',flush=True)
        print('\nDONE',n,'%.0fs'%(time.time()-t))
