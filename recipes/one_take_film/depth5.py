"""Inverse distance of solved frames (units of the place).  python depth5.py place a|b k k k ... | a:b:step  -> trk/<place>/z/a_00461.npy (half size of the source picture, float16)
Depth-Anything's picture of near and far is fitted to the solved points of the same frame (a smooth rising curve), the sky lies at 0."""
import sys,os,cv2,numpy as np,time,onnxruntime as ort; sys.path[:0]=['projects/bad05','.']
from sheet import rd
S='projects/bad05/lab/models/depth_v2_s_dyn.onnx'; _s=None
def net(rgb,side=518,th=1):
    global _s
    if _s is None: o=ort.SessionOptions(); o.intra_op_num_threads=th; o.log_severity_level=3; _s=ort.InferenceSession(S,o,providers=['CPUExecutionProvider'])
    h,w=rgb.shape[:2]; H=side//14*14; W=int(side*w/h)//14*14; x=cv2.resize(rgb,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255; x=(x-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225]); return np.squeeze(_s.run(None,{_s.get_inputs()[0].name:x.transpose(2,0,1)[None]})[0])
def sky(g):
    """rough sky from a BGR frame (half size): bright, not warm, joined to the top"""
    q=g.astype(np.float32)/255; mx,mn=q.max(-1),q.min(-1); L=q@np.float32([.11,.59,.3]); c=(L>.50)&(q[...,0]-q[...,2]>-.012)&((mx-mn)/(mx+.02)<.5); c[:3]|=c[3:6]; c=cv2.morphologyEx(c.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); c=cv2.morphologyEx(c,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); n,lb,st,_=cv2.connectedComponentsWithStats(c); k=(st[:,1]<12)&(st[:,4]>900); k[0]=False; return k[lb]
KN=9
def basis(v,kn): j=np.clip(np.searchsorted(kn,v,'right')-1,0,len(kn)-2); return j,(v-kn[j])/(kn[j+1]-kn[j])
def fit(d,uv,z,sk):
    v=cv2.remap(d,uv[:,0].astype(np.float32)[None],uv[:,1].astype(np.float32)[None],cv2.INTER_LINEAR)[0].astype(float); w=1/z; n0=len(v); zz=np.median(z); hs=sk.sum()>2000
    b=np.clip((np.log(np.maximum(z/zz,.02))*4+20).astype(int),0,40); cnt=np.bincount(b,minlength=41); bw=np.sqrt(np.minimum(1.,60./np.maximum(cnt[b],1))); lo=float(np.median(d[sk])) if hs else float(d.min()); hi=float(np.percentile(d,99.9)); kn=lo+(hi-lo)*np.linspace(0,1,KN)**1.5
    if hs: n=80; v=np.concatenate([v,np.full(n,lo)]); w=np.concatenate([w,np.full(n,.002/zz)]); bw=np.concatenate([bw,np.ones(n)])
    j,t=basis(v,kn); A=np.zeros((len(v),KN)); A[np.arange(len(v)),j]=1-t; A[np.arange(len(v)),j+1]+=t; h=np.diff(kn); D=np.zeros((KN-2,KN))
    for i in range(KN-2): D[i,i]=1/h[i]; D[i,i+1]=-1/h[i]-1/h[i+1]; D[i,i+2]=1/h[i+1]
    D*=h.mean(); q=np.polyval(np.polyfit(v,w,1),kn); W=np.ones_like(w); lim=.15/zz
    for _ in range(18):
        s=1/np.maximum(w,lim); u=W*s*bw; M=np.concatenate([A*u[:,None],D*np.sqrt((bw**2).sum())*.35]); q=np.linalg.lstsq(M,np.concatenate([w*u,np.zeros(KN-2)]),rcond=None)[0]; r=np.abs(A@q-w)*s; W=1/(1+(r/.10)**2)
    for i in range(1,KN): q[i]=max(q[i],q[i-1]+1e-6)
    return (kn,q),float(np.median(r[:n0]))
def curve(d,c): j,t=basis(d,c[0]); return (c[1][j]*(1-t)+c[1][j+1]*t).astype(np.float32)
def source(c,k):
    """the picture as the solver saw it"""
    if c=='a':
        for _,f in rd(k,k+1,1,1920,884): return f
    for _,f in rd(k,k+1,1,2346,1080): return f[66:1008,633:1713]
def one(W,c,k,bad=None,f=None):
    f=source(c,k) if f is None else f; h,w=f.shape[:2]; d=net(f[...,::-1]); hw=(w//2,h//2); d=cv2.resize(d,hw,interpolation=cv2.INTER_CUBIC).astype(np.float32); g=cv2.resize(f,hw,interpolation=cv2.INTER_AREA); sk=sky(g); K=W.k[c]; sure=np.zeros(len(W.P),bool)
    for j in np.where(np.abs(K-k)<=6)[0]: sure[W.vis[c][j]]=True
    p=W.proj(W.P[sure],c,k,1920,884) if c=='a' else W.proj(W.P[sure],c,k); p=p[(p[:,2]>.05)&(p[:,0]>6)&(p[:,0]<w-6)&(p[:,1]>6)&(p[:,1]<h-6)]
    if bad is not None: m=bad[np.clip(p[:,1].astype(int),0,h-1),np.clip(p[:,0].astype(int),0,w-1)]>0; p=p[~m]
    q,e=fit(d,p[:,:2]/2,p[:,2],sk); inv=np.maximum(curve(d,q),1e-5); inv[sk]=1e-5; return inv,e,len(p),sk
if __name__=='__main__':
    from duel import Duel
    n=sys.argv[1]; W=Duel(n); c=sys.argv[2]; D=f'projects/bad05/trk/{n}/z'; os.makedirs(D,exist_ok=True); L=[]
    for r in sys.argv[3:]: L+=list(range(*map(int,r.split(':')))) if ':' in r else [int(r)]
    t=time.time()
    for k in L: inv,e,m,sk=one(W,c,k); np.save(f'{D}/{c}_{k:05d}.npy',inv.astype(np.float16) if inv.max()<6e4 else inv); print(c,k,'%.1f%%'%(e*100),m,'sky %.2f'%sk.mean(),end='  ',flush=True)
    print('\nDEPTH',len(L),'%.0fs'%(time.time()-t))
