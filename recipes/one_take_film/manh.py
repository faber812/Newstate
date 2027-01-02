"""Yaw and pitch of the camera from every straight line of the bunker (along, across, up).  python manh.py test k...  |  run -> trk/manh.npz"""
import sys; sys.path[:0]=['projects/bad05','.']
from tile6 import *
_D=cv2.createLineSegmentDetector(1)
def segs(f,h,lo=34):
    g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) if f.ndim==3 else f; L=np.asarray(_D.detect(g)[0]).reshape(-1,4).astype(float); l=np.hypot(L[:,2]-L[:,0],L[:,3]-L[:,1]); ok=l>lo; L,l=L[ok],l[ok]; ok=np.ones(len(L),bool)
    for a in (0,.25,.5,.75,1): x=(L[:,0]*(1-a)+L[:,2]*a)/2; y=(L[:,1]*(1-a)+L[:,3]*a)/2; ok&=~h[y.astype(int).clip(0,539),x.astype(int).clip(0,959)]
    return L[ok],l[ok]
def vps(yaw,pitch,roll=0.,K=K0):
    O=[]; c,s=np.cos(pitch),np.sin(pitch); cw,sw=np.cos(yaw),np.sin(yaw); cr,sr=np.cos(roll),np.sin(roll)
    for D in ((1,0,0),(0,1,0),(0,0,1)):
        a=D[0]*cw-D[1]*sw; b=D[0]*sw+D[1]*cw; f=b*c-D[2]*s; q=b*s+D[2]*c; a,q=a*cr-q*sr,a*sr+q*cr; O.append((K[2]*f+K[0]*a,K[3]*f-K[1]*q,f))
    return np.array(O)
def resl(L,V):
    """how far the ends of each piece are from the line middle -> vanishing point"""
    m=np.stack([(L[:,0]+L[:,2])/2,(L[:,1]+L[:,3])/2,np.ones(len(L))],1); n=np.cross(m,V); return (n[:,0]*L[:,0]+n[:,1]*L[:,1]+n[:,2])/np.maximum(np.hypot(n[:,0],n[:,1]),1e-9)
def fitm(L,l,yaw,pitch,roll=0.,free=2,lims=(6.,3.,1.5,1.)):
    z=np.array([yaw,pitch,roll]); 
    for lim in lims:
        for _ in range(4):
            V=vps(*z); R=np.stack([resl(L,v) for v in V],1); A=np.abs(R)/(l[:,None]/2); j=A.argmin(1); ok=(A.min(1)<np.radians(lim))
            if ok.sum()<8: return z,0,99,j,ok
            Lo,jo=L[ok],j[ok]
            def f(q): w=z.copy(); w[:free]=q; V=vps(*w); return np.choose(jo,[resl(Lo,v) for v in V])
            r=least_squares(f,z[:free],loss='cauchy',f_scale=.6,x_scale=.01,max_nfev=30); d=np.abs(r.x-z[:free]).max(); z[:free]=r.x
            if d<1e-6: break
    return z,int(ok.sum()),float(np.median(np.abs(f(z[:free])))),j,ok
def man(h): h=h.copy(); h[265:,275:520]=True; return h
if __name__=='__main__':
    z=np.load(P+'trk/tile6.npz')
    if sys.argv[1]=='test':
        O=[]
        for k in map(int,sys.argv[2:]):
            f=[x for _,x in rd(k,k+1,1,1920,1080)][0]; L,l=segs(f,man(hud(k))); p=z['p'][k-A0]
            for free in (2,3): q,n,e,j,ok=fitm(L,l,p[0],p[1],0.,free); print(k,'track',np.degrees(p[:2]).round(2),'lines',np.degrees(q).round(2),'of',len(L),'used',n,'err %.2f'%e,[int((j[ok]==a).sum()) for a in range(3)])
            q,n,e,j,ok=fitm(L,l,p[0],p[1]); g=f.copy()
            for i in np.flatnonzero(ok): cv2.line(g,tuple(L[i,:2].astype(int).tolist()),tuple(L[i,2:].astype(int).tolist()),[(0,255,255),(0,255,0),(255,120,255)][j[i]],2,cv2.LINE_AA)
            O.append(cv2.resize(g,(960,540),interpolation=cv2.INTER_AREA))
        while len(O)%3: O.append(O[0]*0)
        cv2.imwrite(P+'tmp/dbg.jpg',np.vstack([np.hstack(O[i:i+3]) for i in range(0,len(O),3)]),[1,88])
    else:
        import time; t0=time.time(); Y=z['p'].copy(); Q={}; k0=5400; i0=int(sys.argv[2]); n0=int(sys.argv[3])      # part i of n: only the pieces of lines; then 'join'
        ks=[k for k in range(A0,A1) if k%n0==i0]; S={}
        for k,x in rd(A0,A1,1,1920,1080):
            if k%n0==i0: S[k]=segs(x,man(hud(k)))
        np.save(P+f'trk/segs_{i0}.npy',np.array([S],dtype=object),allow_pickle=True); print('segs',i0,len(S),'%.0fs'%(time.time()-t0))
