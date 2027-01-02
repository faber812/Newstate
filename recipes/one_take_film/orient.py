"""Yaw, pitch, roll of every frame from its lines, each frame starting from its neighbour.  -> trk/orient.npz"""
import sys,time; sys.path[:0]=['projects/bad05','.']
from manh import *
t0=time.time(); S={}
for i in range(4): S.update(np.load(P+f'trk/segs_{i}.npy',allow_pickle=True)[0])
T6=np.load(P+'trk/tile6.npz')['p']; R={}
def one(k,a):
    L,l=S[k]; A,n,e,j,ok=fitm(L,l,a[0],a[1],0.,2,(4.,2.,1.2)); 
    def f(w): V=vps(*w); return np.r_[np.choose(j[ok],[resl(L[ok],v) for v in V]),w[2]/np.radians(1.)*2]
    z=A
    for lim in (1.6,1.,.8):
        V=vps(*z); M=np.stack([resl(L,v) for v in V],1); B=np.abs(M)/(l[:,None]/2); j=B.argmin(1); ok=B.min(1)<np.radians(lim)
        if ok.sum()<8: return z,int(ok.sum()),99.
        z=least_squares(f,z,loss='cauchy',f_scale=.5,x_scale=.01,max_nfev=40).x
    return z,int(ok.sum()),float(np.median(np.abs(f(z)[:-1])))
def go(ks,a):
    b=ks[0]-(ks[1]-ks[0])
    for k in ks:
        d=T6[k-A0,:2]-T6[b-A0,:2]; z,n,e=one(k,[a[0]+d[0],a[1]+d[1]]); R[k]=(*z,n,e); a=z; b=k
z,n,e=one(5400,T6[5400-A0]); R[5400]=(*z,n,e); go(list(range(5401,A1)),z); go(list(range(5399,A0-1,-1)),z); K=np.arange(A0,A1); M=np.array([R[k] for k in K]); np.savez(P+'trk/orient.npz',K=K,o=M[:,:3],n=M[:,3],e=M[:,4])
D=np.degrees(M[:,:3]); dl=np.diff(D[:,:2],axis=0)-np.diff(np.degrees(T6[:,:2]),axis=0)
for k in K[::12]: i=k-A0; print(k,D[i].round(2),'lines %d err %.2f'%(M[i,3],M[i,4]),'against the points, worst in 12: yaw %.2f pitch %.2f'%tuple(np.abs(dl[i:i+12]).max(0)))
print('few lines',[int(k) for k in K if M[k-A0,3]<60],'%.0fs'%(time.time()-t0))
