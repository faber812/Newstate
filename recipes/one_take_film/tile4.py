"""Follow the tiles through the whole bunker scene, starting from frame 5400 where the grid is known.
World: 1 = one tile, thick seams at even numbers in both directions, floor 0.   python tile4.py -> trk/tile.npz"""
import sys,os,time,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from tilecal import *
from tile3 import floorm,MH
K0=np.array([985.,985*RY,960.,540.]); PX=24
def world(u,v,p): return wl(u,v,p,K0)
def image(X,Y,Z,p): return img(X,Y,Z,p,K0)
def small(f): return cv2.resize(f,(960,540),interpolation=cv2.INTER_AREA)
import numba as nb
@nb.njit(cache=True,fastmath=True)
def _samp(C,X,Y,PX):
    o=np.empty(X.size,np.float32)
    for i in range(X.size):
        x=(X[i]-2*np.floor(X[i]/2))*PX-.5+4; y=(Y[i]-2*np.floor(Y[i]/2))*PX-.5+4; a=int(x); b=int(y); fx=x-a; fy=y-b; o[i]=(C[b,a]*(1-fx)+C[b,a+1]*fx)*(1-fy)+(C[b+1,a]*(1-fx)+C[b+1,a+1]*fx)*fy
    return o
def samp(C,X,Y):
    """the repeating cell (2x2 tiles) at any place of the floor"""
    return _samp(C,X,Y,PX)
def pad(c): return np.pad(c,4,mode='wrap').astype(np.float32)
def blur(c,s): n=c.shape[0]; return cv2.GaussianBlur(np.tile(c,(3,3)).astype(np.float32),(0,0),s)[n:2*n,n:2*n]
def solve(C,g,m,p,it=14,step=3,far=14.,prior=None,hp=None):
    yy,xx=np.nonzero(m[::step,::step]); yy,xx=yy*step,xx*step; I=g[yy,xx]; u,v=(xx+.5)*2.,(yy+.5)*2.; p=np.array(p,float); d=np.array([2e-4,2e-4,2e-3,2e-3,2e-3]); res=99; p0=p.copy()
    for n in range(it):
        X,Y,t=world(u,v,p); k=(t<far)&(t>0)
        if k.sum()<400: return p,99,int(k.sum())
        uu,vv,i,tt=u[k],v[k],I[k],t[k]; m0=samp(C,X[k],Y[k]); J=[]
        for j in range(5): e=np.zeros(5); e[j]=d[j]; A=world(uu,vv,p+e); B=world(uu,vv,p-e); J.append((samp(C,A[0],A[1])-samp(C,B[0],B[1]))/(2*d[j]))
        o=np.ones_like(m0); J=np.stack(J+[o,m0-m0.mean(),(tt-tt.mean())/tt.std(),(uu-960)/960],1); r=i-m0; q=np.linalg.lstsq(J[:,5:],r,rcond=None)[0]; r=r-J[:,5:]@q; s=1.4826*np.median(np.abs(r))+1e-3; c=4.*s; W=np.where(np.abs(r)<c,(1-(r/c)**2)**2,0); H=(J*W[:,None]).T@J; b=(J*W[:,None]).T@r
        if prior is not None: L=np.r_[1/np.array(prior)**2*s*s,0,0,0,0]; H[np.diag_indices(9)]+=L; b+=L*np.r_[p0-p,0,0,0,0]
        if hp is not None: a=np.array([0,-hp[1]*np.cos(p[1]),0,0,1.,0,0,0,0]); e=p[4]-hp[0]-hp[1]*np.sin(p[1]); w=s*s/hp[2]**2; H+=w*np.outer(a,a); b-=w*a*e
        H[np.diag_indices(9)]*=1.00001; z=np.linalg.solve(H+np.eye(9)*1e-9,b); p+=z[:5]; res=s
        if np.abs(z[:2]).max()<2e-6 and np.abs(z[2:5]).max()<2e-5: break
    return p,res,int(k.sum())
def cellof(F,far=9.):
    """average cell of several (gray, mask, camera)"""
    n=2*PX; S=[]
    for g,m,p in F:
        yy,xx=np.nonzero(m); X,Y,t=world((xx+.5)*2.,(yy+.5)*2.,p); o=(t<far)&(t>0); z=g[yy,xx][o]; z=z-np.median(z); i=(np.floor((X[o]%2)*PX).astype(int)%n)+n*(np.floor((Y[o]%2)*PX).astype(int)%n); S.append((i,z))
    i=np.concatenate([a for a,_ in S]); z=np.concatenate([b for _,b in S]); q=np.argsort(i,kind='stable'); i,z=i[q],z[q]; c=np.full(n*n,np.nan); st=np.searchsorted(i,np.arange(n*n+1))
    for a in range(n*n):
        if st[a+1]>st[a]: c[a]=np.median(z[st[a]:st[a+1]])
    c=c.reshape(n,n); bad=~np.isfinite(c); c=np.where(bad,0,c); w=(~bad).astype(np.float32); f=blur(c,1.)/np.maximum(blur(w,1.),.05); return np.where(bad,f,c).astype(np.float32)
if __name__=='__main__':
    t0=time.time(); G={k:small(x) for k,x in rd(A0,A1,1,1920,1080)}; gray=lambda k:cv2.cvtColor(G[k],cv2.COLOR_BGR2GRAY).astype(np.float32); p0=np.array([np.radians(5.61),np.radians(29.75),.223,.092-1,2.667]); k0=5400; M={}
    def mask(k):
        if k not in M: M[k]=cv2.erode(floorm(k),np.ones((3,3),np.uint8))
        return M[k]
    def clean(p):
        """the cell from eight clean places of the first frame"""
        x,y=np.meshgrid((np.arange(2*PX)+.5)/PX,(np.arange(2*PX)+.5)/PX); g=gray(k0); S=[]
        for a in (-6,-4,-2,0):
            for b in (6,8): u,v,_=image(x+a,y+b,0.,p); z=cv2.remap(g,(u*.5-.25).astype(np.float32),(v*.5-.25).astype(np.float32),cv2.INTER_LINEAR); S.append(z-np.median(z))
        return np.median(S,0).astype(np.float32)
    c=clean(p0)
    for n in range(3): p0,r,cnt=solve(pad(blur(c,.7)),gray(k0),mask(k0),p0,12,2); c=clean(p0); print('start',np.degrees(p0[:2]).round(3),p0[2:].round(4),'left %.2f'%r,cnt,flush=True)
    v=c-c.min(); cv2.imwrite(P+'tmp/cell.png',cv2.resize(np.tile(v/v.max()*255,(2,2)).astype(np.uint8),None,fx=6,fy=6,interpolation=cv2.INTER_NEAREST)); Cs=[pad(blur(c,4.)),pad(blur(c,2.)),pad(blur(c,.8))]; R={k0:(p0,r,cnt)}
    def go(ks,p,v):
        for k in ks:
            g,m=gray(k),mask(k); q=p+v; pr=(.02,.01,.25,.25,.08)
            q,_,_=solve(Cs[0],cv2.GaussianBlur(g,(0,0),2.5),m,q,10,4,10.,pr); q,_,_=solve(Cs[1],cv2.GaussianBlur(g,(0,0),1.3),m,q,8,3,12.,pr); q,r,n=solve(Cs[2],g,m,q,10,2,14.,pr); R[k]=(q,r,n); v=.6*v+.4*(q-p); p=q
            if k%20==0 or r>12: print(k,np.degrees(q[:2]).round(2),q[2:].round(3),'left %.1f n %d %.0fs'%(r,n,time.time()-t0),flush=True)
    go(range(k0+1,A1),p0,np.zeros(5)); go(range(k0-1,A0-1,-1),p0,np.zeros(5)); K=np.arange(A0,A1); np.savez(P+'trk/tile.npz',K=K,p=np.array([R[k][0] for k in K]),r=np.array([R[k][1] for k in K]),n=np.array([R[k][2] for k in K]),cell=c); print('TRACKED %.0fs'%(time.time()-t0))
