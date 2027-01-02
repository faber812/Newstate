"""Place of the camera over the tiles, its direction being known from the lines.  python tile8.py -> trk/tile8.npz: p = yaw, pitch, roll, x, y, height"""
import sys,time; sys.path[:0]=['projects/bad05','.']
from tile6 import *
def unroll(u,v,r):
    x=(u-K0[2])/K0[0]; y=(v-K0[3])/K0[1]; c,s=np.cos(r),np.sin(r); return K0[2]+K0[0]*(x*c-y*s),K0[3]+K0[1]*(x*s+y*c)
def world6(u,v,p): a,b=unroll(u,v,p[2]); return world(a,b,np.r_[p[:2],p[3:]])
def image6(X,Y,Z,p):
    u,v,g=image(X,Y,Z,np.r_[p[:2],p[3:]]); x=(u-K0[2])/K0[0]; y=(v-K0[3])/K0[1]; c,s=np.cos(p[2]),np.sin(p[2]); return K0[2]+K0[0]*(x*c+y*s),K0[3]+K0[1]*(-x*s+y*c),g
H0=[1.81,1.70,.05]
def hp(o): return H0[0]+H0[1]*np.sin(o[1])
def solve3(C,g,m,o,q,far,pr,step=2,it=10,neff=150.):
    """x, y, height from the pattern; pr = how far from q it may go"""
    yy,xx=np.nonzero(m[::step,::step]); yy,xx=yy*step,xx*step; I=g[yy,xx]; u,v=unroll((xx+.5)*2.,(yy+.5)*2.,o[2]); q=np.array(q,float); q0=q.copy(); d=.002; X,Y,t=world(u,v,np.r_[o[:2],0,0,1.])
    # on the floor: X = cx + h*X1, Y = cy + h*Y1
    k=(t>0)&(t*q[2]<far); X,Y,t,I,u=X[k],Y[k],t[k],I[k],u[k]; n=len(X); s=99.
    if n<300: return q,99.,n
    tt=(t-t.mean())/t.std(); uu=(u-960)/960
    for i in range(it):
        xx_,yy_=q[0]+q[2]*X,q[1]+q[2]*Y; m0=samp(C,xx_,yy_); gx=(samp(C,xx_+.01,yy_)-samp(C,xx_-.01,yy_))/.02; gy=(samp(C,xx_,yy_+.01)-samp(C,xx_,yy_-.01))/.02
        B=np.stack([np.ones(n),m0-m0.mean(),tt,uu,tt*uu],1); r=I-m0; c=np.linalg.lstsq(B,r,rcond=None)[0]; r=r-B@c; s=1.4826*np.median(np.abs(r))+1e-3; w=np.where(np.abs(r)<4*s,(1-(r/(4*s))**2)**2,0); J=np.concatenate([np.stack([gx,gy,gx*X+gy*Y],1)*max(.3,1+c[1]),B],1); H=(J*w[:,None]).T@J; b=(J*w[:,None]).T@r; f=s*s*max(n,neff)/neff
        for j in range(3): H[j,j]+=f/pr[j]**2; b[j]+=f/pr[j]**2*(q0[j]-q[j])
        H[2,2]+=f/H0[2]**2; b[2]+=f/H0[2]**2*(hp(o)-q[2]); z=np.linalg.solve(H+np.eye(8)*1e-9,b)[:3]; q+=z
        if np.abs(z).max()<1e-5: break
    return q,s,n
if __name__=='__main__':
    t0=time.time(); G={k:cv2.cvtColor(small(x),cv2.COLOR_BGR2GRAY) for k,x in rd(A0,A1,1,1920,1080)}; gray=lambda k:G[k].astype(np.float32); O=np.load(P+'trk/orient.npz')['o']; z=np.load(P+'trk/tile6.npz'); c=z['cell']; C2,C1,C0=pad(blur(c,3.)),pad(blur(c,1.6)),pad(blur(c,.7)); Z={}; R={}
    def dat(k):
        if k not in Z: d=np.load(P+f'dp/{k}.npy').astype(np.float32); h=hud(k); Z[k]=(d,h,floor6(k,d,h))
        return Z[k]
    def flat(p,d,m):
        y,x=np.nonzero(m); i=np.linspace(0,len(y)-1,min(len(y),6000)).astype(int); y,x=y[i],x[i]; t=world6((x+.5)*2.,(y+.5)*2.,p)[2]; o=(t>0)&(t<40); A=np.stack([d[y,x][o],np.ones(o.sum())],1); b=1/t[o]; w=np.ones(len(b))
        for _ in range(8): e=np.linalg.lstsq(A*w[:,None],b*w,rcond=None)[0]; r=A@e-b; s=1.5*np.median(np.abs(r))+1e-5; w=1/np.sqrt(1+(r/(2*s))**2)
        return e
    def pts(q,d,m,e,p):
        xi,yi=np.round(q[:,0]).astype(int).clip(0,W2-1),np.round(q[:,1]).astype(int).clip(0,H2-1); u,v=(q[:,0]+.5)*2.,(q[:,1]+.5)*2.; t=1/np.clip(d[yi,xi]*e[0]+e[1],.008,2.); tf=world6(u,v,p)[2]; fl=m[yi,xi]&(tf>0)&(tf<40); t=np.where(fl,tf,t); u,v=unroll(u,v,p[2]); x=(u-960)/K0[0]; y=(v-540)/K0[1]; C,Sn=np.cos(p[1]),np.sin(p[1]); cw,sw=np.cos(p[0]),np.sin(p[0]); a=x*t; g=-y*t; b=t*C+g*Sn; zz=-t*Sn+g*C+p[5]; return p[3]+a*cw+b*sw,p[4]-a*sw+b*cw,zz,fl
    def step(k,b,p,dq):
        d,h,m=dat(b); mn=np.zeros_like(h); mn[265:,275:520]=True; A,B=lk(G[b],G[k],~h&~mn&(d>.004)); X,Y,T,fl=pts(A,d,m,flat(p,d,m),p); o=O[k-A0]
        def f(e): u,v,_=image6(X,Y,T,np.r_[o,p[3:]+e]); return np.r_[np.nan_to_num(np.r_[u*.5-.5-B[:,0],v*.5-.5-B[:,1]],nan=99.),(e-dq)/np.array([.3,.3,.06])*.5,(p[5]+e[2]-hp(o))/H0[2]*2]
        r=least_squares(f,dq,loss='cauchy',f_scale=.5,x_scale=.1,max_nfev=60); return p[3:]+r.x,float(np.median(np.abs(f(r.x)[:-4]))),len(X)
    k0=5400; q,s,n=solve3(C1,cv2.GaussianBlur(gray(k0),(0,0),1.),dat(k0)[2],O[k0-A0],[.237,-.878,2.65],16.,(.2,.2,.1)); q,s,n=solve3(C0,gray(k0),dat(k0)[2],O[k0-A0],q,16.,(.1,.1,.1)); R[k0]=(*O[k0-A0],*q,s,n,0.,0.,0.); print('start',q.round(3),'left %.1f'%s)
    def go(ks,far):
        b=ks[0]-(ks[1]-ks[0]); p=np.array(R[b][:6]); dq=np.zeros(3)
        for k in ks:
            q,e,m=step(k,b,p,.7*dq); o=O[k-A0]; mk=dat(k)[2]; g=gray(k); q1,_,_=solve3(C2,cv2.GaussianBlur(g,(0,0),1.6),mk,o,q,far*.7,(.08,.08,.04),3); q1,_,_=solve3(C1,cv2.GaussianBlur(g,(0,0),.9),mk,o,q1,far,(.05,.05,.03)); q1,s,n=solve3(C0,g,mk,o,q1,far,(.04,.04,.03)); dq=q1-p[3:]; p=np.r_[o,q1]; b=k; R[k]=(*p,s,n,e,*(q1-q)[:2])
            if k%12==0: print(k,np.degrees(o).round(1),q1.round(3),'h-rule %.2f'%(q1[2]-hp(o)),'left %.1f n %d | points %d err %.2f | pulled'%(s,n,m,e),(q1-q).round(3),'%.0fs'%(time.time()-t0),flush=True)
    go(list(range(k0+1,A1)),18.); go(list(range(k0-1,A0-1,-1)),20.); K=np.arange(A0,A1); M=np.array([R[k] for k in K]); np.savez(P+'trk/tile8.npz',K=K,p=M[:,:6],s=M[:,:6],r=M[:,6],n=M[:,7],e=M[:,8],pull=M[:,9:],cell=c); print('TRACKED %.0fs'%(time.time()-t0))
