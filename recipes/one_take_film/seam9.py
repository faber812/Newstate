"""Last touch of the bunker's camera: the wide dark seams of the floor must lie at even numbers.
python seam9.py see p/n win | python seam9.py fit"""
import sys,os,glob,cv2,numpy as np
sys.path[:0]=['/home/user/Newstate/projects/bad05','/home/user/Newstate']
import lit2,plan
from lit2 import P,FX,FY,T6
from topmap import floorxy
from sheet import rd
A0=5088; T9=P+'trk/tile9.npz'; C=np.load(T9)['s'] if os.path.exists(T9) else lit2.CAM0
if __name__=='__main__' and sys.argv[1]=='see':
    i,n=map(int,sys.argv[2].split('/')); win=float(sys.argv[3]); m=(329+n-1)//n; lo,hi=A0+i*m,min(5417,A0+(i+1)*m); R=[]; nb=36
    for k,f in rd(lo,hi,1,1920,1080):
        p=C[k-A0]; g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY).astype(np.float32); X,Y,t=floorxy(p,1080,1920); X=X.astype(np.float32); Y=Y.astype(np.float32); ok=plan.seen(X,Y,t,p[3],p[4],plan.SOLID,plan.FLOOR,16.)>0; hd=cv2.resize(T6.hud(k).astype(np.uint8),(1920,1080),interpolation=cv2.INTER_NEAREST)>0; ok&=~hd; ok[510:,540:1050]=False
        g=g/np.maximum(cv2.GaussianBlur(g,(0,0),40),5); Yp=np.where(Y<0,Y*1.045,Y)
        for ax,U in ((0,X),(1,Yp)):
            for s in range(-10,20,2):
                a=ok&(np.abs(U-s)<win+.16)&(t<(11 if ax==0 else 14))
                if a.sum()<500: continue
                W=win+.16; b=np.clip(((U[a]-s+W)/(2*W)*nb*2).astype(int),0,nb*2-1); c=np.bincount(b,minlength=nb*2)
                if c.min()<8: continue
                q=np.bincount(b,weights=g[a],minlength=nb*2)/c; w=max(3,int(.085/(2*W)*nb*2)); q=np.convolve(np.pad(q,2,'edge'),np.ones(5)/5,'valid') if w>4 else q; l=np.full(nb*2,-9.)
                for j in range(w,nb*2-w): l[j]=min(q[j-w],q[j+w])-q[j]
                j=int(l.argmax()); R.append((k,ax,s,(j+.5)/(nb*2)*2*W-W,l[j],np.median(t[a])))
    np.save(P+f'trk/seam{i}.npy',np.array(R))
if __name__=='__main__' and sys.argv[1]=='fit':
    R=np.concatenate([np.load(f) for f in sorted(glob.glob(P+'trk/seam?.npy'))]); R=R[R[:,4]>.045]; n=329; from scipy.sparse import coo_matrix,vstack,diags; from scipy.sparse.linalg import spsolve
    k=(R[:,0]-A0).astype(int); ax=R[:,1].astype(int); cam=C[k,3+ax]; r=np.arange(len(R)); yp=np.where((ax==1)&(R[:,2]<0),1.045,1.); arm=(R[:,2]/yp-cam)
    # offset = d(axis) + a*(distance)
    A=coo_matrix((np.concatenate([np.ones(len(R)),arm]),(np.concatenate([r,r]),np.concatenate([k+ax*n,k+2*n]))),shape=(len(R),3*n)).tocsr(); b=R[:,3]/yp; D2=diags([1,-2,1],[0,1,2],shape=(n-2,n)); from scipy.sparse import block_diag,identity
    L=block_diag([D2*6.,D2*6.,D2*60.]); Z=block_diag([identity(n)*.15,identity(n)*.15,identity(n)*1.5]); x=np.zeros(3*n)
    for it in range(40):
        e=A@x-b; w=1/(1+(e/.035)**2); AW=A.multiply(w[:,None]); x=spsolve((AW.T@A+L.T@L+Z.T@Z).tocsc(),AW.T@b)
    e=A@x-b; g=np.abs(e)<.08; print('seams',len(R),'inside .08: %.2f'%g.mean(),'left error %.3f'%np.median(np.abs(e[g])),'before %.3f'%np.median(np.abs(b[g])))
    dx,dy,a=x[:n],x[n:2*n],x[2*n:]; np.set_printoptions(suppress=True,linewidth=200); print('dx',dx[::12].round(2)); print('dy',dy[::12].round(2)); print('a',a[::12].round(3)); S=C.copy(); S[:,3]-=dx; S[:,4]-=dy; S[:,5]/=1+a; np.savez(T9,s=S)
