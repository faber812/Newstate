"""The ground of the place from above: height and colour on a square grid.  python ground.py  -> trk/p2/ground.npz (height), tmp/ground.jpg
Cell of the height .1 unit, of the colour .0125 unit."""
import sys,cv2,numpy as np,time,glob,os; sys.path[:0]=['projects/bad05','.']
from field import Field,holes
from scipy.ndimage import gaussian_filter,median_filter
X0,X1,Y0,Y1=-16.,7.,-14.,8.; CH=.1; CT=.0125
def main():
    L=[os.path.basename(p)[:-4] for p in sorted(glob.glob('projects/bad05/trk/p2/z/*.npy'))]; src=[(n[0],int(n[2:])) for n in L]; src=[q for q in src if not(q[0]=='a' and q[1] in (440,442,466,468))]; F=Field('p2',src); t=time.time()
    nx,ny=int((X1-X0)/CH),int((Y1-Y0)/CH); B=[[] for _ in range(1)]; A=[]
    for q in F.S:
        P=q['P'][::2,::2].reshape(-1,3); g=cv2.resize(q['good'],(q['P'].shape[1],q['P'].shape[0]))[::2,::2].ravel()>.9; d=np.linalg.norm(P-q['C'],axis=1); m=g&(d<16)&(P[:,2]<3)&(P[:,2]>-6)&(P[:,0]>X0)&(P[:,0]<X1)&(P[:,1]>Y0)&(P[:,1]<Y1); A.append(np.c_[P[m],1/d[m],np.full(m.sum(),q['k'])])
    A=np.concatenate(A); i=((A[:,0]-X0)/CH).astype(int)+nx*((A[:,1]-Y0)/CH).astype(int); o=np.lexsort((A[:,2],i)); A=A[o]; i=i[o]; u,st,c=np.unique(i,return_index=True,return_counts=True); H=np.full(nx*ny,np.nan); N=np.zeros(nx*ny)
    lo=st+(c*.35).astype(int); H[u]=A[lo,2]; N[u]=c; H=H.reshape(ny,nx); N=N.reshape(ny,nx); ok=N>=4; print('cells',ok.mean(),'points',len(A),'%.0fs'%(time.time()-t)); hh=H[ok]; print('height',np.percentile(hh,[2,20,50,80,98]).round(2))
    # closed and smoothed: normalised blurs from fine to wide
    V=np.where(ok,H,0); W=np.where(ok,np.minimum(N,30),0).astype(float); out=None
    for sg,wt in ((1.,1.),(3,.03),(8,1e-3),(20,3e-5),(60,1e-7)):
        a=gaussian_filter(V*W,sg)*wt; b=gaussian_filter(W,sg)*wt; out=(a,b) if out is None else (out[0]+a,out[1]+b)
    Hs=out[0]/np.maximum(out[1],1e-20); np.savez('projects/bad05/trk/p2/ground.npz',H=Hs.astype(np.float32),N=N,box=np.array([X0,X1,Y0,Y1,CH,CT]))
    v=np.clip((Hs-np.percentile(hh,2))/(np.percentile(hh,98)-np.percentile(hh,2)),0,1); im=cv2.applyColorMap((v*255).astype(np.uint8),cv2.COLORMAP_TURBO); im[~ok]=im[~ok]//3
    for c,col in (('a',(255,255,255)),('b',(0,0,255))):
        for p in F.W.C[c]: cv2.circle(im,(int((p[0]-X0)/CH),int((p[1]-Y0)/CH)),1,col,-1)
    cv2.imwrite('projects/bad05/tmp/gh.png',cv2.resize(im[::-1],None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST)); return F
if __name__=='__main__': main()
