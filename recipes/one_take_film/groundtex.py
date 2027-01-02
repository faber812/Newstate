"""Colour of the ground from above, out of all frames (cars, shadows of cars and buttons voted out)."""
import sys,cv2,numpy as np,time,glob,os; sys.path[:0]=['projects/bad05','.']
from field import Field
from duel import CB
from scipy.ndimage import gaussian_filter,minimum_filter,grey_opening
z=np.load('projects/bad05/trk/p2/ground.npz'); X0,X1,Y0,Y1,CH,CT=z['box']; H=z['H'].copy(); N=z['N']
# the tree stands on the ground, it is not the ground
op=grey_opening(gaussian_filter(H,1),size=(41,41)); ny,nx=H.shape; xx,yy=np.meshgrid(X0+(np.arange(nx)+.5)*CH,Y0+(np.arange(ny)+.5)*CH); tree=(H-op>.28)&(xx>-14.5)&(xx<-5)&(yy<-3)
from scipy.ndimage import binary_dilation
tree=binary_dilation(tree,iterations=6); V=np.where((N>=4)&~tree,H,0); W=((N>=4)&~tree)*np.minimum(N,30.); a=b=0
for sg,wt in ((1.5,1.),(4,.03),(10,1e-3),(25,3e-5),(70,1e-7)): a=a+gaussian_filter(V*W,sg)*wt; b=b+gaussian_filter(W,sg)*wt
G=(a/np.maximum(b,1e-20)).astype(np.float32); G=gaussian_filter(G,1.5)
L=[os.path.basename(p)[:-4] for p in sorted(glob.glob('projects/bad05/trk/p2/z/*.npy'))]; src=[(n[0],int(n[2:])) for n in L]; src=[q for q in src if not(q[0]=='a' and q[1] in (440,442,466,468))]; F=Field('p2',src); t=time.time()
W_,H_=int(round((X1-X0)/CT)),int(round((Y1-Y0)/CT)); x=X0+(np.arange(W_)+.5)*CT; y=Y0+(np.arange(H_)+.5)*CT; x,y=np.meshgrid(x,y); g=cv2.resize(G,(W_,H_),interpolation=cv2.INTER_CUBIC); P=np.stack([x,y,g],-1).astype(np.float32); I=[];Wt=[]
for q in F.S:
    p=(P-q['C'].astype(np.float32))@q['R'].T.astype(np.float32); zc=p[...,2]; zz=np.where(zc>.3,zc,1.); cx,cy=(960.,442.) if q['c']=='a' else CB; u=(cx+q['fl']*p[...,0]/zz).astype(np.float32); v=(cy+q['fl']*p[...,1]/zz).astype(np.float32); h,w=q['f'].shape[:2]
    gd=cv2.remap(q['good'],u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*(zc>.3)*(u>8)*(u<w-8)*(v>8)*(v<h-8); D=q['P'];
    inv=cv2.remap(np.load(f"projects/bad05/trk/p2/z/{q['c']}_{q['k']:05d}.npy").astype(np.float32),u/2,v/2,cv2.INTER_LINEAR); ok=np.exp(-(np.log(np.maximum(inv,1e-4)*zz)/.16)**2); down=1.45/np.maximum(np.linalg.norm(p,axis=-1),.5)
    wt=gd*ok*np.minimum(q['fl']/zz*np.sqrt(down)*CT,1.)**1.5*(.5 if q['c']=='b' else 1.); im=cv2.remap(q['f'],u,v,cv2.INTER_LINEAR); I.append(im); Wt.append((wt).astype(np.float32))
I=np.stack(I);Wt=np.stack(Wt); print('sampled %.0fs'%(time.time()-t))
# the brightness most pictures agree on, then a mean of those close to it
Y=I.astype(np.float32).mean(-1); ok=Wt>.004; o=np.argsort(np.where(ok,Y,999),0); Ys=np.take_along_axis(Y,o,0); Ws=np.take_along_axis(np.where(ok,Wt,0),o,0); cs=np.cumsum(Ws,0); k=np.argmax(cs>=cs[-1:]*.6,0); med=np.take_along_axis(Ys,k[None],0)[0]; w=Wt*ok*np.exp(-((Y-med)/22)**2); w=w**2; s=w.sum(0); T=(I*w[...,None]).sum(0)/np.maximum(s,1e-12)[...,None]; cov=ok.any(0)
print('done %.0fs covered %.2f'%(time.time()-t,cov.mean())); np.savez('projects/bad05/trk/p2/groundtex.npz',T=np.clip(T,0,255).astype(np.uint8),cov=cov,G=G,tree=tree,box=z['box']); v=T.copy(); v[~cov]=(200,0,200); cv2.imwrite('projects/bad05/tmp/gt.jpg',np.clip(v[::-1],0,255).astype(np.uint8),[1,90])
