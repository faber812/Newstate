"""The letters' own layer with its soft glow: how much of every pixel is letter (m) and its colour by row.  -> cl/msglet.npz"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
from msgoff import gx,ox,rowp,L0,Y0,Y1,X0,X1
T,B=364,416; R=[];W=[]
for k,f in rd(2646,2716,1,1920,1080):
    q=f[Y0:Y1,X0:X1].astype(np.float32); r=rowp[Y0:Y1,None,None]; g=1-(1-gx[None])*r; o=ox[None]*r; w=(q-o)/g
    a=np.median(w[T-5-Y0:T+3-Y0],0); b=np.median(w[B-3-Y0:B+5-Y0],0); t=((np.arange(T,B)-T)/(B-T))[:,None,None]; wg=a[None]*(1-t)+b[None]*t; P=wg*gx[None]+ox[None]; R.append(q[T-Y0:B-Y0]); W.append(np.clip(P,0,255))
R,W=np.array(R),np.array(W); core=cv2.erode(L0[T:B],np.ones((3,2),np.uint8))>0; med=np.median(R,0); C=np.zeros((B-T,3),np.float32); last=None
for y in range(B-T):
    m=core[max(y-1,0):y+2]; v=med[max(y-1,0):y+2][m]
    if len(v)>25: C[y]=np.percentile(v,75,0)
ok=np.where(C.sum(1)>0)[0]; print('rows with letters',T+ok[0],T+ok[-1]); 
for c in range(3): C[:,c]=np.interp(np.arange(B-T),ok,C[ok,c])
C=cv2.GaussianBlur(C,(1,5),0); print('letter colour by row',[tuple(int(x) for x in C[y]) for y in range(0,B-T,6)])
C[:,2]=np.maximum(C[:,2],238); m3=np.median((R-W)/np.maximum(C[None,:,None]-W,10),0); m=m3[...,:2].mean(-1); print('red glow wider by',np.round(np.median(m3[20:40,90:430,2]-m[20:40,90:430]),3)); print('glow away from letters',np.round([np.median(m[:4]),np.median(m[-4:]),np.median(m[:, :60]),np.median(m[:,-40:])],3)); m=np.clip(m,0,1)
np.savez('projects/edit04/cl/msglet.npz',m=m.astype(np.float32),m3=np.clip(m3,0,1).astype(np.float32),C=C,T=T,B=B); cv2.imwrite('projects/edit04/tmp/let.jpg',cv2.resize((m*255).astype(np.uint8),None,fx=3.6,fy=3.6)); print('m histogram in the band',np.histogram(m[12:44,85:435],bins=[0,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.01])[0])
