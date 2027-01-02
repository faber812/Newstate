"""The red-zone banner made see-through again: what the dark box, the letters and the red glow do to the picture, measured over frames 0-200.  fit -> trk/ban2.npz;  off(f) -> picture without it"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from sheet import rd
P='/home/user/Newstate/projects/bad05/trk/ban2.npz'; X0,Y0,X1,Y1=700,60,1220,270      # working window
BX=(749,180,1171,253)
def fit():
    A=[];
    for i,f in rd(0,201,1,1920,1080): A.append(f[Y0:Y1,560:1360].copy())
    A=np.stack(A).astype(np.float32); print(A.shape); o=560; m=A.mean(0); sd=A.std(0)
    # the box: how its levels map onto the levels of the same rows beside it
    x0,y0,x1,y1=BX; I=A[:,y0-Y0+6:y1-Y0-6,x0-o+8:x1-o-8]; t=sd[y0-Y0+6:y1-Y0-6,x0-o+8:x1-o-8].mean(-1); row=np.median(t,1)[:,None]; plain=(t/row>.90)&(m[y0-Y0+6:y1-Y0-6,x0-o+8:x1-o-8].max(-1)<np.median(m[y0-Y0+6:y1-Y0-6,x0-o+8:x1-o-8].max(-1),1)[:,None]+14); print('plain part of the box %.2f'%plain.mean())
    Rf=np.concatenate([A[:,y0-Y0+6:y1-Y0-6,600-o:736-o],A[:,y0-Y0+6:y1-Y0-6,1186-o:1330-o]],2); q=np.linspace(1,99,25); cu=[]
    for c in range(3): a=np.percentile(I[...,c][:,plain],q); b=np.percentile(Rf[...,c],q); k=np.polyfit(a,b,1); print('BGR'[c],'rec',a[::4].round(0),'free',b[::4].round(0),'slope %.2f shift %.1f'%tuple(k),'err',np.abs(np.polyval(k,a)-b).max().round(1)); cu.append((a,b))
    np.savez_compressed(P,m=m,sd=sd,a=np.array([c[0] for c in cu]),b=np.array([c[1] for c in cu])); v=np.hstack([np.clip(m,0,255),np.clip(sd*3,0,255)]); cv2.imwrite('/home/user/Newstate/projects/bad05/tmp/ban2.jpg',cv2.resize(v.astype(np.uint8),None,fx=1.2,fy=1.2),[1,93])
if __name__=='__main__': fit()
