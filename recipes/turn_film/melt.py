"""First frames of the turn: the recorded picture with its buttons melts into the clean one while the world already turns; only the feed line and the caption are taken out at once, they lie still on the screen.  -> cl/A/s_01926..31.png
Also the yellow flash of the caption plate, measured frame by frame -> cl/capflash.npz"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
D='projects/edit04/cl/A/'; G=lambda m,s: cv2.GaussianBlur(m.astype(np.float32),(0,0),s); z=np.load('projects/edit04/cl/capoff.npz'); T,B=int(z['T']),int(z['B']); Y0,X0=636,690
bx=np.zeros((1080,1920),np.float32); bx[644:764,694:1222]=1; bx[440:504,130:556]=1; bx=G(bx,3); m=z['m3'].mean(-1); pl=np.zeros((B-T-4,540),bool); pl[:,40:500]=True; pl&=cv2.dilate((m>.06).astype(np.uint8),np.ones((5,5),np.uint8))==0; out=[]
for k,f in rd(1924,1940,1,1920,1080):
    if k>=1926:
        w=cv2.imread(D+f'x_{k:05d}.png').astype(np.float32); r=f.astype(np.float32); s=r[T+2:B-2,X0:X0+540]; c=w[T+2:B-2,X0:X0+540]*z['g'][None]+z['o'][None]; ab=[]
        for i in range(3):
            x,y=c[...,i][pl],s[...,i][pl]; a,b=.6,float(np.median(y)-.6*np.median(x))
            for _ in range(25): q=1/(1+((y-a*x-b)/8)**2); M=np.array([[(q*x*x).sum(),(q*x).sum()],[(q*x).sum(),q.sum()]]); a,b=np.linalg.solve(M,[(q*x*y).sum(),(q*y).sum()]); a=float(np.clip(a,0,1.3))
            ab.append((a,b))
        ring=[np.median(r[652:660,760:1150].mean(-1)/np.maximum(w[652:660,760:1150].mean(-1),8)),np.median(r[743:750,760:1150].mean(-1)/np.maximum(w[743:750,760:1150].mean(-1),8))]; out.append((k,*[v for p in ab for v in p],float(np.clip(np.mean(ring),.3,1)))); print(k,np.round(out[-1][1:],2).tolist())
    if 1926<=k<=1931: q=(.10,.26,.46,.66,.83,.95)[k-1926]; w=cv2.imread(D+f'x_{k:05d}.png').astype(np.float32); q=np.maximum(q,bx)[...,None]; cv2.imwrite(D+f's_{k:05d}.png',np.clip(f*(1-q)+w*q,0,255).astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1])
np.savez('projects/edit04/cl/capflash.npz',v=np.array(out,np.float32))
