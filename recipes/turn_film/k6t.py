"""The caption of the sixth kill as clean letters, found over the frames in which it stands still.  -> cl/K6/text.npz (m1 red line, m2 white line, ic the sign above), rows 700..920, columns 700..1240"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
ss=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1)); Y,X=slice(700,920),slice(700,1240)
F=np.stack([f[Y,X].astype(np.float32).copy() for k,f in rd(2759,2803,1,1920,1080)]); mn=F.min(-1); lo=np.percentile(mn,6,0); print(lo.max())
m2=ss(120,196,lo); red=ss(50,110,F[...,2]-F[...,1])*ss(-35,0,F[...,0]-F[...,1])*ss(120,190,F[...,2]); m1=np.percentile(red,12,0); z=np.zeros_like(m2); ic=z.copy(); ic[20:66,232:292]=m2[20:66,232:292]; a=z.copy(); a[138:164,80:440]=m2[138:164,80:440]; b=z.copy(); b[84:126,160:362]=m1[84:126,160:362]; b=ss(.25,.7,b)
np.savez('projects/edit04/cl/K6/text.npz',m1=b.astype(np.float32),m2=a.astype(np.float32),ic=ic.astype(np.float32)); cv2.imwrite('projects/edit04/tmp/tx.jpg',np.vstack([cv2.resize((q*255).astype(np.uint8),None,fx=2,fy=2) for q in (np.maximum(np.maximum(a,b),ic),)]+[cv2.cvtColor(cv2.resize(np.median(F,0).astype(np.uint8),None,fx=2,fy=2),cv2.COLOR_BGR2GRAY)]),[1,92])
