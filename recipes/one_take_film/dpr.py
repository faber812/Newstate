"""Inverse depth of recorded frames just as they are (the thin interface hardly disturbs it).  dpr.py side p/n a b  -> dp/k.npy"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/bad05','projects/edit04','.']
import dep
from sheet import rd
P='/home/user/Newstate/projects/bad05/'; side=int(sys.argv[1]); p,n=(int(v) for v in sys.argv[2].split('/')); a,b=int(sys.argv[3]),int(sys.argv[4]); L=(b-a+n-1)//n; lo=a+p*L; hi=min(b,lo+L)
for k,f in rd(lo,hi,1,960,540):
    if os.path.exists(P+f'dp/{k}.npy'): continue
    d=dep.run(f[...,::-1].copy(),side,1); d=cv2.resize(d,(960,540),interpolation=cv2.INTER_CUBIC); d=np.clip(d,0,None)/np.percentile(d,99); np.save(P+f'dp/{k}.npy',d.astype(np.float16))
print('ok',lo,hi,flush=True)
