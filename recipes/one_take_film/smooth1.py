"""His game threw my car aside between two pictures (network): film frames 353-364 pass that spot evenly.  smooth1.py part/n"""
import sys,numpy as np; sys.path[:0]=['projects/bad05','.']
from his2 import H,save
from rife import between
T={353:1225.6,354:1227.2,355:1228.7,356:1230,357:1230+1/6,358:1230+2/6,359:1230+3/6,360:1230+4/6,361:1230+5/6,362:1231,363:1233,364:1235}
p,n=(int(v) for v in sys.argv[1].split('/')) if len(sys.argv)>1 else (0,1)
for j,(F,t) in enumerate(T.items()):
    if j%n!=p: continue
    i=int(np.floor(t+1e-6)); u=t-i; q=lambda k:np.clip(H(k,F),0,255).astype(np.uint8)
    save(F,q(i) if u<.03 else between(q(i),q(i+1),u).astype(np.float32)); print(F,t,flush=True)
