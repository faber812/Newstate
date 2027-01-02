"""Inverse depth of recorded frames on foot, the interface taken off first.  dp.py side part/n a:b:s ...  -> dp/k.npy (540x960 float16, 0 far, about 1 near)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/bad05','projects/edit04','.']
import dep
from foot import scene,P
from pm import smooth
from sheet import rd
def get(k): return np.load(P+f'dp/{k}.npy').astype(np.float32)
if __name__=='__main__':
    os.makedirs(P+'dp',exist_ok=True); side=int(sys.argv[1]); p,n=(int(v) for v in sys.argv[2].split('/')); K=[]
    for q in sys.argv[3:]: K+=list(range(*map(int,q.split(':')))) if ':' in q else [int(q)]
    for k in K[p::n]:
        if os.path.exists(P+f'dp/{k}.npy'): continue
        s,op=scene(k,cap=True); s=smooth(cv2.resize(s,(960,540),interpolation=cv2.INTER_AREA),(cv2.resize(op,(960,540),interpolation=cv2.INTER_AREA)>0).astype(np.uint8)); d=dep.run(np.clip(s,0,255).astype(np.uint8)[...,::-1].copy(),side,2); d=cv2.resize(d,(960,540),interpolation=cv2.INTER_CUBIC); d=np.clip(d,0,None)/np.percentile(d,99); np.save(P+f'dp/{k}.npy',d.astype(np.float16))
    print('ok',len(K[p::n]),flush=True)
