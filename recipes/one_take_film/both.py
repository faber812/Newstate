"""The same moments from both cameras, film look.  both.py out.jpg cols y0 k k k ...  (k = my frame, his = k+715)"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from sheet import rd
from crop import crop,pic
o,cols,y0=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); K=[]
for r in sys.argv[4:]: K+=list(range(*map(int,r.split(':')))) if ':' in r else [int(r)]
mine={k:f.copy() for k,f in rd(min(K),max(K)+1,1,640,360) if k in K}; O=[]
for k in K:
    a=mine[k]; b=cv2.resize(crop(pic(k+715),0,y0,1080),(640,360),interpolation=cv2.INTER_AREA); cv2.putText(a,str(k),(6,24),0,.8,(0,255,255),2); cv2.putText(b,str(k+715),(6,24),0,.8,(0,255,0),2); O.append(np.vstack([a,b]))
while len(O)%cols: O.append(O[0]*0)
cv2.imwrite(o,np.vstack([np.hstack(O[i:i+cols]) for i in range(0,len(O),cols)]),[1,86])
