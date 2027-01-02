"""rows of close frames round every kill.  python kstrip.py out.jpg step cols f1 f2 ...  (each row starts at f)   crop = middle of the picture, feed line underneath"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from sheet import rd
o,s,c=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); R=[]
for a in map(int,sys.argv[4:]):
    O=[]
    for i,f in rd(a,a+s*c,s,1920,1080):
        g=cv2.resize(f[300:800,520:1400],(308,175),interpolation=cv2.INTER_AREA).copy(); h=cv2.resize(f[440:580,120:620],(308,86),interpolation=cv2.INTER_AREA); cv2.putText(g,str(i),(5,18),0,.55,(0,255,255),2); O.append(np.vstack([g,h]))
    R.append(np.hstack(O))
cv2.imwrite(o,np.vstack(R),[1,88])
