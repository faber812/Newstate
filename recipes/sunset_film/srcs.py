"""source frames in one sheet: python srcs.py out cols w k k k ..."""
import sys; sys.path[:0]=['projects/ny27/at']; from base import *
from concurrent.futures import ThreadPoolExecutor
out,c,w=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); h=int(w*9/16/2)*2; K=[int(x) for x in sys.argv[4:]]
def one(k): g=next(rd(k,k+1,w,h,'bgr24')).copy(); cv2.putText(g,str(k),(8,22),0,.6,(0,255,255),2); return g
with ThreadPoolExecutor(4) as X: O=list(X.map(one,K))
while len(O)%c: O.append(O[0]*0)
cv2.imwrite(out,np.vstack([np.hstack(O[i:i+c]) for i in range(0,len(O),c)]),[1,86])
