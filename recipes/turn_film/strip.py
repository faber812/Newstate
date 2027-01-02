"""strip.py out.jpg cols width i i i | a:b:s : film frames as they stand now"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
import film
I=[]
for a in sys.argv[4:]: I+=list(range(*map(int,a.split(':')))) if ':' in a else [int(a)]
c,w=int(sys.argv[2]),int(sys.argv[3]); O=[]
for i in I: f=cv2.resize(np.clip(film.pic(i),0,255).astype(np.uint8),(w,w*9//16),interpolation=cv2.INTER_AREA); cv2.putText(f,str(i),(8,26),0,.8,(0,255,255),2); O.append(f)
while len(O)%c: O.append(O[0]*0)
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(O[i:i+c]) for i in range(0,len(O),c)]),[1,88])
