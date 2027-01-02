"""sheet of made film frames: fs.py out.jpg cols w F F a:b:step ..."""
import sys,os,cv2,numpy as np; D='/home/user/Newstate/projects/bad05/f/'
c,w=map(int,sys.argv[2:4]); K=[]
for a in sys.argv[4:]: K+=list(range(*map(int,a.split(':')))) if ':' in a else [int(a)]
O=[]
for F in K:
    p=next((q for q in (D+f'{F:05d}.jpg',D+f'{F:05d}.png',D+f't1/{F-292:03d}.png') if os.path.exists(q)),None); f=cv2.imread(p) if p else np.zeros((1080,1920,3),np.uint8); f=cv2.resize(f,(w,w*9//16),interpolation=cv2.INTER_AREA); cv2.putText(f,str(F),(6,w*9//16-8),0,.7,(0,255,255),2); O.append(f)
while len(O)%c: O.append(O[0]*0)
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(O[i:i+c]) for i in range(0,len(O),c)]),[1,88])
