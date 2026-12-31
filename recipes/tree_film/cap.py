# cap.py out.jpg frame ... : wide strip with caption and red lines, two a row
import sys,cv2,numpy as np; from studio.video import frames
O=[]
for k in map(int,sys.argv[2:]):
    f=next(iter(frames('projects/ny27/src.mp4',1920,1080,max(k/60-.004,0),1,fps=60)))[...,::-1]; b=f[600:860,420:1500].copy(); cv2.putText(b,str(k),(8,30),0,.9,(0,255,255),2); O.append(cv2.resize(b,(810,195),interpolation=cv2.INTER_AREA))
while len(O)%2: O.append(O[0]*0)
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(O[i:i+2]) for i in range(0,len(O),2)]),[1,88])
