"""Frames 381-388: the doubled caption letters on the grey wall are covered with the same wall from frame 379.  python wallclean.py -> pc/f"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
import film,piece
b=piece.pic(379).astype(np.float32); O=[]
for i in range(381,389):
    a=piece.pic(i).astype(np.float32); m=np.zeros(a.shape[:2],np.float32); m[900:1004,1380:1548]=1; m=cv2.GaussianBlur(m,(0,0),4)[...,None]; g=(a[880:895,1400:1540].mean()-b[880:895,1400:1540].mean()); o=a*(1-m)+(b+g)*m; cv2.imwrite(film.own(i),np.clip(o+.5,0,255).astype(np.uint8),[1,1]); O.append(cv2.resize(np.clip(o,0,255).astype(np.uint8)[600:1080,1240:1920],(510,360)))
cv2.imwrite('projects/edit04/tmp/h1.jpg',np.vstack([np.hstack(O[:4]),np.hstack(O[4:])]),[1,90])
