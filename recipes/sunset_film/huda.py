"""Buttons that really stand on the screen during the descent (steady pixels while the ground moves) -> t/huda.npy"""
import sys; sys.path[:0]=['projects/ny27/at']; from base import *
X=[]
for i,f in enumerate(rd(60,196)):
    if i%4==0: X.append(cv2.cvtColor(f,cv2.COLOR_RGB2GRAY).astype(np.float32))
X=np.array(X); s=X.std(0); sl=cv2.GaussianBlur(np.sort(X,0)[len(X)//10:-len(X)//10].std(0),(0,0),1.); m=(sl<7.).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); n,l,st,_=cv2.connectedComponentsWithStats(m); k=st[:,4]>60; k[0]=False; m=k[l].astype(np.uint8); m=cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
np.save('projects/ny27/at/t/huda.npy',cv2.GaussianBlur(m.astype(np.float32),(0,0),1.2)); cv2.imwrite('projects/ny27/at/t/huda.jpg',cv2.resize(m*255,(960,540)))
