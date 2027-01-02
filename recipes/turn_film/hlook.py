"""Trial views of the closing place from free cameras, and where the ground lies.  python hlook.py out.jpg x,y,z,yaw,pitch,f ..."""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
import hill2,mesh
from hill2 import P,A0,RY
def R_(yaw,pitch):
    y,p=np.radians(yaw),np.radians(pitch); fw=np.array([np.sin(y)*np.cos(p),np.cos(y)*np.cos(p),np.sin(p)]); r=np.array([np.cos(y),-np.sin(y),0]); d=np.cross(fw,r); return np.stack([r,d,fw])
if __name__=='__main__':
    g=np.load('projects/edit04/cl/hA.npz'); im=cv2.resize(g['im'],(1920,1080),interpolation=cv2.INTER_AREA); gP,gU=mesh.grid(A0,*P.cam(4196)); X=gP[700:1080:60,200:1900:200]; print('ground heights'); print(X[...,2].round(2)); print('distance'); print(np.hypot(X[...,0]-P.cam(4196)[0][0],X[...,1]-P.cam(4196)[0][1]).round(1)); Y=gP[450:800:50,500:1700:200]; print('hill x,y,z'); print(Y.round(1).tolist())
    O=[]
    for a in sys.argv[2:]:
        x,y,z,yw,pt,f=map(float,a.split(',')); zb,u,v=mesh.draw(gP,A0>0,gU,np.array([x,y,z]),R_(yw,pt),f,960,540,jump=1.12); o=cv2.remap(im,u,v,cv2.INTER_LINEAR); o[zb<=0]=(235,200,150); cv2.putText(o,a,(8,24),0,.7,(0,0,255),2); O.append(o)
    while len(O)%2: O.append(O[0]*0)
    cv2.imwrite(sys.argv[1],np.vstack([np.hstack(O[i:i+2]) for i in range(0,len(O),2)]),[1,90])
