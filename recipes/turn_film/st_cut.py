"""Cut-outs of the frozen frame 686 (4K): explosion, enemy with blood, gun.  -> cl/st_fire.png cl/st_foe.png cl/st_gun.png (BGRA), tmp/sc.jpg"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from wallgeo import live4k
from st_ground import dz4
f=live4k(686); g,a=dz4(f); H,W=f.shape[:2]; o=f.astype(np.float32)
E=lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
# --- explosion: warm pixels, solid inside
x0,y0,x1,y1=2540,0,3760,830; c=o[y0:y1,x0:x1]; b_,g_,r_=c[...,0],c[...,1],c[...,2]; warm=np.clip((r_-.55*b_-55)/70,0,1)*np.clip((r_-95)/50,0,1)
solid=(warm>.45).astype(np.uint8); n,l,s,_=cv2.connectedComponentsWithStats(solid); k=1+s[1:,4].argmax(); solid=(l==k).astype(np.uint8); solid=cv2.morphologyEx(solid,cv2.MORPH_CLOSE,E(41)); ff=np.pad(solid,1); cv2.floodFill(ff,None,(0,ff.shape[0]-1),2); solid=np.where(ff[1:-1,1:-1]==2,0,1).astype(np.uint8)
print('explosion box',cv2.boundingRect(solid),'share %.2f'%solid.mean())
v=np.hstack([c[::2,::2],np.repeat(warm[::2,::2,None]*255,3,2),np.repeat(solid[::2,::2,None]*255.,3,2)]); cv2.imwrite('projects/edit04/tmp/sc.jpg',v.astype(np.uint8),[1,88])
e=o[760:1290,1680:2180]; cv2.imwrite('projects/edit04/tmp/sc2.png',cv2.resize(e.astype(np.uint8),None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC))
