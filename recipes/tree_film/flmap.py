"""where the finished light jumps: map of the odd differences beside the frame.  python flmap.py out.jpg F F ..."""
import sys; sys.path[:0]=['projects/ny27','.']; import cv2,numpy as np; from tl import *
T='projects/ny27/tmp/'; O=[]
def g(F): return cv2.imread(f'{T}lit/{F:05d}.png').astype(np.float32)
for a in sys.argv[2:]:
    F=int(a); x,y,z=g(F-1),g(F),g(F+1); d=np.abs(y-(x+z)/2).max(-1); r=np.abs(x-z).max(-1)/2; m=np.maximum(cv2.GaussianBlur(d,(0,0),1.5)-1.2*cv2.GaussianBlur(cv2.dilate(r,np.ones((7,7))),(0,0),2)-4,0)
    v=y*.5; v[...,2]+=m*8; v[...,1]+=m*3; v=cv2.resize(v.clip(0,255).astype(np.uint8),(960,540),interpolation=cv2.INTER_AREA); cv2.putText(v,f'F{F} s{src(scene(F),F):.2f} {m.mean():.2f}',(8,28),0,.8,(0,255,255),2); O.append(v)
while len(O)%2: O.append(O[0]*0)
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(O[i:i+2]) for i in range(0,len(O),2)]),[1,86])
