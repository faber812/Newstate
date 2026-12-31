"""Silhouette of the parachute in front of the sign, source frames 54..206 -> t/canopy.npz (half size)"""
import sys; sys.path[:0]=['projects/ny27/at']; from base import *
A,B=54,207; M=[]; pc=(485.,160.)
for i,f in enumerate(rd(A,B)):
    k=A+i; g=cv2.resize(f,(960,540),interpolation=cv2.INTER_AREA).astype(np.float32); b=cv2.GaussianBlur(g,(0,0),1.2); R,G,B_=b[...,0],b[...,1],b[...,2]; mx=b.max(-1)
    m=((mx<62)|((R>1.55*np.maximum(G,B_)+6)&(R<235)))&~((G>R*1.12)&(G>30)); m=m.astype(np.uint8)
    y,x=np.mgrid[0:540,0:960]; rx,ry=(150,75) if k<150 else (150,130) if k<200 else (260,260); m[((x-pc[0])/rx)**2+((y-pc[1])/ry)**2>1]=0
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17))); n,l,s,c=cv2.connectedComponentsWithStats(m)
    if n>1:
        j=1+int(np.argmax(s[1:,4])); m=(l==j).astype(np.uint8); cn,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); m[:]=0; cv2.drawContours(m,[max(cn,key=cv2.contourArea)],-1,1,-1); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(19,19))); pc=tuple(c[j]) if k<200 else pc
    M.append(cv2.GaussianBlur(m.astype(np.float32),(0,0),1.)); 
    if k in (58,74,90,106,118,150,190,204):
        o=g.copy(); o[...,1]=o[...,1]*(1-.5*m)+255*.5*m; cv2.imwrite(f'projects/ny27/at/t/cp{k}.png',o[60:360,300:800,::-1])
np.savez_compressed('projects/ny27/at/t/canopy.npz',a=A,m=(np.array(M)*255).astype(np.uint8)); cv2.imwrite('projects/ny27/at/t/cp.jpg',np.vstack([np.hstack([cv2.imread(f'projects/ny27/at/t/cp{k}.png') for k in r]) for r in ((58,74,90,106),(118,150,190,204))]))
