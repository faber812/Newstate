"""Steady cut-outs of the gun in the sixth kill: what only one or two frames in a row call gun is not gun.  -> cl/K6/g_*.png"""
import cv2,numpy as np
D='projects/edit04/cl/K6/'; E=lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(r,r)); K=list(range(2724,2831)); M={}
for k in K: M[k]=(np.load(D+f'm_{k:05d}.npz')['gun']>127).astype(np.uint8)
c=lambda m:(m.sum()); big={k:cv2.dilate(M[k],E(11)) for k in K}; sml={k:cv2.erode(M[k],E(7)) for k in K}; out=[]
for k in K:
    J=[j for j in range(k-4,k+5) if j in M]; n=len(J); a=sum(big[j].astype(np.int32) for j in J)>=int(.72*n+.5); b=sum(sml[j].astype(np.int32) for j in J)>=int(.72*n+.5); m=((M[k]>0)&a)|b; m=m.astype(np.uint8); q,lab,st,_=cv2.connectedComponentsWithStats(m); keep=np.zeros(q,np.uint8); keep[1:]=st[1:,4]>900; m=keep[lab]; cv2.imwrite(D+f'g_{k:05d}.png',m*255); d=int((m!=M[k]).sum())
    if d>1500: out.append((k,int(M[k].sum()),int(m.sum())))
print('changed a lot:',out)
