"""Step between frames at low size, plus sharpness. python diff.py part -> tmp/d{part}.npz"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
k=int(sys.argv[1]); a=k*1130; b=min(a+1131,4514)
P=None; D=[]; H=[]; S=[]; N=[]
for n,im in rd(a,b,1,480,270):
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    N.append(n); S.append(cv2.Laplacian(g,cv2.CV_32F).var())
    h=cv2.calcHist([im],[0,1,2],None,[8,8,8],[0,256]*3).ravel(); h/=h.sum()
    D.append(0 if P is None else float(np.abs(g.astype(np.float32)-P[0]).mean())); H.append(0 if P is None else float(np.abs(h-P[1]).sum())); P=(g.astype(np.float32),h)
np.savez(f'projects/edit04/tmp/d{k}.npz',n=N,d=D,h=H,s=S)
