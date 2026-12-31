"""Frames without the buttons: python clean.py k1 ... -> tmp/clean/NNNNN.png (all source frames that a lit piece needs)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/ny27','.']; from tl import *; from unhud import Unhud; from studio.video import frames
SRC='projects/ny27/src.mp4'; OUT='projects/ny27/tmp/clean'; get=lambda k:next(iter(frames(SRC,1920,1080,k/60-.004,1,fps=60))).copy()
def span(k): a,b=EVE[k]; q=[src(scene(F),F) for F in range(a,b)]; return int(np.floor(min(q))),int(np.ceil(max(q)))+1
def hood(k): x,y=span(k); return Unhud([get(q) for q in np.linspace(x,y,5).astype(int)])
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True)
    for k in sys.argv[1:]:
        x,y=span(k); U=hood(k); n=0
        for i,f in enumerate(frames(SRC,1920,1080,x/60-.004,y-x+1,fps=60)):
            p=f'{OUT}/{x+i:05d}.png'
            if not os.path.exists(p): cv2.imwrite(p,U(f)[...,::-1].clip(0,255).astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1]); n+=1
        print(k,x,y,n,flush=True)
