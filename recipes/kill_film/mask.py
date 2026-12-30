"""Cut-outs of the enemy, frame by frame. python mask.py scene from to step  -> tmp/mask/scene/NNNNN.png (half size). Prompt: the followed point, optional extra points."""
import sys,os,numpy as np,cv2; sys.path[:0]=['projects/film02','.']
from studio.video import frames; from sam import embed,decode; from follow import AT
SRC='projects/drop01/src.mp4'
PTS=dict(c6=[(0,20,1),(10,80,1),(30,190,1),(-110,-40,2),(130,330,3),(-150,-60,0),(-100,-150,0)],c9=[(0,0,1),(-55,-75,2),(55,85,3)],c13=[(0,0,1),(-50,-60,2),(50,70,3)],c7=[(0,0,1),(30,110,1),(-110,-120,2),(130,260,3)],c2=[(0,0,1),(-60,10,1),(60,0,1),(-150,-95,2),(150,95,3)])
PICK=dict(c6=1)
if __name__=='__main__':
    n,a,b,st=sys.argv[1],*map(int,sys.argv[2:5]); d=f'projects/film02/tmp/mask/{n}'; os.makedirs(d,exist_ok=True)
    for k,f in zip(range(a,b),frames(SRC,1920,1080,a/60-.004,b-a,fps=60)):
        if (k-a)%st: continue
        x,y=AT(n,k); e=embed(f,2); m,s=decode(e,None,[(x+dx,y+dy,l) for dx,dy,l in PTS[n]],(1080,1920)); q=[int((v>0).sum()) for v in m]; i=PICK.get(n,int(np.argmax(s))); M=cv2.resize(m[i],(960,540)); M[357:503,344:464]=-9; M[503:,342:614]=-9; M[418:466,462:586]=-9; cv2.imwrite(f'{d}/{k:05d}.png',np.uint8(np.clip(M/4+.5,0,1)*255)); print(n,k,'score',s.round(2),'size',q,flush=True)
