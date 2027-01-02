"""Full size (3840x1768) frames of the recording in normal colours. python k4.py f f f ... -> k4/f.png"""
import sys,subprocess,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from studio import hdr
SRC='projects/edit04/src.mp4'
def grab(f,n=1):
    p=f'projects/edit04/k4/{f:05d}.png'
    if os.path.exists(p): return p
    vf=hdr.vf(SRC); q=['ffmpeg','-v','error','-y','-ss',f'{max(0,(f-.4)/60):.5f}','-i',SRC,'-frames:v','1','-vf',vf+(',' if vf else '')+'format=rgb24','-threads','2',p]
    subprocess.run(q,check=True); return p
if __name__=='__main__':
    for f in map(int,sys.argv[1:]): print(grab(f),flush=True)
