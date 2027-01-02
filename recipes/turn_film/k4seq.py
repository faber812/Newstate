"""Many full-size frames in one pass.  python k4seq.py a b step -> k4/f.jpg (quality 97) ; also f f f with 'pick'"""
import sys,os,subprocess,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from studio import hdr
SRC='projects/edit04/src.mp4'
def run(a,b,st):
    vf=hdr.vf(SRC); w,h=3840,1768; q=subprocess.Popen(['ffmpeg','-v','error','-ss',f'{max(0,(a-.4)/60):.5f}','-i',SRC,'-frames:v',str((b-a+st-1)//st),'-vf',f"select='not(mod(n,{st}))',"+(vf+',' if vf else '')+'format=bgr24','-fps_mode','passthrough','-threads','2','-f','rawvideo','-'],stdout=subprocess.PIPE,bufsize=1<<26); k=a
    while len(x:=q.stdout.read(w*h*3))==w*h*3: cv2.imwrite(f'projects/edit04/k4/{k:05d}.jpg',np.frombuffer(x,np.uint8).reshape(h,w,3),[1,97]); k+=st
    print('done',a,k-st,flush=True)
if __name__=='__main__': run(*map(int,sys.argv[1:4]))
