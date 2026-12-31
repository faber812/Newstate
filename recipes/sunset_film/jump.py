"""light jumps of the film that the recording does not have"""
import sys,subprocess,numpy as np
from clock import *
from concurrent.futures import ThreadPoolExecutor
def lum(p,extra=()): 
    r=subprocess.run(['ffmpeg','-v','error','-threads','1',*extra,'-i',p,'-vf','scale=64:36:flags=area,format=gray','-f','rawvideo','-'],capture_output=True,stdin=subprocess.DEVNULL).stdout; return np.frombuffer(r,np.uint8).reshape(-1,36*64).astype(np.float32).mean(1)
c='projects/ny27/at/t/srclum.npy'
import os
if not os.path.exists(c): np.save(c,lum('projects/ny27/src.mp4'))
S=np.load(c); a,b=int(sys.argv[1]),int(sys.argv[2]); M=np.concatenate([lum(f'projects/ny27/at/pc/{p:05d}.mkv') for p in range(a,b,40)]); o=[]
for i in range(1,len(M)):
    F=a+i
    if F in CUTS or F>=3480: continue
    d=M[i]-M[i-1]; s0,s1=src(F-1)[0],src(F)[0]; e=np.interp(s1,np.arange(len(S)),S)-np.interp(s0,np.arange(len(S)),S); 
    if abs(d)>5: o.append((F,round(float(d),1),round(float(e),1)))
print('frame, jump in the film, jump in the recording:'); print([x for x in o if abs(x[2])<.45*abs(x[1])]); print('same in the recording:',[x[0] for x in o if abs(x[2])>=.45*abs(x[1])])
