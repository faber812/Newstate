"""every frame of the finished picture against the one before: repeats, near black and sudden jumps.  steps.py video"""
import sys,subprocess,numpy as np
w,h=480,270; p=subprocess.Popen(['ffmpeg','-v','error','-i',sys.argv[1],'-vf',f'scale={w}:{h}:flags=area,format=gray','-f','rawvideo','-'],stdout=subprocess.PIPE); a=None; D=[]; M=[]; 
# the interface stands still: judge the middle of the world only
while True:
    b=p.stdout.read(w*h)
    if len(b)<w*h: break
    f=np.frombuffer(b,np.uint8).reshape(h,w).astype(np.float32); g=f[40:230,60:400]; M.append(f.mean()); D.append(0 if a is None else np.abs(g-a).mean()); a=g
D=np.array(D); M=np.array(M); print('frames',len(D)); z=[i for i in range(1,len(D)) if D[i]<.12]; print('repeats',z)
print('darkest',[(int(i),round(float(M[i]),1)) for i in np.argsort(M)[:8]])
J=[]
for i in range(3,len(D)-3):
    n=np.median(np.r_[D[i-3:i],D[i+1:i+4]])
    if D[i]>6*n+6: J.append((i,round(float(D[i]),1),round(float(n),1)))
print('hard cuts',J)
np.save('projects/bad05/tmp/steps.npy',np.c_[D,M])
