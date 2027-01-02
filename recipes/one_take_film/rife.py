"""Pictures between recorded ones.  rife.py F0 F1 expr   film frames F0..F1-1 show the recording at time expr(u), u=0..1   -> f/F.jpg"""
import sys,os,cv2,numpy as np,subprocess,tempfile; sys.path[:0]=['projects/bad05','.']
from sheet import rd
TOOL=os.path.expanduser('~/.studio/rife'); TOOL=TOOL if os.path.exists(TOOL) else 'projects/bad05/lab/rife/rife-ncnn-vulkan-20221029-ubuntu'
def between(a,b,u):
    d=tempfile.mkdtemp(); cv2.imwrite(d+'/a.png',a); cv2.imwrite(d+'/b.png',b); subprocess.run([TOOL+'/rife-ncnn-vulkan','-0',d+'/a.png','-1',d+'/b.png','-o',d+'/o.png','-s',f'{u:.4f}','-m',TOOL+'/rife-v4.6','-g','-1','-j','1:1:1'],check=True,capture_output=True); return cv2.imread(d+'/o.png')
if __name__=='__main__':
    F0,F1=int(sys.argv[1]),int(sys.argv[2]); ts=[float(eval(sys.argv[3],{'u':i/(F1-F0-1),'np':np})) for i in range(F1-F0)]; a,b=int(np.floor(min(ts))),int(np.ceil(max(ts)))+1; P={i:f.copy() for i,f in rd(a,b,1,1920,1080)}; part,n=(int(v) for v in sys.argv[4].split('/')) if len(sys.argv)>4 else (0,1)
    for j,t in enumerate(ts):
        if j%n!=part: continue
        i=int(np.floor(t+1e-6)); u=t-i; o=P[i] if u<.03 else P[i+1] if u>.97 else between(P[i],P[i+1],u); cv2.imwrite(f'/home/user/Newstate/projects/bad05/f/{F0+j:05d}.jpg',o,[1,97,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111]); print(F0+j,'%.2f'%t,flush=True)
