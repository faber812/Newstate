"""Inverse depth of the recording without its buttons, 960x540 float16: python depth.py threads k1:378:440 ... -> tmp/deep/NNNNN.npy"""
import sys,os,time,numpy as np,cv2,onnxruntime as ort; sys.path[:0]=['projects/ny27','.']
from studio.video import frames; from studio import HOME; from unhud import Unhud
SRC='projects/ny27/src.mp4'; OUT='projects/ny27/tmp/deep'; os.makedirs(OUT,exist_ok=True)
o=ort.SessionOptions(); o.intra_op_num_threads=int(sys.argv[1]); s=ort.InferenceSession(f'{HOME}/models/depth.onnx',o,providers=['CPUExecutionProvider']); nm=s.get_inputs()[0].name; w,h=784,448; T=time.time(); n=0
for a in sys.argv[2:]:
    nme,x,y=a.split(':')[:3]; x,y=int(x),int(y); U=Unhud([next(iter(frames(SRC,1920,1080,k/60-.004,1,fps=60))).copy() for k in np.linspace(x,y,5).astype(int)])
    for k,f in zip(range(x,y+1),frames(SRC,1920,1080,x/60-.004,y-x+1,fps=60)):
        p=f'{OUT}/{k:05d}.npy'
        if os.path.exists(p): continue
        f=U(f).clip(0,255).astype(np.uint8); g=(((cv2.resize(f,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255)-(.485,.456,.406))/(.229,.224,.225)).transpose(2,0,1)[None].astype(np.float32); d=s.run(None,{nm:g})[0][0]; np.save(p,cv2.resize(d,(960,540),interpolation=cv2.INTER_CUBIC).astype(np.float16)); n+=1
        if n%10==1: print(a,k,'%.2f s a frame'%((time.time()-T)/n),flush=True)
print('ALLDEEP',n,'%.0fs'%(time.time()-T))
