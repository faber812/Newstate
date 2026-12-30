"""Relative inverse depth (Depth Anything) of recorded frames, half size, float16. python deep.py side c2:504:570:2 c4:1128:1184:1 ...  -> tmp/deep/NNNNN.npy"""
import sys,os,time,numpy as np,cv2,onnxruntime as ort; sys.path[:0]=['projects/film02','.']
from studio.video import frames; from studio import HOME
SRC='projects/drop01/src.mp4'; OUT='projects/film02/tmp/deep'
def main():
    side=int(sys.argv[1]); os.makedirs(OUT,exist_ok=True); o=ort.SessionOptions(); o.intra_op_num_threads=int(os.environ.get('TH',2)); s=ort.InferenceSession(f'{HOME}/models/depth.onnx',o,providers=['CPUExecutionProvider']); nm=s.get_inputs()[0].name; w,h=int(side*16/9)//14*14,side//14*14; T=time.time(); n=0; U={}
    for a in sys.argv[2:]:
        sc,x,y,st=a.split(':')[:4]; x,y,st=int(x),int(y),int(st)
        if a.endswith(':clean') and sc not in U:                  # without the interface, else its round buttons become balls in the sky
            from unhud import Unhud; from kills import SP
            U[sc]=Unhud([next(frames(SRC,1920,1080,k/60-.004,1,fps=60)).copy() for k in SP[sc]['un']])
        for k,f in zip(range(x,y+1),frames(SRC,1920,1080,x/60-.004,y-x+1,fps=60)):
            p=f'{OUT}/{k:05d}.npy'
            if (k-x)%st or os.path.exists(p): continue
            if sc in U: f=U[sc](f).clip(0,255).astype(np.uint8)
            g=(((cv2.resize(f,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255)**.75-(.485,.456,.406))/(.229,.224,.225)).transpose(2,0,1)[None].astype(np.float32); d=s.run(None,{nm:g})[0][0]; np.save(p,cv2.resize(d,(960,540),interpolation=cv2.INTER_CUBIC).astype(np.float16)); n+=1
            if n%5==1: print(a,k,'%.1f s a frame'%((time.time()-T)/n),flush=True)
main()
