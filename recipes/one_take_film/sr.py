"""Sharper pictures of his stream.  python sr.py test out.jpg frame ... | python sr.py run a b part parts   -> projects/bad05/sr/f.png (1620x1413 = 1.5 x his window)"""
import sys,cv2,numpy as np,time,os; sys.path[:0]=['projects/bad05','.']
import onnxruntime as ort
from hisview import his
S='projects/bad05/lab/models/'
def sess(n,th): o=ort.SessionOptions(); o.intra_op_num_threads=th; return ort.InferenceSession(S+n,o,providers=['CPUExecutionProvider'])
def up(s,g,small=(720,628)):
    a=cv2.resize(g,small,interpolation=cv2.INTER_AREA)[...,::-1].astype(np.float32)/255; y=s.run(None,{'in':a.transpose(2,0,1)[None].copy()})[0][0].transpose(1,2,0)[...,::-1]; return (np.clip(y,0,1)*255).astype(np.uint8)
if __name__=='__main__' and sys.argv[1]=='test':
    O=[]; A=sess('sr_gen.onnx',2); B=sess('sr_wdn.onnx',2)
    for i in map(int,sys.argv[3:]):
        for _,g in his(i):
            t=time.time(); a=up(A,g); t1=time.time()-t; b=up(B,g); print(i,'%.1fs'%t1); W=(1620,1413); a,b=[cv2.resize(q,W,interpolation=cv2.INTER_AREA) for q in (a,b)]; o=cv2.resize(g,W,interpolation=cv2.INTER_CUBIC); c=(slice(500,1200),slice(300,1150)); O.append(np.hstack([o[c],a[c],cv2.addWeighted(a,.5,b,.5,0)[c]]))
    cv2.imwrite(sys.argv[2],np.vstack(O),[1,92])

if __name__=='__main__' and sys.argv[1]=='run':
    a,b,k,n=map(int,sys.argv[2:6]); A=sess('sr_gen.onnx',1); os.makedirs('projects/bad05/sr',exist_ok=True)
    for i,g in his(a,b):
        if i%n!=k or os.path.exists(f'projects/bad05/sr/{i:05d}.png'): continue
        y=cv2.resize(up(A,g),(1620,1413),interpolation=cv2.INTER_AREA); o=cv2.resize(g,(1620,1413),interpolation=cv2.INTER_CUBIC)
        # colours stay those of the recording: only the fine part comes from the network
        y=y.astype(np.float32); lo=cv2.GaussianBlur(y,(0,0),6); y=y-lo+cv2.GaussianBlur(o.astype(np.float32),(0,0),6); cv2.imwrite(f'projects/bad05/sr/{i:05d}.png',np.clip(y,0,255).astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1]); print(i,flush=True)
    print('SRDONE',k,flush=True)
