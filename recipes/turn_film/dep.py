"""Inverse depth of full frames. python dep.py side f f f -> k4/f.npy (half size float32, 0 = far)"""
import sys,os,time,cv2,numpy as np,onnxruntime as ort
S='projects/edit04/lab/depth_v2_s_dyn.onnx'; _s=None
def ses(th=2):
    global _s
    if _s is None: o=ort.SessionOptions(); o.intra_op_num_threads=th; o.log_severity_level=3; _s=ort.InferenceSession(S,o,providers=['CPUExecutionProvider'])
    return _s
def run(rgb,side,th=2):
    h,w=rgb.shape[:2]; H=side//14*14; W=int(side*w/h)//14*14; x=cv2.resize(rgb,(W,H),interpolation=cv2.INTER_AREA if H<h else cv2.INTER_CUBIC).astype(np.float32)/255
    x=(x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32); s=ses(th); d=s.run(None,{s.get_inputs()[0].name:x.transpose(2,0,1)[None].astype(np.float32)})[0]; return np.squeeze(d)
def fine(rgb,side=630,tiles=(2,3),th=2):
    """whole picture once, then larger pieces fitted to it: far edges come out sharper"""
    h,w=rgb.shape[:2]; g=run(rgb,side,th); G=cv2.resize(g,(w//2,h//2),interpolation=cv2.INTER_CUBIC); acc=np.zeros_like(G); wt=np.zeros_like(G); ny,nx=tiles; th_,tw=int(np.ceil(h/(ny-.35*(ny-1))/2))*2,int(np.ceil(w/(nx-.35*(nx-1))/2))*2
    for j in range(ny):
        for i in range(nx):
            y=int(round(j*(h-th_)/max(1,ny-1)/2))*2; x=int(round(i*(w-tw)/max(1,nx-1)/2))*2
            d=run(rgb[y:y+th_,x:x+tw],side,th); hh,ww=th_//2,tw//2; d=cv2.resize(d,(ww,hh),interpolation=cv2.INTER_CUBIC); r=G[y//2:y//2+hh,x//2:x//2+ww]
            lo=cv2.GaussianBlur(d,(0,0),hh/9); lr=cv2.GaussianBlur(r,(0,0),hh/9); A=np.stack([d.ravel()[::37],np.ones(d.size)[::37]],1); k=np.linalg.lstsq(A,r.ravel()[::37],rcond=None)[0]; f=d*k[0]+k[1]; f=f+(lr-cv2.GaussianBlur(f,(0,0),hh/9))
            yy,xx=np.mgrid[0:hh,0:ww]; m=np.minimum(np.minimum(xx+1,ww-xx)/(ww*.2),np.minimum(yy+1,hh-yy)/(hh*.2)).clip(0,1).astype(np.float32)+1e-4; acc[y//2:y//2+hh,x//2:x//2+ww]+=f*m; wt[y//2:y//2+hh,x//2:x//2+ww]+=m
    assert wt.min()>0; return acc/wt,G
if __name__=='__main__':
    for f in map(int,sys.argv[2:]):
        t=time.time(); p=f'projects/edit04/k4/{f:05d}.png'; im=cv2.imread(p)[...,::-1]; d,g=fine(im,int(sys.argv[1])); np.save(p[:-4]+'.npy',d.astype(np.float32)); v=lambda a:cv2.applyColorMap((np.clip(a/np.percentile(a,99.5),0,1)**.6*255).astype(np.uint8),cv2.COLORMAP_TURBO)
        cv2.imwrite(f'projects/edit04/tmp/dep{f}.jpg',cv2.resize(np.vstack([v(g),v(d)]),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)); print(f,'%.1fs'%(time.time()-t),d.min().round(2),d.max().round(2),flush=True)
