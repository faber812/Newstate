"""Real-ESRGAN on the CPU for single stills: up(rgb uint8, model) -> 4x"""
import numpy as np,ncnn,time
M='projects/film02/lab/esr/models/'; _n={}
def net(name,th=3):
    if name not in _n: n=ncnn.Net(); n.opt.use_vulkan_compute=False; n.opt.num_threads=th; n.load_param(M+name+'.param'); n.load_model(M+name+'.bin'); _n[name]=n
    return _n[name]
def up(im,name='realesrgan-x4plus',tile=200,pad=12,s=4):
    H,W=im.shape[:2]; n=net(name); o=np.zeros((H*s,W*s,3),np.float32); P=np.pad(im,((pad,pad),(pad,pad),(0,0)),'reflect').astype(np.float32)/255
    for y in range(0,H,tile):
        for x in range(0,W,tile):
            h,w=min(tile,H-y),min(tile,W-x); a=P[y:y+h+2*pad,x:x+w+2*pad].transpose(2,0,1).copy(); e=n.create_extractor(); e.input('data',ncnn.Mat(a)); r=np.array(e.extract('output')[1]).transpose(1,2,0); o[y*s:(y+h)*s,x*s:(x+w)*s]=r[pad*s:(pad+h)*s,pad*s:(pad+w)*s]
    return (o.clip(0,1)*255).round().astype(np.uint8)
