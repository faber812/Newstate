"""Cut-outs with EfficientSAM: mask(im_rgb, points[(x,y,label)...]) -> float mask of the picture size. label 1 = in, 0 = out; 2/3 = box corners."""
import numpy as np, cv2, onnxruntime as ort, time
D='projects/film02/lab/seg/'; _s={}
def ses(n,th=4):
    if n not in _s: o=ort.SessionOptions(); o.log_severity_level=3; o.intra_op_num_threads=th; _s[n]=ort.InferenceSession(D+n,o,providers=['CPUExecutionProvider'])
    return _s[n]
def embed(im,th=4):
    h,w=im.shape[:2]; k=1024/max(h,w); x=cv2.resize(im,(int(round(w*k)),int(round(h*k))),interpolation=cv2.INTER_AREA).astype(np.float32)/255; return ses('es_enc.onnx',th).run(None,{'batched_images':x.transpose(2,0,1)[None]})[0],x.shape[:2]
def decode(e,shape,pts,size):
    emb,(h,w)=e; H,W=size; p=np.array(pts,np.float32); k=w/W; kv=h/H; c=p[:,:2]*[k,kv]; l=p[:,2]
    o=ses('es_dec.onnx').run(None,{'image_embeddings':emb,'batched_point_coords':c[None,None].astype(np.float32),'batched_point_labels':l[None,None].astype(np.float32),'orig_im_size':np.array([h,w],np.int64)}); m=o[0][0,0]; s=o[1][0,0]; b=int(np.argmax(s)); return m,s
if __name__=='__main__':
    import sys; from studio.video import frames
    f=next(frames('projects/drop01/src.mp4',1920,1080,5.3-.004,1,fps=60)); t=time.time(); e=embed(f); print('embed %.1fs'%(time.time()-t),e[0].shape,e[1]); O=[]
    for i in ses('es_dec.onnx').get_inputs(): print(i.name,i.shape,i.type)
    for name,pts in {'player':[(810,650,2),(935,960,3),(870,640,1),(900,680,1)],'enemy':[(1080,500,2),(1160,700,3),(1115,620,1)],'wall':[(1300,480,1),(1250,560,1)]}.items():
        t=time.time(); m,s=decode(e,None,pts,(1080,1920)); print(name,'%.2fs'%(time.time()-t),m.shape,s.round(2)); b=int(np.argmax(s)); M=cv2.resize(m[b],(1920,1080))>0; v=f[...,::-1].copy(); v[M]=(v[M]*.4+np.array([255,0,255])*.6).astype(np.uint8); O.append(cv2.resize(v,(960,540)))
    cv2.imwrite('projects/film02/lab/t/sam.jpg',np.vstack(O),[1,88])
