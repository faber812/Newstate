"""SAM cut-outs on a crop of a 4K frame. seg(im, box, points) -> uint8 mask of the full frame"""
import sys,numpy as np,cv2; sys.path[:0]=['projects/film02','projects/edit04','.']
import sam
def seg(im,box,pts,pick=None,th=2):
    """box: crop x0,y0,x1,y1; pts in full-frame pixels with labels (1 in, 0 out, 2/3 box corners)"""
    x0,y0,x1,y1=box; c=im[y0:y1,x0:x1]; e=sam.embed(c,th); m,s=sam.decode(e,None,[(x-x0,y-y0,l) for x,y,l in pts],c.shape[:2]); b=int(np.argmax(s)) if pick is None else pick; M=(cv2.resize(m[b],(x1-x0,y1-y0),interpolation=cv2.INTER_CUBIC)>0).astype(np.uint8); o=np.zeros(im.shape[:2],np.uint8); o[y0:y1,x0:x1]=M; return o,s
