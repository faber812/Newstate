"""Cut-outs of cars and men, kept on disk.  seg.py test out.jpg a|b frame x0,y0,x1,y1[,px,py,l ...]   (film points: a = my frame 1920x1080, b = his frame cut to the film's shape)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/bad05','projects/film02','.']
import sam
from sheet import rd
from crop import crop,pic
Y0=290.
def film(c,k):
    if c=='b': return crop(pic(k),0,Y0,1080)
    for _,f in rd(k,k+1,1,1920,1080): return f
def cut(c,k,box,pts=(),pick=None,f=None):
    """mask 0..1 of film size"""
    f=film(c,k) if f is None else f; e=sam.embed(f[...,::-1],2); P=([(box[0],box[1],2),(box[2],box[3],3)] if box is not None else [])+list(pts); m,s=sam.decode(e,None,P,(1080,1920)); b=int(np.argmax(s)) if pick is None else pick; q=cv2.resize(m[b].astype(np.float32),(1920,1080),interpolation=cv2.INTER_CUBIC); return 1/(1+np.exp(-np.clip(q*1.5,-20,20))),s
if __name__=='__main__':
    c,k=sys.argv[3],int(sys.argv[4]); a=[float(v) for v in sys.argv[5].split(',')]; f=film(c,k); O=[]
    for pk in (None,0,1,2):
        m,s=cut(c,k,a[:4],[tuple(a[i:i+3]) for i in range(4,len(a),3)],pk,f); v=f.astype(np.float32); v=v*(1-.55*m[...,None])+m[...,None]*.55*np.array([255,0,255]); O.append(cv2.resize(np.clip(v,0,255).astype(np.uint8),(960,540)))
    print(s.round(2)); cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[:2]),np.hstack(O[2:])]),[1,86])
