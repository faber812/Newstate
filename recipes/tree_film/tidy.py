"""Letters that are left on the clean frames (compass, labels) go before anything is made from them. python tidy.py k1 ... ; tmp/clean -> tmp/clean (once, marks tmp/clean/.done_k)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/ny27','.']; from tl import *; from night import smooth; from clean import span; from kills import Kill; from fx import proj
def wipe(f,box,med=31,lo=7,hi=16):
    x0,y0,x1,y1=[int(v) for v in box]; x0,y0,x1,y1=max(x0,0),max(y0,0),min(x1,1920),min(y1,1080)
    if x1-x0<40 or y1-y0<24: return
    c=f[y0:y1,x0:x1]; m=cv2.GaussianBlur(cv2.medianBlur(c.clip(0,255).astype(np.uint8),med).astype(np.float32),(0,0),3); k=smooth(np.abs(c-m).max(-1),lo,hi); k=cv2.GaussianBlur(cv2.dilate(k.astype(np.float32),np.ones((5,5))),(0,0),1.2)[...,None]; e=np.zeros(c.shape[:2],np.float32); e[(12 if y0 else 0):-12,12:-12]=1; k=k*cv2.GaussianBlur(e,(0,0),5)[...,None]; f[y0:y1,x0:x1]=c*(1-k)+m*k
FIX={'k1':[(1140,580,1460,660)],'k3':[(1395,425,1455,485)],'k4':[(1395,425,1455,485),(1838,480,1920,540)],'k5':[(1500,560,1560,600),(480,520,530,560)]}
def label(k):
    """a team mate's name far away moves with the direction it lies in"""
    if k!='k3': return None
    K=Kill(k); R,t=K.pose(1200); from fx import Kmat; d=np.linalg.inv(Kmat(1.))@np.array([1028,450,1.])@R; return lambda q:(lambda R:(lambda v:(v[0]/v[2]*990+960,v[1]/v[2]*1210+540))(R@d))(K.pose(q)[0])
if __name__=='__main__':
    for k in sys.argv[1:]:
        done=f'projects/ny27/tmp/clean/.done_{k}'
        if os.path.exists(done): continue
        x,y=span(k); g=label(k)
        for q in range(x,y+1):
            p=f'projects/ny27/tmp/clean/{q:05d}.png'; f=cv2.imread(p).astype(np.float32); wipe(f,(620,0,1310,128))
            for b in FIX.get(k,[]): wipe(f,b)
            if g is not None: u,v=g(q); wipe(f,(u-105,v-45,u+105,v+48),41,5,11)
            cv2.imwrite(p,f.clip(0,255).astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1])
        open(done,'w').write('1'); print(k,'tidy',flush=True)
