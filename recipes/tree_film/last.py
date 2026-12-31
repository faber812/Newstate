"""The last picture: the whole tree, every ball with a kill in it, 2027, the words. End().frame(F)"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/ny27','.']
import comp; from comp import *; from words import words
class End:
    def __init__(s,name='r/E/00078'):
        O={k:v.astype(np.float32) for k,v in load(P+name+'.zl').items()}; s.sc=O['amb'].shape[1]/W; s.amb=O['amb']; s.g=O['gA']+O['gB']+O['gC']; s.d=O['gD']; s.ref=O['ref']; c=O['cov']; idn=np.where(c>.02,np.round(O['bid']/np.maximum(c,.02)),0).astype(int); s.cov={}
        for b in range(len(B)):
            m=(idn==b+1)
            if m.sum()>=12: s.cov[b]=(c*m).astype(np.float32)
        s.row=PATH['E'][0][-1]
    def zoom(s,F): t=np.clip((F-4160)/480,0,1); return 1+.055*t
    def frame(s,F,show=True):
        g,am=lights('E',F); w=float(np.mean(g[:3])); I=s.amb*am+s.g*w+s.d*g[3]+s.ref*(.22+.78*min(w,1.3)); z=s.zoom(F); M=np.float32([[s.sc/z,0,s.sc*(960-960/z)],[0,s.sc/z,s.sc*(500-500/z)]]); w_=lambda a:cv2.warpAffine(cv2.GaussianBlur(a,(0,0),.5) if s.sc>1.2 else a,M,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
        I=np.maximum(w_(I),0); cam=Cam(s.row); cam.fx*=z; cam.dy=(500-540)*(1-z)
        for b,c in s.cov.items(): pic,k=inside('E',b,F); I=ball(I,cam,b,pic,w_(c),k*1.15)
        I=words(I,F,float(1-ss(F,4612,4632))) if show else I
        q=np.zeros((H,W,3),np.float32); q=snow(q,'E',cam,F,g); o=look(I); return (255*(1-(1-o/255)*(1-np.clip(q,0,1)))).clip(0,255)
if __name__=='__main__':
    import time,os; t=time.time()
    if sys.argv[1]=='batch':
        E=End()
        for F in range(int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]) if len(sys.argv)>4 else 1):
            q=f'projects/ny27/tmp/tree/{F:05d}.png'
            if os.path.exists(q): continue
            cv2.imwrite(q[:-4]+'.t.png',E.frame(F)[...,::-1].astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1]); os.rename(q[:-4]+'.t.png',q)
            if F%20==0: print('E',F,'%.1f'%(time.time()-t),flush=True)
        print('ALLTREE E')
    else:
        E=End(); O=[]; w=int(sys.argv[2])
        for a in sys.argv[3:]: g=cv2.resize(E.frame(int(a))[...,::-1].astype(np.uint8),(w,w*9//16),interpolation=cv2.INTER_AREA); cv2.putText(g,'F'+a,(8,24),0,.7,(0,255,255),2); O.append(g)
        while len(O)%2: O.append(O[0]*0)
        cv2.imwrite(sys.argv[1],np.vstack([np.hstack(O[i:i+2]) for i in range(0,len(O),2)]) if len(O)>1 else O[0],[1,90]); print('%.1fs'%(time.time()-t))
