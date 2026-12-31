"""Puts the last words into finished closing pieces at a new time, without rendering the island again.  python thanks.py from_dir F0 | still out.jpg F..."""
import sys,os,subprocess; sys.path[:0]=['projects/ny27/at','.']
import cv2,numpy as np; cv2.setNumThreads(1)
import dawn as DW, at as AT
from base import ss
W,H=1920,1080; OLD=(3690,3702,3714); L=DW.lines(); V=AT.VIG.reshape(H,W,1).astype(np.float32); y0,y1=780,H
_y=(np.arange(256)/255.)**2.2; INV=np.where(_y>.6,.6-.4*np.log(np.maximum(1-(_y-.6)/.4,2e-3)),_y).astype(np.float32); X=(np.arange(4096)/1023.); X=np.where(X>.6,.6+.4*(1-np.exp(-(X-.6)/.4)),X); FWD=(np.clip(X,0,1)**(1/2.2)*255).astype(np.float32)
def put(o,F):
    if F<L[0][3]: return o
    g=INV[o[y0:y1]]; ch=False
    for (m,sh,c,f),f0 in zip(L,OLD):
        u=float(ss(F,f,f+20)); v=float(ss(F,f0,f0+20)); m=m[y0:y1]; sh=sh[y0:y1]
        if u<=v: continue
        ch=True; g=g*(1-sh*u*.55)/(1-sh*v*.55); w=(u-v)/np.maximum(1-m*v,1e-3); g=g*(1-m*w)+c**1.6*m*w*.92*V[y0:y1]
    if not ch: return o
    i=np.clip(g*1023,0,4094); j=i.astype(int); t=FWD[j]+(FWD[np.minimum(j+1,4095)]-FWD[j])*(i-j); o=o.copy(); o[y0:y1]=np.clip(t+.5,0,255).astype(np.uint8); return o
def frames(p):
    q=subprocess.Popen(['ffmpeg','-v','error','-i',p,'-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
    while True:
        b=q.stdout.read(W*H*3)
        if len(b)<W*H*3: break
        yield np.frombuffer(b,np.uint8).reshape(H,W,3)
if __name__=='__main__':
    if sys.argv[1]=='still':
        O=[]
        for F in map(int,sys.argv[3:]):
            a=F//40*40; fr=[x for i,x in enumerate(frames(f'projects/ny27/at/old6/{a:05d}.mkv')) if i==F-a][0]; O.append(put(fr,F)[...,::-1])
        cv2.imwrite(sys.argv[2],np.hstack(O)); 
    else:
        a=int(sys.argv[2]); o=f'projects/ny27/at/pc/{a:05d}.mkv'; p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','60','-i','-','-c:v','libx264','-preset','ultrafast','-crf','7','-pix_fmt','yuv444p','-threads','1',o+'.tmp.mkv'],stdin=subprocess.PIPE); n=0
        for i,x in enumerate(frames(f'{sys.argv[1]}/{a:05d}.mkv')): p.stdin.write(put(x,a+i).tobytes()); n+=1
        p.stdin.close(); p.wait(); assert n==40,n; os.replace(o+'.tmp.mkv',o); print(a,n)
