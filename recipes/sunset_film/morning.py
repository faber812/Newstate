"""More light and clarity for the finished closing pieces (no new render): python morning.py from_dir F0 | still out.jpg cols w F..."""
import sys,os,subprocess; sys.path[:0]=['projects/ny27/at']
import cv2,numpy as np; cv2.setNumThreads(1); import bright
from base import ss
W,H=1920,1080; LUM=bright.LUM; _v=np.hypot((np.arange(W)[None]-960)/1100,(np.arange(H)[:,None]-540)/660); VIG=(1-.20*ss(_v,.62,1.25)).astype(np.float32)[...,None]
_y=(np.arange(256)/255.)**2.2; INV=np.where(_y>.6,.6-.4*np.log(np.maximum(1-(_y-.6)/.4,2e-3)),_y).astype(np.float32); KEEP=np.zeros((H,W),np.float32)
yy=np.arange(H,dtype=np.float32)[:,None]; LOW=(ss(yy,690.,830.)*np.exp(-((np.arange(W)[None]-960)/620.)**4)).astype(np.float32); BUF=np.empty((H,W,3),np.float32)
def grade(o,F):
    """the snow comes up, the sky gets its colours back, the ground under the last words stays a little deeper"""
    g=INV[o]/VIG; g=g.astype(np.float32); ga,gb=bright.base(g,r=22,eps=.006); v=np.power(np.maximum(g@LUM,1e-6),1/2.2); b=np.clip(ga*v+gb,.02,1.3); w=float(ss(F,3612,3660))*LOW
    gm=.66+.16*w; nb=np.where(b<1,b**gm,b); q=np.clip(nb+(v-b)*1.30*(nb/b)**.6,.02,1.4); g=g*((q/v)**2.2)[...,None]; y=(g@LUM)[...,None]; x=(g-y)/(y+1e-4); sat=1.34-.22*ss(y,.5,1.)
    # the map under the snow is blotchy green and violet: one calm cold colour there, whites and warm light stay
    m=(ss(g[...,2]/(g[...,0]+1e-4),1.0,1.12)*ss(y[...,0],.10,.16)*ss(yy,540.,580.)).astype(np.float32); q4=lambda a: cv2.resize(a,(W//4,H//4),interpolation=cv2.INTER_AREA); ms=cv2.GaussianBlur(q4(m),(0,0),14)+1e-3
    c=cv2.resize(np.dstack([cv2.GaussianBlur(q4(x[...,i]*m),(0,0),14)/ms for i in range(3)]),(W,H),interpolation=cv2.INTER_LINEAR); k=(.88*m)[...,None]; x=x*(1-k)+c*k; sat=sat*(1-k)+1.06*k
    # red letters stay red in the glow of the sun
    gs=cv2.GaussianBlur(g[:640,:,:2],(0,0),1.6); r=np.zeros((H,W,1),np.float32); r[:640,:,0]=ss(gs[...,0]/(gs[...,1]+1e-4),3.0,4.0)*(1-ss(yy[:640],600.,616.)); sat=sat*(1+.20*r); g=np.maximum(y*(1-.20*r)*(1+x*sat),0).astype(np.float32)
    return bright.fin(np.ascontiguousarray(g),np.zeros_like(g),1.,bright.TAB,.10,KEEP,BUF)
def frames(p):
    q=subprocess.Popen(['ffmpeg','-v','error','-i',p,'-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
    while True:
        b=q.stdout.read(W*H*3)
        if len(b)<W*H*3: break
        yield np.frombuffer(b,np.uint8).reshape(H,W,3)
if __name__=='__main__':
    if sys.argv[1]=='still':
        O=[]; c,w=int(sys.argv[3]),int(sys.argv[4])
        for F in map(int,sys.argv[5:]):
            a=F//40*40; x=[x for i,x in enumerate(frames(f'projects/ny27/at/pc7/{a:05d}.mkv')) if i==F-a][0]; o=grade(x,F)[...,::-1]; cv2.imwrite(f'projects/ny27/at/t/m{F}.png',o); g=cv2.resize(o,(w,w*9//16),interpolation=cv2.INTER_AREA); cv2.putText(g,'%d mean %.0f was %.0f'%(F,o.mean(),x.mean()),(8,24),0,.7,(0,255,255),2); O.append(g)
        cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[i:i+c]) for i in range(0,len(O),c)]),[1,92])
    else:
        a=int(sys.argv[2]); o=f'projects/ny27/at/pc/{a:05d}.mkv'; p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','60','-i','-','-c:v','libx264','-preset','ultrafast','-crf','7','-pix_fmt','yuv444p','-threads','1',o+'.tmp.mkv'],stdin=subprocess.PIPE); n=0
        for i,x in enumerate(frames(f'{sys.argv[1]}/{a:05d}.mkv')): p.stdin.write(grade(x,a+i).tobytes()); n+=1
        p.stdin.close(); p.wait(); assert n==40,n; os.replace(o+'.tmp.mkv',o); print(a,n)
