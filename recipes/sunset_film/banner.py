"""The game's own banner (squad eliminated) blinks pink and yellow while it opens. Under a coloured look it turns hot pink: take it back to a calm red.
python banner.py [look]      reads the two pieces from pc8/, writes pc/ (look: only a sheet t/ban2.jpg)"""
import os,subprocess,sys,cv2,numpy as np
T='projects/ny27/at/'; W,H=1920,1080; cv2.setNumThreads(2)
ss=lambda x,a,b:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
X0,X1,Y0,Y1=600,1400,745,890; yy,xx=np.mgrid[Y0:Y1,X0:X1].astype(np.float32); BOX=ss(xx,620,680)*(1-ss(xx,1320,1390))*ss(yy,746,756)*(1-ss(yy,876,888))
def calm(f,F):
    """f: RGB uint8 picture, F: film frame"""
    k=float(ss(F,3435,3437)*(1-ss(F,3461,3464)))
    if k<=0: return f
    r=f[Y0:Y1,X0:X1].astype(np.float32); R,G,B=r[...,0],r[...,1],r[...,2]
    pink=ss(R-G,30,90)*ss(R-B,8,40)*ss(B-G,-4,18)*BOX*k                          # red with more blue than green in it
    lum=(.2126*R+.7152*G+.0722*B); t=np.stack([R*.70+lum*.14,G*.92+4,np.minimum(B,G*.92+10)],-1); r+= (t-r)*(pink*.92)[...,None]
    yel=ss(np.minimum(R,G)-B,50,110)*ss(G-R*.62,0,26)*BOX*ss(xx,830,900)*k*float(ss(F,3440,3441)*(1-ss(F,3446,3448)))
    l2=(.3*r[...,0]+.55*r[...,1]+.15*r[...,2])[...,None]; r+=(l2+(r-l2)*.30-r)*(yel*.9)[...,None]
    o=f.copy(); o[Y0:Y1,X0:X1]=np.clip(r+.5,0,255).astype(np.uint8); return o
def read(a):
    q=subprocess.Popen(['ffmpeg','-v','error','-i',f'{T}pc8/{a:05d}.mkv','-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE); i=0
    while True:
        b=q.stdout.read(W*H*3)
        if len(b)<W*H*3: break
        yield a+i,np.frombuffer(b,np.uint8).reshape(H,W,3); i+=1
if __name__=='__main__':
    O=[]; look='look' in sys.argv
    for a in (3400,3440):
        o=f'{T}pc/{a:05d}.mkv'; p=None if look else subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','60','-i','-','-c:v','libx264','-preset','ultrafast','-crf','7','-pix_fmt','yuv444p','-threads','2',o+'.tmp.mkv'],stdin=subprocess.PIPE); n=0
        for F,f in read(a):
            g=calm(f,F); n+=1
            if p: p.stdin.write(g.tobytes())
            if F in (3437,3438,3440,3441,3442,3443,3444,3446,3454,3456,3458,3460): c=cv2.resize(g[620:920,520:1420,::-1],None,fx=.66,fy=.66,interpolation=cv2.INTER_AREA); cv2.putText(c,str(F),(6,24),0,.8,(0,255,255),2); O.append(c)
        if p: p.stdin.close(); p.wait(); assert n==40; os.replace(o+'.tmp.mkv',o)
    cv2.imwrite(T+'t/ban2.jpg',np.vstack([np.hstack(O[j:j+4]) for j in range(0,12,4)]),[1,90])
