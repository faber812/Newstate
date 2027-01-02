"""His camera as film pictures without the overlays of the stream.  H(k,F=None) -> 1920x1080; python his2.py run F0 F1 off   (film frame F shows his frame F+off)
The cut out of his window moves in a little during film frames 322-350, which takes the last of the streamer's corner out of sight."""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from crop import crop,pic
from pm import smooth
END=(79.,318.,1001.)
def win(F):
    if F is None or F>=350: return END
    u=float(np.clip((F-321)/29,0,1)); u=u*u*(3-2*u); return tuple(a+(b-a)*u for a,b in zip((0.,290.,1080.),END))
def mp(x,y): return (x/1.77778-END[0])*1920/END[2],(y/2.17245+290-END[1])*1920/END[2]*1.222          # old film point -> new film point
def mbox(b): x0,y0=mp(b[0],b[1]); x1,y1=mp(b[2],b[3]); return int(max(x0,0)),int(max(y0,0)),int(min(x1,1920)),int(min(y1,1080))
def clean(k):
    g=pic(k).astype(np.float32); q=g.shape[1]/1080
    for x1,y0,y1 in ((76,284,316),)+(((82,352,388),) if k<1250 else ()):
        X1,Y0,Y1=int(x1*q),int(y0*q),int(y1*q); p=int(46*q); R=g[Y0-p:Y1+p,:X1+p].copy(); m=np.zeros(R.shape[:2],np.uint8); m[p:p+Y1-Y0,:X1]=1; s=smooth(R,m); h=Y1-Y0; d=R[p+h:p+2*h][::-1]; d=d-cv2.GaussianBlur(d,(0,0),5*q); w=min(d.shape[0],h); s[p:p+w]+=d[:w]*.55*m[p:p+w][...,None]; a=cv2.GaussianBlur(m.astype(np.float32),(0,0),2*q)[...,None]; a[:,:3]=a[:,3:4]; g[Y0-p:Y1+p,:X1+p]=R*(1-a)+s*a
    return g
def H(k,F=None): return crop(np.clip(clean(k),0,255).astype(np.uint8),*win(F)).astype(np.float32)
def save(F,o): cv2.imwrite(f'/home/user/Newstate/projects/bad05/f/{F:05d}.jpg',np.clip(o,0,255).astype(np.uint8),[1,97,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111])
if __name__=='__main__':
    a,b,off=map(int,sys.argv[2:5])
    for F in range(a,b): save(F,H(F+off,F))
