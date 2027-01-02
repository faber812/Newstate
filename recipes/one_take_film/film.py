"""The film from its pieces: made frames in f/ go before the recording.
film.py part a b out.mkv [w] [crf]  |  film.py sheet out.jpg cols w i a:b:step"""
import sys,os,subprocess,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from edl import *
from sheet import rd
P='/home/user/Newstate/projects/bad05/'
def own(i):
    for p in (f'f/{i:05d}.jpg',f'f/{i:05d}.png',f'f/t1/{i-292:03d}.png' if 292<=i<322 else 'x'):
        if os.path.exists(P+p): return P+p
def stream(a,b):
    """film frames a..b-1 in order"""
    i=a
    while i<b:
        p=own(i)
        if p: yield i,cv2.imread(p); i+=1; continue
        n,s,e,o,c=seg(i); j=i
        while j<min(b,e) and not own(j): j+=1
        if o is None or c=='b': raise SystemExit(f'film frame {i} ({n}) is not made yet')
        for k,f in rd(i+o,j+o,1,1920,1080): yield k-o,f
        i=j
def rng(A):
    for q in A: yield from (range(*map(int,q.split(':'))) if ':' in q else [int(q)])
if __name__=='__main__':
    if sys.argv[1]=='sheet':
        o,c,w=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); L=[]
        for i in rng(sys.argv[5:]):
            for _,f in stream(i,i+1): q=cv2.resize(f,(w,w*9//16),interpolation=cv2.INTER_AREA); cv2.putText(q,str(i),(6,w*9//16-8),0,w/900,(0,255,255),2); L.append(q)
        while len(L)%c: L.append(L[0]*0)
        cv2.imwrite(o,np.vstack([np.hstack(L[j:j+c]) for j in range(0,len(L),c)]),[1,88])
    else:
        a,b=int(sys.argv[2]),int(sys.argv[3]); w=int(sys.argv[5]) if len(sys.argv)>5 else 1920; h=w*9//16; crf=sys.argv[6] if len(sys.argv)>6 else '8'; n=0
        o=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r','60','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-preset','veryfast','-crf',crf,'-threads','1','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709',sys.argv[4]],stdin=subprocess.PIPE)
        for i,f in stream(a,b): o.stdin.write(np.ascontiguousarray(f if w==1920 else cv2.resize(f,(w,h),interpolation=cv2.INTER_AREA)).tobytes()); n+=1
        o.stdin.close(); print('part',a,b,'frames',n,'done',o.wait())
