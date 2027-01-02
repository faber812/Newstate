"""The whole film from its pieces.  Made frames lie in pc/f/<film frame>.png and go before everything else; without them the recording runs.
python film.py frames out_dir i i a:b:step   |   python film.py part k n [w]   (-> tmp/film_k.mkv)   |   python film.py sheet out.jpg cols width i a:b:step"""
import sys,os,subprocess,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from edl import *
import piece
from zone import dz
P='projects/edit04/'; FB=dict(walls=(837,1400),time=(1900,686),end=(2577,4512))
def rec(k):
    """a recorded frame; the zone keeps its lightning but gives the light back"""
    q=piece.R(k); return dz(q.copy(),.45 if k>=4098 else .6) if 450<=k<819 or k>=3375 else q
def own(i): return P+f'pc/f/{i:05d}.png'
def pic(i,bare=False):
    if not bare and os.path.exists(own(i)): return cv2.imread(own(i))
    n,a,b,o=seg(i)
    if n=='piece': return piece.pic(i)
    if isinstance(o,str): a0,s0=FB[n]; return rec(min(s0+i-a0,4512))
    return rec(min(i+o,4512))
def rng(A):
    for q in A: yield from (range(*map(int,q.split(':'))) if ':' in q else [int(q)])
if __name__=='__main__':
    m=sys.argv[1]
    if m=='frames':
        os.makedirs(sys.argv[2],exist_ok=True)
        for i in rng(sys.argv[3:]): cv2.imwrite(f'{sys.argv[2]}/{i:05d}.png',pic(i),[1,1])
    elif m=='sheet':
        o,c,w=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); L=[]
        for i in rng(sys.argv[5:]): q=cv2.resize(pic(i),(w,w*9//16),interpolation=cv2.INTER_AREA); cv2.putText(q,str(i),(6,w*9//16-8),0,w/1100,(0,0,255),2); L.append(q)
        while len(L)%c: L.append(L[0]*0)
        cv2.imwrite(o,np.vstack([np.hstack(L[j:j+c]) for j in range(0,len(L),c)]),[1,88])
    else:
        k,n=int(sys.argv[2]),int(sys.argv[3]); a,b=N*k//n,N*(k+1)//n; w=int(sys.argv[4]) if len(sys.argv)>4 else 1920; h=w*9//16
        o=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r','60','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-preset','veryfast','-crf','8' if w==1920 else '20','-threads','1','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709',P+f'tmp/film_{k}.mkv'],stdin=subprocess.PIPE)
        for i in range(a,b): q=pic(i); o.stdin.write((q if w==1920 else cv2.resize(q,(w,h),interpolation=cv2.INTER_AREA)).tobytes())
        o.stdin.close(); print('part',k,a,b,'done',o.wait())
