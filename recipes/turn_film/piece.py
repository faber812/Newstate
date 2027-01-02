"""The first finished piece: fifth kill -> the world turns over -> sixth kill.  Film frame i = t-177.
python piece.py frames out_dir i i i...   |   python piece.py part k n   (-> tmp/piece_k.mkv)"""
import sys,os,subprocess,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
P='projects/edit04/'; N=438; ss=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1)); png=lambda p: cv2.imread(p)
def src(i):
    """recorded frame under film frame i, None where the picture is made"""
    t=i+177; return t+1606 if t<320 else t+2242 if t>588 else None
class Rec:
    def __init__(s): s.g=None; s.n=-1; s.f=None; s.hold={}
    def __call__(s,k):
        if k in s.hold: return s.hold[k]
        if s.g is None or k<s.n or k>s.n+40: s.g=rd(k,min(k+400,4514),1,1920,1080); s.n=k-1
        while s.n<k: s.n,s.f=next(s.g)
        return s.f
    def keep(s,k): s.hold[k]=next(rd(k,k+1,1,1920,1080))[1].copy(); return s.hold[k]
R=Rec()
class Over:
    """the interface of the roof lying still on the screen while the world turns under it"""
    def __init__(s):
        from layer import Lay
        s.L=Lay('A'); s.z=np.load(P+'cl/capoff.npz'); s.fl=np.load(P+'cl/capflash.npz')['v']; f=R.keep(1936); A,Q=s.L.parts(f,s.clean(1936),[(455,494,150,545)]); m=np.zeros((1080,1920),np.float32); m[452:497,150:545]=1; s.feed=(A*m)[...,None],Q*m[...,None]
    def clean(s,k):
        for a in 'sxw':
            if os.path.exists(P+f'cl/A/{a}_{k:05d}.png'): return png(P+f'cl/A/{a}_{k:05d}.png')
    def caption(s,W,c,t):
        Y0,Y1,X0,X1=636,770,690,1230; z=s.z; T,B=int(z['T']),int(z['B']); ys=np.arange(Y0,Y1); r=np.clip(np.minimum((ys-T+1.5)/3,(B+.5-ys)/3),0,1)[:,None,None].astype(np.float32); G=1-(1-z['g'][None])*r; M=np.zeros((Y1-Y0,X1-X0,3),np.float32); M[T+2-Y0:B-2-Y0]=z['m3']; w=W[Y0:Y1,X0:X1]; o=w*G+z['o'][None]*r; k=int(round(t))+1606
        if k<1940:          # the flash of the plate as it was recorded
            q=s.fl[max(k-1926,0),1:]; e=np.clip((1-z['g'].mean(-1))*3,0,1)[None,:,None]*r; o=o*(1-e)+(o*q[[0,2,4]]+q[[1,3,5]])*e
            if q[6]<.99: h=np.zeros((1080,1920),np.float32); h[T-11:B+12,708:1210]=1; h[T+1:B,720:1198]=0; h=cv2.GaussianBlur(h,(0,0),2)[...,None]; W*=1-(1-q[6])*h; o=o
        o=o*(1-M)+M*z['C']; W[Y0:Y1,X0:X1]=w*(1-c)+o*c
    def __call__(s,W,t):
        W=W.astype(np.float32); c=float(1-ss(347,357,t))
        if c>0: s.caption(W,c,t); a,f=s.feed; W=W*(1-c*a)+c*f
        return np.clip(W,0,255).astype(np.uint8)
_o=[]
def pic(i):
    t=i+177; k=src(i)
    if k is not None: return R(k)
    if t<=434:
        w=png(P+f'pc/turn/{t:05d}.png')
        if t<358:
            if not _o: _o.append(Over())
            return _o[0](w,t)
        if t>=404: q=float(ss(403,415,t)); return w if q<=0 else cv2.addWeighted(w,1-q,png(P+f'pc/live/{t+2242:05d}.png'),q,0) if q<1 else png(P+f'pc/live/{t+2242:05d}.png')
        return w
    return png(P+(f'pc/live/{t+2242:05d}.png' if t<482 else f'pc/k6/{t+2242:05d}.png'))
if __name__=='__main__':
    if sys.argv[1]=='frames':
        os.makedirs(sys.argv[2],exist_ok=True)
        for i in map(int,sys.argv[3:]): cv2.imwrite(f'{sys.argv[2]}/{i:04d}.png',pic(i),[cv2.IMWRITE_PNG_COMPRESSION,1])
    else:
        k,n=int(sys.argv[2]),int(sys.argv[3]); a,b=N*k//n,N*(k+1)//n; o=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','60','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-preset','veryfast','-crf','8','-threads','2','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709',P+f'tmp/piece_{k}.mkv'],stdin=subprocess.PIPE)
        for i in range(a,b): o.stdin.write(pic(i).tobytes())
        o.stdin.close(); print('part',k,a,b,'done',o.wait())
