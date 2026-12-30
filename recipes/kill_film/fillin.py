"""Every second frame of a rendered flight is made from its neighbours (RIFE). python fillin.py dive a b | bul a b"""
import sys,os,subprocess,numpy as np,cv2,OpenEXR; from concurrent.futures import ThreadPoolExecutor
D=dict(dive='projects/film02/tmp/dive/w',bul='projects/film02/tmp/bul/r',dune='projects/film02/tmp/dune/r',dune3='projects/film02/tmp/dune3/r'); T=f"{os.environ['STUDIO_HOME']}/rife"
def rd(p): return OpenEXR.File(p).channels()['ViewLayer.Combined'].pixels[...,:3].astype(np.float32)
KN=4.                                                            # the pictures go through 8 bits as a curve that keeps the lights
enc=lambda a:(np.clip(a,0,KN)/KN)**(1/2.6)*255; dec=lambda a:(a.astype(np.float32)/255)**2.6*KN
def one(a):
    d,k=a; p=lambda j:f'{d}/{j:04d}.exr'
    if os.path.exists(p(k)) or not (os.path.exists(p(k-1)) and os.path.exists(p(k+1))): return 0
    t=[f'{d}/.{k}{c}.png' for c in 'abm']; [cv2.imwrite(q,(enc(rd(p(j)))+.5).astype(np.uint8)[...,::-1],[16,1]) for q,j in zip(t,(k-1,k+1))]
    subprocess.run([T+'/rife-ncnn-vulkan','-0',t[0],'-1',t[1],'-o',t[2],'-s','0.5','-m',T+'/rife-v4.6','-g','-1','-j','1:1:1'],check=True,capture_output=True); m=dec(cv2.imread(t[2])[...,::-1]); np.save(f'{d}/{k:04d}.npy',m.astype(np.float16)); [os.remove(q) for q in t]; return 1
if __name__=='__main__':
    n,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
    with ThreadPoolExecutor(int(os.environ.get('JOBS',2))) as p: print('made',sum(p.map(one,[(D[n],k) for k in range(a,b) if not os.path.exists(f'{D[n]}/{k:04d}.npy')])))
