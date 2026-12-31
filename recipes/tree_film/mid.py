"""In-between frames of the slowed moments (RIFE) from the clean frames: python mid.py jobs k2 k3 ... -> tmp/mid/k2_071450.png (source position x100)"""
import sys,os,subprocess,time; sys.path[:0]=['projects/ny27','.']; from tl import *; from studio import HOME; from concurrent.futures import ThreadPoolExecutor
O='projects/ny27/tmp/mid'; os.makedirs(O,exist_ok=True); tool=f'{HOME}/rife'; Q=[]
for arg in sys.argv[2:]:
    k,*r=arg.split(':'); a,b=EVE[k]; n=scene(a)
    for F in range(*[int(v) for v in r]) if r else range(a,b):
        s=round(src(n,F),2); i=int(np.floor(s+1e-6)); u=s-i; p=f'{O}/{k}_{int(round(s*100)):06d}.png'
        if u<.04 or u>.96 or abs(speed(n,F))>1.25 or os.path.exists(p) or any(q[0]==p for q in Q): continue
        Q.append((p,i,u))
T=time.time(); print(len(Q),'to make',flush=True); C=[0]
def one(q):
    p,i,u=q; t=p[:-4]+f'.{os.getpid()}.tmp.png'
    if os.path.exists(p): return
    c='projects/ny27/tmp/clean'; subprocess.run([f'{tool}/rife-ncnn-vulkan','-0',f'{c}/{i:05d}.png','-1',f'{c}/{i+1:05d}.png','-o',t,'-s',f'{u:.4f}','-m',f'{tool}/rife-v4.6','-g','-1','-j','1:1:1'],check=True,capture_output=True); os.rename(t,p); C[0]+=1
    if C[0]%20==0: print(C[0],os.path.basename(p),'%.2f s a frame'%((time.time()-T)/C[0]),flush=True)
with ThreadPoolExecutor(int(sys.argv[1])) as e: list(e.map(one,Q))
print('ALLMID','%.0fs'%(time.time()-T))
