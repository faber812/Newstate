"""Step between neighbouring frames and sharpness of the whole recording.  python motion.py part parts -> tmp/mo_<part>.npz"""
import sys,subprocess,numpy as np,cv2
k,n=int(sys.argv[1]),int(sys.argv[2]); T=5455; a=T*k//n; b=T*(k+1)//n; w,h=480,222
q=subprocess.Popen(['ffmpeg','-v','error','-ss','%.6f'%max(0,(a-.5)/60),'-i','projects/bad05/src.mp4','-frames:v',str(b-a+(k<n-1)),'-vf',f'scale={w}:{h}:flags=area','-f','rawvideo','-pix_fmt','gray','-'],stdout=subprocess.PIPE,bufsize=1<<24); L=None; D=[];B=[];M=[]
while len(x:=q.stdout.read(w*h))==w*h:
    g=np.frombuffer(x,np.uint8).reshape(h,w); B.append(cv2.Laplacian(g[40:190,90:400],cv2.CV_32F).var()); M.append(g.mean())
    if L is not None: D.append(np.abs(g.astype(np.int16)-L).mean())
    L=g.astype(np.int16)
np.savez(f'projects/bad05/tmp/mo_{k}.npz',a=a,D=np.array(D),B=np.array(B),M=np.array(M))
