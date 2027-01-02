"""contact sheets from the working copy.  python sheet.py out.jpg cols width first last step   (frame numbers of the recording; the number is written on each picture)"""
import sys,cv2,numpy as np,subprocess
P='projects/edit04/base/'; N=1130
def rd(a,b,step,w=1920,h=1080):
    """frames a..b (every step) of the recording as BGR, read from the four parts"""
    for k in range(a//N,(b-1)//N+1):
        lo=max(a,k*N); lo=a+((lo-a+step-1)//step)*step; hi=min(b,(k+1)*N)
        if lo>=hi: continue
        vf=f"select='not(mod(n-{0},{step}))',scale={w}:{h}:flags=area" if step>1 else f'scale={w}:{h}:flags=area'
        q=subprocess.Popen(['ffmpeg','-v','fatal','-ss','%.6f'%max(0,(lo-k*N-.5)/60),'-i',P+f'b{k}.mkv','-frames:v',str((hi-lo+step-1)//step),'-vf',vf,'-fps_mode','passthrough','-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE,bufsize=1<<24)
        i=lo
        while len(x:=q.stdout.read(w*h*3))==w*h*3: yield i,np.frombuffer(x,np.uint8).reshape(h,w,3); i+=step
        q.wait()
if __name__=='__main__':
    o,c,w,a,b,s=sys.argv[1],*map(int,sys.argv[2:7]); O=[]
    for i,g in rd(a,b,s,w,w*9//16): g=g.copy(); cv2.putText(g,'%d  %.2f'%(i,i/60),(6,18),0,.5,(0,255,255),2); O.append(g)
    while len(O)%c: O.append(O[0]*0)
    cv2.imwrite(o,np.vstack([np.hstack(O[i:i+c]) for i in range(0,len(O),c)]),[1,86]); print(o,len(O))
