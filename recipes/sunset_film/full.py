"""full-size frames out of rendered pieces: python full.py out.jpg cols scale F F F"""
import sys,subprocess,numpy as np,cv2,os,glob
O=[]; c=int(sys.argv[2]); s=float(sys.argv[3])
P=sorted(int(os.path.basename(p)[:5]) for p in glob.glob('projects/ny27/at/pc/?????.mkv'))
for a in map(int,sys.argv[4:]):
    p=max([q for q in P if q<=a],default=None); r=subprocess.run(['ffmpeg','-v','error','-i',f'projects/ny27/at/pc/{p:05d}.mkv','-vf',f"select=eq(n\\,{a-p})",'-frames:v','1','-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True,stdin=subprocess.DEVNULL).stdout
    if len(r)<1920*1080*3: print('no',a); continue
    g=np.frombuffer(r,np.uint8).reshape(1080,1920,3); g=cv2.resize(g,None,fx=s,fy=s,interpolation=cv2.INTER_AREA) if s!=1 else g.copy(); cv2.putText(g,str(a),(6,24),0,.8,(0,255,255),2); O.append(g)
while len(O)%c: O.append(O[0]*0)
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(O[i:i+c]) for i in range(0,len(O),c)]),[1,92])
