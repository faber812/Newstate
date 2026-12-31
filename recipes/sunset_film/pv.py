"""look at rendered pieces: python pv.py out cols width piece:step[:from[:to]] ..."""
import sys,subprocess,numpy as np,cv2
O=[]; c,w=int(sys.argv[2]),int(sys.argv[3]); h=int(w*9/16/2)*2
for a in sys.argv[4:]:
    v=a.split(':'); p=int(v[0]); st=int(v[1]); lo=int(v[2]) if len(v)>2 else 0; hi=int(v[3]) if len(v)>3 else 40
    r=subprocess.run(['ffmpeg','-v','error','-i',f'projects/ny27/at/pc/{p:05d}.mkv','-vf',f'scale={w}:{h}:flags=area','-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True).stdout; f=np.frombuffer(r,np.uint8).reshape(-1,h,w,3)
    for i in range(lo,min(hi,len(f)),st): g=f[i].copy(); cv2.putText(g,str(p+i),(6,20),0,.6,(0,255,255),2); O.append(g)
while len(O)%c: O.append(O[0]*0)
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(O[i:i+c]) for i in range(0,len(O),c)]),[1,88])
