"""Every kill out of the finished file: 0.3 s before to 0.8 s after.  python killsheet.py film.mp4 out.jpg first last"""
import sys,subprocess,cv2,numpy as np
K=[2.13,5.08,9.51,13.20,18.37,21.33,28.71,31.66,40.52][int(sys.argv[3]):int(sys.argv[4])]; R=[]
for t in K:
    k=round(t*60); a=k-18; b=subprocess.run(['ffmpeg','-v','error','-ss',f'{a/60-.004:.4f}','-i',sys.argv[1],'-frames:v','67','-vf','scale=640:360:flags=area','-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True).stdout; F=np.frombuffer(b,np.uint8).reshape(-1,360,640,3); L=[]
    for d in (-12,0,8,46): q=F[18+d].copy(); cv2.putText(q,f'{k+d}',(8,350),0,.7,(0,255,255),2); L.append(q)
    R.append(np.hstack(L))
cv2.imwrite(sys.argv[2],np.vstack(R),[1,88])
