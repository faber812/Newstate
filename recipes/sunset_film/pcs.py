# sheet of finished pieces: pcs.py out.jpg cols width F F F ...   (reads each piece once)
import sys,subprocess,cv2,numpy as np
o,c,w=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); Fs=list(map(int,sys.argv[4:])); h=w*9//16; G={}
for a in sorted({F//40*40 for F in Fs}):
    L=sorted(F-a for F in Fs if F//40*40==a); e='+'.join(f'eq(n\\,{i})' for i in sorted(set(L))); r=subprocess.run(['ffmpeg','-v','error','-i',f'projects/ny27/at/pc/{a:05d}.mkv','-vf',f"select='{e}',scale={w}:{h}:flags=area",'-vsync','0','-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True); x=np.frombuffer(r.stdout,np.uint8).reshape(-1,h,w,3)
    for i,g in zip(sorted(set(L)),x): G[a+i]=g.copy()
O=[]
for F in Fs: g=G[F]; cv2.putText(g,str(F),(6,20),0,.6,(0,255,255),2); O.append(g)
while len(O)%c: O.append(O[0]*0)
cv2.imwrite(o,np.vstack([np.hstack(O[i:i+c]) for i in range(0,len(O),c)]),[1,88])
