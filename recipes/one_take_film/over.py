"""over.py video out.jpg cols w a:b:s ...   sheet of a finished video, frame numbers on it"""
import sys,cv2,numpy as np,subprocess
v,o,c,w=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); K=[]
for a in sys.argv[5:]: K+=list(range(*map(int,a.split(':')))) if ':' in a else [int(a)]
K=sorted(K); h=w*9//16; sel=set(K); O={}; a,b=K[0],K[-1]
p=subprocess.Popen(['ffmpeg','-v','error','-ss','%.4f'%max(0,a/60-.004),'-i',v,'-frames:v',str(b-a+1),'-vf',f'scale={w}:{h}:flags=area','-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE)
for i in range(a,b+1):
    q=p.stdout.read(w*h*3)
    if len(q)<w*h*3: break
    if i in sel: f=np.frombuffer(q,np.uint8).reshape(h,w,3).copy(); cv2.putText(f,str(i),(6,h-8),0,w/900,(0,0,0),4); cv2.putText(f,str(i),(6,h-8),0,w/900,(0,255,255),2); O[i]=f
L=[O[i] for i in K if i in O]
while len(L)%c: L.append(np.zeros((h,w,3),np.uint8))
cv2.imwrite(o,np.vstack([np.hstack(L[i:i+c]) for i in range(0,len(L),c)]),[1,86])
