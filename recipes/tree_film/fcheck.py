"""finished film: repeats, single frames that stick out from their neighbours, jumps of brightness.  python fcheck.py film.mp4 sheet.jpg [F0 F1]"""
import sys,subprocess,cv2,numpy as np; sys.path[:0]=['projects/ny27','.']; from tl import *
f,sheet=sys.argv[1:3]; a,b=(int(sys.argv[3]),int(sys.argv[4])) if len(sys.argv)>4 else (0,END); w,h=480,270
p=subprocess.Popen(['ffmpeg','-v','error','-ss',f'{max(a/60-.004,0):.4f}','-i',f,'-frames:v',str(b-a),'-vf',f'scale={w}:{h}:flags=area','-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE); X=[]
while True:
    d=p.stdout.read(w*h*3)
    if len(d)<w*h*3: break
    X.append(np.frombuffer(d,np.uint8).reshape(h,w,3))
X=np.stack(X); n=len(X); print('frames',n); Y=np.stack([cv2.GaussianBlur(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY),(0,0),1.2) for x in X]).astype(np.float32)
D1=np.array([0]+[np.abs(Y[i]-Y[i-1]).mean() for i in range(1,n)]); D2=np.array([0,0]+[np.abs(Y[i]-Y[i-2]).mean() for i in range(2,n)])
print('repeats',[a+i for i in range(1,n) if D1[i]<.06])
S=[]                                                     # a block that differs from both neighbours although these two agree
for i in range(1,n-1):
    u=np.minimum(np.abs(Y[i]-Y[i-1]),np.abs(Y[i]-Y[i+1]))-1.15*np.abs(Y[i+1]-Y[i-1]); u=cv2.blur(np.maximum(u,0),(33,33)); S.append((float(u.max()),a+i,np.unravel_index(u.argmax(),u.shape)))
s=np.array([x[0] for x in S]); med=np.array([np.median(s[max(0,i-12):i+13]) for i in range(len(s))]); O=[S[i] for i in range(len(s)) if s[i]>max(4*med[i],5.)]; print('single frames that stick out',[(F,round(v,1)) for v,F,_ in O])
m=Y.mean((1,2)); print('brightness jumps',[(a+i,round(float(m[i-1])),round(float(m[i]))) for i in range(1,n) if abs(m[i]-m[i-1])>9]); G=[]
for v,F,(y,x) in sorted(O,key=lambda t:-t[0])[:12]:
    r=[X[F-a+j].copy() for j in (-1,0,1)]; [cv2.rectangle(q,(max(x-20,0),max(y-20,0)),(x+20,y+20),(0,255,255),1) for q in r]; cv2.putText(r[1],f'F{F} {v:.0f}',(6,20),0,.6,(0,255,255),2); G.append(np.hstack(r))
if G:
    while len(G)%2: G.append(G[0]*0)
    cv2.imwrite(sheet,np.vstack([np.hstack(G[i:i+2]) for i in range(0,len(G),2)]),[1,85])
