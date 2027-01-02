"""banner.clean carried on to the frames 154-167 (chain of alignments from 168 down)"""
import sys,cv2,numpy as np,json; sys.path[:0]=['projects/bad05','.']
import banner as B; from sheet import rd
O=json.load(open(B.J)); s=cv2.GaussianBlur(cv2.cvtColor(B.src().astype(np.uint8),cv2.COLOR_BGR2GRAY),(0,0),1.5).astype(np.float32); X0,Y0,X1,Y1=470,128,1560,345; F={i:f.copy() for i,f in rd(154,169,1,1920,1080)}; M=np.float32(O['168']['M']); D=np.float32(O['168']['M'])-np.float32(O['170']['M'])
for k in range(167,153,-1):
    g=cv2.GaussianBlur(cv2.cvtColor(F[k],cv2.COLOR_BGR2GRAY),(0,0),1.5).astype(np.float32); m=np.zeros((1080,1920),np.uint8); m[Y0-20:Y1+20,X0-120:X1+120]=255; BX=B.BX
    for x0,y0,x1,y1 in ((BX[0]-6,0,BX[2]+6,BX[3]+4),(560,262,680,368),(1150,300,1262,436)): m[y0:y1,x0:x1]=0
    M0=M+D/2; best=None
    for q in (M0,M):
        try: r,A=cv2.findTransformECC(s[Y0:Y1,X0:X1],g,q.astype(np.float32).copy(),cv2.MOTION_AFFINE,(3,120,1e-6),m,1)
        except cv2.error: continue
        if best is None or r>best[0]: best=(r,A)
    r,A=best; D=(A-M)*2; M=A; O[str(k)]=dict(M=M.tolist(),o=[X0,Y0],r=float(r)); print(k,round(float(r),3),(M[:,2]-[X0,Y0]).round(1))
json.dump(O,open(B.J,'w'))
v=[]
for k in (154,158,163,167): a=F[k][30:360,500:1420]; b=B.clean(k,F[k])[30:360,500:1420].astype(np.uint8); v.append(np.hstack([a,b]))
cv2.imwrite('projects/bad05/tmp/ban3.jpg',np.vstack(v),[1,90])
