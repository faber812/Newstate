"""Outline of the enemy of kill 4 on every second source frame -> tmp/guard/NNNNN.png (half size). python guard.py a b step [sheet.jpg]"""
import sys,os; sys.path[:0]=['projects/ny27','.','projects/film02']; from kills import *; from sam import embed,decode
K=Kill('k4'); en=K.enemy(); O=[]
S0=[1541,1544,1549,1551.5,1555,1565,1580,1602]; DX=[-8,-8,15,30,60,95,150,230]; DY=[70,90,140,120,130,130,150,170]
for k in range(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])):
    p_=f'{T}guard/{k:05d}.png'; R,t=K.pose(float(k)); p,z=proj(np.array([en]),R,t,PL['k4']['z']); bx=p[0,0]+np.interp(k,S0,DX); by=p[0,1]+np.interp(k,S0,DY); x0=int(np.clip(bx-280,0,W-560)); y0=int(np.clip(by-280,0,H-560)); f=K.png(k)[y0:y0+560,x0:x0+560]; e=embed(np.ascontiguousarray(f),2); cx,cy=bx-x0,by-y0
    pts=[(cx-78,cy-105,2),(cx+82,min(cy+175,555),3),(cx,cy,1),(cx,min(cy+60,540),1)]; m,s=decode(e,None,pts,(560,560)); b=int(np.argmax(s)); M=(cv2.resize(m[b],(560,560))>0).astype(np.uint8); G=np.zeros((H,W),np.float32); M=cv2.dilate(M,np.ones((5,5))); G[y0:y0+560,x0:x0+560]=M; cv2.imwrite(p_,(cv2.resize(G,(960,540),interpolation=cv2.INTER_AREA)*255).astype(np.uint8)); print(k,s.round(2),int(M.sum()),flush=True)
    if len(sys.argv)>4: v=f[...,::-1].copy(); v[M>0]=(v[M>0]*.45+np.array([255,0,255])*.55).astype(np.uint8); cv2.putText(v,str(k),(8,24),0,.8,(0,255,255),2); O.append(np.hstack([f[...,::-1],v])[::1,::1])
if O: cv2.imwrite(sys.argv[4],np.vstack([np.hstack(O[i:i+2]) for i in range(0,len(O)//2*2,2)]),[1,86])
