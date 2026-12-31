"""Outline of the enemy of kill 1 on every source frame -> tmp/guard/NNNNN.png (half size). python guard1.py a b step [sheet.jpg]"""
import sys; sys.path[:0]=['projects/ny27','.','projects/film02']; from kills import *; from sam import embed,decode
B={378:(525,462,747,998),380:(591,480,788,1005),382:(621,405,809,957),384:(632,330,827,900),386:(623,427,818,1043),388:(663,555,888,1043),390:(860,640,960,1000),392:(955,653,1043,983),394:(965,645,1136,975),396:(922,615,1162,953),398:(920,600,1168,968),400:(930,615,1223,990),403:(986,660,1354,1020),406:(1057,675,1469,1043),409:(1123,713,1573,1078),412:(1178,780,1660,1078),416:(1301,908,1720,1078),420:(1400,1000,1780,1078)}
K=Kill('k1'); O=[]; ks=sorted(B)
for k in range(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])):
    x0,y0,x1,y1=[float(np.interp(k,ks,[B[q][j] for q in ks])) for j in range(4)]; cx,cy=(x0+x1)/2,(y0+y1)/2; n=int(max(x1-x0,y1-y0)*1.35)//2*2; X=int(np.clip(cx-n/2,0,W-n)); Y=int(np.clip(cy-n/2,0,H-n)); f=K.png(k)[Y:Y+n,X:X+n]; e=embed(np.ascontiguousarray(f),2)
    P1={378:(620,640),380:(675,640),382:(700,580),384:(720,520),386:(700,640),388:(740,760),390:(950,800),392:(983,825),394:(1008,830),396:(997,815),398:(1010,765),400:(1020,780),403:(1076,840),406:(1146,840),409:(1205,860),412:(1305,900),416:(1440,980),420:(1560,1050)}
    P2={378:(610,800),380:(660,800),382:(690,760),384:(690,760),386:(680,820),388:(710,860),390:(950,850),392:(983,850),394:(1000,860),396:(985,850),398:(980,915),400:(1015,930),403:(1090,960),406:(1146,965),409:(1235,1010),412:(1290,1030),416:(1400,1040),420:(1500,1070)}
    NG={378:(1000,900),384:(1000,900),385:(940,850),391:(940,850),392:(905,900),398:(905,900),400:(905,850),403:(920,850),406:(930,860),409:(930,900),420:(930,900)}
    at=lambda t:tuple(float(np.interp(k,sorted(t),[t[q][j] for q in sorted(t)]))-(X,Y)[j] for j in (0,1)); p1,p2,ng=at(P1),at(P2),at(NG); bx=lambda e:[(x0-X-e,y0-Y-e,2),(x1-X+e,min(y1-Y+e,n-2),3)]; neg=[(*ng,0)] if 0<ng[0]<n and 0<ng[1]<n else []
    V=np.zeros((n,n),np.float32); q=0.; yy,xx=np.mgrid[0:n,0:n]; ins=(xx>x0-X-14)&(xx<x1-X+14)&(yy>y0-Y-14)&(yy<y1-Y+14); s=[]
    for pts in (bx(4),bx(10)+[(*p1,1)],bx(6)+[(*p1,1),(*p2,1)],bx(6)+[(*p1,1),(*p2,1)]+neg,bx(14)+[(*p2,1)]+neg,[(*p1,1),(*p2,1)]+neg):
        m,sc=decode(e,None,pts,(n,n))
        for j in range(len(sc)):
            L=cv2.resize(m[j],(n,n)); g=L>0; A=float(g.sum())
            if A<900: continue
            r=float((g&ins).sum())/A; fill=A/max(float(ins.sum()),1); w=float(sc[j])**4*max(r-.75,0)*4*(fill>.12)*(fill<.62); V+=w*(1/(1+np.exp(-np.clip(L*1.5,-20,20)))); q+=w; s.append(round(w,2))
    M=((V/max(q,1e-6)>.5)&ins).astype(np.uint8); s=np.array(s)
    M=cv2.dilate(M,np.ones((3,3))); G=np.zeros((H,W),np.float32); G[Y:Y+n,X:X+n]=M; G[812:1002,735:890]=0; cv2.imwrite(f'{T}guard/{k:05d}.png',(cv2.resize(G,(960,540),interpolation=cv2.INTER_AREA)*255).astype(np.uint8)); print(k,'%.2f'%q,int(M.sum()),flush=True)
    if len(sys.argv)>4: v=f[...,::-1].copy(); v[M>0]=(v[M>0]*.45+np.array([255,0,255])*.55).astype(np.uint8); v=cv2.resize(np.hstack([f[...,::-1],v]),(840,420)); cv2.putText(v,str(k),(8,24),0,.8,(0,255,255),2); O.append(v)
if O:
    while len(O)%2: O.append(O[0]*0)
    cv2.imwrite(sys.argv[4],np.vstack([np.hstack(O[i:i+2]) for i in range(0,len(O),2)]),[1,86])
