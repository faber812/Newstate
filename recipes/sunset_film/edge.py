"""right edge of the wall in scene E, frame by frame: guessed from a few frames, then snapped to the strongest upright line -> t/edge.npy (x at y 0, x at y 800)"""
import sys; sys.path[:0]=['projects/ny27/at']; from base import *
KE={1712:(1500,1390),1720:(1468,1360),1740:(1580,1500),1760:(1368,1330),1780:(1176,1158),1800:(1192,1176),1820:(976,972),1828:(976,972),1896:(810,806),1910:(1120,1112),1930:(1152,1146),1950:(860,856),1962:(560,556),1970:(384,380),1990:(290,280),2010:(200,190),2034:(60,50)}
ks=sorted(KE); O={}
TR=np.load('projects/ny27/at/t/trk.npy'); C=np.concatenate([[0],np.cumsum(TR[:,1])])
for a,b in zip(ks[:-1],ks[1:]):
    for k in range(a,b+1):
        u=(k-a)/max(b-a,1); m=C[k]-C[a]; e=(KE[b][0]-KE[a][0])-(C[b]-C[a]); x0=KE[a][0]+m+e*u; O[k]=(x0,(KE[a][1]-KE[a][0])*(1-u)+(KE[b][1]-KE[b][0])*u)
P=np.zeros((4162,2),np.float32); P[:,0]=-999; I=[]
for i,f in enumerate(rd(1712,2036)):
    k=1712+i
    if not k in O: continue
    x0,sl=O[k]; P[k]=(x0,x0+sl)
    if 1830<=k<1894 or k>1960: continue
    g=cv2.GaussianBlur(cv2.cvtColor(f,cv2.COLOR_RGB2GRAY).astype(np.float32),(0,0),1.5); best=(0,0,0)
    for s in np.linspace(sl-40,sl+40,9):
        M=np.float32([[1,s/800,0],[0,1,0]]); w=cv2.warpAffine(g[100:640],np.float32([[1,s/800,s/800*100],[0,1,0]]),(W,540),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP); d=np.abs(np.roll(w,-3,1)-np.roll(w,3,1)); d=np.minimum(d,40).mean(0); a,b=int(max(x0-110,5)),int(min(x0+110,W-5))
        if b<=a: continue
        j=a+int(d[a:b].argmax()); v=d[j]-abs(j-x0)*.03
        if v>best[0]: best=(v,j,s)
    if best[0]>5: P[k]=(best[1],best[1]+best[2])
    if k%14==0: h=f[::3,::3,::-1].copy(); x=P[k]/3; cv2.line(h,(int(x[0]),0),(int(x[1]),267),(0,0,255),1); cv2.putText(h,str(k),(5,20),0,.6,(0,255,255),2); I.append(h)
X=P[1712:1830,0]; print(np.abs(np.diff(X)).max()); np.save('projects/ny27/at/t/edge.npy',P)
while len(I)%5: I.append(I[0]*0)
cv2.imwrite('projects/ny27/at/t/edge.jpg',np.vstack([np.hstack(I[i:i+5]) for i in range(0,len(I),5)]),[1,85])
