"""kill 5: outline of the man in the scope -> tmp/guardm/NNNNN.png; every second frame by hand prompts, the rest carried"""
import sys; sys.path[:0]=['projects/ny27','.','projects/film02']; import own,cv2,numpy as np
T=own.T; N=[(1100,560),(780,700),(700,500)]
M={1875:((788,452,1005,768),[(852,560),(880,718),(845,610)]),1877:((792,462,1018,778),[(872,554),(867,603),(899,707)]),1879:((780,470,1005,768),[(865,549),(826,663),(886,636)]),1881:((862,440,1004,756),[(933,521),(922,608),(884,663)]),
 1883:((878,420,1006,742),[(940,507),(945,627)]),1885:((904,430,1046,746),[(976,518),(965,616),(1003,638)]),1887:((930,430,1060,742),[(984,518),(973,627),(1012,627)]),1889:((950,396,1070,742),[(999,507),(982,616),(1026,605)]),1891:((984,405,1104,728),[(1038,504),(1027,613),(1065,602)]),
 1892:((990,565,1112,900),[(1041,635),(1024,787),(1068,787)]),1893:((1016,570,1142,908),[(1082,646),(1055,798),(1093,798)])}
R={}
for k,(b,p) in M.items(): m,q=own.step(k,420,(b,p,N),None); R[k]=m; print(k,'%.2f'%q,int((m>.5).sum()),flush=True)
for k in range(1876,1891,2):
    a,b=own.carry(R[k-1],own.grey(k-1),own.grey(k)),own.carry(R[k+1],own.grey(k+1),own.grey(k)); R[k]=(a+b)/2
O=[]
for k in sorted(R):
    m=(np.clip(R[k],0,1)*255).astype(np.uint8); cv2.imwrite(f'{T}guardm/{k:05d}.png',m); f=cv2.resize(cv2.imread(f'{T}clean/{k:05d}.png'),(960,540),interpolation=cv2.INTER_AREA); f[m>127]=(f[m>127]*.5+np.array([255,0,255])*.5).astype(np.uint8); f=f[180:460,340:620]; cv2.putText(f,str(k),(4,20),0,.6,(0,255,255),2); O.append(f)
while len(O)%7: O.append(O[0]*0)
cv2.imwrite(T+'man5.jpg',np.vstack([np.hstack(O[i:i+7]) for i in range(0,len(O),7)]),[1,88])
