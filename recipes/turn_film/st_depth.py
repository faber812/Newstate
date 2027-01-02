"""Distances of frame 686 in metres: the network's map tied to the solved points and the flat street.  -> cl/st_inv686.npy (1/m, 1080x1920), tmp/sd.jpg"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from place import Place,RY
W,H=1920,1080; ZS=-8.05; q=np.load('projects/edit04/cl/st_pose686.npz'); C,R,F=q['C'],q['R'],float(q['f'])
def ray(x,y): return np.stack([(np.asarray(x,float)-W/2)/F,(np.asarray(y,float)-H/2)/(F*RY),np.ones_like(np.asarray(x,float))],-1)@R          # world direction for depth 1
def px(X,C=C,R=R,F=F): p=(np.asarray(X)-C)@R.T; return np.stack([W/2+F*p[...,0]/p[...,2],H/2+F*RY*p[...,1]/p[...,2],p[...,2]],-1)
if __name__=='__main__':
    d=cv2.medianBlur(np.load('projects/edit04/cl/st_d686.npy'),5); yy,xx=np.mgrid[0:H,0:W]; D=ray(xx,yy); vg=np.where(D[...,2]<-1e-3,D[...,2]/(ZS-C[2]),0)          # inverse depth of the street
    P=Place('s2'); ids=np.unique(np.concatenate([P.vis[i] for i in range(len(P.k)) if 636<=P.k[i]<=730])); X=P.P[ids]; p=px(X); ok=(p[:,2]>1)&(p[:,0]>6)&(p[:,0]<W-6)&(p[:,1]>6)&(p[:,1]<H-6); X,p=X[ok],p[ok]; gun=(p[:,0]>780)&(p[:,0]<1190)&(p[:,1]>360); fire=(p[:,0]>1290)&(p[:,1]<410); ledge=p[:,2]<9; w0=~gun&~fire&~ledge; X,p=X[w0],p[w0]; x=d[p[:,1].astype(int),p[:,0].astype(int)]; y=1/p[:,2]; w=np.ones(len(x))
    for _ in range(40): A=np.stack([x,np.ones_like(x)],1); c=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0]; r=y-A@c; s=1.48*np.median(np.abs(r))+1e-6; w=1/(1+(r/(2*s))**2)
    print('points',len(x),'v = %.5f d + %.5f'%tuple(c),'spread %.5f'%s); v=c[0]*d+c[1]
    # street pixels are known exactly
    G=[[(1210,425),(1560,425),(1560,660),(1300,660)],[(300,760),(620,700),(620,800),(200,860)],[(620,520),(760,440),(830,480),(700,520)],[(1120,390),(1180,420),(1150,470),(1100,440)],[(640,215),(760,300),(900,360),(820,290)]]; M=np.zeros((H,W),np.uint8); [cv2.fillPoly(M,[np.int32(a)],1) for a in G]; M=M>0
    num=np.zeros((H//4,W//4),np.float32); den=num.copy(); e=(vg-v); num+=cv2.resize((e*M).astype(np.float32),(W//4,H//4),interpolation=cv2.INTER_AREA)*.15; den+=cv2.resize(M.astype(np.float32),(W//4,H//4),interpolation=cv2.INTER_AREA)*.15
    for (a,b,_),r_ in zip(p,y-v[p[:,1].astype(int),p[:,0].astype(int)]):
        if abs(r_)<.012: num[int(b)//4,int(a)//4]+=r_; den[int(b)//4,int(a)//4]+=1
    c1=cv2.GaussianBlur(num,(0,0),26); c2=cv2.GaussianBlur(den,(0,0),26); cor=cv2.resize(c1/(c2+2e-4),(W,H),interpolation=cv2.INTER_CUBIC); v2=np.maximum(v+cor,.004); np.save('projects/edit04/cl/st_inv686.npy',v2.astype(np.float32))
    r0=1/np.maximum(v[p[:,1].astype(int),p[:,0].astype(int)],.004)/p[:,2]; r1=1/v2[p[:,1].astype(int),p[:,0].astype(int)]/p[:,2]; print('distance ratio at the points before',np.percentile(r0,[10,50,90]).round(2),'after',np.percentile(r1,[10,50,90]).round(2)); print('street ratio',np.percentile((vg/v2)[M],[5,50,95]).round(2))
    Z=C[2]+D[...,2]/v2-ZS; o=cv2.applyColorMap((np.clip(Z/8,0,1)*255).astype(np.uint8),cv2.COLORMAP_TURBO); cc=cv2.applyColorMap((np.clip((X[:,2]-ZS)/8,0,1)*255).astype(np.uint8)[:,None],cv2.COLORMAP_TURBO)[:,0]
    for (a,b,_),t in zip(p,cc): cv2.circle(o,(int(a),int(b)),5,(255,255,255),-1); cv2.circle(o,(int(a),int(b)),4,tuple(int(u) for u in t),-1)
    cv2.imwrite('projects/edit04/tmp/sd.jpg',o,[1,88])
    for n,(a,b) in dict(enemy=(965,617),fire=(1565,396),fire_l=(1330,398),fire_r=(1800,362),gate=(1040,400),barr_r=(925,603),barr_l=(585,662),barr2_r=(430,690),barr2_l=(45,757)).items(): t=(ZS-C[2])/ray(a,b)[2]; print(n,(C+ray(a,b)*t-[0,0,ZS]).round(2),'depth %.1f'%t)
    print('camera',(C-[0,0,ZS]).round(2))
