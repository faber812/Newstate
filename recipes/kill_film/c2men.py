"""outline of the man who is thrown out of the jeep (kill 2)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/film02','.']
from studio.video import frames
SRC='projects/drop01/src.mp4'; S='projects/film02/lab/t/'
P={517:(692,366),518:(675,390),519:(669,414),520:(666,434),522:(660,452),524:(665,421),527:(667,397),530:(670,379),533:(677,372),536:(692,372),539:(755,399),540:(766,449),541:(769,449),542:(771,449)}
K=sorted(P); at=lambda k:tuple(float(np.interp(k,K,[P[q][i] for q in K])) for i in (0,1))
def line(im,x,y):
    """the black bar of the scope near him: middle line y=a*x+b and half its thickness"""
    d=(im.max(-1)<48); X=[];Y=[];T=[]
    for u in list(range(int(x)-170,int(x)-34,3))+list(range(int(x)+40,int(x)+210,3)):
        if not 0<=u<im.shape[1]: continue
        c=d[max(int(y)-190,0):int(y)+190,u]; q=np.flatnonzero(np.diff(np.concatenate([[0],c.astype(np.int8),[0]])))
        for i in range(0,len(q),2):
            t=q[i+1]-q[i]
            if 6<=t<=15: X.append(u); Y.append(max(int(y)-190,0)+(q[i]+q[i+1]-1)/2); T.append(t)
    X,Y,T=[np.array(v,float) for v in (X,Y,T)]; best=(0,)
    if len(X)<12: return None
    r=np.random.default_rng(1)
    for _ in range(400):
        i,j=r.integers(0,len(X),2)
        if abs(X[i]-X[j])<50: continue
        a=(Y[i]-Y[j])/(X[i]-X[j])
        if not .25<a<.55: continue
        b=Y[i]-a*X[i]; n=(np.abs(Y-a*X-b)<1.6).sum()
        if n>best[0]: best=(n,a,b)
    if best[0]<14: return None
    k=np.abs(Y-best[1]*X-best[2])<2.; a,b=np.polyfit(X[k],Y[k],1); return a,b,float(np.median(T[k]))/2
def cut(im,x,y,w=66,h=108,z=4):
    R=80; ln=line(im,x,y); L0=np.zeros(im.shape[:2],np.uint8); yy,xx=np.mgrid[0:im.shape[0],0:im.shape[1]]
    if ln: L0=(np.abs(yy-ln[0]*xx-ln[1])<ln[2]+2.2).astype(np.uint8)
    x,y=int(round(x)),int(round(y)); sl=(slice(max(y-R,0),y+R),slice(x-R,x+R)); c0=im[sl]; l0=L0[sl]; top=2*R-c0.shape[0]; c0=cv2.copyMakeBorder(c0,top,0,0,0,cv2.BORDER_REPLICATE); l0=cv2.copyMakeBorder(l0,top,0,0,0,cv2.BORDER_REPLICATE); cl=cv2.inpaint(c0,l0,5,cv2.INPAINT_TELEA) if l0.any() else c0
    c=cv2.resize(cl,None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC); H=c.shape[0]; Y_,X_=np.mgrid[0:H,0:H]; dx,dy=(X_/z-R)/(w/2),(Y_/z-R)/(h/2)
    b=cv2.GaussianBlur(cv2.medianBlur(cl,51),(0,0),6).astype(np.float32); df=np.abs(cv2.GaussianBlur(cl,(0,0),.7).astype(np.float32)-b).max(-1); df=cv2.resize(df,(H,H),interpolation=cv2.INTER_CUBIC); green=(c[...,1].astype(int)-np.maximum(c[...,0],c[...,2])>24)
    m=np.full((H,H),cv2.GC_BGD,np.uint8); inn=(np.maximum(np.abs(dx),np.abs(dy))<1)&~green; m[inn]=cv2.GC_PR_BGD; m[inn&(df>30)]=cv2.GC_PR_FGD; m[inn&(df>90)]=cv2.GC_FGD; bb,ff=np.zeros((1,65)),np.zeros((1,65)); cv2.grabCut(c[...,::-1].copy(),m,None,bb,ff,4,cv2.GC_INIT_WITH_MASK); a=((m==1)|(m==3)|(inn&(df>44))).astype(np.uint8); a=cv2.morphologyEx(a,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8)); a=cv2.morphologyEx(a,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); Lz=cv2.resize(l0,(H,H),interpolation=cv2.INTER_NEAREST)
    j=cv2.dilate(a,np.ones((25,25),np.uint8)); n,l,st,ce=cv2.connectedComponentsWithStats(j)
    if n>1: d=[(st[i,4]*np.exp(-((ce[i][0]/z-R)**2+(ce[i][1]/z-R)**2)/1600.),i) for i in range(1,n)]; a=a*(l==max(d)[1]).astype(np.uint8)
    return a,Lz,cv2.resize(c0,None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC)
if __name__=='__main__':
    O=[]
    for i,f in enumerate(frames(SRC,1920,1080,517/60-.004,26,fps=60)):
        k=517+i; x,y=at(k); a,L,c=cut(f,x,y); v=c[...,::-1].copy(); cs,_=cv2.findContours(a*(1-L),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(v,cs,-1,(0,0,255),2); v=v[80:560,120:520]; v=cv2.resize(v,(200,240)); cv2.putText(v,str(k),(4,18),0,.5,(0,255,255),1); O.append(v)
    O+=[O[0]*0]*((-len(O))%9); cv2.imwrite(S+'men.jpg',np.vstack([np.hstack(O[i:i+9]) for i in range(0,len(O),9)]),[1,90])
