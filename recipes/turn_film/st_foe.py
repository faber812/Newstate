"""The enemy and the blood of frame 686 as separate pictures.  -> cl/st_foe.npz (body BGRA, blood BGRA, 4x the 4K crop 1680..2180 x 760..1290), tmp/sf.jpg"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/film02','projects/edit04','.']
from wallgeo import live4k
import sam
x0,y0,x1,y1=1700,900,2120,1300; f=live4k(686)[y0:y1,x0:x1]; h,w=f.shape[:2]; u=cv2.resize(f,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
P=lambda X,Y:((1680+X/2-x0)*3,(760+Y/2-y0)*3)          # points read from the 2x picture
pts=[(*P(480,790),1),(*P(500,900),1),(*P(465,930),1),(*P(530,960),1),(*P(470,700),1),(*P(250,700),0),(*P(700,900),0),(*P(320,900),0),(*P(620,800),0),(*P(420,560),0)]
E=sam.embed(u[...,::-1].copy(),1); M_,sc=sam.decode(E,None,pts,u.shape[:2]); print('scores',sc.round(2),[int((a>0).sum()) for a in M_]); b_=[i for i in np.argsort(-sc) if 20000<(M_[i]>0).sum()*(u.shape[1]/M_.shape[2])**2<200000]; m=cv2.resize(M_[b_[0] if b_ else int(np.argmax(sc))],(u.shape[1],u.shape[0]),interpolation=cv2.INTER_CUBIC)
m=(m>0).astype(np.uint8); n,l,s,_=cv2.connectedComponentsWithStats(m); m=(l==1+s[1:,4].argmax()).astype(np.uint8); print('body box',cv2.boundingRect(m),'size in 4K',[v/3 for v in cv2.boundingRect(m)])
o=u.copy(); c,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(o,c,-1,(0,255,0),1); np.save('projects/edit04/cl/st_foe_m.npy',m)
b=f.astype(np.float32); red=b[...,2]-b[...,1]; al=np.clip((red-28)/120,0,1); thin=cv2.morphologyEx(al,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13))); al2=np.minimum(al,cv2.GaussianBlur(thin,(0,0),2)*1.15)
cv2.imwrite('projects/edit04/tmp/sf.jpg',np.hstack([o[:,:,:],np.repeat(cv2.resize(al,None,fx=3,fy=3)[...,None]*255,3,2).astype(np.uint8),np.repeat(cv2.resize(al2,None,fx=3,fy=3)[...,None]*255,3,2).astype(np.uint8)])[::1,::1],[1,88])
# --- blood without the game's red cross, body without the blood behind it
k=1.4674; A=np.zeros((h,w),np.uint8)
for a,b in (((368,128),(446,222)),((584,134),(503,228)),((592,398),(503,288))): cv2.line(A,tuple(int(v*k/3) for v in a),tuple(int(v*k/3) for v in b),1,23)
cv2.circle(A,(int(497*k/3),int(283*k/3)),10,1,-1); al8=cv2.inpaint((al*255).astype(np.uint8),A,5,cv2.INPAINT_TELEA).astype(np.float32)/255; col=cv2.inpaint(f,A,5,cv2.INPAINT_TELEA).astype(np.float32); al8[:60,:60]=0; op=cv2.morphologyEx(al8,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21))); al8=np.minimum(al8,cv2.GaussianBlur(cv2.dilate(op,np.ones((3,3))),(0,0),2.5)*1.1); al8=cv2.GaussianBlur(al8,(0,0),1.2); col=cv2.GaussianBlur(col,(0,0),2.2)
q=np.clip((al8-.35)/.45,0,1)[...,None]; red_=np.float32([22,8,176]); col=red_*(1-q)+np.minimum(col,[90,70,255])*q
up=lambda v:cv2.resize(v,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
cut=np.zeros(m.shape,np.uint8); cv2.fillPoly(cut,[np.int32([(440,540),(600,540),(600,640),(580,690),(560,760),(440,800)])],1); mb=(m&(1-cut)).astype(np.uint8); mb=cv2.morphologyEx(mb,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))); a_=cv2.GaussianBlur(cv2.erode(mb,np.ones((5,5))).astype(np.float32),(0,0),2.2)
uf=up(f.astype(np.float32)); s_=cv2.bilateralFilter(np.clip(uf,0,255).astype(np.uint8),9,28,5).astype(np.float32); s_=np.clip(s_+.9*(s_-cv2.GaussianBlur(s_,(0,0),4)),0,255)
body=np.dstack([s_,a_*255]).astype(np.uint8); blood=np.dstack([np.clip(up(col),0,255),np.clip(up(al8),0,1)*255*(1-.75*a_)]).astype(np.uint8); np.savez('projects/edit04/cl/st_foe.npz',body=body,blood=blood,box=(x0,y0,x1,y1))
bg=np.full(body.shape[:2]+(3,),(110,80,50),np.float32); 
for L in (blood,body): a=L[...,3:]/255.; bg=bg*(1-a)+L[...,:3]*a
bg2=np.full(body.shape[:2]+(3,),(60,150,250),np.float32)
for L in (blood,body): a=L[...,3:]/255.; bg2=bg2*(1-a)+L[...,:3]*a
cv2.imwrite('projects/edit04/tmp/sf2.jpg',np.hstack([bg[80:1150,250:1000],bg2[80:1150,250:1000]]),[1,90])
