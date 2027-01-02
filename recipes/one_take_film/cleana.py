"""My frame 460 without buttons: ground from other frames, the car from his camera where buttons hide it.  -> trk/p2/a460.npz"""
import sys,os,cv2,numpy as np,time; sys.path[:0]=['projects/bad05','.']
from seg import film
from bcar import mycar,Duel
from pm import patch
t=time.time(); f=film('a',460).copy().astype(np.float32); V='projects/bad05/tmp/v460.npz'
if not os.path.exists(V):
    from field import Field
    L=[('a',k) for k in (449,450,452,454,457,458,459,460)]+[('b',k) for k in (1193,1198,1206,1214)]; F=Field('p2',L); C,R,fl=F.W.cam('a',460); im,cov,zb=F.view(C,R,1004.,1920,1080,prefer=lambda q:(3. if q['k']==460 else 1.)*(1. if q['c']=='a' else .15)); sk=F.sky(C,R,1004.); a=np.clip(cov/.02,0,1)[...,None]; np.savez(V,bg=(im*a+sk*(1-a)).astype(np.float32),cov=cov)
v=np.load(V); bg,cov=v['bg'],v['cov']; W=Duel('p2'); C,R,fl=W.cam('a',460)
# the caption's and the weapon's dark boxes are see-through: take them off
def unbox(f,x0,y0,x1,y1,T,thr,d):
    m=np.zeros(f.shape[:2],np.float32); m[y0:y1,x0:x1]=1; s=cv2.GaussianBlur(m,(0,0),1.2)[...,None]; txt=((f.mean(-1)>thr)&(m>.5)).astype(np.uint8); txt=cv2.dilate(txt,np.ones((d,d),np.uint8)); o=np.clip(f*(1-s)+f/np.float32(T)*s,0,255).astype(np.uint8); return cv2.inpaint(o,txt,5,cv2.INPAINT_TELEA).astype(np.float32)
f0=f.copy(); f=unbox(f,690,664,1231,739,[.48,.485,.48],112,7)
fr=np.zeros(f.shape[:2],np.uint8); cv2.rectangle(fr,(926,832),(1170,912),1,5); f=cv2.inpaint(np.clip(f,0,255).astype(np.uint8),fr,4,cv2.INPAINT_TELEA).astype(np.float32)
POLY=np.array([(612,799),(623,788),(654,764),(689,747),(701,737),(726,722),(740,716),(826,684),(857,669),(914,666),(945,687),(1001,694),(1082,694),(1120,703),(1129,756),(1145,831),(1170,840),(1173,912),(1170,1012),(1160,1080),(700,1080),(682,1031),(670,987),(629,925),(614,862)]); car=np.zeros(f.shape[:2],np.uint8); cv2.fillPoly(car,[POLY],255); car=cv2.GaussianBlur(car.astype(np.float32)/255,(0,0),1.3)
HUD=[(50,12,470,58),(618,0,1302,88),(1296,84,1442,130),(1664,2,1726,50),(1836,130,1906,395),(138,444,556,586),(56,584,306,696),(1096,508,1136,552),(1160,330,1252,430),(1380,404,1472,498),(1584,394,1686,524),(1522,494,1616,602),(1694,534,1782,628),(1046,496,1156,656),(1172,508,1440,648),(944,586,976,630),(520,790,612,924),(462,934,540,1022),(0,992,706,1080),(618,920,700,1060),(722,814,884,1060),(690,1008,1236,1058),(1168,916,1300,1060),(1290,910,1410,1052),(1406,926,1508,1046),(1594,844,1782,1060),(1410,1040,1600,1070)]
h=np.zeros((1080,1920),np.uint8)
for x0,y0,x1,y1 in HUD: h[y0:y1,x0:x1]=1
yy=np.arange(1080)[:,None]; hole=((cov<.01)&(yy>360)).astype(np.uint8); hole[545:705,50:330]=1; hole=cv2.dilate(hole,np.ones((7,7),np.uint8)); hole[:360]=0; B=np.where((h>0)[...,None],bg,f); H=cv2.resize(B,(960,540),interpolation=cv2.INTER_AREA); hm=(cv2.resize((hole*h).astype(np.float32),(960,540),interpolation=cv2.INTER_AREA)>.02).astype(np.uint8); big=cv2.dilate((car>.02).astype(np.uint8),np.ones((21,21),np.uint8)); cm=cv2.resize(big,(960,540),interpolation=cv2.INTER_NEAREST)
# under the car: plain smooth ground (only its edge is ever seen)
from pm import smooth
sm=smooth(H.astype(np.float32),np.maximum(cm,hm)); H=np.where((cm>0)[...,None],sm,H); r=patch(H,hm&(1-cm),120,50); g=cv2.GaussianBlur((hole*h).astype(np.float32),(0,0),2)[...,None]; u=cv2.resize(r,(1920,1080),interpolation=cv2.INTER_CUBIC); B=B*(1-g)+u*g; c=cv2.GaussianBlur(big.astype(np.float32),(0,0),4)[...,None]; ground=B*(1-c)+u*c; print('ground %.0fs'%(time.time()-t))
e=cv2.GaussianBlur(cv2.dilate(h,np.ones((5,5),np.uint8)).astype(np.float32),(0,0),2)
C2,M2=mycar(W,C,R,1004.); ok=(car>.95)&(h==0)&(M2>.9); gain=np.array([np.median(f[...,c][ok])/max(np.median(C2[...,c][ok]),1) for c in range(3)]); g=(M2>.5).astype(np.float32); C2=C2*np.clip(gain,.7,1.5); far=cv2.GaussianBlur(C2*g[...,None],(0,0),25)/np.maximum(cv2.GaussianBlur(g,(0,0),25),1e-3)[...,None]; C2=np.where(g[...,None]>0,C2,far); print('gain',gain.round(2)); cp=f*(1-e[...,None])+C2*e[...,None]
o=ground*(1-car[...,None])+cp*car[...,None]; o=np.where((e*(1-car))[...,None]>0,o,np.where(car[...,None]>0,o,f))
np.savez('projects/bad05/trk/p2/a460.npz',I=np.clip(o,0,255).astype(np.uint8),bg=np.clip(ground,0,255).astype(np.uint8),car=(car*255).astype(np.uint8),hud=np.maximum(h,(np.abs(f0-f).max(-1)>6).astype(np.uint8))); cv2.imwrite('projects/bad05/tmp/a460.jpg',np.vstack([o,ground])[:,:,:].clip(0,255).astype(np.uint8)[::1,::1],[1,90]); print('all %.0fs'%(time.time()-t))
