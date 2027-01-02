"""The two reference pictures of the sixth kill get their covered places from frames just before, where the same walls stood lower in the picture, below the compass.  -> cl/K6/ref_*.png (old ones kept as old_*)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from wash import setup,unblend,E3
from sheet import rd
from k6b import hid,load,homo,D,REF
S=setup('B'); G=lambda m,s: cv2.GaussianBlur(m.astype(np.float32),(0,0),s)
def box(x0,x1,y0,y1): m=np.zeros((1080,1920),np.uint8); m[y0:y1,x0:x1]=1; return m
sf=cv2.SIFT_create(4000,contrastThreshold=.015)
def ft(u,m): p,d=sf.detectAndCompute(cv2.cvtColor(u,cv2.COLOR_BGR2GRAY),m*255); return np.array([q.pt for q in p],np.float32),d
DON=[]
for k in (2718,2722,2712,2706,2700,2694):
    f=cv2.imread(f'projects/edit04/pc/msg/{k:05d}.png'); u,b=unblend('B',k,f,S); u[336:436,640:1340]=f[336:436,640:1340]; zero=np.zeros((1080,1920),np.uint8); bad=hid(k,u,zero)|box(596,1336,0,104)|box(700,1420,425,1080)|box(1395 if k>=2700 else 1290,1920,0,1080)|box(690,1210,344,432)*0; DON.append((k,u,bad,ft(u,(1-cv2.dilate(bad,E3(9)))*box(0,1420,0,620))))
q=cv2.imread('projects/edit04/cl/B/c_02674.png'); qb=box(0,1920,330,1080)|box(0,640,0,1080)|box(1300,1920,0,1080); DON.append((2674,q,qb,ft(q,(1-qb)*box(700,1290,90,330))))          # the same house seen without the sight
for r in REF:
    u,bad,gun,en=load(r); h=hid(r,u,gun); old=D+f'old_{r}.png'; im=cv2.imread(old) if os.path.exists(old) else cv2.imread(D+f'ref_{r}.png'); cv2.imwrite(old,im)
    Z=(h|box(600,1330,0,104)).astype(np.uint8); Z[:, :]=Z*(cv2.dilate(gun,E3(7))==0); a=ft(u,(1-cv2.dilate((bad>0).astype(np.uint8)|gun|cv2.dilate(en,E3(31)),E3(9)))*box(0,1330,0,620)); got=np.zeros((1080,1920),np.float32); acc=np.zeros((1080,1920,3),np.float32)
    for k,du,db,df in DON:
        H,ok,al=homo(df,a); w=cv2.warpPerspective(du,H,(1920,1080),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32); v=cv2.warpPerspective((1-cv2.dilate(db,E3(5))).astype(np.float32),H,(1920,1080)); ring=(cv2.dilate(Z,E3(61))&(1-cv2.dilate(Z,E3(9)))&(v>.99)&(cv2.dilate((bad>0).astype(np.uint8),E3(5))==0)&(box(0,1330,0,640)>0)); e=np.abs(G(w[...,1],3)-G(u[...,1],3))[ring>0]; g=np.array([np.median(u[...,i][ring>0])/max(np.median(w[...,i][ring>0]),1) for i in range(3)]) if ring.sum()>500 else np.ones(3); t=np.clip(G(v>.99,2.)*1.5-.25,0,1)*(1-got); print(r,k,'points',ok,'of',al,'difference around %.1f'%(np.median(e) if len(e) else -1),'light',g.round(2))
        if ok<(30 if k!=2674 else 14): continue
        acc+=w*np.clip(g,.85,1.18)*t[...,None]; got+=t
    a_=G(cv2.dilate(Z,E3(5)),1.8)*np.clip(got*1.3-.2,0,1); o=im*(1-a_[...,None])+(acc/np.maximum(got,1e-3)[...,None])*a_[...,None]; cv2.imwrite(D+f'ref_{r}.png',np.clip(o,0,255).astype(np.uint8)); print(r,'covered',int(Z.sum()),'still old',int(((got<.5)&(Z>0)).sum()))
