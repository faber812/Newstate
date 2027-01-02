"""The runner without the interface, cut out, for the take-off of the closing flight (frames without the caption, same step of his run).
python him9.py part parts a b -> cl/him9/<k>.png (BGRA)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/film02','projects/edit04','.']
import sam
from sheet import rd
from zone import dz
from pm import smooth
W,H=1920,1080
i,n,a,b=map(int,sys.argv[1:5]); os.makedirs('projects/edit04/cl/him9',exist_ok=True); z=np.load('projects/edit04/cl/tc_zone.npz'); T=z['T'].astype(np.float32); C=z['C'].astype(np.float32)
hole=np.zeros((H,W),np.uint8)
for x0,x1,y0,y1 in ((724,888,818,1060),(610,690,916,1066),(0,1320,1008,1066)): hole[y0:y1,x0:x1]=1
for j,(k,f) in enumerate(rd(a,b,1,W,H)):
    if j%n!=i: continue
    f=dz(f.copy(),1.); u=f.astype(np.float32).copy(); q=slice(822,922),slice(912,1182); u[q]=np.clip((u[q]-C[q])/np.maximum(T[q],.35)[...,None],0,255); g=u.copy(); d=cv2.GaussianBlur(u,(0,0),9)
    s=smooth(u[560:1080,500:1200],hole[560:1080,500:1200]); u[560:1080,500:1200]=np.where(hole[560:1080,500:1200][...,None]>0,s,u[560:1080,500:1200]); v=np.clip(u,0,255).astype(np.uint8)
    e=sam.embed(v[...,::-1],1); m,qv=sam.decode(e,None,[(690,590,2),(1010,1079,3),(840,740,1),(800,800,1),(900,960,1),(700,1000,1)],(H,W)); P=(cv2.resize(m[int(np.argmax(qv))],(W,H),interpolation=cv2.INTER_LINEAR)>0).astype(np.uint8); P[985:,690:960]=1
    lum=cv2.GaussianBlur(v,(0,0),.8).max(-1); dark=((lum<66)&(hole==0)).astype(np.uint8); dark[:540]=0; dark[930:]=0; dark[:,:640]=0; dark[:,930:]=0; dark=cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); nn,ll,ss_,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(dark,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))); big=np.zeros(nn,bool); big[1:]=ss_[1:,4]>700; P|=(big[ll]&(cv2.dilate(dark,np.ones((3,3),np.uint8))>0)).astype(np.uint8); P=cv2.morphologyEx(P,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    l=cv2.connectedComponentsWithStats(P); L=(l[1]==(1+int(np.argmax(l[2][1:,4])))).astype(np.uint8); L=cv2.morphologyEx(L,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8)); al=cv2.GaussianBlur(cv2.erode(L,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),1.1)
    # behind the small map: cloth and straps run on from around it
    mp=np.zeros((H,W),np.uint8); mp[818:1066,724:888]=1; body=(cv2.erode(L,np.ones((9,9),np.uint8))>0)&(hole==0); no=(~body).astype(np.uint8); cs=smooth(g[560:1080,500:1200],no[560:1080,500:1200]); w=g.copy(); sub=w[560:1080,500:1200]; hh=hole[560:1080,500:1200][...,None]>0; sub[:]=np.where(hh,cs,sub); w[912-90:922,912:1182]=u[822:922,912:1182]
    cv2.imwrite(f'projects/edit04/cl/him9/{k:05d}.png',np.dstack([np.clip(w,0,255),al*255]).astype(np.uint8),[1,1]); print(k,'area %.3f'%L.mean(),flush=True)
