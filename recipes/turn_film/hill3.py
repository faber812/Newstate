"""Finish of the two plates: whole sky, sharp outlines, holes in the ground, left-over labels.  python hill3.py A|B -> cl/hA.npz (im 4K BGR world, al 4K outline against the sky, sky 1080p BGR, inv), tmp/hA.jpg"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from pm import patch,smooth
W,H=1920,1080
def gradient(s,m):
    """blue as a low surface through the clean sky (clouds count little)"""
    x,y=np.meshgrid(np.linspace(-1,1,W),np.linspace(-1,1,H)); A=np.stack([np.ones_like(x),x,y,y*y],-1).astype(np.float32); q=np.where(m.ravel())[0][::97]; a=A.reshape(-1,4)[q]; L=cv2.GaussianBlur(s,(0,0),3).astype(np.float32).reshape(-1,3)[q]; w=np.ones(len(q))
    for _ in range(30): k=np.linalg.lstsq(a*w[:,None],L*w[:,None],rcond=None)[0]; r=(L-a@k).mean(1); w=np.where(r>0,1/(1+(r/4.)**2),1/(1+(r/10.)**2))
    return np.clip((A.reshape(-1,4)@k).reshape(H,W,3),0,255)
def thing(im,G):
    """0..1: no sky.  Sky is blue and light; leaves, grass and walls are neither"""
    x=cv2.GaussianBlur(im,(0,0),.7).astype(np.float32); g=cv2.resize(G,(im.shape[1],im.shape[0]),interpolation=cv2.INTER_LINEAR).astype(np.float32); l=x@np.float32([.11,.59,.3]); L=g@np.float32([.11,.59,.3]); a=((x[...,1]-x[...,0])-np.minimum(g[...,1]-g[...,0],-2)-9)/14; b=(.80-l/L)/.10; return np.clip(np.maximum(a,b),0,1)
def depurple(im,air):
    x=im.astype(np.float32); p=np.maximum(np.minimum(x[...,0]-x[...,1]*1.07-2,x[...,2]-x[...,1]*1.0-2),0)*(1-air); x[...,0]-=p; x[...,2]-=p; x[...,1]+=p*.25; return np.clip(x,0,255).astype(np.uint8)
if __name__=='__main__':
    from zone import EDGE
    w=sys.argv[1]; z=np.load(f'projects/edit04/cl/h{w}0.npz'); im=z['im']; air=z['sky']>0; tot=z['tot'].astype(np.float32); hole=tot<.0006; s=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA); e=cv2.resize(EDGE,(W,H))
    near=cv2.dilate((~air).astype(np.uint8),np.ones((15,15),np.uint8)); hz=cv2.dilate((hole&air).astype(np.uint8),np.ones((21,21),np.uint8)); no=((near>0)|(hz>0)|(cv2.GaussianBlur(tot,(0,0),5)<(.22 if w=='A' else .12))).astype(np.uint8)
    if w=='A': no[:215,:470]=1; no[:285,:330]=1; no[:130,960:1070]=1; no[330:420,1650:1820]=1; no[250:320,680:850]=1; no[505:560,1540:1600]=1
    G=gradient(s,no==0); q=cv2.GaussianBlur(no.astype(np.float32),(0,0),11)[...,None]; D_=smooth(s.astype(np.float32)-G,no); dist=cv2.distanceTransform(no,cv2.DIST_L2,5)[...,None]; D_=D_*(1-q)+cv2.GaussianBlur(D_,(0,0),18)*q; SKY=np.clip(G+D_*np.exp(-np.maximum(dist-20,0)/130.),0,255); SKY[...,1]=np.maximum(SKY[...,1],.985*(SKY[...,0]+SKY[...,2])/2); SKY[...,2]=np.minimum(SKY[...,2],SKY[...,1]*1.0+3); print('blue',G[100,960].round(),G[400,960].round(),G[100,100].round(),G[100,1800].round(),'clean sky %.2f'%(no==0).mean())
    big4=lambda m:cv2.resize(m.astype(np.float32),(3840,2160),interpolation=cv2.INTER_LINEAR); r0=(~air).astype(np.uint8)
    if w=='A': r0[262:315,690:805]=1; r0[330:420,1650:1830]=0; r0[455:490,250:360]=0
    rough=cv2.dilate(r0,np.ones((31,31),np.uint8)); sure=cv2.erode(r0,np.ones((25,25),np.uint8)); al=thing(im,SKY)*big4(rough); al=np.maximum(al,big4(sure)*(big4((np.arange(H)[:,None]>560)*np.ones((1,W)))>.5)).astype(np.float32); al[big4(hole&air)>.3]=0
    if w=='A': al[2*640:]=1; al[2*300:2*420,2*1640:]=0; pass
    n,lb,st,_=cv2.connectedComponentsWithStats((al>.35).astype(np.uint8),connectivity=4); keep=np.isin(lb,[i for i in range(1,n) if st[i,4]>5000]); al*=cv2.dilate(keep.astype(np.uint8),np.ones((3,3),np.uint8))
    im=depurple(im,cv2.resize(air.astype(np.float32),(3840,2160),interpolation=cv2.INTER_NEAREST)); s=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA); a1=cv2.resize(al,(W,H),interpolation=cv2.INTER_AREA)
    gr=(~air)&hole; lab=np.zeros((H,W),bool)
    if w=='A': lab[810:900,0:60]=1; cv2.fillPoly(l2:=np.zeros((H,W),np.uint8),[np.int32([[1738,615],[1766,615],[1782,782],[1752,782]])],1); lab|=l2>0; lab[680:760,1700:1750]=1; lab[700:760,195:215]=1; lab[900:,0:130]=1; lab[612:660,1738:1766]=1; lab[508:548,1545:1590]=1; lab[845:948,1745:1920]=1
    m=cv2.dilate((gr|lab).astype(np.uint8),np.ones((7,7),np.uint8)); m[a1<.5]=0; f=patch(np.where((a1<.5)[...,None],SKY,s.astype(np.float32)),m,rad=170); f4=cv2.resize(np.clip(f,0,255).astype(np.uint8),(3840,2160),interpolation=cv2.INTER_CUBIC); e4=cv2.resize(cv2.GaussianBlur(m.astype(np.float32),(0,0),1.5),(3840,2160),interpolation=cv2.INTER_LINEAR)[...,None]; out=np.clip(im*(1-e4)+f4*e4,0,255).astype(np.uint8)
    # colour of the outlines without sky in it: taken from a little further inside
    inn=(al>.97).astype(np.uint8); o2=out.copy(); iw=cv2.GaussianBlur(inn.astype(np.float32),(0,0),3); blur=cv2.GaussianBlur(out.astype(np.float32)*inn[...,None],(0,0),3)/(iw[...,None]+1e-4); al*=np.clip(iw/.04,0,1); ed=((al>.02)&(al<=.97)&(iw>.02))[...,None]; out=np.where(ed,np.clip(blur,0,255).astype(np.uint8),out)
    np.savez(f'projects/edit04/cl/h{w}.npz',im=out,al=(al*255).astype(np.uint8),sky=SKY.astype(np.uint8),inv=z['inv']); a1=al[...,None]; v=out*a1+cv2.resize(SKY.astype(np.float32),(3840,2160))*(1-a1); cv2.imwrite(f'projects/edit04/tmp/h{w}.jpg',cv2.resize(np.clip(v,0,255).astype(np.uint8),(W,H),interpolation=cv2.INTER_AREA),[1,92])
