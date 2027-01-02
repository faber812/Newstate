"""Street and pavement near the camera made whole from their own clean tiles (laid straight, one period copied along the kerb).  after st_ground.py -> cl/st_ground.npz in place"""
import cv2,numpy as np
P='projects/edit04/cl/st_ground.npz'; X0,Y1,GS=-22.,74.,100.; e1=np.array([.9696,.2449]); e2=np.array([-.2449,.9696]); Q=100; A0,A1,B0,B1=-22.,14.,4.,27.
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def main():
    z=dict(np.load(P.replace('.npz','_raw.npz'))); G=z['g'].astype(np.float32); ok=z['ok'].astype(np.uint8); a=np.arange(A0,A1,1/Q)+.5/Q; b=np.arange(B1,B0,-1/Q)-.5/Q; A,B=np.meshgrid(a.astype(np.float32),b.astype(np.float32)); X=(A*e1[0]+B*e2[0]).astype(np.float32); Y=(A*e1[1]+B*e2[1]).astype(np.float32); r=cv2.remap(G,(X-X0)*GS-.5,(Y1-Y)*GS-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    o=cv2.remap(ok,(X-X0)*GS-.5,(Y1-Y)*GS-.5,cv2.INTER_NEAREST); bx=(slice(int((B1-18.4)*Q),int((B1-15.9)*Q)),slice(int((6.7-A0)*Q),int((12.3-A0)*Q))); c_=np.clip(r[bx],0,255).astype(np.uint8); pale=(c_.min(2)>np.median(c_.min(2))+38); hm=cv2.dilate(((o[bx]==0)|pale).astype(np.uint8),np.ones((9,9),np.uint8)); r[bx]=cv2.inpaint(c_,hm,7,cv2.INPAINT_TELEA)
    at=lambda u,v:cv2.remap(r,((u-A0)*Q-.5).astype(np.float32),((B1-v)*Q-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    # period of the street pattern along the kerb
    c=r[int((B1-25.6)*Q):int((B1-20.5)*Q),int((6.9-A0)*Q):int((12.6-A0)*Q)].mean(2); c=c-cv2.GaussianBlur(c,(0,0),30); v=[float((c[:,:-k]*c[:,k:]).mean()/np.sqrt((c[:,:-k]**2).mean()*(c[:,k:]**2).mean())) for k in range(100,430)]; k=int(np.argmax(v))+100; per=k/Q; print('street period %.2f m, alike %.2f'%(per,max(v)))
    low=lambda im,s:cv2.GaussianBlur(im,(0,0),s)
    # tiles
    tb,aa,bb=2.14,6.87,16.09; tri=lambda x,a,b:a+np.abs(np.mod(x-a+(b-a),2*(b-a))-(b-a)); pave=at(tri(A,aa,12.06),bb+np.mod(B-bb,tb)); kerb=at(tri(A,aa,11.9),B); n=np.ceil(np.clip(4.2-A,0,None)/per); street=at(A+n*per,B)
    N=np.where((B<18.17)[...,None],pave,np.where((B<20.12)[...,None],kerb,street)); g=np.random.default_rng(4); no=cv2.resize(low(g.normal(0,1,(40,60)).astype(np.float32),1.6),(r.shape[1],r.shape[0]),interpolation=cv2.INTER_CUBIC); N=N*(1+.16*no[...,None])
    w=(A<aa)&(B<20.12)|(B<16.07)&(A<13); w=cv2.GaussianBlur(w.astype(np.float32),(0,0),2); w=np.maximum(w,(1-ss(-1.6,-1.,A))*(B<26.2)*(B>20.1))[...,None]; r2=r*(1-w)+N*w
    # single holes in the street: the same place of the pattern a few periods on, brought to the light around
    o=cv2.remap(ok,((A*e1[0]+B*e2[0]-X0)*GS-.5).astype(np.float32),((Y1-A*e1[1]-B*e2[1])*GS-.5).astype(np.float32),cv2.INTER_NEAREST); zone=(A>-1.7)&(A<6.9)&(B>20.1)&(B<26.3); h=((cv2.dilate((o==0).astype(np.uint8),np.ones((15,15),np.uint8))>0)&zone).astype(np.float32); n=np.ceil((6.95-A)/per); m=at(A+n*per,B); kn=((h==0)&zone).astype(np.float32); f=lambda im:low(im*kn[...,None],45)/np.maximum(low(kn,45),1e-3)[...,None]; gain=np.clip(f(r2)/np.maximum(f(m),1),.7,1.4); gain=np.where((low(kn,45)>.03)[...,None],gain,1); hw=np.clip(low(h,4)*1.0,0,1); hw=np.maximum(hw,cv2.erode(h,np.ones((7,7),np.uint8)))[...,None]; r2=r2*(1-hw)+m*gain*hw; w=np.maximum(w,hw)
    cv2.imwrite('projects/edit04/tmp/h3.jpg',cv2.resize(np.clip(r2,0,255).astype(np.uint8),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),[1,92])
    # back into the map
    h,w_=G.shape[:2]; y0,y1=int((Y1-(A1*e1[1]+B1))*GS),h; y0=max(y0,0); xx,yy=np.meshgrid(X0+(np.arange(w_)+.5)/GS,Y1-(np.arange(y0,h)+.5)/GS); u=(xx*e1[0]+yy*e1[1]).astype(np.float32); v=(xx*e2[0]+yy*e2[1]).astype(np.float32); mu,mv=((u-A0)*Q-.5).astype(np.float32),((B1-v)*Q-.5).astype(np.float32); ww=cv2.remap(w[...,0],mu,mv,cv2.INTER_LINEAR,borderValue=0)[...,None]; nn=cv2.remap(r2,mu,mv,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); G[y0:]=G[y0:]*(1-ww)+nn*ww; ok[y0:][ww[...,0]>.5]=1
    z['g']=np.clip(G,0,255).astype(np.uint8); z['ok']=ok>0; np.savez(P,**z)
if __name__=='__main__': main()
