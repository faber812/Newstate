"""The place of the first scene for Blender: heights, a whitened map texture, houses and walls found on the map -> tmp/dive/site.npz, tex.png"""
import cv2,numpy as np,math
S='projects/film02/lab/'; O='projects/film02/tmp/dive/'
CX,CY,HALF=1720,-770,1500
c=cv2.imread(S+'home/maps/erangel_color.png'); h=cv2.imread(S+'home/maps/erangel_height.png',-1).astype(np.float32); h=(h-32500)/128
X0,Y1=CX-HALF+4096,4096-(CY+HALF); a=c[Y1:Y1+2*HALF,X0:X0+2*HALF]; z=h[Y1:Y1+2*HALF,X0:X0+2*HALF]; print('patch',a.shape,z.min(),z.max())
b=a.astype(np.float32); B,G,R=b[...,0],b[...,1],b[...,2]
roof=(R>165)&(R-B>22)&(np.abs(R-G)<26); road=(b.min(-1)>120)&(R-B<=22); print('roof px',roof.mean(),'road',road.mean())
n,lab,st,cen=cv2.connectedComponentsWithStats(roof.astype(np.uint8),connectivity=4); H=[];W=[]
for i in range(1,n):
    x,y,w,hh,ar=st[i]
    if ar<7: continue
    p=cv2.findContours((lab[y:y+hh,x:x+w]==i).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]; p=max(p,key=len).reshape(-1,2).astype(np.float32); (u,v),(l,q),an=cv2.minAreaRect(p); l+=1; q+=1
    if l<q: l,q,an=q,l,an+90
    e=(CX-HALF+x+u+.5,CY+HALF-y-v-.5,l,q,-an,ar/(l*q))
    if q>=4.2 and ar>=26: H.append(e)
    elif l/q>2.2 and l>5: W.append(e)
H=np.array(H);W=np.array(W); print('houses',len(H),'walls',len(W))
near=[tuple(np.round(e,1)) for e in H if abs(e[0]-1720)<110 and abs(e[1]+770)<90]; print('\n'.join(map(str,near)))
# whitened texture: light ground, road a bit smoother and lighter, sea its own tone
lum=cv2.GaussianBlur(b,(0,0),.7).mean(-1); loc=cv2.GaussianBlur(lum,(0,0),40); d=np.clip((lum-loc)/60,-1,1); t=.80+.15*d; t[cv2.dilate(roof.astype(np.uint8),np.ones((3,3),np.uint8))>0]=.82; rd=cv2.GaussianBlur(road.astype(np.float32),(0,0),1.2); t=t*(1-rd)+.47*rd; cv2.imwrite(O+'road.png',(rd*255).astype(np.uint8))
zs=cv2.GaussianBlur(np.where(z>300,-4,z),(0,0),2.2); gy,gx=np.gradient(zs); gr=np.hypot(gx,gy)+1e-3; ln=np.zeros_like(zs)
for st,w,o in ((2.,.55,.55),(10.,.95,1.)): q=np.abs((zs/st+.5)%1-.5)*st/gr; ln=np.maximum(ln,np.clip(w+.5-q,0,1)*o*np.clip(gr/.02,0,1))
ln[(zs<.6)|(rd>.2)]=0; cv2.imwrite(O+'lines.png',(ln*255).astype(np.uint8))
cv2.imwrite(O+'tex.png',np.clip(t*255,0,255).astype(np.uint8)); zz=np.where(z>300,-4,z); sea=(z<=0.05)|(z>300); zz=np.where(sea,np.maximum(zz,-6),zz); np.savez_compressed(O+'site.npz',z=zz.astype(np.float32),sea=sea,H=H,W=W,CX=CX,CY=CY,HALF=HALF)
v=cv2.cvtColor(np.clip(t*255,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR); k=lambda x,y:(int(x-CX+HALF),int(CY+HALF-y))
for e,col in [(e,(0,0,255)) for e in H]+[(e,(255,0,0)) for e in W]: r=cv2.boxPoints(((e[0]-CX+HALF,CY+HALF-e[1]),(e[2],e[3]),-e[4])); cv2.polylines(v,[r.astype(np.int32)],True,col,1)
cv2.imwrite(S+'t/site.jpg',cv2.resize(v[1500-220:1500+220,1500-250:1500+350],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC),[1,90])

# small tileable grain for the ground close by: 24 m on 1024 px
rng=np.random.default_rng(3); N=1024; f=np.hypot(*np.meshgrid(np.fft.fftfreq(N)*N,np.fft.fftfreq(N)*N)); x=np.fft.ifft2(np.fft.fft2(rng.standard_normal((N,N)))*np.where(f<3,0,1/np.maximum(f,1)**1.25)).real; x=(x-x.mean())/x.std(); cv2.imwrite(O+'detail.png',np.clip(127+48*x,0,255).astype(np.uint8))
