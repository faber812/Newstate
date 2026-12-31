# picture of the song: spectrum and three loudness curves over the beat grid
import json,cv2,numpy as np,soundfile as sf
P='projects/ny27/'; x,sr=sf.read(P+'tmp/s22.wav'); m=json.load(open(P+'song/music.json')); n,h=2048,441
w=np.hanning(n); F=np.stack([np.abs(np.fft.rfft(x[i:i+n]*w)) for i in range(0,len(x)-n,h)],1); f=np.fft.rfftfreq(n,1/sr); T=F.shape[1]
e=np.geomspace(35,10000,121); M=np.stack([F[(f>=a)&(f<max(b,a+11))].mean(0) for a,b in zip(e[:-1],e[1:])]); D=20*np.log10(M+1e-3); D=np.clip((D+20)/62,0,1); D=D[::-1]
band=lambda a,b:20*np.log10(np.sqrt((F[(f>=a)&(f<b)]**2).mean(0))+1e-3)
B=[band(35,110),band(250,2500),band(5000,10000)]; np.savez(P+'tmp/bands.npz',B=np.array(B),dt=h/sr)
rows=[]; per=30.4
for r in range(4):
    a,b=int(r*per*sr/h),int((r+1)*per*sr/h); W=1900; im=cv2.applyColorMap((cv2.resize(D[:,a:min(b,T)],(int(W*(min(b,T)-a)/(b-a)),200))*255).astype(np.uint8),cv2.COLORMAP_INFERNO); im=cv2.copyMakeBorder(im,0,90,0,W-im.shape[1],cv2.BORDER_CONSTANT)
    X=lambda t:int((t-r*per)/per*W)
    for i,t in enumerate(m['beats']):
        t=t if not isinstance(t,dict) else t['t']
        if r*per<=t<(r+1)*per: cv2.line(im,(X(t),0),(X(t),200 if i%4==0 else 12),(255,255,255) if i%4==0 else (160,160,160),1); 
        if r*per<=t<(r+1)*per and i%4==0: cv2.putText(im,f'{t:.1f}',(X(t)+2,284),0,.36,(200,200,200),1)
    for c,bb in zip(((80,160,255),(120,255,120),(255,180,120)),B):
        q=[(X(i*h/sr),int(275-np.clip((bb[i]+25)/60,0,1)*70)) for i in range(a,min(b,T),2)]; cv2.polylines(im,[np.array(q)],False,c,1)
    rows.append(im)
cv2.imwrite(P+'tmp/songmap.jpg',np.vstack(rows),[1,90]); print('beats',m['beats'][:3],m['bars'][:3],len(x)/sr)
