"""Level snow ridge for the sign on the hill, winter colours with dark woods, two bakes: with the low sun and without it.  python site.py sun|shade|map"""
import os; os.environ['OPENCV_IO_MAX_IMAGE_PIXELS']='4000000000'
import sys,cv2,numpy as np,math; S=os.path.expanduser(os.environ.get('LAB','projects/ny27/lab/')); M=S+'home/maps/'
from studio import world as WD
AZ,EL=142.,7.; a=math.radians(AZ); D=np.array([math.sin(a),math.cos(a)]); R=np.array([math.cos(a),-math.sin(a)]); PH=math.radians(17.); TD=R*math.cos(PH)-D*math.sin(PH); NF=-D*math.cos(PH)-R*math.sin(PH)
PC=np.array([-460.,900.])+D*1055+R*-150; Z0=233.; LW=400.
WD.LOOKS['sun']=dict(sun=(AZ,EL),gs=(9.4,5.3,2.35),ga=(.40,.47,.82),hs=(1,1,1),hf=(1,1,1),ze=(1,1,1),cs=(1,1,1),ca=(1,1,1)); WD.LOOKS['shade']=dict(WD.LOOKS['sun'],gs=(0,0,0),ga=(.50,.50,.80))
ss_=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
if __name__=='__main__':
    if sys.argv[1]=='map':
        hr=cv2.imread(M+'erangel_height.png',-1).astype(np.float32); n=hr.shape[0]; z=(hr-32500.)/128*1.9; y,x=np.mgrid[0:n,0:n].astype(np.float32); c=n/8192; x=x/c-4096; y=4096-y/c; u=(x-PC[0])*TD[0]+(y-PC[1])*TD[1]; v=(x-PC[0])*NF[0]+(y-PC[1])*NF[1]; rng=np.random.default_rng(5)
        no=0
        for k,am in ((16,9.),(48,5.),(160,2.)): no=no+cv2.resize(rng.normal(0,1,(k,k)).astype(np.float32),(n//2,n//2),interpolation=cv2.INTER_CUBIC).repeat(2,0).repeat(2,1)*am if False else no+cv2.resize(rng.normal(0,1,(k*8,k*8)).astype(np.float32),(n,n),interpolation=cv2.INTER_CUBIC)*am
        drift=1.5+1.9*np.sin(u/19.+.6*np.sin(u/47.))*np.cos(v/16.+u/60.)+1.3*np.sin(u/8.3+v/11.)
        du=np.maximum(np.abs(u)-LW/2-6,0); dv=np.maximum(np.maximum(v-10,-32-v),0); r=np.hypot(du*.75,dv); rid=Z0-.0095*np.minimum(r,60)**2*.9-np.maximum(r-60,0)*.72+no*np.clip(r/40,0,1); k=7.; near=r<420; o=z.copy(); a_,b_=z[near],rid[near]; m=np.maximum(a_,b_); o[near]=m+np.log(np.exp((a_-m)/k)+np.exp((b_-m)/k))*k; foot=(np.abs(u)<LW/2+4)&(v<10)&(v>-32); print('ground under the sign %.1f..%.1f, before %.1f..%.1f'%(o[foot].min(),o[foot].max(),z[foot].min(),z[foot].max())); o[(np.abs(u)<LW/2+30)&(v<60)&(v>-60)]=np.minimum(o[(np.abs(u)<LW/2+30)&(v<60)&(v>-60)],Z0+1.+drift[(np.abs(u)<LW/2+30)&(v<60)&(v>-60)])
        rr=np.hypot(x-1456,y+2212); q=ss_(1-(rr-420)/380); bl=cv2.resize(cv2.GaussianBlur(cv2.resize(np.minimum(o,150.),(1024,1024),interpolation=cv2.INTER_AREA),(0,0),9.),(n,n),interpolation=cv2.INTER_LINEAR); o=o*(1-q)+bl*q      # the stepped rock behind the sign becomes a soft hill
        cv2.imwrite(S+'t/hsign.png',np.clip(o/1.9*128+32500,0,65535).astype(np.uint16),[1,1])
        c_=cv2.imread(M+'erangel_color.png'); h=cv2.resize(z,(2048,2048),interpolation=cv2.INTER_AREA); land=cv2.resize((h>.06).astype(np.float32),(n,n),interpolation=cv2.INTER_LINEAR); s4=cv2.resize(c_,(n//4,n//4),interpolation=cv2.INTER_AREA).astype(np.float32)/255; low=cv2.GaussianBlur(s4,(0,0),6.); lowL=cv2.resize(low@np.float32([.11,.59,.30]),(n,n),interpolation=cv2.INTER_LINEAR); no=cv2.resize(cv2.GaussianBlur(rng.random((n//4,n//4)).astype(np.float32),(0,0),7.),(n,n),interpolation=cv2.INTER_LINEAR); no=(no-.5)*14; tree=rng.random((n,n),np.float32); tree=cv2.GaussianBlur(tree,(0,0),1.3); tree=np.clip((tree-.5)*7+.5,0,1)
        q=np.empty_like(c_); b=1024
        for r_ in range(0,n,b):
            s=slice(r_,r_+b); a_=c_[s].astype(np.float32)/255; L=a_@np.float32([.11,.59,.30]); lo=lowL[s]; d_=L-lo; f=np.clip((.200-lo)/.05+no[s]*.55,0,1)*np.clip(.35+tree[s],0,1); f*=1-np.clip(d_*9,0,1); f*=ss_((r[s]-520)/500); w=.88+1.3*d_; v_=np.clip(w*(1-.80*f)+.13*.80*f,.06,.97); k_=.14; W3=np.stack([v_*(1.02+.05*f),v_*(.985+.02*f),v_*(.955-.05*f)],-1); W3=W3*(1-k_)+W3*k_*(a_/np.maximum(L[...,None],.02)).clip(.5,1.7); m=land[s][...,None]; q[s]=(np.clip(W3*m+a_*np.float32([.92,.80,.74])*(1-m),0,1)*255+.5).astype(np.uint8)
        cv2.imwrite(S+'t/csign.png',q,[1,1]); cv2.imwrite('projects/ny27/at/t/winter.jpg',np.hstack([cv2.resize(q,(900,900),interpolation=cv2.INTER_AREA),cv2.resize(q[3300:4700,3400:4800],(900,900),interpolation=cv2.INTER_AREA)]),[1,90])
    else: WD.bake(S+'t/csign.png',S+'t/hsign.png',S+'world_'+sys.argv[1],kind=sys.argv[1])
