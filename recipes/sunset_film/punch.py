"""Black point and middle contrast of finished pieces against the recording, and a curve on top: python punch.py out.jpg F F F"""
import sys,subprocess; sys.path[:0]=['projects/ny27/at']
from base import *; from clock import *; import bright
LUT=np.power(np.arange(256)/255.,2.2).astype(np.float32)
def piece(F):
    a=F//40*40; r=subprocess.run(['ffmpeg','-v','error','-i',f'projects/ny27/at/pc/{a:05d}.mkv','-vf',f"select='eq(n\\,{F-a})'",'-vsync','0','-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True).stdout; return np.frombuffer(r,np.uint8).reshape(H,W,3)
def curve(f,b=.035,s=.13):
    """black point b, then a soft S in the lower half: dark things get dark again, the middle and the whites stay"""
    v=f.astype(np.float32)/255.; y=v@np.float32([.114,.587,.299]); u=np.clip((y-b)/(1-b),0,1); t=u+s*u*(1-u)*(2*u-.62)*1.6; k=np.clip(t,0,1)/np.maximum(y,1e-3); return np.clip(v*np.minimum(k,1.25)[...,None]*255,0,255).astype(np.uint8)
def cubes():
    g=np.linspace(0,255,65); b,gr,r=np.meshgrid(g,g,g,indexing='ij'); x=np.stack([b,gr,r],-1).reshape(-1,3).astype(np.float32)/255.
    for n,b0,s,hi in (('day',.035,.13,0.),('dark',.028,.13,0.),('yard',.028,.13,.055)):      # yard: white walls in the sun keep their plaster
        y=x@np.float32([.114,.587,.299]); u=np.clip((y-b0)/(1-b0),0,1); t=u+s*u*(1-u)*(2*u-.62)*1.6; t=t-hi*ss(t,.70,1.); o=np.clip(x*np.minimum(np.clip(t,0,1)/np.maximum(y,1e-3),1.25)[:,None],0,1)[:,::-1]; open(f'projects/ny27/at/t/{n}.cube','w').write('LUT_3D_SIZE 65\n'+'\n'.join('%.6f %.6f %.6f'%tuple(v) for v in o)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='cubes': cubes(); sys.exit()
    O=[]
    for F in map(int,sys.argv[2:]):
        k=int(round(src(F)[0])); f=next(rd(k,k+1)); n=np.empty((H,W,3),np.float32); bright.sdr(LUT[f],bright.HLG,bright.T02,bright.T09,n); r=(np.clip(n,0,1)**(1/2.2)*255).astype(np.uint8)[...,::-1]; g=piece(F); c=curve(g); p=lambda x: ' '.join('%3d'%v for v in np.percentile(x@np.float32([.114,.587,.299]),(1,5,25,50,75,95,99)))+'  mean %.0f'%x.mean()
        print(F,'rec ',p(r)); print(F,'film',p(g)); print(F,'curv',p(c)); O.append(np.hstack([cv2.resize(x,(960,540),interpolation=cv2.INTER_AREA) for x in (g,c)]))
    cv2.imwrite(sys.argv[1],np.vstack(O),[1,92])
