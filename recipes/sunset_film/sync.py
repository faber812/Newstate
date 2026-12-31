"""do the shots sound when the picture shows them?  the muzzle flash and the recoil step of the picture against the crack in the sound"""
import sys; sys.path[:0]=['projects/ny27/at','.']; from clock import *; import soundfile as sf, cv2, subprocess
from scipy.signal import butter,sosfilt
from studio.video import sound
SR=48000; y,sr=sf.read('projects/ny27/tmp/game.wav'); y=y.T; hp=sosfilt(butter(2,1500,'highpass',fs=sr,output='sos'),y.mean(0)); h=int(.002*sr); e=np.sqrt((hp[:len(hp)//h*h].reshape(-1,h)**2).mean(1)); 
def on(a,b,k=8):
    i0,i1=int(a/.002),int(b/.002); q=e[i0-20:i1]; r=[]; last=-99
    for i in range(20,len(q)):
        p=q[i-14:i-2].mean()+1e-4
        if q[i]>4.*p and q[i]>.02 and i-last>22: r.append((i0-20+i)*.002); last=i
    return r
def film(s0,s1):
    r=subprocess.run(['ffmpeg','-v','error','-ss',f'{(s0-.5)/60:.5f}','-i','projects/ny27/src.mp4','-frames:v',str(s1-s0),'-vf','scale=480:270:flags=area','-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True,stdin=subprocess.DEVNULL).stdout; return np.frombuffer(r,np.uint8).reshape(-1,270,480,3).astype(np.float32)
for k,s in KSRC.items():
    f=film(s-34,s+10); c=f[:,60:230,120:360]; d=np.abs(np.diff(c,axis=0)).mean((1,2,3)); m=np.convolve(d,np.ones(5)/5,'same'); st=[s-34+1+i for i in range(1,len(d)-1) if d[i]>1.25*max(d[i-1],d[i+1]*.9) and d[i]>m[i]*1.12]
    o=[round(t*60-s,1) for t in on((s-34)/60,(s+10)/60)]; print(k,'sound (frames from the kill):',o,'| picture jumps:',[a-s for a in st])
