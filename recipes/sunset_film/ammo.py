"""does the sound of the recording lag behind the picture?  frames where the ammo counter drops against the cracks in the sound"""
import sys; sys.path[:0]=['projects/ny27/at','.']; from base import *; from clock import KSRC; from studio.video import sound; from scipy.signal import butter,sosfilt
SR=48000; y=sound('projects/ny27/src.mp4',SR); hp=np.abs(sosfilt(butter(2,1500,'highpass',fs=SR,output='sos'),y.mean(0))); h=48; e=hp[:len(hp)//h*h].reshape(-1,h).max(1)
def on(a,b):
    """onsets (in frames) between frames a and b"""
    i0,i1=int(a/60*1000),int(b/60*1000); r=[]; last=-99
    for i in range(i0,i1):
        if e[i]>.05 and e[i]>2.2*(e[max(i-9,0):max(i-1,1)].mean()+1e-4) and i-last>30: r.append(i*.06); last=i
    return np.array(r)
def drops(a,b):
    D=[]
    for f in rd(a,b): g=f[878:914,928:964].min(-1); t=cv2.subtract(g,cv2.morphologyEx(g,cv2.MORPH_OPEN,np.ones((11,11),np.uint8))).astype(np.float32); D.append(t)
    r=[]; s=[]
    for i in range(1,len(D)):
        p,q=D[i-1],D[i]; c=((p-p.mean())*(q-q.mean())).sum()/(np.sqrt(((p-p.mean())**2).sum()*((q-q.mean())**2).sum())+1e-3); s.append(c)
    s=np.array(s); m=np.median(s); 
    return [a+1+i for i in range(len(s)) if s[i]<m-.16 and s[i]<=s[max(i-1,0):i+2].min()],D,round(float(m),2)
if __name__=='__main__':
    for n,(a,b) in dict(k1=(345,400),k2=(660,735),k3=(1140,1215),k4=(1485,1552),k5=(1845,1890),k6=(2130,2185),k7=(2395,2560),k8=(3375,3425),k9=(3695,3750),k10=(3990,4050)).items():
        d,D,m=drops(a,b); s=on(a-6,b+12); lag=[]
        for q in d:
            z=s[(s>q-3)&(s<q+9)]
            if len(z): lag.append(round(float(z[np.argmin(np.abs(z-q-2))]-q),1))
        print(n,'corr',m,'counter drops',d,'| shots',[round(float(x),1) for x in s],'| sound after picture by',lag,'median',np.median(lag) if lag else None)
