"""How late is the recorded sound against the recorded picture?  lag.py [shift in frames]
Three separate signs: the hits round every kill (one of them belongs to the man going down), first frames of recoil of single shots, and the ammo counter where its box is clean."""
import sys; sys.path[:0]=['projects/bad05','.']
import numpy as np,cv2,librosa
from sheet import rd
from studio.video import sound
SR=48000; P='/home/user/Newstate/projects/bad05/'
KILL=[383,664,1712,2084,2547,2846,3718,4096,4210,4663,4954,5257,5373]; SHOT=[4931.5,4939.5]   # recoil of the two single shots starts between these frames
if __name__=='__main__':
    g=sound(P+'snd/game.wav',SR); o=librosa.onset.onset_strength(y=g.mean(0),sr=SR,hop_length=240,n_fft=960); o=np.minimum(np.maximum(o-np.median(o),0),np.percentile(o,99.5)); L=np.arange(-60,161,5)
    def near(t): return np.array([o[max(int(round((t/60+l/1000)*200))-1,0):int(round((t/60+l/1000)*200))+2].max() for l in L])
    def show(n,T): s=np.mean([near(t)/near(t).max() for t in T],0); print(n,' '.join('%d:%.2f'%(l,v) for l,v in zip(L,s)),'-> best',L[s.argmax()]); return s
    a=show('kills ',KILL); b=show('single',SHOT)
    q=None; D=[]
    for k,f in rd(2696,2856,1,1920,1080):
        z=cv2.cvtColor(f[876:914,952:1012],cv2.COLOR_BGR2GRAY).astype(np.float32)
        if q is not None: D.append((k,float(np.abs(z-q).mean())))
        q=z
    v=np.array([d[1] for d in D]); kk=np.array([d[0] for d in D]); ch=[int(kk[i]) for i in range(1,len(v)-1) if v[i]>max(3*np.median(v),5) and v[i]==v[i-1:i+2].max()]; print('counter changes',ch); c=show('ammo  ',ch)
    s=a/a.max()+b/b.max()+c/c.max(); print('together best',L[s.argmax()],'ms')
