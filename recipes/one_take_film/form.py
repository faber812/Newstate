"""the song's form bar by bar: bass, drums, voice band, hits"""
import sys; sys.path[:0]=['.']
import numpy as np, librosa, json
from scipy.signal import butter,sosfilt
from studio.video import sound
SR=22050; x=sound('projects/bad05/song/song.m4a',SR).mean(0); m=json.load(open('projects/bad05/song/music.json')); B=np.array(m['bars'])
db=lambda v:10*np.log10((v**2).mean()+1e-9)
band=lambda lo,hi: sosfilt(butter(4,[lo,hi],'bandpass',fs=SR,output='sos'),x)
L=band(35,110); M=band(300,3000); H=band(5000,10500)
C=np.abs(librosa.cqt(x,sr=SR,hop_length=512,n_bins=72,fmin=55)); C=np.log1p(20*C/C.max()); n=len(B)-1
def seg(t0,t1): i=int(t0*SR/512); k=int((t1-t0)*SR/512); q=C[:,i:i+k]; q=np.stack([q[:,int(j*k/32):int((j+1)*k/32)].mean(1) for j in range(32)],1); q=q-q.mean(); return q/(np.linalg.norm(q)+1e-9)
S=[seg(B[i],B[i+1]) for i in range(n)]
for i in range(n):
    a=slice(int(B[i]*SR),int(B[i+1]*SR)); sim=[(float((S[i]*S[j]).sum()),j) for j in range(i)]; sim.sort(reverse=True)
    print('%3d %6.2f bass %4.0f voice %4.0f hats %4.0f all %4.0f like %s'%(i,B[i],db(L[a]),db(M[a]),db(H[a]),db(x[a]),' '.join('%d(%.2f)'%(j,v) for v,j in sim[:3])))
