"""the song's form bar by bar: bass, drums, voice band, and which bars repeat"""
import sys; sys.path[:0]=['.']
import numpy as np, librosa
from scipy.signal import butter,sosfilt
from studio.video import sound
SR=22050; x=sound('projects/edit04/song/b_rest.m4a',SR).mean(0); B=.64517; T0=.447; bar=4*B
db=lambda v:10*np.log10((v**2).mean()+1e-9)
band=lambda lo,hi: sosfilt(butter(4,[lo,hi],'bandpass',fs=SR,output='sos'),x)
L=band(35,110); M=band(300,3000); H=band(5000,10500)
C=np.abs(librosa.cqt(x,sr=SR,hop_length=512,n_bins=72,fmin=55)); C=np.log1p(20*C/C.max()); n=int((len(x)/SR-T0-3*B)//bar)
def seg(t0): i=int(t0*SR/512); k=int(bar*SR/512); q=C[:,i:i+k]; q=np.stack([q[:,int(j*k/32):int((j+1)*k/32)].mean(1) for j in range(32)],1); q=q-q.mean(); return q/(np.linalg.norm(q)+1e-9)
off=3*B       # bar lines found by studio.beats start at 2.38 s
S=[seg(T0+off+i*bar) for i in range(n)]
for i in range(n):
    t=T0+off+i*bar; a=slice(int(t*SR),int((t+bar)*SR)); sim=[(float((S[i]*S[j]).sum()),j) for j in range(n) if j<i]; sim.sort(reverse=True); print('%2d %6.2f  bass %4.0f voice %4.0f hats %4.0f  like %s'%(i,t,db(L[a]),db(M[a]),db(H[a]),' '.join('%d(%.2f)'%(j,v) for v,j in sim[:3])))
