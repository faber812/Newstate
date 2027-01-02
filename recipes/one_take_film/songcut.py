"""The film's song: bars 40-63 of the file, then on beat 96 on with bar 72 to the last question.  -> song/film.wav (48 kHz float)"""
import sys; sys.path[:0]=['projects/bad05','.']
import numpy as np,soundfile as sf
from scipy.signal import fftconvolve,butter,sosfiltfilt
from studio.video import sound
from edl import *
SR=48000; D='/home/user/Newstate/projects/bad05/song/'; x=sound(D+'song.m4a',SR); n=int((N/60+1)*SR); out=np.zeros((2,n),np.float32)
tj=F(96)/60; s64=SONG0+tj; s72=BAR0+BAR*72; print('jump at %.3f s: song %.3f (bar %.3f) -> %.3f'%(tj,s64,(s64-BAR0)/BAR,s72))
so=butter(4,[45,2500],'bandpass',fs=SR,output='sos'); cutp=lambda t0,d:sosfiltfilt(so,x[:,int(t0*SR):int((t0+d)*SR)].mean(0))
# the beat before the jump against the beat before bar 72: shift that lies best
r=cutp(s64-BAR/4,BAR/4+.25); L=int(.03*SR); c=cutp(s72-BAR/4-.03,BAR/4+.25+.06); k=fftconvolve(c,r[::-1],'valid'); j=int(np.argmax(k))-L; w=c[j+L:j+L+len(r)]; v=float((w*r).sum()/np.linalg.norm(w)/np.linalg.norm(r)); g=np.sqrt((r**2).mean()/(w**2).mean()); print('shift %.1f ms, alike %.3f, gain %.2f dB'%(j/SR*1000,v,20*np.log10(g)))
s72+=j/SR if abs(j/SR)<.012 else 0
k=int(tj*SR); f=int(.018*SR); pre=int(.012*SR); k-=pre; a=x[:,int(SONG0*SR):int(SONG0*SR)+k+f]; out[:,:k]=a[:,:k]; r=np.linspace(0,1,f); b=x[:,int(s72*SR)-pre:int(s72*SR)-pre+n-k]; m=min(b.shape[1],n-k); out[:,k:k+m]=b[:,:m]; out[:,k:k+f]=a[:,k:k+f]*np.cos(r*np.pi/2)+b[:,:f]*np.sin(r*np.pi/2)
sf.write(D+'film.wav',out.T,SR,subtype='FLOAT'); e=[10*np.log10((out[:,int(F(u)/60*SR):int(F(u+1)/60*SR)]**2).mean()+1e-9) for u in range(0,113)]; print('level by beats',' '.join('%d'%round(v) for v in e)); print('length',out.shape[1]/SR)
