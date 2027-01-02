"""The film's song: the slowed start, then the full song slowed the same way, then the chorus once more.  -> song/film.wav (48 kHz)"""
import sys; sys.path[:0]=['projects/edit04','.']
import numpy as np,soundfile as sf,soxr
from scipy.signal import fftconvolve,butter,sosfiltfilt
from studio.video import sound
from edl import *
SR=48000; D='projects/edit04/song/'; a=sound(D+'a_start.mp3',SR); b=sound(D+'b_rest.m4a',SR); R=.87379; n=int((N/60+1)*SR)
slow=lambda t0,dur: soxr.resample(b[:,int(t0*SR):int((t0+dur*R+.3)*SR)].T,SR*R,SR,quality='VHQ').T[:,:int(dur*SR)]
so=butter(4,[60,5000],'bandpass',fs=SR,output='sos'); rms=lambda x:float(np.sqrt((sosfiltfilt(so,x)**2).mean()))
def best(ref,cand,look):
    """shift of cand (samples) that lies best on ref, and how alike they are"""
    r=ref.mean(0); c=cand.mean(0); k=fftconvolve(c,r[::-1],'valid'); e=np.sqrt(np.convolve(c**2,np.ones(len(r)),'valid')) if len(c)<2e5 else 1; j=int(np.argmax(k)); w=c[j:j+len(r)]; return j-look,float((w*r).sum()/np.linalg.norm(w)/np.linalg.norm(r))
# 1. start -> full song on a bar line before the start fades out
u1=next(u for u in range(24,0,-4) if F(u)/60<19.2); t1=F(u1)/60; L=int(.05*SR); ref=a[:,int((t1-1.)*SR):int((t1+.6)*SR)]; c=slow(SONG_T(t1-1.)-.05*R,1.8); j,v=best(ref,c,L); t1b=SONG_T(t1)+j/SR*R
g=rms(ref)/rms(slow(SONG_T(t1-1.)+j/SR*R,1.6)); print('start -> song at %.2f s: shift %.1f ms, alike %.3f, gain %.2f dB'%(t1,j/SR*1000,v,20*np.log10(g)))
out=np.zeros((2,n),np.float32); k=int(t1*SR); f=int(.03*SR); out[:,:k]=a[:,:k]; w=slow(t1b-.03*R,F(JUMP)/60-t1+.08)*g; r=np.linspace(0,1,f); out[:,k-f:k]=out[:,k-f:k]*(1-r)+w[:,:f]*r; out[:,k:k+w.shape[1]-f]=w[:,f:]
# 2. the chorus again: bar 47 on beat 40
tj=F(JUMP)/60; s47=BAR0+47*BAR+(t1b-SONG_T(t1)); s63=t1b+(tj-t1)*R; print('on beat 40 the song stood at %.3f (bar %.3f)'%(s63,(s63-BAR0)/BAR)); s47=s63-16*BAR
ref=slow(s63-4*BAR-.2,1.5)[...]; x=slow(s47-.2-.05*R,1.6)          # fine place: the kick of the new bar against the kick of an old one
j,v=best(slow(s63-4*BAR-.15*R,.5),slow(s47-.15*R-.05*R,.6),L); print('kick of the new bar: shift %.1f ms, alike %.3f'%(j/SR*1000,v)); s47+=j/SR*R
k=int((tj-.012)*SR); w=slow(s47-.012*R-.02*R,n/SR-tj+.05)*g; f=int(.02*SR); r=np.linspace(0,1,f); m=min(n-k+f,w.shape[1]); out[:,k-f:k]=out[:,k-f:k]*(1-r)+w[:,:f]*r; out[:,k:]=0; out[:,k:k-f+m]=w[:,f:m]
sf.write(D+'film.wav',out.T,SR,subtype='FLOAT'); e=np.array([10*np.log10((out[:,int(F(u)/60*SR):int(F(u+1)/60*SR)]**2).mean()+1e-9) for u in range(-2,65)]); print('level by beats',' '.join('%d'%round(v) for v in e)); print('length',out.shape[1]/SR)
