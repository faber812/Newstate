"""The film's sound: song + the game's own sounds.  mix5.py [frames] -> tmp/film.wav, tmp/film_game.wav (without the song)"""
import sys,json; sys.path[:0]=['projects/bad05','.']
import numpy as np,soundfile as sf
from edl import *
from studio.mix import mix,limit
from studio.video import sound
SR=48000; P='/home/user/Newstate/projects/bad05/'; g=P+'snd/game.wav'; clips=[]
LAG=4.7   # this recorder writes the sound 78 ms behind the picture (lag.py): the pieces are taken that much later, so every shot sits on its own frame
def add(i0,s0,s1,db=0.,fade=.02): clips.append({'file':g,'in':(s0+LAG)/60,'out':(s1+LAG)/60,'at':i0/60,'gain_db':db,'fade':fade})
from sndlist import SND
for i0,s0,s1,db,*r in SND: add(i0,s0,s1,db,*(r or []))
if __name__=='__main__':
    n=int(sys.argv[1]) if len(sys.argv)>1 else N; cl=[c for c in clips if c['at']<n/60]
    j={'length':n/60,'song':{'file':P+'song/film.wav','in':0,'gain_db':0},'game':cl,'duck_db':1.5,'dips':[],'lufs':-14,'peak_db':-1.2,'fade_out':.35}; x,l,p=mix(j); sf.write(P+'tmp/film.wav',x.T,SR,subtype='PCM_24'); print('film %.1f LUFS, true peak %.1f dB'%(l,p))
    s=sound(P+'song/film.wav',SR)[:,:int(n/60*SR)]; G=np.zeros_like(s)
    for c in cl: y=sound(c['file'],SR,start=c['in'],dur=c['out']-c['in']); f=int(c['fade']*SR); w=np.linspace(0,1,f); y[:,:f]*=w; y[:,-f:]*=w[::-1]; q=int(c['at']*SR); m=min(y.shape[1],G.shape[1]-q); G[:,q:q+m]+=y[:,:m]*10**(c['gain_db']/20)
    import pyloudnorm; M=pyloudnorm.Meter(SR); y=G.copy()
    for _ in range(4): y=limit(y*10**((-16-M.integrated_loudness(y.T))/20),-1.5)
    sf.write(P+'tmp/film_game.wav',y.T,SR,subtype='PCM_24'); print('game only %.1f LUFS, peak %.1f; song %.1f, game %.1f LUFS before mixing'%(M.integrated_loudness(y.T),20*np.log10(np.abs(y).max()),M.integrated_loudness(s.T),M.integrated_loudness(G.T)))
    def pk(q,a,b): z=q[:,int(max(a,0)*SR):int(b*SR)]; k=int(.03*SR); m=z.shape[1]//k; return 10*np.log10((z[:,:m*k].reshape(2,m,k)**2).mean((0,2))+1e-9)
    print('kill: song (1 s) / loudest 30 ms of the game in the second before / at the kill')
    for k_,f in KILLS.items():
        if f<n-10: t=f/60; t0=max(t-1,0); print('  %s %.2f s  %.1f / %.1f / %.1f'%(k_,t,10*np.log10((s[:,int(t0*SR):int((t+.1)*SR)]**2).mean()),pk(G,t0,t+.12).max(),pk(G,t-.08,t+.13).max()))
