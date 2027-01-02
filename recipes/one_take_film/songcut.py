"""The film's song: first chorus from the word before its bar line, its closing question and the riff after it, then, one beat before a cymbal, over into the
last two choruses and on to the song's own end.  Everything lies by the ATTACK of the drums, not by the beat tracker's grid (that one sits 26-32 ms late).
-> song/film.wav (48 kHz float), time 0 = film frame -9"""
import sys; sys.path[:0]=['projects/bad05','.']
import numpy as np,soundfile as sf
from studio.video import sound
from edl import F,BAR0,BAR
SR=48000; D='/home/user/Newstate/projects/bad05/song/'; PRE=9; LEN=3642/60
ATT1,ATT2=-.026,-.031                                   # where the drums strike against the grid in the two parts
def tf(b): return (F(b)+PRE)/60                          # film second of a beat
S1=BAR0+BAR*32+ATT1-tf(0); S2=BAR0+BAR*104+ATT2-tf(48)   # song second at film second 0, before and after the join
JOIN=47                                                  # beat on which the song goes on with the last choruses
if __name__=='__main__':
    x=sound(D+'song.m4a',SR); n=int((LEN+.5)*SR); t=tf(JOIN); f=int(.014*SR); k=int((t-.019)*SR); take=lambda s:(lambda i:np.pad(x[:,max(i,0):max(i,0)+n],((0,0),(0,n-x[:,max(i,0):max(i,0)+n].shape[1]))))(int(round(s*SR)))
    a,b=take(S1),take(S2); w=np.zeros(n); w[k:k+f]=np.linspace(0,1,f); w[k+f:]=1; out=a*np.cos(w*np.pi/2)+b*np.sin(w*np.pi/2); g=int(.006*SR); out[:,:g]*=np.linspace(0,1,g)
    sf.write(D+'film.wav',out.T.astype(np.float32),SR,subtype='FLOAT')
    print('song from %.3f s; at %.3f s of the film from %.3f to %.3f; last word at film %.3f s = song %.3f'%(S1,t,S1+t,S2+t,tf(112),S2+tf(112)))
    e=[10*np.log10((out[:,int(tf(u)*SR):int(tf(u+1)*SR)]**2).mean()+1e-9) for u in range(0,113)]; print('level by beats',' '.join(('| ' if i%8==0 else '')+'%d'%round(v) for i,v in enumerate(e)))
