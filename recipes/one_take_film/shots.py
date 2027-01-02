"""Is the recording's own sound late against its picture?  shots.py : steps of the ammo counter against hits in the sound, and the hits round every kill in both finished sounds"""
import sys; sys.path[:0]=['projects/bad05','.']
import numpy as np,librosa
from studio.video import sound
from edl import KILLS
SR=48000; P='/home/user/Newstate/projects/bad05/'
def onset(x): return librosa.onset.onset_strength(y=x.mean(0),sr=SR,hop_length=240,n_fft=960)
if __name__=='__main__':
    g=sound(P+'snd/game.wav',SR); G=onset(g); fg=onset(sound(P+'tmp/film_game.wav',SR)); ff=onset(sound(P+'tmp/film.wav',SR))
    K={'1':383,'2':664,'3':1712,'4':2084,'5':2547,'6':2846,'7':3718,'8':4096,'8b':4210,'9':4663,'10':4954,'11':5257,'11b':5373}
    def pk(o,t,a=-.25,b=.2):
        c=int(round(t*200)); i0=max(c+int(a*200),2); w=o[i0:c+int(b*200)]; m=np.median(o)
        return [(int((i0+i-c)*5),round(float(w[i]/m),1)) for i in range(2,len(w)-2) if w[i]==w[i-2:i+3].max() and w[i]>3*m]
    for k,f in KILLS.items():
        print('kill',k,'film',round(f/60,2),'\n   recording',pk(G,K[str(k)]/60),'\n   game only',pk(fg,f/60),'\n   with song',pk(ff,f/60))
