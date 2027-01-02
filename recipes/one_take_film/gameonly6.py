"""The game's sound alone for the file without the song -> tmp/game6.wav (film second 0 = film frame -9)"""
import sys; sys.path[:0]=['projects/bad05','.']
import numpy as np,soundfile as sf,pyloudnorm,mix6
from studio.mix import limit
G=mix6.tame(mix6.game()*10**.1); M=pyloudnorm.Meter(48000); k=1.
for _ in range(5): y=limit(G*k,-1.5); k*=10**((-16-M.integrated_loudness(y.T))/20)
y=limit(G*k,-1.5); sf.write(mix6.P+'tmp/game6.wav',y.T,48000,subtype='PCM_24'); print('game only %.1f LUFS, peak %.1f dB'%(M.integrated_loudness(y.T),20*np.log10(np.abs(y).max())))
