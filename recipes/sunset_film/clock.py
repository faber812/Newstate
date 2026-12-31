"""Film frame -> source position. Everything runs at the speed of the recording; two stretches are 1.3 % longer so that both kills meet the beat (40 frames)."""
import numpy as np
SONG0=18.7237; N=3840
#      F from, to, source at F from, step, scene
SEG=[(0,408,58.,1.,'A'),(408,680,522.,1.,'B'),(680,1107,875.,1.,'C'),(1107,1440,1308.,1.,'D'),(1440,1800,1675.,1.,'E'),(1800,1920,2050.,1.,'F'),(1920,2220,2170.,296/300,'F'),(2220,2444,2466.,1.,'F'),(2444,2860,3089.,1.,'G'),(2860,3060,3532.,1.,'H'),(3060,3360,3732.,296/300,'H'),(3360,3494,4028.,1.,'H')]
KILL=dict(k1=320,k2=600,k3=1000,k4=1340,k5=1640,k6=1920,k7=2220,k8=2760,k9=3060,k10=3360)
KSRC=dict(k1=378,k2=714,k3=1195,k4=1541,k5=1875,k6=2170,k7=2466,k8=3405,k9=3732,k10=4028)
KPOS=dict(k1=(599,604),k2=(990,529),k3=(923,567),k4=(1016,548),k5=(904,529),k6=(967,518),k7=(979,529),k8=(811,604),k9=(979,548),k10=(1016,492))
CUTS=[408,680,1107,1440,1800,2444,2860,3494]
def src(F):
    for a,b,s,r,n in SEG:
        if a<=F<b: return s+(F-a)*r,n
    return None,'Z'
if __name__=='__main__':
    for k,F in KILL.items(): print(k,F,'beat %.1f'%(F/40),src(F),KSRC[k],'song %.2f'%(SONG0+F/60))
