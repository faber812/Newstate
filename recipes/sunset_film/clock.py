"""Film frame -> source position. Everything runs at the speed of the recording; a few stretches are 1 % longer or shorter so that the kills meet the beat (40 frames)."""
import numpy as np
SONG0=18.7237; N=3840
#      F from, to, source at F from, step, scene
SEG=[(0,320,58.,1.,'A'),(320,660,378.,336/340,'A'),(660,760,714.,1.,'A'),(760,1180,875.,1.,'C'),(1180,1420,1303.,238/240,'D'),(1420,1520,1541.,1.,'D'),(1520,1880,1675.,1.,'E'),(1880,2000,2050.,1.,'F'),(2000,2290,2170.,286/290,'F'),(2290,2524,2456.,1.,'F'),(2524,2940,3089.,1.,'G'),(2940,3140,3532.,1.,'H'),(3140,3440,3732.,296/300,'H'),(3440,3534,4028.,1.,'H')]
KILL=dict(k1=320,k2=660,k3=1080,k4=1420,k5=1720,k6=2000,k7=2290,k8=2840,k9=3140,k10=3440)
KSRC=dict(k1=378,k2=714,k3=1195,k4=1541,k5=1875,k6=2170,k7=2456,k8=3405,k9=3732,k10=4028)
KPOS=dict(k1=(599,604),k2=(990,529),k3=(923,567),k4=(1016,548),k5=(904,529),k6=(967,518),k7=(979,529),k8=(811,604),k9=(979,548),k10=(1016,492))
CUTS=[760,1180,1520,1880,2524,2940,3520]
def src(F):
    for a,b,s,r,n in SEG:
        if a<=F<b: return s+(F-a)*r,n
    return None,'Z'
if __name__=='__main__':
    for k,F in KILL.items(): print(k,F,'beat %.2f'%(F/40),src(F),KSRC[k],'song %.2f'%(SONG0+F/60))
    print('joins',[(a,src(a-1),src(a)) for a in CUTS if a<3520])
