"""Which moment of the recording (A, frames 86-168) the closing picture shows at film frame F: 0.8 of real speed out of the window, then time almost stands, then it runs on into the first frame of the film."""
import numpy as np
BEAT=31.90735; B=lambda b:24+BEAT*b; FA,FE=3374,3642; OUT=B(112)
_sm=lambda u:u*u*(3-2*u)
def _v(F):
    if F<3396: return .8
    if F<3440: return .8+(.10-.8)*_sm((F-3396)/44)
    if F<OUT: return .10
    return .10+.90*_sm(min((F-OUT)/(FE-4-OUT),1))
_V=np.array([_v(F+.5) for F in range(FA,FE)]); _A=np.r_[0,np.cumsum(_V)]; _A=_A+(168.-_A[-1])          # frame FE is the first of the film: 168
def A(F): return float(np.interp(F,np.arange(FA,FE+1),_A))
if __name__=='__main__': print([(F,round(A(F),2)) for F in (3374,3396,3406,3420,3438,3440,3470,3502,3534,3566,3597,3610,3617,3627,3635,3641,3642)])
