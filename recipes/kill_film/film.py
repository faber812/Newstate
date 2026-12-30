"""The cut of film 2. Beat k starts at film frame 36k+1 (100 BPM, 60 fps). SC[scene] = (first film frame, last+1, [(film frame, source frame)...]).
python film.py base c5 [c6 ...]   -> tmp/base/c5/NNNNNN.png only for frames that RIFE has to make; whole source frames are read from the recording.
src(k) gives for a film frame: ('x', n) = source frame n as it is, ('m', a, b) = mean of two, ('r', x) = made at x."""
import sys,os,numpy as np; sys.path[:0]=['projects/film02','.']
SRC='projects/drop01/src.mp4'; B=lambda k:int(round(36*k+1)); END=B(116)
SC=dict(
 c1=(217,B(19),[(217,0),(511,294),(541,318,.78)]),
 c2=(B(19),B(25),[(685,385),(801,501),(829,506.5),(843,512),(900,569)]),
 c3=(B(25),B(33),[(901,617),(1009,725),(1098,726),(1189,817)]),
 c4=(B(33),B(43),[(1189,840),(1261,912),(1333,1056),(1405,1128),(1445,1168),(1477,1182),(1487,1187),(1501,1201),(1549,1225)]),
 c5=(B(43),B(52),[(1549,1252),(1727,1430),(1765,1442),(1819,1448),(1873,1501)]),
 c6=(B(52),B(61),[(1873,1530),(2088,1745),(2124.99,1756),(2125,1757),(2127,1759),(2197,1794)]),
 c7=(B(61),B(69),[(2197,1838),(2413,2054),(2428,2069),(2440,2070.7),(2485,2071.2)]),
 c8=(B(69),B(75),[(2485,2099),(2557,2171),(2645,2190),(2655,2200),(2679,2212),(2701,2234)]),
 c9=(B(75),B(81),[(2701,2270),(2731,2330),(2845,2444),(2857,2450),(2865,2458),(2917,2471)]),
 c10=(B(81),B(86),[(2917,2517),(3025,2625),(3049,2640),(3097,2688)]),
 c11=(B(86),B(93),[(3097,2715),(3245,2863),(3277,2872),(3301,2880),(3349,2928)]),
 c12=(B(93),B(99),[(3349,2953),(3461,3065),(3493,3074),(3517,3082),(3565,3130)]),
 c13=(B(99),B(107),[(3565,3175),(3725,3335),(3745,3344),(3781,3357),(3853,3429)]))
KILL=dict(c1=541,c2=829,c3=1081,c4=1477,c5=1765,c6=2125,c7=2413,c8=2629,c9=2845,c10=3025,c11=3277,c12=3493,c13=3745)
WAVES={B(25):('c2','c3',8),B(43):('c4','c5',8),B(61):('c6','c7',8),B(81):('c9','c10',9),B(93):('c11','c12',9),B(107):('c13',None,10)}   # cut: outgoing, incoming, half length
SKIP=((541,685),(1009,1098),(2557,2645))                                       # made elsewhere: the bloom, the two bullets
def scene(k):
    for n,(a,b,_) in SC.items():
        if a<=k<b: return n
def times(n):
    """source position (in frames) of every film frame of the scene. Whole-speed parts stay whole; the rest is a smooth curve that meets them at their speed."""
    a,b,K=SC[n]; f=np.arange(a,b); o=np.zeros(len(f)); X=[q[0] for q in K]; Y=[q[1] for q in K]; d=np.diff(Y)/np.diff(X); one=[min(abs(v-u) for u in (.25,.5,1,2))<1e-6 for v in d]; m=[]
    for i in range(len(K)):
        if len(K[i])>2: m.append(K[i][2]); continue
        l=d[i-1] if i else d[0]; r=d[i] if i<len(d) else d[-1]
        if i and one[i-1]: m.append(l)
        elif i<len(d) and one[i]: m.append(r)
        else: m.append(0 if l*r<=0 else 2*l*r/(l+r))
    for j,q in enumerate(f):
        i=int(np.clip(np.searchsorted(X,q+1e-9,'right')-1,0,len(d)-1)); h=X[i+1]-X[i]; u=(q-X[i])/h
        if one[i]: o[j]=Y[i]+d[i]*(q-X[i]); continue
        s=lambda v:np.clip(v,0,3*max(d[i],1e-6)) if d[i]>0 else 0; o[j]=Y[i]*(1+2*u)*(1-u)**2+h*s(m[i])*u*(1-u)**2+Y[i+1]*u*u*(3-2*u)+h*s(m[i+1])*u*u*(u-1)
    return f,o
_T={}
def src(k):
    n=scene(k)
    if n is None: return None
    if n not in _T: _T[n]=times(n)
    f,o=_T[n]; j=int(k-f[0]); x=o[j]; r=round(x)
    if k!=int(k): x=(o[j]+(o[j+1] if j+1<len(o) else 2*o[j]-o[j-1]))/2; r=round(x)
    if n=='c4' and 1261<=k<1333 or n=='c9' and 2701<=k<2731: return ('m',int(r),int(r)+1)
    if abs(x-r)<.045 and not (j and k==int(k) and abs(o[j-1]-r)<.045 and x-o[j-1]>.03): return ('x',int(r))      # in slow motion only one frame may take the recorded picture, or it repeats
    return ('r',float(x))
if __name__=='__main__':
    if sys.argv[1]=='list':
        for n in SC:
            f,o=times(n); q=[src(k) for k in f]; print(n,f[0],f[-1],'source %.2f-%.2f s'%(o[0]/60,o[-1]/60),'made',sum(x[0]=='r' for x in q),'backwards',int((np.diff(o)<-1e-6).sum()),'speed at the kill %.2f'%((o[min(KILL[n]-f[0]+1,len(o)-1)]-o[KILL[n]-f[0]]) if KILL[n]>=f[0] else 0))
    if sys.argv[1]=='half':
        from studio.retime import retime
        for c in map(int,sys.argv[2:] or WAVES):
            a,b,h=WAVES[c]
            for n,q in ((a,[c-h+i+.5 for i in range(h)]),(b,[c+i+.5 for i in range(h)])):
                if n is None: continue
                d=f'projects/film02/tmp/base/{n}'; os.makedirs(d+'/h',exist_ok=True); q=[k for k in q if src(k)[0]=='r' and not os.path.exists(f'{d}/h/{int(k*2):06d}.png')]; t=d+f'/h/t{c}'
                if not q: continue
                retime(SRC,[src(k)[1]/60 for k in q],t,(1920,1080),jobs=int(os.environ.get('JOBS',2)))
                for i,k in enumerate(q): os.replace(f'{t}/{i:06d}.png',f'{d}/h/{int(k*2):06d}.png')
    if sys.argv[1]=='base':
        from studio.retime import retime; import shutil,glob
        for n in sys.argv[2:]:
            f,o=times(n); d=f'projects/film02/tmp/base/{n}'; os.makedirs(d,exist_ok=True); q=[int(k) for k in f if src(k)[0]=='r' and not any(a<=k<b for a,b in SKIP) and not os.path.exists(f'{d}/{k:06d}.png')]
            if not q: print(n,'nothing to make'); continue
            t=f'{d}/t{os.getpid()}'; retime(SRC,[src(k)[1]/60 for k in q],t,(1920,1080),jobs=int(os.environ.get('JOBS',2))); [os.replace(f'{t}/{i:06d}.png',f'{d}/{k:06d}.png') for i,k in enumerate(q)]; shutil.rmtree(t)
