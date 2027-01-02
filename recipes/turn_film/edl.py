"""The whole film: 64 beats after the first kill.  Film frame i, recorded frame src = i + offset.  Beat u lies on frame F(u); every fourth is a bar."""
BEAT=44.302; F=lambda u:127.70+BEAT*u; N=3003; B=lambda u:int(round(F(u)))
# name, first film frame, last (not included), offset or name of the made scene
SEG=[('piece',0,438,'piece'),('S5',438,B(8),2419),('S6',B(8),B(12),2670),('S3',B(12),B(16),178),('walls',B(16),B(20),'walls'),('S4',B(20),B(24),563),('S1',B(24),B(30),-1029),('S7',B(30),B(38),2266),('S2',B(38),B(40),-1215),('time',B(40),B(43),'time'),('S2b',B(43),B(46),-1347),('S8',B(46),2577,1937),('end',2577,N,'end')]
KILLS=dict(K5=(0,1911),K6=(4,2724),K7=(10,3241),K3=(15,970),K4=(22,1665),K1=(26,251),K8=(36,3989),K2=(40,685),K9=(52,4368))
SONG_T=lambda t:137.299+.87379*t                       # place in the full song while the start runs on
JUMP=40; BAR=2.58068; BAR0=2.3825                       # on beat 40 the chorus begins again: bar 47 of the song
def seg(i):
    for s in SEG:
        if s[1]<=i<s[2]: return s
def src(i):
    s=seg(i); return None if isinstance(s[3],str) else i+s[3]
if __name__=='__main__':
    for n,a,b,o in SEG: print('%-6s %5d..%-5d %5.2f..%5.2f s'%(n,a,b,a/60,b/60),'made' if isinstance(o,str) else 'src %d..%d'%(a+o,b+o-1))
    for k,(u,s) in KILLS.items(): print(k,'beat',u,'%.2f s'%(F(u)/60),'src',s,'->',next((s-o for n,a,b,o in SEG if not isinstance(o,str) and a<=s-o<=b),None))
