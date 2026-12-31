"""Figures as single lines (one unit high), for bulbs on a wire. dots(text, step) -> points x,z (in heights) and wires"""
import numpy as np
def arc(cx,cy,rx,ry,a,b,n=90): t=np.radians(np.linspace(a,b,n)); return np.stack([cx+rx*np.cos(t),cy+ry*np.sin(t)],1)
def ln(*p): return np.array(p,float)
G={'0':[arc(.32,.5,.30,.5,90,450)],'1':[ln((.02,.76),(.26,1.),(.26,0.))],
 '2':[np.concatenate([arc(.30,.70,.28,.30,168,-38),ln((.02,0.),(.60,0.))])],
 '3':[np.concatenate([arc(.28,.755,.25,.245,155,-90),arc(.28,.27,.28,.27,88,-155)])],
 '4':[ln((.48,0.),(.48,1.),(.02,.28),(.66,.28))],
 '5':[np.concatenate([ln((.54,1.),(.12,1.),(.075,.56)),arc(.29,.315,.29,.315,118,-148)])],
 '6':[np.concatenate([ln((.44,1.)),arc(.30,.31,.29,.31,152,512)])],
 '7':[ln((.0,1.),(.58,1.),(.18,0.))],
 '8':[arc(.29,.76,.235,.24,-90,270),arc(.29,.26,.285,.26,90,-270)],
 '9':[np.concatenate([arc(.30,.69,.29,.31,-28,332),ln((.16,0.))])]}
def even(L,step):
    L=np.asarray(L); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(L,axis=0),axis=1))]; n=max(int(round(d[-1]/step)),2); s=np.linspace(0,d[-1],n+1); return np.stack([np.interp(s,d,L[:,0]),np.interp(s,d,L[:,1])],1)
def dots(text,step=.044,gap=.17):
    P=[]; E=[]; D=[]; x=0.; n=0
    for q,ch in enumerate(text):
        w=max(l[:,0].max() for l in G[ch])
        for l in G[ch]:
            e=even(l,step); closed=np.linalg.norm(e[0]-e[-1])<step*.5; e=e[:-1] if closed else e
            keep=[i for i in range(len(e)) if not len(P) or np.linalg.norm(np.array(P)-(e[i]+[x,0]),axis=1).min()>step*.62] if ch in '46889' and False else list(range(len(e)))
            P+=[e[i]+[x,0] for i in keep]; D+=[q]*len(keep); E+=[(n+i,n+i+1) for i in range(len(keep)-1)]+([(n+len(keep)-1,n)] if closed else []); n+=len(keep)
        x+=w+gap
    return np.array(P),np.array(E),np.array(D)
if __name__=='__main__':
    import cv2; I=np.zeros((260,1500,3),np.uint8); x=20
    for c in ('10','9','8','7','6','5','4','3','2','1','2027'):
        p,e,d=dots(c,.06); 
        for a,b in e: cv2.line(I,tuple(np.int32([x+p[a,0]*180,230-p[a,1]*180])),tuple(np.int32([x+p[b,0]*180,230-p[b,1]*180])),(60,60,60),1,16)
        for a in p: cv2.circle(I,tuple(np.int32([x+a[0]*180,230-a[1]*180])),4,(120,200,255),-1,16)
        x+=int((p[:,0].max()+.22)*180)
    cv2.imwrite('projects/ny27/tmp/str.jpg',I)
    p,e,d=dots('2027',.043); np.savez('projects/ny27/tmp/num.npz',P=p*.66,E=e,D=d); print('bulbs',len(p),'width',round(float(p[:,0].max()*.66),2))
