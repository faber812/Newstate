# joins baked into the recording: change of the picture, blur and repeats per frame at 60 a second
import numpy as np,cv2; from studio.video import frames
g0=None; D=[]; S=[]; B=[]
for f in frames('projects/ny27/src.mp4',320,180,0,4170,fps=60):
    g=cv2.cvtColor(f,cv2.COLOR_RGB2GRAY).astype(np.float32); D.append(0 if g0 is None else float(np.abs(g-g0).mean())); S.append(float(cv2.Laplacian(g,cv2.CV_32F).var())); B.append(float(g.mean())); g0=g
D,S,B=map(np.array,(D,S,B)); np.savez('projects/ny27/tmp/joins.npz',D=D,S=S,B=B); print('frames',len(D),'repeats',int((D[1:]<.08).sum()))
med=np.array([np.median(D[max(0,i-9):i+10]) for i in range(len(D))]); c=[i for i in range(1,len(D)) if D[i]>17 and D[i]>2.*med[i]]
G=[]
for i in c:
    if G and i-G[-1][-1]<=4: G[-1].append(i)
    else: G.append([i])
print('hard changes',[(g[0],g[-1],round(float(D[g].max()),1)) for g in G])
ms=np.array([np.median(S[max(0,i-40):i+41]) for i in range(len(S))]); q=[i for i in range(len(S)) if S[i]<.38*ms[i]]
G=[]
for i in q:
    if G and i-G[-1][1]<=3: G[-1][1]=i
    else: G.append([i,i])
print('blurred runs',[tuple(g) for g in G])
