"""my frames in the film's look.  mine.py out.jpg cols w frame ... | a:b:step"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from sheet import rd
o,cols,w=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); K=[]
for r in sys.argv[4:]: K+=list(range(*map(int,r.split(':')))) if ':' in r else [int(r)]
h=w*9//16; O=[]; S=set(K); D={}
for k in sorted(S):
    pass
import itertools
L=sorted(S); G=[]
for k in L:
    if G and k-G[-1][-1]<40: G[-1].append(k)
    else: G.append([k])
for g in G:
    for k,f in rd(g[0],g[-1]+1,1,w,h):
        if k in S: D[k]=f.copy()
for k in K: a=D[k]; cv2.putText(a,str(k),(6,24),0,.8,(0,255,255),2); O.append(a)
while len(O)%cols: O.append(O[0]*0)
cv2.imwrite(o,np.vstack([np.hstack(O[i:i+cols]) for i in range(0,len(O),cols)]),[1,88])
