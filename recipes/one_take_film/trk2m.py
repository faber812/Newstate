"""matching and solving for trk2.  python trk2m.py name threads"""
import sys,time,shutil,os,pycolmap
name,th=sys.argv[1],int(sys.argv[2]); D=f'projects/bad05/trk/{name}'; t=time.time()
db=pycolmap.Database.open(D+'/db.db') if hasattr(pycolmap.Database,'open') else pycolmap.Database(D+'/db.db')
im=db.read_all_images(); cams={c.camera_id:c for c in db.read_all_cameras()}
for c in cams.values():
    c.params=[1004.,960,442] if c.width==1920 else [957.,511,483]; c.has_prior_focal_length=True; db.update_camera(c)
N=sorted(x.name for x in im); db.close()
a=[x for x in N if x[0]=='a']; b=[x for x in N if x[0]=='b']; P=set()
for L in (a,b):
    for i in range(len(L)):
        for k in (1,2,3,4,6,9,13,18): 
            if i+k<len(L): P.add((L[i],L[i+k]))
fa=lambda s:int(s[2:7])
for x in a:
    for y in b:
        if fa(x)%8<2 and fa(y)%8<2 and (fa(x)>=424): P.add((x,y))
open(D+'/pairs.txt','w').write('\n'.join('%s %s'%p for p in sorted(P))); print(len(P),'pairs')
mo=pycolmap.FeatureMatchingOptions(); mo.num_threads=th; mo.use_gpu=False
po=pycolmap.ImportedPairingOptions(); po.match_list_path=D+'/pairs.txt'
pycolmap.match_image_pairs(D+'/db.db',matching_options=mo,pairing_options=po,device=pycolmap.Device.cpu); print('matches %.0fs'%(time.time()-t),flush=True)
import numpy as np
db=pycolmap.Database.open(D+'/db.db') if hasattr(pycolmap.Database,'open') else pycolmap.Database(D+'/db.db'); nm={x.image_id:x.name for x in db.read_all_images()}
ids,tv=db.read_two_view_geometries(); X=[]
for (i,j),g in zip(ids,tv) if not isinstance(ids[0],int) else []: 
    if nm[i][0]!=nm[j][0]: X.append((len(g.inlier_matches),nm[i],nm[j]))
X.sort(reverse=True); print('across',len([x for x in X if x[0]>=15]),X[:25]); db.close()
