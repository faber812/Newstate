"""Like track4, but free view and aiming are two cameras.  python track5.py name threads t:a:b:step ... s:a:b:step ...   (t = free view, s = through the sight; any other letter = one more camera)"""
import sys,os,cv2,numpy as np,shutil,time; sys.path[:0]=['projects/edit04','.']
from sheet import rd
import pycolmap
name,th=sys.argv[1],int(sys.argv[2]); D=f'projects/edit04/trk/{name}'; shutil.rmtree(D,ignore_errors=True); t=time.time()
kind='zone' if name.endswith('z') else 'plain'
m=cv2.resize(np.load(f'projects/edit04/cl/tc_{kind}.npz')['big'],(1920,884),interpolation=cv2.INTER_NEAREST); m=cv2.dilate(m,np.ones((9,9),np.uint8))
for x0,y0,x1,y1 in ((60,340,690,540),(600,520,1320,620),(100,790,1240,884),(560,0,1270,75),(640,120,1290,260),(905,330,1010,420)): m[y0:y1,x0:x1]=255
n=0
for r in sys.argv[3:]:
    g,a,b,s=r.split(':'); os.makedirs(f'{D}/i/{g}',exist_ok=True); os.makedirs(f'{D}/m/{g}',exist_ok=True); q=m.copy(); x0,y0,x1,y1=(690,400,1010,884) if g=='t' else (690,330,1260,884); q[y0:y1,x0:x1]=255
    if name=='b5' and g=='t': q[280:535,700:1140]=255
    if name=='b5' and g=='s': q[275:352,690:1140]=255; q[620:884,620:1200]=255; q[60:884,1180:1920]=255 if int(a)<2690 else q[60:884,1180:1920]
    for i,f in rd(int(a),int(b),int(s),1920,884): cv2.imwrite(f'{D}/i/{g}/{i:05d}.png',f,[cv2.IMWRITE_PNG_COMPRESSION,1]); cv2.imwrite(f'{D}/m/{g}/{i:05d}.png.png',255-q); n+=1
eo=pycolmap.FeatureExtractionOptions(); eo.num_threads=th; eo.sift.max_num_features=3000; eo.sift.first_octave=0; eo.sift.peak_threshold=.004; eo.use_gpu=False
ro=pycolmap.ImageReaderOptions(); ro.mask_path=D+'/m'; ro.camera_model='SIMPLE_PINHOLE'; ro.camera_params='984,960,442'
pycolmap.extract_features(D+'/db.db',D+'/i',camera_mode=pycolmap.CameraMode.PER_FOLDER,reader_options=ro,extraction_options=eo,device=pycolmap.Device.cpu); print(n,'features %.0fs'%(time.time()-t),flush=True)
mo=pycolmap.FeatureMatchingOptions(); mo.num_threads=th; mo.use_gpu=False
# neighbours in time over both cameras + a sparse net over the whole stretch
db=pycolmap.Database.open(D+'/db.db'); ims=sorted(((int(os.path.basename(x.name)[:5]),x.name) for x in db.read_all_images())); db.close(); N=[x[1] for x in ims]; P=set()
for i in range(len(N)):
    for j in range(i+1,min(i+8,len(N))): P.add((N[i],N[j]))
S=N[::6]
for i in range(len(S)):
    for j in range(i+1,len(S)): P.add((S[i],S[j]))
open(D+'/pairs.txt','w').write('\n'.join(a+' '+b for a,b in sorted(P))); po=pycolmap.ImportedPairingOptions(); po.match_list_path=D+'/pairs.txt'
pycolmap.match_image_pairs(D+'/db.db',matching_options=mo,pairing_options=po,device=pycolmap.Device.cpu); print('matches %.0fs'%(time.time()-t),flush=True)
io=pycolmap.IncrementalPipelineOptions(); io.num_threads=th; io.ba_refine_principal_point=False; io.multiple_models=True; io.max_num_models=3; io.min_model_size=10; io.mapper.init_min_tri_angle=3; io.mapper.abs_pose_min_num_inliers=15; io.mapper.abs_pose_min_inlier_ratio=.15
r=pycolmap.incremental_mapping(D+'/db.db',D+'/i',D+'/rec',io)
for i,q in r.items(): print('MODEL',i,'images',q.num_reg_images(),'of',n,'points',q.num_points3D(),'error %.2f'%q.compute_mean_reprojection_error(),'f',[round(float(c.params[0]),1) for c in q.cameras.values()],'missing',[x[0] for x in ims if x[1] not in {y.name for y in q.images.values()}][:60])
print('DONE %.0fs'%(time.time()-t),flush=True)
