"""My camera alone over a stretch of frames.  python trk0.py name a b step threads   -> trk/name/rec"""
import sys,os,cv2,numpy as np,shutil,time,json; sys.path[:0]=['projects/bad05','.']
from sheet import rd
import pycolmap
name,a,b,s,th=sys.argv[1],*map(int,sys.argv[2:6]); D=f'projects/bad05/trk/{name}'; shutil.rmtree(D,ignore_errors=True); t=time.time(); os.makedirs(D+'/i/a'); os.makedirs(D+'/m/a')
HUD=[(40,0,480,70),(600,0,1320,135),(1180,85,1330,130),(735,80,1185,262),(1660,0,1760,60),(1820,70,1920,500),(40,520,330,710),(360,670,690,860),(1050,470,1145,660),(1180,505,1440,700),(590,270,670,350),(1160,335,1260,435),(1590,390,1720,540),(1490,520,1790,700),(1450,710,1620,900),(1340,870,1470,960),(120,880,1500,1080),(1480,900,1600,1060),(1600,830,1790,1070),(560,560,1290,1080),(1240,900,1310,1080),(1440,420,1620,520)]
m=np.zeros((1080,1920),np.uint8)
for x0,y0,x1,y1 in HUD: m[y0:y1,x0:x1]=255
m=cv2.resize(m,(1920,884),interpolation=cv2.INTER_NEAREST); N=[]
for i,f in rd(a,b,s,1920,884): cv2.imwrite(f'{D}/i/a/{i:05d}.png',f,[cv2.IMWRITE_PNG_COMPRESSION,1]); cv2.imwrite(f'{D}/m/a/{i:05d}.png.png',255-m); N.append(f'a/{i:05d}.png')
eo=pycolmap.FeatureExtractionOptions(); eo.num_threads=th; eo.sift.max_num_features=4000; eo.sift.first_octave=0; eo.sift.peak_threshold=.002; eo.use_gpu=False
ro=pycolmap.ImageReaderOptions(); ro.mask_path=D+'/m'; ro.camera_model='SIMPLE_PINHOLE'; ro.camera_params='1004,960,442'
pycolmap.extract_features(D+'/db.db',D+'/i',camera_mode=pycolmap.CameraMode.PER_FOLDER,reader_options=ro,extraction_options=eo,device=pycolmap.Device.cpu); print(len(N),'features %.0fs'%(time.time()-t),flush=True)
P=set()
for i in range(len(N)):
    for k in (1,2,3,4,6,9,13,18,24):
        if i+k<len(N): P.add((N[i],N[i+k]))
open(D+'/pairs.txt','w').write('\n'.join('%s %s'%p for p in sorted(P))); mo=pycolmap.FeatureMatchingOptions(); mo.num_threads=th; mo.use_gpu=False; po=pycolmap.ImportedPairingOptions(); po.match_list_path=D+'/pairs.txt'; pycolmap.match_image_pairs(D+'/db.db',matching_options=mo,pairing_options=po,device=pycolmap.Device.cpu); print('matches %.0fs'%(time.time()-t),flush=True)
os.makedirs(D+'/rec'); io=pycolmap.IncrementalPipelineOptions(); io.num_threads=th; io.ba_refine_principal_point=False; io.ba_refine_focal_length=False; io.ba_refine_extra_params=False; io.multiple_models=True; io.max_num_models=3; io.min_model_size=8; io.mapper.init_min_tri_angle=1.5; io.mapper.abs_pose_min_num_inliers=20; io.mapper.abs_pose_min_inlier_ratio=.2
r=pycolmap.incremental_mapping(D+'/db.db',D+'/i',D+'/rec',io)
for i,q in r.items(): n=sorted(x.name for x in q.images.values()); print('MODEL',i,q.num_reg_images(),n[:1],n[-1:],'points',q.num_points3D(),'error %.2f'%q.compute_mean_reprojection_error())
print('DONE %.0fs'%(time.time()-t),flush=True)
