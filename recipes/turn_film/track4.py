"""Camera path of stretches of the recording.  python track4.py name threads a:b:step a:b:step ...  -> trk/name/rec, poses in trk/name.npz (unstretched 1920x884 pictures)"""
import sys,os,cv2,numpy as np,shutil,time; sys.path[:0]=['projects/edit04','.']
from sheet import rd
import pycolmap
name,th=sys.argv[1],int(sys.argv[2]); D=f'projects/edit04/trk/{name}'; shutil.rmtree(D,ignore_errors=True); os.makedirs(D+'/i'); os.makedirs(D+'/m'); t=time.time()
m=cv2.resize(np.load('projects/edit04/cl/tc_plain.npz')['big'],(1920,884),interpolation=cv2.INTER_NEAREST); m=cv2.dilate(m,np.ones((9,9),np.uint8))
for x0,y0,x1,y1 in ((690,400,1010,884),(60,340,690,540),(600,520,1320,620),(100,790,1240,884),(560,0,1270,75),(640,120,1290,260),(905,330,1010,420)): m[y0:y1,x0:x1]=255
n=0
for r in sys.argv[3:]:
    a,b,s=map(int,r.split(':'))
    for i,f in rd(a,b,s,1920,884): cv2.imwrite(f'{D}/i/{i:05d}.png',f,[cv2.IMWRITE_PNG_COMPRESSION,1]); cv2.imwrite(f'{D}/m/{i:05d}.png.png',255-m); n+=1
eo=pycolmap.FeatureExtractionOptions(); eo.num_threads=th; eo.sift.max_num_features=3500; eo.sift.first_octave=0; eo.sift.peak_threshold=.004; eo.use_gpu=False
ro=pycolmap.ImageReaderOptions(); ro.mask_path=D+'/m'; ro.camera_model='SIMPLE_PINHOLE'; ro.camera_params='1008.9,960,442'
pycolmap.extract_features(D+'/db.db',D+'/i',camera_mode=pycolmap.CameraMode.SINGLE,reader_options=ro,extraction_options=eo,device=pycolmap.Device.cpu); print(n,'features %.0fs'%(time.time()-t),flush=True)
mo=pycolmap.FeatureMatchingOptions(); mo.num_threads=th; mo.use_gpu=False; po=pycolmap.SequentialPairingOptions(); po.overlap=8; po.quadratic_overlap=False
pycolmap.match_sequential(D+'/db.db',matching_options=mo,pairing_options=po,device=pycolmap.Device.cpu); print('matches %.0fs'%(time.time()-t),flush=True)
io=pycolmap.IncrementalPipelineOptions(); io.num_threads=th; io.ba_refine_principal_point=False; io.multiple_models=True; io.max_num_models=3; io.min_model_size=10; io.mapper.init_min_tri_angle=3; io.mapper.abs_pose_min_num_inliers=15; io.mapper.abs_pose_min_inlier_ratio=.15
r=pycolmap.incremental_mapping(D+'/db.db',D+'/i',D+'/rec',io)
for i,q in r.items(): print('MODEL',i,'images',q.num_reg_images(),sorted(int(x.name[:5]) for x in q.images.values())[::max(1,q.num_reg_images()-1)],'points',q.num_points3D(),'error %.2f'%q.compute_mean_reprojection_error(),'f',[round(c.params[0],1) for c in q.cameras.values()])
print('DONE %.0fs'%(time.time()-t),flush=True)
