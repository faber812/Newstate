"""Camera of the first second of the drive, fixed lens: python track0.py from_frame to_frame step out"""
import sys,os,cv2,numpy as np,shutil,time,pycolmap
a,b,st,D=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; S='projects/film02/lab/dive/'; shutil.rmtree(D,ignore_errors=True); os.makedirs(D+'/i'); os.makedirs(D+'/m'); t=time.time(); m=cv2.imread(S+'mask.png',0); m[:140]=0   # clouds move by themselves
if m.mean()<128 and m[300,300]==0: m=255-m
m[:140]=0; F=[]
from studio.video import frames
for k,f in enumerate(frames('projects/drop01/src.mp4',1920,880,a/60,b-a,fps=60)):
    if k%st==0: n=f'{a+k:05d}.png'; cv2.imwrite(f'{D}/i/{n}',f[...,::-1]); cv2.imwrite(f'{D}/m/{n}.png',m)
eo=pycolmap.FeatureExtractionOptions(); eo.num_threads=3; eo.sift.max_num_features=4000; eo.sift.first_octave=0; eo.sift.peak_threshold=.0025; eo.use_gpu=False
ro=pycolmap.ImageReaderOptions(); ro.mask_path=D+'/m'; ro.camera_model='SIMPLE_PINHOLE'; ro.camera_params='987,960,440'
pycolmap.extract_features(D+'/db.db',D+'/i',camera_mode=pycolmap.CameraMode.SINGLE,reader_options=ro,extraction_options=eo,device=pycolmap.Device.cpu); print('features %.0fs'%(time.time()-t),flush=True)
mo=pycolmap.FeatureMatchingOptions(); mo.num_threads=3; mo.use_gpu=False; po=pycolmap.SequentialPairingOptions(); po.overlap=8; po.quadratic_overlap=False
pycolmap.match_sequential(D+'/db.db',matching_options=mo,pairing_options=po,device=pycolmap.Device.cpu); print('matches %.0fs'%(time.time()-t),flush=True)
io=pycolmap.IncrementalPipelineOptions(); io.num_threads=3; io.ba_refine_principal_point=False; io.ba_refine_focal_length=False; io.multiple_models=False; io.min_model_size=8; io.mapper.init_min_tri_angle=3; io.mapper.abs_pose_min_num_inliers=15; io.mapper.abs_pose_min_inlier_ratio=.15
r=pycolmap.incremental_mapping(D+'/db.db',D+'/i',D+'/rec',io)
for i,q in r.items():
    print('MODEL',i,'images',q.num_reg_images(),'points',q.num_points3D(),'error %.2f'%q.compute_mean_reprojection_error()); im=sorted(q.images.values(),key=lambda i:i.name); C=np.array([x.projection_center() for x in im]); print('steps',np.linalg.norm(np.diff(C,axis=0),axis=1).round(3))
print('DONE %.0fs'%(time.time()-t),flush=True)
