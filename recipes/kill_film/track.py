"""Camera path of one stretch of the recording: python track.py name from to step [player box x0,y0,x1,y1 ...]  (pixels of the 1920x880 recording)"""
import sys,os,cv2,numpy as np,shutil,time; sys.path.insert(0,'.'); from studio.video import frames
import pycolmap
name,a,b,step=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); D=f'projects/film02/tmp/trk_{name}'; shutil.rmtree(D,ignore_errors=True); os.makedirs(D+'/i'); os.makedirs(D+'/m'); t=time.time()
z=np.load('projects/film02/tmp/hud.npz'); m=cv2.resize(z['fill'],(1920,880),interpolation=cv2.INTER_NEAREST); m=cv2.dilate(m,np.ones((7,7),np.uint8))
for x0,y0,x1,y1 in((675,560,935,880),(130,350,640,425),(620,540,1300,600),(130,825,1240,880),(560,90,1260,200)): m[y0:y1,x0:x1]=255
for q in sys.argv[5:]: x0,y0,x1,y1=[int(v) for v in q.split(',')]; m[y0:y1,x0:x1]=255
n0=int(round(a*60)); n1=int(round(b*60))
for k,f in enumerate(frames('projects/drop01/src.mp4',1920,880,max(a-.004,0),n1-n0,fps=60)):
    if k%step: continue
    n=f'{n0+k:05d}.png'; cv2.imwrite(f'{D}/i/{n}',f[...,::-1]); cv2.imwrite(f'{D}/m/{n}.png',255-m)
eo=pycolmap.FeatureExtractionOptions(); eo.num_threads=4; eo.sift.max_num_features=3000; eo.sift.first_octave=0; eo.sift.peak_threshold=.004; eo.use_gpu=False
ro=pycolmap.ImageReaderOptions(); ro.mask_path=D+'/m'; ro.camera_model='SIMPLE_PINHOLE'; ro.camera_params='1008.9,960,440'
pycolmap.extract_features(D+'/db.db',D+'/i',camera_mode=pycolmap.CameraMode.SINGLE,reader_options=ro,extraction_options=eo,device=pycolmap.Device.cpu); print('features %.0fs'%(time.time()-t),flush=True)
mo=pycolmap.FeatureMatchingOptions(); mo.num_threads=4; mo.use_gpu=False; po=pycolmap.SequentialPairingOptions(); po.overlap=7; po.quadratic_overlap=False
pycolmap.match_sequential(D+'/db.db',matching_options=mo,pairing_options=po,device=pycolmap.Device.cpu); print('matches %.0fs'%(time.time()-t),flush=True)
io=pycolmap.IncrementalPipelineOptions(); io.num_threads=4; io.ba_refine_principal_point=False; io.multiple_models=False; io.min_model_size=8; io.mapper.init_min_tri_angle=4; io.mapper.abs_pose_min_num_inliers=15; io.mapper.abs_pose_min_inlier_ratio=.15
r=pycolmap.incremental_mapping(D+'/db.db',D+'/i',D+'/rec',io)
for i,q in r.items(): print('MODEL',i,'images',q.num_reg_images(),'points',q.num_points3D(),'error %.2f'%q.compute_mean_reprojection_error(),'f',[c.params[0] for c in q.cameras.values()])
print('DONE %.0fs'%(time.time()-t),flush=True)
