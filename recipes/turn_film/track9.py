"""The hill again: frames with the usual lens (folder a) and the frames of the change to the sight, each with its own lens.  -> trk/s9"""
import sys,os,cv2,numpy as np,shutil,time; sys.path[:0]=['projects/edit04','.']
from sheet import rd
from zone import dz
import pycolmap
D='projects/edit04/trk/s9'; th=3; shutil.rmtree(D,ignore_errors=True); os.makedirs(D); t=time.time()
m=cv2.resize(np.load('projects/edit04/cl/tc_plain.npz')['big'],(1920,884),interpolation=cv2.INTER_NEAREST); m=cv2.dilate(m,np.ones((9,9),np.uint8))
for x0,y0,x1,y1 in ((60,360,640,540),(100,790,1240,884),(560,0,1270,90),(905,330,1010,420),(520,250,980,300),(1250,280,1370,330)): m[y0:y1,x0:x1]=255
mp=m.copy(); mp[490:,470:1010]=255; mp[520:640,600:1320]=255; mz=m.copy(); mz[640:,700:900]=255
def put(k,f,sub,mk): os.makedirs(f'{D}/i/{sub}',exist_ok=True); os.makedirs(f'{D}/m/{sub}',exist_ok=True); cv2.imwrite(f'{D}/i/{sub}/{k:05d}.png',cv2.resize(dz(f),(1920,884),interpolation=cv2.INTER_AREA),[16,1]); cv2.imwrite(f'{D}/m/{sub}/{k:05d}.png.png',255-mk)
for r in ((4158,4196,4),(4378,4468,6)):
    for k,f in rd(*r,1920,1080): put(k,f,'a',mp)
for k in (4196,4197,4198,4199,4200,4202,4204):
    for k,f in rd(k,k+1,1,1920,1080): q=mz.copy(); q[640:,960:1320]=255 if k>4199 else q[640:,960:1320]; put(k,f,f'z{k}',q)
eo=pycolmap.FeatureExtractionOptions(); eo.num_threads=th; eo.sift.max_num_features=3500; eo.sift.first_octave=0; eo.sift.peak_threshold=.004; eo.use_gpu=False
ro=pycolmap.ImageReaderOptions(); ro.mask_path=D+'/m'; ro.camera_model='SIMPLE_PINHOLE'; ro.camera_params='980,960,442'
pycolmap.extract_features(D+'/db.db',D+'/i',camera_mode=pycolmap.CameraMode.PER_FOLDER,reader_options=ro,extraction_options=eo,device=pycolmap.Device.cpu); print('features %.0fs'%(time.time()-t),flush=True)
mo=pycolmap.FeatureMatchingOptions(); mo.num_threads=th; mo.use_gpu=False; pycolmap.match_exhaustive(D+'/db.db',matching_options=mo,device=pycolmap.Device.cpu); print('matches %.0fs'%(time.time()-t),flush=True)
io=pycolmap.IncrementalPipelineOptions(); io.num_threads=th; io.ba_refine_principal_point=False; io.multiple_models=True; io.max_num_models=3; io.min_model_size=10; io.mapper.init_min_tri_angle=3; io.mapper.abs_pose_min_num_inliers=15; io.mapper.abs_pose_min_inlier_ratio=.15
os.makedirs(D+'/rec'); r=pycolmap.incremental_mapping(D+'/db.db',D+'/i',D+'/rec',io)
for i,q in r.items(): print('MODEL',i,'images',q.num_reg_images(),sorted(int(os.path.basename(x.name)[:5]) for x in q.images.values()),'points',q.num_points3D(),'error %.2f'%q.compute_mean_reprojection_error(),'f',{j:round(c.params[0],1) for j,c in q.cameras.items()})
print('DONE %.0fs'%(time.time()-t),flush=True)
