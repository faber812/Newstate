"""Both cameras of the same fight solved in one place.  python trk2.py name threads  -> trk/name/rec
Pictures: mine 1920x884 (unstretched), his 1080x942 window of the recording."""
import sys,os,cv2,numpy as np,shutil,time,subprocess; sys.path[:0]=['projects/bad05','.']
from sheet import rd
import pycolmap
name,th=sys.argv[1],int(sys.argv[2]); A=[tuple(map(int,r.split(':'))) for r in sys.argv[3].split(',')]; B=[tuple(map(int,r.split(':'))) for r in sys.argv[4].split(',')]
D=f'projects/bad05/trk/{name}'; shutil.rmtree(D,ignore_errors=True); t=time.time()
for c in 'ab': os.makedirs(f'{D}/i/{c}'); os.makedirs(f'{D}/m/{c}')
# interface of my screen, in 1920x1080
HA=[(120,0,470,70),(600,0,1320,135),(470,85,640,140),(970,85,1130,140),(1830,100,1905,410),(120,435,570,600),(50,525,320,705),(1155,325,1255,435),(1045,455,1145,650),(1180,505,1440,645),(1385,405,1470,495),(1580,395,1685,530),(1525,490,1620,600),(1700,535,1780,625),(1600,845,1790,1060),(120,910,1500,1080),(725,815,890,1050),(915,820,1180,925),(510,795,615,915),(685,635,1235,745),(1670,0,1830,105),(860,190,1060,270)]
def mine(i):
    m=np.zeros((1080,1920),np.uint8)
    for x0,y0,x1,y1 in HA: m[y0:y1,x0:x1]=255
    ads=(228<=i<=418) or (616<=i<=685)
    if ads: m[345:1080,770:1150]=255; m[620:1080,740:1190]=255
    if i>=616 and i<=685: m[690:1080,0:640]=255; m[780:1080,0:1300]=255; m[330:760,540:1400]=255
    if not ads: m[590:1080,500:1260]=255
    if 486<=i<=530 or 560<=i<=615: m[520:1000,180:1300]=255
    return m
HB=[(0,0,884,58),(330,58,660,175),(0,255,110,410),(120,620,220,760),(110,780,260,900),(300,780,590,885),(0,875,884,942),(560,215,640,310),(590,430,790,580),(560,370,660,430),(640,70,800,110),(770,600,860,720)]
def his(i):
    m=np.zeros((942,884),np.uint8)
    for x0,y0,x1,y1 in HB: m[y0:y1,x0:x1]=255
    if i<1182: m[530:942,250:600]=255; m[380:942,360:600]=255
    elif i<1381: m[500:942,60:720]=255; m[430:942,0:720]=255 if i>1300 else m[430:942,0:720]
    else: m[430:942,150:760]=255
    return m
n=0
for a,b,s in A:
    for i,f in rd(a,b,s,1920,884): cv2.imwrite(f'{D}/i/a/{i:05d}.png',f,[cv2.IMWRITE_PNG_COMPRESSION,1]); m=cv2.resize(mine(i),(1920,884),interpolation=cv2.INTER_NEAREST); cv2.imwrite(f'{D}/m/a/{i:05d}.png.png',255-m); n+=1
L='/root/.studio/hlg_sdr.cube'
for a,b,s in B:
    for i,f in rd(a,b,s,2346,1080): g=f[66:1008,633:1713]; cv2.imwrite(f'{D}/i/b/{i:05d}.png',g,[cv2.IMWRITE_PNG_COMPRESSION,1]); m=cv2.resize(his(i),(1080,942),interpolation=cv2.INTER_NEAREST); cv2.imwrite(f'{D}/m/b/{i:05d}.png.png',255-m); n+=1
eo=pycolmap.FeatureExtractionOptions(); eo.num_threads=th; eo.sift.max_num_features=3000; eo.sift.first_octave=0; eo.sift.peak_threshold=.003; eo.use_gpu=False
ro=pycolmap.ImageReaderOptions(); ro.mask_path=D+'/m'; ro.camera_model='SIMPLE_PINHOLE'
pycolmap.extract_features(D+'/db.db',D+'/i',camera_mode=pycolmap.CameraMode.PER_FOLDER,reader_options=ro,extraction_options=eo,device=pycolmap.Device.cpu); print(n,'features %.0fs'%(time.time()-t),flush=True)
