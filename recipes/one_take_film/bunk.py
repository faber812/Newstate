"""Plate of the bunker for the last flight: the window's upper half, which the recorded picture cuts off, comes from a moment when the whole window was seen."""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','projects/edit04','.']
from foot import scene
P='/home/user/Newstate/projects/bad05/'; W,H=1920,1080; QQ=460
A_=np.float32([[998.5,87.5],[1142,86.5],[1137,232],[998.5,229]]); B_=np.float32([[647.4,-82],[860.3,-79],[868.5,125.5],[674,131]]); IN=np.float32([[1004.5,96],[1135.5,93.5],[1130.5,224],[1004.5,220]])
HH=cv2.getPerspectiveTransform(A_,B_); POLY=cv2.perspectiveTransform(IN[None],HH)[0]
def warp():
    """canvas x -QQ..W+QQ, y -QQ..140"""
    s=scene(5360,feed=False,cap=False)[0]; y0=83; s=s[y0:420,560:1180]; T=np.array([[1,0,QQ],[0,1,QQ],[0,0,1.]])@HH@np.array([[1,0,560],[0,1,y0],[0,0,1.]]); return cv2.warpPerspective(s,T,(W+2*QQ,QQ+140),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
def plate(s,op):
    """s: cleaned recorded picture, op: its holes -> both with the window mended; top: the strip above the picture"""
    w=warp(); q=w[QQ:,QQ:QQ+W]; m=np.zeros((140,W),np.float32); m[:134,600:960]=1; ring=np.zeros_like(m); ring[96:128,560:640]=1; ring[96:128,890:1000]=1; g=s[:140][ring>0].mean(0)/np.maximum(q[ring>0].mean(0),1); print('window light',g.round(3),'glass',POLY.round(1).tolist()); w=w*g; q=w[QQ:,QQ:QQ+W]; e=cv2.copyMakeBorder(m,20,20,20,20,cv2.BORDER_CONSTANT); e[:20]=e[20:21]; e=cv2.GaussianBlur(e,(0,0),5)[20:-20,20:-20,None]; s=s.copy(); s[:140]=s[:140]*(1-e)+q*e; op=op.copy(); op[:134,610:950]=0; return s,op,w[:QQ]
