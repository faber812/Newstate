"""Looks shared by the scenes: white(rgb uint8) -> the paper world's look of a game picture, linear float."""
import numpy as np,cv2
lin=lambda a:(np.clip(a,0,255)/255.).astype(np.float32)**2.2
def srgb(a): a=np.where(a>.72,.72+.28*(1-np.exp(-(a-.72)/.28)),a); return np.clip(a,0,1)**(1/2.2)*255
def white(im,amt=1.,hi=.95,lo=(.30,.28,.40)):
    """clay: large light and dark areas become equal, only shape and edges stay"""
    g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype(np.float32)/255; g=np.sqrt(np.maximum(g,0)+.002); k=im.shape[1]/1920; b=cv2.GaussianBlur(g,(0,0),26*k); d=g-b; s=np.sqrt(cv2.GaussianBlur(d*d,(0,0),40*k))+.05; t=np.clip(.74+.17*d/s*np.clip(s/.09,.6,1.2)+.16*(b-.5),0,1); t=t*t*(3-2*t); lo=np.float32(lo); w=np.float32([hi,hi*.985,hi*1.02]); return (lo+(w-lo)*t[...,None])*amt
