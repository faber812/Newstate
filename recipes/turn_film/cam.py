"""Geometry of the recorded camera. A picture point (x,y of 1920x1080) is the ray ((x-960)/f,(y-540)/(f*RY),1); d = yaw(pitch(ray)), x right, y down, z forward; pitch > 0 looks up. Angles in degrees."""
import numpy as np
RY=1080/1768*2.0           # the picture is stretched upwards: 1768 rows became 1080, 3840 columns became 1920
def rot(yaw,pitch,roll=0.):
    a,b,c=np.radians([yaw,pitch,roll]); Y=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]); P=np.array([[1,0,0],[0,np.cos(b),-np.sin(b)],[0,np.sin(b),np.cos(b)]]); R=np.array([[np.cos(c),-np.sin(c),0],[np.sin(c),np.cos(c),0],[0,0,1]]); return Y@P@R
def Kmat(f,w=1920,h=1080): s=w/1920; t=h/1080; return np.array([[f*s,0,w/2],[0,f*RY*t,h/2],[0,0,1]],float)
def H(R1,f1,R2,f2,w=1920,h=1080):
    """homography that takes points of picture 1 to picture 2"""
    return Kmat(f2,w,h)@R2.T@R1@np.linalg.inv(Kmat(f1,w,h))
