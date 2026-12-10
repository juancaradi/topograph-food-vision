import numpy as np
from scipy.spatial.distance import cdist
from scipy.ndimage import zoom
from .topology import rips,descriptor


def kernel(points, features=None, sigma_g=.18, sigma_s=.25):
    p=np.asarray(points,float)
    if sigma_g<=0 or sigma_s<=0: raise ValueError('sigma positivo')
    d=cdist(p,p,'sqeuclidean')/(2*sigma_g**2)
    if features is not None: d+=cdist(features,features,'sqeuclidean')/(2*sigma_s**2)
    return np.exp(-d).astype(np.float32)


def neighborhood(W):
    return cdist(W,W)/np.sqrt(len(W))


def region_graph(mask,rgb,n=32,seed=7):
    xy=np.argwhere(mask); h,w=mask.shape
    if len(xy)==0: return np.zeros((0,0)),np.zeros((0,0)),[np.empty((0,2))]*2,np.zeros(25,np.float32)
    ix=np.random.default_rng(seed).choice(len(xy),min(n,len(xy)),replace=False); xy=xy[ix]
    points=xy/np.array([h,w]); f=rgb[xy[:,0],xy[:,1]].astype(float)/255
    W=kernel(points,f); R=neighborhood(W); ds=rips(R)
    degree=W.mean(1); vals=np.linalg.eigvalsh(W/len(W))
    desc=np.r_[descriptor(ds),W.mean(),degree.std(),np.quantile(degree,.25),np.quantile(degree,.75),vals[-1]].astype(np.float32)
    return W,R,ds,desc


def grid_graph(rgb,side=16):
    import cv2
    small=cv2.resize(rgb,(side,side),interpolation=cv2.INTER_AREA).astype(float)/255
    xy=np.indices((side,side)).reshape(2,-1).T/(side-1)
    return kernel(xy,small.reshape(-1,3),.13,.18)
