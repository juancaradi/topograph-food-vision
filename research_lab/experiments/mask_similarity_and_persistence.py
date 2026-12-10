import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from tgfv.topology import cubical

def iou(a,b):
    u=(a|b).sum(); return float((a&b).sum()/u) if u else 1.

def diagrams(m, resolution=40):
    # Distance filtration on original grid, resampled for reference solver.
    f=(distance_transform_edt(~m)-distance_transform_edt(m))/max(m.shape)
    h,w=m.shape; scale=min(1,resolution/max(h,w))
    if scale<1: f=np.asarray(Image.fromarray(f.astype('float32')).resize((max(1,round(w*scale)),max(1,round(h*scale))),Image.Resampling.BILINEAR),float)
    return cubical(f)
