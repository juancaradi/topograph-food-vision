import numpy as np
from experiments.region_correspondence import forest,pair_metrics

def test_forest_threshold():
    edges=[dict(i=0,j=1,affinity=.9),dict(i=1,j=2,affinity=.4)]
    g,e=forest(4,edges,.5);assert g==[[0,1],[2],[3]] and len(e)==1
    g,e=forest(4,edges);assert g==[[0,1,2],[3]] and len(e)==2

def test_containment():
    a=np.ones((4,4),bool);b=np.zeros((4,4),bool);b[:2,:2]=True
    assert pair_metrics(dict(mask=a,area=16),dict(mask=b,area=4))==(.25,1.,4)
