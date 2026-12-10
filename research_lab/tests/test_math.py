import numpy as np
from tgfv.topology import cubical,bottleneck,rips
from tgfv.graphons import kernel,neighborhood

def test_cubical_ring():
    f=np.ones((5,5)); f[1:4,1:4]=0; f[2,2]=1
    d,crit=cubical(f,pairs=True);assert np.any(np.all(np.isclose(d[1],[0,1]),axis=1));assert len(crit[1])==len(d[1]);assert np.isinf(d[0][:,1]).sum()==1

def test_rips_square():
    from scipy.spatial.distance import cdist
    x=np.array([[0,0],[1,0],[1,1],[0,1]]);d=rips(cdist(x,x));assert np.allclose(d[1],[[1,2**.5]])

def test_bottleneck():
    assert np.isclose(bottleneck(np.array([[0.,2.]]),np.empty((0,2))),1.)
    assert np.isclose(bottleneck(np.array([[0.,2.]]),np.array([[0.,1.8]])),.2)

def test_graphon():
    p=np.random.default_rng(2).random((12,2));a=kernel(p,sigma_g=.2);b=kernel(p,sigma_g=.25);assert np.max(abs(neighborhood(a)-neighborhood(b)))<=2*np.max(abs(a-b))+1e-8
