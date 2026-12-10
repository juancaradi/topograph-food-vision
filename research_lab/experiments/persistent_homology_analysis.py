"""Reusable persistence and semantic connectivity descriptors."""
import numpy as np
from scipy.spatial.distance import cdist
from tgfv.topology import cubical,finite

def summary(ds):
    out={}
    for k,d in enumerate(ds):
        lifetimes=np.diff(finite(d),axis=1).ravel(); out.update({f'H{k}_finite':len(lifetimes),f'H{k}_essential':int(np.isinf(d[:,1]).sum()),f'H{k}_max':float(lifetimes.max(initial=0)),f'H{k}_total':float(lifetimes.sum())})
    return out

def h0(D):
    # Exact MST via Kruskal, including zero-distance duplicate vertices.
    n=len(D); parent=list(range(n)); bars=[]
    def root(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for d,i,j in sorted((float(D[i,j]),i,j) for i in range(n) for j in range(i+1,n)):
        a,b=root(i),root(j)
        if a==b: continue
        parent[a]=b; bars.append((0.,d))
        if len(bars)==n-1: break
    return np.array(bars+([(0.,np.inf)] if n else []),float).reshape(-1,2)

def family_features(z,txt):
    D=cdist(np.vstack([z,txt]),np.vstack([z,txt])); reach=D[0].copy()
    # Minimax connectivity from region, restricted to family.
    for k in range(len(D)): D=np.minimum(D,np.maximum(D[:,k,None],D[None,k,:]))
    v=np.sort(D[0,1:]); direct=reach[1:]; n=len(v)
    return dict(first=float(v[0]),majority=float(v[max(0,int(np.ceil(n*2/3))-1)]),full=float(v[-1]),direct_mean=float(direct.mean()),mean_cosine=float((txt@z).mean()),family_size=n)
