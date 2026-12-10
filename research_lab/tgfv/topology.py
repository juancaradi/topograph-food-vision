"""Finite cubical PH (closed squares, lower-star filtration); Rips over row distances.
GUDHI/Ripser optional accelerators; exact small-complex reference over F2.
"""
import itertools
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def reduce_complex(cells, maxdim=1, pairs=False):
    # (filtration, dimension, key, boundary keys, critical pixel index)
    cells.sort(key=lambda t: (t[0], t[1], t[2]))
    index = {c[2]: i for i,c in enumerate(cells)}
    reduced, births, matched = {}, [], set()
    out = [[] for _ in range(maxdim+1)]; critical = [[] for _ in out]
    for j,(death,dim,key,bd,pix) in enumerate(cells):
        col = {index[k] for k in bd}
        while col and max(col) in reduced:
            col ^= reduced[max(col)]
        if not col:
            births.append(j); continue
        i=max(col); reduced[i]=col; matched.add(i)
        birth, k, _, _, bp = cells[i]
        if k<=maxdim and death>birth+1e-10:
            out[k].append((birth,death)); critical[k].append((bp,pix))
    for i in births:
        b,k,_,_,bp=cells[i]
        if i not in matched and k<=maxdim:
            out[k].append((b,np.inf)); critical[k].append((bp,-1))
    result=[np.array(x,dtype=float).reshape(-1,2) for x in out]
    return (result,critical) if pairs else result


def cubical(field, pairs=False):
    """Sublevel of pixels as closed 2-cells; lower-dimensional faces enter at min incident pixel."""
    f=np.asarray(field,dtype=float)
    if f.ndim!=2 or not np.isfinite(f).all(): raise ValueError('Campo 2D finito requerido')
    if not pairs:
        try:
            import gudhi
        except ImportError: pass
        else:
            c=gudhi.CubicalComplex(top_dimensional_cells=f)
            c.persistence(homology_coeff_field=2)
            return [c.persistence_intervals_in_dimension(k) for k in (0,1)]
    h,w=f.shape; records={}
    def put(key,dim,bd,value,p):
        if key not in records or (value,p)<(records[key][0],records[key][4]):
            records[key]=(value,dim,key,bd,p)
    for y in range(h):
        for x in range(w):
            v=[(0,y,x),(0,y,x+1),(0,y+1,x),(0,y+1,x+1)]
            e=[(1,y,x),(1,y+1,x),(2,y,x),(2,y,x+1)]
            val=float(f[y,x]); p=y*w+x
            for a in v: put(a,0,(),val,p)
            for a,b in zip(e,[(v[0],v[1]),(v[2],v[3]),(v[0],v[2]),(v[1],v[3])]): put(a,1,b,val,p)
            put((3,y,x),2,tuple(e),val,p)
    return reduce_complex(list(records.values()),pairs=pairs)


def mask_field(mask):
    """Signed-distance surrogate in [0,1], NOT a neural probability/logit."""
    m=np.asarray(mask,bool)
    if not m.any(): return np.ones(m.shape)
    if m.all(): return np.zeros(m.shape)
    a=distance_transform_edt(m); b=distance_transform_edt(~m)
    return np.clip(.5+(b-a)/(2*max(m.shape)),0,1)


def rips(R):
    R=np.asarray(R,float); n=len(R)
    if not n: return [np.empty((0,2)),np.empty((0,2))]
    try:
        from ripser import ripser
    except ImportError:
        if n>48: raise RuntimeError('Instale ripser para n>48')
        cells=[(0.,0,(i,),(),i) for i in range(n)]
        for k in (2,3):
            for v in itertools.combinations(range(n),k):
                t=max(R[i,j] for i,j in itertools.combinations(v,2))
                cells.append((float(t),k-1,v,tuple(itertools.combinations(v,k-1)),0))
        return reduce_complex(cells)
    return ripser(R,distance_matrix=True,maxdim=1)['dgms']


def finite(d):
    d=np.asarray(d).reshape(-1,2); return d[np.isfinite(d).all(axis=1)]


def descriptor(diagrams, scale=1.):
    out=[]
    for d in diagrams:
        a=finite(d)/scale; life=a[:,1]-a[:,0]; s=life.sum()
        prob=life/s if s>0 else life
        out.extend([np.log1p(len(life)),s,life.max(initial=0),-np.sum(prob*np.log(prob+1e-12)),np.sum(life**2)])
        out.extend([np.sum((a[:,0]<=t)&(t<a[:,1])) for t in (.1,.25,.5,.75)])
        out.append(float(np.isinf(np.asarray(d)[:,1]).sum()))
    return np.asarray(out,np.float32)


def assignment_cost(a,b):
    a,b=finite(a),finite(b); n,m=len(a),len(b)
    C=np.full((n+m,n+m),np.inf)
    if n and m: C[:n,:m]=cdist(a,b,metric='chebyshev')
    for i in range(n): C[i,m+i]=(a[i,1]-a[i,0])/2
    for j in range(m): C[n+j,j]=(b[j,1]-b[j,0])/2
    C[n:,m:]=0
    return C


def bottleneck(a,b):
    # Essential H0 is identical for full rectangular-domain filtrations; compare finite bars.
    C=assignment_cost(a,b)
    if not len(C): return 0.
    vals=np.unique(C[np.isfinite(C)]); lo,hi=0,len(vals)-1
    while lo<hi:
        mid=(lo+hi)//2
        match=maximum_bipartite_matching(csr_matrix(C<=vals[mid]),perm_type='column')
        if np.all(match>=0): hi=mid
        else: lo=mid+1
    return float(vals[lo])


def topology_loss(prob,target):
    """Piecewise differentiable finite-bar matching on 12x12 pooled maps.
    Discrete pairing/matching fixed during backward; gradients at critical pixels.
    Essential bars omitted; CE and Dice supply presence/location supervision.
    """
    import torch
    import torch.nn.functional as F
    p=F.adaptive_avg_pool2d(prob,(12,12)); t=F.adaptive_avg_pool2d(target,(12,12))
    loss=p.sum()*0.; count=0
    for b in range(p.shape[0]):
        for c in range(1,p.shape[1]):
            if t[b,c].max().item()==0 and p[b,c].max().item()<.25: continue
            f=1-p[b,c]; truth=1-t[b,c]
            ds,ps=cubical(f.detach().cpu().numpy(),pairs=True); dt=cubical(truth.detach().cpu().numpy())
            for d,crit,g in zip(ds,ps,dt):
                ids=np.where(np.isfinite(d[:,1]))[0]; a=d[ids]; g=finite(g); C=assignment_cost(a,g)
                if not len(C): continue
                rows,cols=linear_sum_assignment(C**2); flat=f.flatten()
                for i,j in zip(rows,cols):
                    if i<len(a):
                        u,v=crit[ids[i]]; x,y=flat[u],flat[v]
                        if j<len(g): loss=loss+(x-float(g[j,0]))**2+(y-float(g[j,1]))**2
                        else: loss=loss+(y-x)**2/2
                        count+=1
                    elif j<len(g):
                        # Missing true bars have no predicted critical pair; no gradient from this term.
                        # Penalize their lifetime for monitoring, CE still supplies gradient.
                        loss=loss+float((g[j,1]-g[j,0])**2/2); count+=1
    return loss/max(count,1)
