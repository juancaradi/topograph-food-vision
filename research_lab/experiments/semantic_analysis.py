"""Analyze original normalized visual/text embeddings; never use PCA for distances."""
import numpy as np
from scipy.spatial.distance import cdist
from lab.core import read,csvout,dump
from experiments.persistent_homology_analysis import family_features,h0
from experiments.m4_image_fusion import norm
from tgfv.topology import rips,bottleneck
from tgfv.graphons import neighborhood


def analyze(out,folder,kind):
    views=read(folder/'views.json'); prompts=read(folder/'prompts.json'); labs=np.array([p['class'] for p in prompts]); rows=[]; arrays={}
    with np.load(folder/'embeddings.npz',allow_pickle=False) as z: vi=norm(z['image_normalized']); txt=norm(z['text_normalized'])
    if len(views)!=len(vi) or len(prompts)!=len(txt) or not len(txt): raise ValueError('Embeddings/metadatos desalineados o vacíos')
    for v in views:
        ix=v['index']; x=vi[ix]; D=cdist(np.vstack([x,txt]),np.vstack([x,txt])); key=f'V{ix:03d}'
        if kind=='tda_semantic': arrays[key+'_H0']=h0(D)
        else:
            W=np.exp(-D**2/(2*.6**2)); R=neighborhood(W); arrays[key+'_W']=W; arrays[key+'_row_distances']=R
        for j,c in enumerate(sorted(set(labs))):
            ind=np.flatnonzero(labs==c); row={'view':ix,'region':v['region'],'mode':v['mode'],'category':str(c),'family_size':len(ind),'mean_cosine':float((txt[ind]@x).mean())}
            if kind=='tda_semantic':
                f=family_features(x,txt[ind]); sub=D[np.ix_(np.r_[0,ind+1],np.r_[0,ind+1])]; ds=rips(sub); ref=rips(sub[1:,1:]); row.update(f,H1_discrepancy=bottleneck(ds[1],ref[1])); arrays[f'{key}_family{j}_H0']=ds[0];arrays[f'{key}_family{j}_H1']=ds[1]
            else:row.update(graphon_row_distance=float(R[0,ind+1].mean()),mean_kernel=float(W[0,ind+1].mean()))
            rows.append(row)
    csvout(out/'semantic_metrics.csv',rows);np.savez_compressed(out/'analysis_arrays.npz',**arrays);dump(out/'summary.json',{'views':len(vi),'prompts':len(txt),'embedding_dimension':vi.shape[1],'families':len(set(labs)),'ground_truth':False,'descriptor':kind})
