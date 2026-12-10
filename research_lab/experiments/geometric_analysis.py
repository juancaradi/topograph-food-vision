"""Independent geometry diagnostics using frozen masks and M4's descriptors."""
import numpy as np
from PIL import Image
from scipy.ndimage import label
from lab.core import csvout,dump
from experiments.mask_similarity_and_persistence import diagrams,iou
from experiments.persistent_homology_analysis import summary
from experiments.m4_image_fusion import graph_signature
from tgfv.topology import cubical,bottleneck


def mask_records(folder, expert, shape, min_area):
    if expert=='mask2former':
        native=np.load(folder/'semantic_map.npy',allow_pickle=False)
        if native.shape!=shape: raise ValueError('Mapa nativo desalineado')
        records=[]
        for c in np.unique(native):
            if c==0: continue
            a,n=label(native==c,structure=np.ones((3,3)))
            records.extend((f'native {c} · CC {j}',a==j) for j in range(1,n+1) if (a==j).sum()>=min_area)
        return records
    with np.load(folder/'masks.npz',allow_pickle=False) as z:
        masks=z['masks'].astype(bool); ids=z['class_ids']; names=z['classes']
        if masks.shape!=(len(ids),*shape): raise ValueError('Máscaras desalineadas')
        return [(f'{names[c]} · {i}',m) for i,(m,c) in enumerate(zip(masks,ids)) if m.sum()>=min_area]


def analyze(out,expert,opt,kind):
    im=np.asarray(Image.open(out/'original.png').convert('RGB')); shape=im.shape[:2]
    records=mask_records(out/expert,expert,shape,opt['min_area']); rows=[]; arrays={}; masks={}; pairs=[]
    if len(records)>180: raise ValueError('Más de 180 máscaras. Aumente el área mínima.')
    for i,(name,m) in enumerate(records):
        k=f'R{i:03d}'; masks[k]=m; row={'region':k,'label':name,'area_pixels':int(m.sum()),'coverage_pct':float(100*m.mean())}
        if kind=='tda_geometry':
            ds=diagrams(m,opt['resolution']); arrays.update({k+f'_H{j}':v for j,v in enumerate(ds)});row.update(summary(ds))
        else:
            g,ws=graph_signature(m,im); arrays.update({k+'_'+a:v for a,v in ws.items()}); arrays[k+'_descriptor']=g
            row.update(kernel_mean=float(g[0]),degree_q25=float(g[1]),degree_median=float(g[2]),degree_q75=float(g[3]),degree_std=float(g[4]),triangle_density=float(g[5]))
        rows.append(row)
    for i,a in enumerate(masks):
        for b in list(masks)[i+1:]:
            row={'left':a,'right':b,'iou':iou(masks[a],masks[b])}
            if kind=='tda_geometry':row.update({f'dB_H{j}':bottleneck(arrays[a+f'_H{j}'],arrays[b+f'_H{j}']) for j in (0,1)})
            else:row['descriptor_distance']=float(np.linalg.norm(arrays[a+'_descriptor']-arrays[b+'_descriptor'])/np.sqrt(len(arrays[a+'_descriptor'])))
            pairs.append(row)
    if expert=='mask2former':
        with np.load(out/expert/'normalized_scores.npz',allow_pickle=False) as z: fg=np.clip(1-z['scores'][0],0,1)
        np.save(out/'foreground.npy',fg); Image.fromarray((255*fg).astype('uint8')).save(out/'foreground.png')
        if kind=='tda_geometry':
            h,w=shape; scale=min(1,opt['resolution']/max(shape)); f=np.asarray(Image.fromarray((1-fg).astype('float32')).resize((max(1,round(w*scale)),max(1,round(h*scale))),Image.Resampling.BILINEAR));ds=cubical(f);arrays.update({f'foreground_H{j}':v for j,v in enumerate(ds)})
    np.savez_compressed(out/'analysis_masks.npz',**masks); np.savez_compressed(out/'analysis_arrays.npz',**arrays);csvout(out/'region_metrics.csv',rows);csvout(out/'pair_metrics.csv',pairs)
    dump(out/'summary.json',{'regions':len(rows),'expert':expert,'descriptor':kind,'ground_truth':False,'foreground_assumption':'ID 0 provisional' if expert=='mask2former' else None})
