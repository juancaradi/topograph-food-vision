"""Evaluate union and semantic masks against one explicitly completed human revision."""
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion,distance_transform_edt
from scipy.optimize import linear_sum_assignment
from pathlib import Path
from lab.core import read,dump,csvout
from experiments.m4_image_fusion import clean
from experiments.evidence import digest


def measures(a,b):
    inter=int((a&b).sum());u=int((a|b).sum());n=int(a.sum()+b.sum());aa=a&~binary_erosion(a);bb=b&~binary_erosion(b)
    if aa.any() and bb.any():
        da=distance_transform_edt(~aa)[bb];db=distance_transform_edt(~bb)[aa];p=float((db<=2).mean());r=float((da<=2).mean());bf=2*p*r/(p+r) if p+r else 0.;haus=float(max(da.max(),db.max()))
    else:bf=float(not aa.any() and not bb.any());haus=None
    return {'iou':inter/u if u else 1.,'dice':2*inter/n if n else 1.,'boundary_f1_2px':bf,'hausdorff_px':haus,'prediction_pixels':int(a.sum()),'reference_pixels':int(b.sum())}


def prediction(run,shape):
    if (run/'regions.npz').exists():
        with np.load(run/'regions.npz',allow_pickle=False) as z:m=z['masks'].astype(bool);ids=z['regions'].tolist()
        rec=read(run/'prediction.json') if (run/'prediction.json').exists() else [];names={r['region']:r.get('label','unknown') for r in rec};return m,[clean(names.get(i)) or 'unknown' for i in ids]
    if (run/'masks.npz').exists():
        with np.load(run/'masks.npz',allow_pickle=False) as z:return z['masks'].astype(bool),[clean(str(z['classes'][i])) or 'unknown' for i in z['class_ids']]
    if (run/'semantic_map.npy').exists():
        from experiments.geometric_analysis import mask_records
        a=mask_records(run,'mask2former',shape,1);return np.asarray([m for _,m in a],bool).reshape(-1,*shape),['unknown']*len(a)
    raise ValueError('No compatible masks in selected run/variant')


def evaluate(run,annotation,out):
    run,annotation,out=map(Path,(run,annotation,out));annotation=annotation/'annotation.json' if annotation.is_dir() else annotation;ref=read(annotation);base=annotation.parent
    if ref.get('complete') is not True or any(not r['geometry_verified'] or not r['semantic_verified'] for r in ref['regions']):raise ValueError('Require complete verified annotation')
    im=np.asarray(Image.open(run/'original.png').convert('RGB'));target=np.asarray(Image.open(base/'image.png').convert('RGB'))
    if not np.array_equal(im,target):raise ValueError('Reference and inference image differ')
    shape=im.shape[:2];truth=np.asarray([np.asarray(Image.open(base/'masks'/f"{r['id']}.png").convert('L'))>0 for r in ref['regions']],bool).reshape(-1,*shape);labels=[clean(r['label']) or r['label'].lower() for r in ref['regions']];m,names=prediction(run,shape)
    if m.shape!=(len(names),*shape) or truth.shape!=(len(labels),*shape):raise ValueError('Misaligned masks')
    if (truth.sum(0)>1).any() or any(not a.any() for a in truth):raise ValueError('Invalid reference masks')
    union=measures(m.any(0),truth.any(0));rows=[]
    for c in sorted(set(labels)|{n for n in names if n!='unknown'}):
        a=m[np.array([n==c for n in names],bool)].any(0);b=truth[np.array([n==c for n in labels],bool)].any(0);rows.append({'class':c,**measures(a,b)})
    # One-to-one geometry matching at fixed IoU threshold; not AP.
    from experiments.mask_similarity_and_persistence import iou
    mat=np.array([[iou(a,b) for b in truth] for a in m]).reshape(len(m),len(truth));pairs=[]
    if mat.size:
        i,j=linear_sum_assignment(-((mat>=.5)*(1+min(mat.shape))+mat));pairs=[{'prediction':int(x),'reference':int(y),'iou':float(mat[x,y]),'correct_label':names[x]==labels[y]} for x,y in zip(i,j) if mat[x,y]>=.5]
    tp=len(pairs);p=tp/len(m) if len(m) else None;r=tp/len(truth) if len(truth) else None
    out.mkdir(parents=True,exist_ok=False);csvout(out/'class_metrics.csv',rows);csvout(out/'matched_regions.csv',pairs);dump(out/'evaluation.json',{'reference_revision':ref.get('revision'),'reference_sha256':digest(annotation),'reference_image_sha256':digest(base/'image.png'),'reference_mask_hashes':{r['id']:digest(base/'masks'/f"{r['id']}.png") for r in ref['regions']},'prediction_path':str(run.resolve()),'prediction_relative_path':run.resolve().relative_to(__import__('lab.core',fromlist=['ROOT']).ROOT/'outputs').as_posix() if run.resolve().is_relative_to(__import__('lab.core',fromlist=['ROOT']).ROOT/'outputs') else None,'reference_split':ref.get('split'),'union':union,'semantic_miou':float(np.mean([r['iou'] for r in rows])) if rows and any(n!='unknown' for n in names) else None,'matched_iou_threshold':.5,'geometry_precision':p,'geometry_recall':r,'geometry_f1':2*p*r/(p+r) if p is not None and r is not None and p+r else (0. if p is not None and r is not None else None),'matched_label_accuracy':sum(x['correct_label'] for x in pairs)/tp if tp and any(n!='unknown' for n in names) else None,'note':'Single reviewed image; independent only if the annotation protocol and split guarantee it. Not AP or dataset-wide metrics. Unknown labels excluded as named categories but missed reference classes count.'})
