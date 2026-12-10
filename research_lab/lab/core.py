"""Shared local artifact format. Predictions are evidence, not ground truth."""
import csv, json, hashlib, shutil, time
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
import sys
if str(BASE) not in sys.path: sys.path.insert(0,str(BASE))
from topograph_config import get_config
CONFIG=get_config()
MODELS=CONFIG.models_directory
COLORS=[(42,125,220),(233,147,39),(33,164,130),(180,79,190),(220,68,85),(104,150,51),(46,180,202)]

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v): Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def csvout(p,rows,fields=None):
    fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('w',newline='',encoding='utf-8') as f:
        if fields:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def concepts(s): return list(dict.fromkeys(v.strip() for v in s.replace('\n',',').split(',') if v.strip()))
def weights(name):
    keys={'sam3.pt':'sam3','yoloe-11s-seg.pt':'yoloe','yoloe-11s-seg-pf.pt':'yoloe_prompt_free','mobileclip_blt.ts':'mobileclip'}
    if name in keys:
        p=CONFIG.model_path(keys[name])
        if p.is_file(): return p
        raise FileNotFoundError(f'No se encontró {name}: {p}. Revise config.local.json.')
    for p in (MODELS/'sam3'/name,MODELS/'yoloe'/name,MODELS/name):
        if p.is_file(): return p
    raise FileNotFoundError(f'No se encontró {name} en {MODELS}.')
def new_run(model):
    from experiments.scientific_store import new_run as allocate
    return allocate(ROOT/'outputs',model)

def image_copy(src,out):
    # Preserve bytes for exact lineage; use a format-correct canonical PNG for inference.
    im=Image.open(src).convert('RGB'); im.save(out/'original.png'); return out/'original.png',im

def mask_bundle(out,im,names,masks,ids,conf,boxes):
    h,w=im.height,im.width; a=np.asarray(masks,dtype=bool).reshape(-1,h,w); ids=np.asarray(ids,dtype=int); conf=np.asarray(conf,dtype=float); boxes=np.asarray(boxes,dtype=float).reshape(-1,4)
    if not (len(a)==len(ids)==len(conf)==len(boxes)): raise ValueError('Máscaras/cajas/puntuaciones desalineadas')
    if np.any((ids<0)|(ids>=len(names))): raise ValueError('ID de clase inválido')
    cm=np.zeros((len(names),h,w),bool); rgb=np.asarray(im); ov=rgb.copy(); clean=np.zeros_like(rgb); rows=[]; instances=[]
    (out/'masks').mkdir(exist_ok=True)
    for i,c in enumerate(names):
        inds=np.flatnonzero(ids==i); m=np.any(a[inds],axis=0) if len(inds) else cm[i]; cm[i]=m; color=np.array(COLORS[i%len(COLORS)])
        ov[m]=(.55*rgb[m]+.45*color).astype('uint8'); clean[m]=color
        Image.fromarray(m.astype('uint8')*255).save(out/'masks'/f'{i:03d}_mask.png')
        iso=np.where(m[...,None],rgb,127).astype('uint8'); Image.fromarray(iso).save(out/'masks'/f'{i:03d}_isolated.png')
        single=rgb.copy(); single[m]=(.55*rgb[m]+.45*color).astype('uint8'); Image.fromarray(single).save(out/'masks'/f'{i:03d}_overlay.png')
        rows.append(dict(class_name=c,instances=len(inds),area_pixels=int(m.sum()),image_area_pct=float(100*m.mean()),max_confidence=float(conf[inds].max()) if len(inds) else None,mean_confidence=float(conf[inds].mean()) if len(inds) else None))
    canvas=Image.fromarray(ov); d=ImageDraw.Draw(canvas)
    for j,(i,b,s,m) in enumerate(zip(ids,boxes,conf,a)):
        color=COLORS[i%len(COLORS)]; d.rectangle(tuple(b),outline=color,width=2); d.text((b[0],max(0,b[1]-12)),f'{names[i]} {s:.2f}',fill='white',stroke_width=1,stroke_fill='black'); instances.append(dict(instance=j,class_name=names[i],confidence=float(s),area_pixels=int(m.sum()),x0=float(b[0]),y0=float(b[1]),x1=float(b[2]),y1=float(b[3])))
    canvas.save(out/'segmentation_labels.png'); Image.fromarray(ov).save(out/'segmentation_clean.png'); Image.fromarray(clean).save(out/'class_map.png')
    union=cm.any(0); Image.fromarray(union.astype('uint8')*255).save(out/'food_union.png'); Image.fromarray((cm.sum(0)>1).astype('uint8')*255).save(out/'class_conflicts.png')
    np.savez_compressed(out/'class_masks.npz',masks=cm,classes=np.array(names,dtype=str)); np.savez_compressed(out/'masks.npz',masks=a,class_ids=ids,confidences=conf,boxes=boxes,classes=np.array(names,dtype=str))
    flat=cm.reshape(len(names),h*w).astype('int64'); np.save(out/'class_overlap_matrix.npy',flat@flat.T)
    csvout(out/'predictions.csv',rows,['class_name','instances','area_pixels','image_area_pct','max_confidence','mean_confidence']); csvout(out/'instances.csv',instances,['instance','class_name','confidence','area_pixels','x0','y0','x1','y1'])
    dump(out/'coverage.json',{'instances':len(a),'classes_detected':int(cm.any((1,2)).sum()),'union_pixels':int(union.sum()),'union_pct':float(100*union.mean()),'conflicting_pixels':int((cm.sum(0)>1).sum())})
    return cm,names

def load_regions(folder,image):
    with np.load(Path(folder)/'class_masks.npz',allow_pickle=False) as z: masks=z['masks'].astype(bool); labels=z['classes'].astype(str).tolist()
    if masks.shape!=(len(labels),image.height,image.width): raise ValueError('Máscaras e imagen incompatibles')
    return masks,labels

