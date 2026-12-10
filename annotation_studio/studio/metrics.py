"""Image-level measurements. Never presents agreement as ground-truth accuracy."""
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from .core import bbox,mask_iou,read

def image_metrics(d):
    count=np.zeros(d.shape,np.uint32)
    for r in d.regions:count+=r.mask
    rows=[]
    for r in d.regions:
        orig=next((x for x in d.original if x.id==r.id),None)
        if orig is None and r.parents:
            refs=[x.mask for x in d.original if x.id in r.parents];base=np.logical_or.reduce(refs) if refs else None
        else:base=orig.mask if orig is not None else None
        # Foreground 4-connectivity, background 8-connectivity; pad to identify exterior.
        comps=label(r.mask)[1]; bg=label(~np.pad(r.mask,1),structure=np.ones((3,3),int))[1]
        rows.append(dict(id=r.id,label=r.name,area=int(r.mask.sum()),coverage=float(100*r.mask.mean()),components=int(comps),holes=max(0,int(bg)-1),iou=mask_iou(r.mask,base) if base is not None else None,geometry=r.geometry_verified,semantic=r.semantic_verified,semantic_suggestion=r.evidence.get('semantic_suggestion'),score=r.evidence.get('score'),score_type=r.evidence.get('score_type','M4 heuristic score'),source=r.evidence.get('source_model','M4' if d.run and orig is not None else 'manual')))
    result=dict(regions=len(rows),coverage=float(100*(count>0).mean()),overlap=int((count>1).sum()),geometry_verified=sum(r.geometry_verified for r in d.regions),semantic_verified=sum(r.semantic_verified for r in d.regions),complete=d.complete,rows=rows)
    if d.complete and d.can_complete() and d.run:
        def unions(rs):
            out={}
            for r in rs:out[r.name]=out.get(r.name,np.zeros(d.shape,bool))|r.mask
            return out
        a,b=unions(d.original),unions(d.regions); classes=sorted(set(a)|set(b));zero=np.zeros(d.shape,bool);result['review_iou']={c:mask_iou(a.get(c,zero),b.get(c,zero)) for c in classes};result['review_miou']=float(np.mean(list(result['review_iou'].values()))) if classes else None
    return result

def run_details(d):
    paths=list(dict.fromkeys(([d.run] if d.run else [])+[e['path'] for e in d.events if e.get('action')=='semantic_expert' and e.get('path')]))
    lines=[]
    for name in paths:
        p=Path(name);lines.append(str(p))
        try:
            meta=read(p/'metadata.json');lines.append(f"Modelo: {meta.get('studio_model','M4')} | tiempo total: {meta.get('wall_s','—')} s")
            for r in meta.get('stages',[]):lines.append(f"  {r['stage']}: {r['seconds']:.3f} s")
            for tele in sorted(p.rglob('*_telemetry.json')):
                r=read(tele);lines.append(f"  Qwen {r.get('task',tele.stem)}: {r.get('response_model','—')} | carga {r.get('load_s','—')} s | gen. {r.get('tokens_s','—')} t/s")
            if (p/'summary.json').is_file():
                r=read(p/'summary.json');lines.append('  Resumen original M4: '+str({k:v for k,v in r.items() if k!='limitations'}))
            for f in ('geometry_scores.csv','semantic_scores.csv','geometry_persistence.npz','geometry_graphons.npz','semantic_graphons.npz'):
                if (p/f).is_file():lines.append('  Evidencia matemática: '+f)
        except (OSError,ValueError,KeyError,TypeError) as e:lines.append('  Registro no disponible: '+str(e))
    return '\n'.join(lines) or 'Sin ejecución neuronal asociada. Edición manual disponible.'
