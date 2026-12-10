"""Controlled ablations of the actual M4 geometry and semantic scoring."""
import shutil,time
import numpy as np
from PIL import Image,ImageDraw
from lab.core import read,dump,csvout,COLORS
from experiments import m4_image_fusion as m4
from experiments.mask_similarity_and_persistence import iou


def variants(opt):
    return [('baseline',0.,0.),('tda',opt['tda'],0.),('graphons',0.,opt['graphon']),('tda_graphons',opt['tda'],opt['graphon'])]


def overlay(out,masks,ids,labels=None):
    im=np.asarray(Image.open(out/'original.png').convert('RGB'));ov=im.copy();count=np.zeros(im.shape[:2],np.uint16)
    for i,m in enumerate(masks):
        ov[m]=(.55*im[m]+.45*np.array(COLORS[i%len(COLORS)])).astype('uint8');count+=m
    canvas=Image.fromarray(ov);d=ImageDraw.Draw(canvas)
    for i,m in enumerate(masks):
        if m.any():
            y,x=np.nonzero(m);d.text((int(x.min()),int(y.min())),str(ids[i])+(' '+labels[i] if labels else ''),fill='white',stroke_width=1,stroke_fill='black')
    canvas.save(out/'prediction.png');Image.fromarray((count>1).astype('uint8')*255).save(out/'overlap.png')
    return count


def geometry_ablation(out,opt,selected=None,all_subsets=False):
    im=np.asarray(Image.open(out/'original.png').convert('RGB'));nodes,n,fg=m4.nodes_from(out,im,opt['min_area']);
    if len(nodes)>180:raise ValueError('Más de 180 regiones; aumente el área mínima.')
    dump(out/'nodes.json',[{k:v for k,v in r.items() if k!='mask'} for r in nodes]); np.savez_compressed(out/'nodes.npz',masks=np.asarray([r['mask'] for r in nodes],bool).reshape(-1,*im.shape[:2]));rows=[];base=None
    for name,t,g in variants(opt):
        print('Fusión geométrica:',name,flush=True);start=time.perf_counter();p=out/name;p.mkdir();shutil.copy2(out/'original.png',p/'original.png');m4.geometry(im,nodes,n,fg,{**opt,'tda':t,'graphon':g},p);masks,ids=m4.load_regions(p);count=overlay(p,masks,ids);union=count>0
        if base is None:base=union.copy()
        rows.append({'variant':name,'tda_weight':t,'graphon_weight':g,'regions':len(masks),'coverage_pct':float(100*union.mean()),'overlapping_pixels':int((count>1).sum()),'union_iou_vs_baseline':iou(base,union),'wall_s':time.perf_counter()-start})
    csvout(out/'ablation.csv',rows);dump(out/'summary.json',{'ground_truth':False,'same_neural_inputs':True,'grouping_can_change':True,'foreground_support_retained':fg is not None})

    if all_subsets:geometry_subsets(out,opt,selected or ['sam3','yoloe','mask2former'],nodes,im,fg)

def semantic_ablation(out,opt,all_subsets=False):
    # Compute expensive semantic descriptors once. Reweight the same rows exactly as M4.
    import csv
    start=time.perf_counter();m4.semantic_rows(out,opt);p=out/'semantic_scores.csv';raw=list(csv.DictReader(p.open(encoding='utf8'))) if p.stat().st_size else []; groups=read(out/'groups.json'); masks,ids=m4.load_regions(out);base={};rows=[]
    for name,t,g in variants(opt):
        print('Fusión semántica:',name,flush=True);sub=out/name;sub.mkdir();shutil.copy2(out/'original.png',sub/'original.png');allrows=[];pred=[]
        for group in groups:
            reg=group['region'];rr=[dict(r) for r in raw if r['region']==reg]
            for r in rr:
                r['score']=.75*((1-t-g)*float(r['cosine_relative'])+t*float(r['tda_relative'])+g*float(r['graphon_relative']))+.15*float(r['qwen_vote'])+.10*float(r['segmenter_vote'])
            rr.sort(key=lambda r:(-r['score'],r['category']));best=rr[0];margin=best['score']-rr[1]['score'] if len(rr)>1 else 0.;pred.append({'region':reg,'label':best['category'],'score':best['score'],'margin':margin});allrows.extend(rr)
        if name=='baseline':base={r['region']:r['label'] for r in pred}
        csvout(sub/'semantic_scores.csv',allrows);dump(sub/'prediction.json',pred);np.savez_compressed(sub/'regions.npz',masks=masks,regions=np.array(ids,dtype=str));overlay(sub,masks,ids,[r['label'] for r in pred]);rows.append({'variant':name,'tda_weight':t,'graphon_weight':g,'regions':len(pred),'changed_labels_vs_baseline':sum(r['label']!=base[r['region']] for r in pred),'mean_margin':float(np.mean([r['margin'] for r in pred])) if pred else None})
    csvout(out/'ablation.csv',rows);dump(out/'summary.json',{'ground_truth':False,'same_neural_inputs':True,'fixed_geometry':True,'shared_descriptor_wall_s':time.perf_counter()-start})

    if all_subsets:semantic_subsets(out,opt,raw,groups,masks,ids)


def subsets(items):
    from itertools import combinations
    return [c for k in range(1,len(items)+1) for c in combinations(items,k)]

def geometry_subsets(out,opt,selected,nodes,im,fg):
    names={'sam3':'SAM 3','yoloe':'YOLOE','mask2former':'Mask2Former'};root=out/'subsets';root.mkdir();rows=[]
    for subset in subsets(selected):
        d=root/('+'.join(subset));d.mkdir();base=None
        ns=[r for r in nodes if r['expert'] in {names[x] for x in subset}];n=sum(r['expert']!='Mask2Former' for r in ns);support=fg if 'mask2former' in subset else None
        dump(d/'nodes.json',[{k:v for k,v in r.items() if k!='mask'} for r in ns]);np.savez_compressed(d/'nodes.npz',masks=np.asarray([r['mask'] for r in ns],bool).reshape(-1,*im.shape[:2]))
        for name,t,g in variants(opt):
            p=d/name;p.mkdir();shutil.copy2(out/'original.png',p/'original.png');start=time.perf_counter()
            m4.geometry(im,ns,n,support,{**opt,'tda':t,'graphon':g},p);masks,ids=m4.load_regions(p);count=overlay(p,masks,ids);union=count>0
            if base is None:base=union.copy()
            rows.append({'experts':'+'.join(subset),'variant':name,'regions':len(ids),'coverage_pct':float(100*union.mean()),'overlapping_pixels':int((count>1).sum()),'union_iou_vs_baseline':iou(base,union),'wall_s':time.perf_counter()-start,'foreground_support':support is not None,'path':str(p.relative_to(out))})
            csvout(out/'subset_ablation.csv',rows)

def semantic_subsets(out,opt,raw,groups,masks,ids):
    # Conditional ablation: freeze candidate vocabulary, masks and embeddings.
    root=out/'subsets';root.mkdir();rows=[]
    for subset in subsets(['siglip','qwen','sam3_vote','yoloe_vote']):
        d=root/('+'.join(subset));d.mkdir();base=None
        use_sig='siglip' in subset; use_q='qwen' in subset; vote_names=[n for k,n in [('sam3_vote','SAM 3'),('yoloe_vote','YOLOE')] if k in subset];den=.75*use_sig+.15*use_q+.10*bool(vote_names)
        for name,t,g in variants(opt) if use_sig else [('baseline',0.,0.)]:
            p=d/name;p.mkdir();shutil.copy2(out/'original.png',p/'original.png');pred=[];allrows=[]
            for group in groups:
                reg=group['region'];rr=[];vote_lists=[group['expert_labels'][n] for n in vote_names if n in group['expert_labels']]
                for src in raw:
                    if src['region']!=reg:continue
                    r=dict(src);v=float(np.mean([r['category'] in vs for vs in vote_lists])) if vote_lists else 0.;r['selected_segmenter_vote']=v;r['score']=(.75*((1-t-g)*float(r['cosine_relative'])+t*float(r['tda_relative'])+g*float(r['graphon_relative']))*use_sig+.15*float(r['qwen_vote'])*use_q+.10*v*bool(vote_names))/den;rr.append(r)
                rr.sort(key=lambda r:(-r['score'],r['category']));best=rr[0];margin=best['score']-rr[1]['score'] if len(rr)>1 else best['score'];lab=best['category'] if best['score']>0 and (use_sig or margin>1e-12) else 'unknown';pred.append({'region':reg,'label':lab,'score':best['score'],'margin':margin});allrows.extend(rr)
            if base is None:base={r['region']:r['label'] for r in pred}
            dump(p/'prediction.json',pred);np.savez_compressed(p/'regions.npz',masks=masks,regions=np.array(ids,dtype=str));csvout(p/'semantic_scores.csv',allrows);overlay(p,masks,ids,[r['label'] for r in pred]);rows.append({'experts':'+'.join(subset),'variant':name,'regions':len(ids),'changed_labels_vs_baseline':sum(r['label']!=base[r['region']] for r in pred),'unknown':sum(r['label']=='unknown' for r in pred),'path':str(p.relative_to(out))});csvout(out/'subset_ablation.csv',rows)
