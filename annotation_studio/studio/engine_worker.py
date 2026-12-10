"""Executed by the shared inference Python, NOT the editor environment.
Only delegates to installed TopoGraph experts. No automatic dependency upgrades.
"""
import sys, json, time, traceback, csv, subprocess
from pathlib import Path

def run(out):
    sys.path.insert(0,str(Path.cwd()))
    import numpy as np
    from PIL import Image
    from scipy.ndimage import label
    from lab.core import dump,read
    opt=read(out/'studio_options.json'); model=opt['model']; source=out/'original.png'; im=Image.open(source).convert('RGB'); shape=(im.height,im.width); start=time.perf_counter(); meta={'complete':False,'studio_model':model,'stages':[]}
    def stage(name,fn):
        print('Studio > '+name,flush=True);t=time.perf_counter();r=fn();meta['stages'].append({'stage':name,'seconds':time.perf_counter()-t,'returncode':0});return r
    def write_regions(masks,rows):
        ids=[f'R{i:03d}' for i in range(len(rows))]
        for i,r in zip(ids,rows):r['region']=i;r['source_model']=model
        np.savez_compressed(out/'regions.npz',masks=np.asarray(masks,bool).reshape(-1,*shape),regions=np.array(ids,dtype=str));dump(out/'prediction.json',rows)
    try:
        if model=='M4':
            # Guided run: the approved vocabulary replaces global discovery, not regional experts.
            from experiments.m4_image_fusion import DEFAULT, MODEL, clean
            names=list(dict.fromkeys(opt.get('concepts',[])))
            if not names or len(names)>64 or not all(clean(x) for x in names):raise ValueError('Conceptos guiados inválidos')
            settings={**DEFAULT,'concept_mode':'human_guided','human_concepts':names,'extra':[],'max_concepts':len(names)}
            dump(out/'options.json',settings);dump(out/'concepts.json',names);(out/'qwen').mkdir(exist_ok=True)
            meta.update(requested_qwen=MODEL,concept_mode='human_guided',skipped_global=['qwen_global','siglip_global'],source_sha256=__import__('hashlib').sha256(source.read_bytes()).hexdigest())
            # Free the shared model before CPU segmenters, only if it is resident.
            from lab.qwen_telemetry import snapshot
            state=snapshot();dump(out/'qwen'/'qwen_state_before_guided.json',state)
            if state.get('loaded') is True:
                from experiments.m4_image_fusion import session_qwen,unload
                session,_=session_qwen()
                try:stage('qwen_release_before_geometry',lambda:unload(session))
                finally:session.close()
            steps=['sam3','yoloe']+(['yolo_pf'] if settings.get('prompt_free') else [])+['mask2former','geometry','qwen_regions','siglip_regions','final']
            for name in steps:
                t=time.perf_counter();print('M4 guiado > '+name,flush=True)
                p=subprocess.run([sys.executable,'-u','-m','experiments.m4_image_fusion','--stage',name,'--out',str(out)],cwd=Path.cwd())
                meta['stages'].append({'stage':name,'seconds':time.perf_counter()-t,'returncode':p.returncode});dump(out/'metadata.json',meta)
                if p.returncode:raise RuntimeError('Etapa fallida: '+name)
        elif model in ('SAM 3','YOLOE','YOLOE Prompt-Free'):
            from experiments.sam3_yoloe_image_segmentation import run as segment
            pf=model=='YOLOE Prompt-Free'; names=opt.get('concepts',[]); folder=out/'expert';folder.mkdir(exist_ok=True)
            stage(model,lambda:segment('SAM 3' if model=='SAM 3' else 'YOLOE',source,folder,{'concepts':names,'confidence':opt['confidence'],'size':644 if model=='SAM 3' else 640,'agnostic':False,'iou':.7,'prompt_free':pf}))
            with np.load(folder/'masks.npz',allow_pickle=False) as z:
                masks=z['masks'];rows=[{'label':str(z['classes'][int(c)]),'score':float(s),'score_type':'native detection score, not calibrated'} for c,s in zip(z['class_ids'],z['confidences'])]
                write_regions(masks,rows)
        elif model=='Mask2Former':
            from experiments.mask2former_food_segmentation import run as segment
            folder=out/'expert';folder.mkdir(exist_ok=True);stage(model,lambda:segment(source,folder,{'size':384})); native=np.load(folder/'semantic_map.npy',allow_pickle=False);rows=[];masks=[]
            with np.load(folder/'normalized_scores.npz',allow_pickle=False) as z:
                scores=z['scores']
                for c in np.unique(native):
                    if c==0:continue
                    a,n=label(native==c,structure=np.ones((3,3),int))
                    for i in range(1,n+1):
                        m=a==i
                        if m.sum()<opt.get('min_area',16):continue
                        masks.append(m);rows.append({'label':'unknown','native_id':int(c),'score':float(scores[c][m].mean()),'score_type':'mean normalized native score','warning':'native mapping unverified; background 0 assumed'})
            write_regions(masks,rows)
        elif model in ('Qwen 4','SigLIP 2'):
            # Semantic-only: use the current selected masks, or full image suggestions.
            inputs=read(out/'semantic_input.json'); ids=inputs['ids']; rows=[]; suggestions=[]; folder=out/'expert';folder.mkdir(exist_ok=True)
            with np.load(out/'semantic_input.npz',allow_pickle=False) as z:masks=z['masks']
            if model=='Qwen 4':
                from experiments.m4_image_fusion import session_qwen,qwen_call,clean,uniq
                from lab.qwen_telemetry import snapshot
                dump(folder/'qwen_state_before.json',snapshot());s,rec=session_qwen();dump(folder/'installed_model.json',rec)
                try:
                    if ids:
                        for i,(rid,m) in enumerate(zip(ids,masks)):
                            y,x=np.nonzero(m);box=(int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1);crop=im.crop(box);crop.save(folder/f'view_{i:03d}.png')
                            hint=' Candidate foods supplied by the reviewer (not ground truth): '+', '.join(opt.get('concepts',[]))+'. Other foods or unknown are allowed.' if opt.get('concepts') else '';data=stage(rid,lambda:qwen_call(s,folder,f'region_{i:03d}',crop,'Identify the main food in this crop. Return JSON with name (short English food name or unknown) and alternative_names (list of plausible names). Do not guess.'+hint))
                            alt=data.get('alternative_names',[]);rows.append({'id':rid,'label':clean(data.get('name')) or 'unknown','alternatives':uniq(alt) if isinstance(alt,list) else [],'source_model':model})
                    else:
                        hint=' Reviewer candidates to consider (not ground truth): '+', '.join(opt.get('concepts',[]))+'. Other foods may be proposed.' if opt.get('concepts') else '';data=stage('global',lambda:qwen_call(s,folder,'global',im,'Identify distinct visible edible foods. Return JSON with foods (list of short English food names). No invented ingredients.'+hint));v=data.get('foods',[]);suggestions=uniq(v) if isinstance(v,list) else []
                finally:s.close();dump(folder/'qwen_state_after.json',snapshot())
            else:
                from experiments.qwen_siglip_image_recognition import siglip
                bank={'catalog':'custom','concepts':opt['concepts'],'top_k':5} if opt.get('concepts') else {'catalog':'expanded','top_k':5};suggestions=stage('SigLIP',lambda:siglip(source,folder,bank,(masks,ids) if ids else None))
                if ids:
                    views=read(folder/'views.json'); rank=list(csv.DictReader((folder/'rankings.csv').open(encoding='utf8')))
                    for rid in ids:
                        v=next(v for v in views if v['mode']=='crop' and v['sam3_reference']==rid); a=[r for r in rank if int(r['view_index'])==v['index']];a.sort(key=lambda r:int(r['rank']));r=a[0];rows.append({'id':rid,'label':r['class'],'score':float(r['mean_cosine']),'score_type':'mean cosine, not probability','alternatives':[x['class'] for x in a[1:3]],'source_model':model})
                    suggestions=[]
            dump(out/'semantic_result.json',{'model':model,'regions':rows,'global_suggestions':suggestions,'image_id':inputs['image_id'],'limitations':'Semantic suggestions do not generate masks. Scores are not calibrated.'})
        else:raise ValueError('Modelo no soportado: '+model)
        meta['complete']=True
    except Exception as e:
        meta['error']=str(e);(out/'error.txt').write_text(traceback.format_exc(),encoding='utf8');raise
    finally:
        meta['wall_s']=time.perf_counter()-start;dump(out/'metadata.json',meta)

if __name__=='__main__':
    sys.path.insert(0,str(Path.cwd()))
    from experiments.evidence import tracked
    tracked(lambda out:out)(run)(Path(sys.argv[1]))
