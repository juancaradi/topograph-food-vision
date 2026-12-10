"""M4 live v0.8 prototype: five frozen experts, PH and empirical graphon fusion.
No fitted weights. All neural inference uses local checkpoints and a fresh image.
"""
from experiments.registry import identity
import argparse, base64, io, json, re, subprocess, sys, time, traceback
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label
from scipy.spatial.distance import cdist
from lab.core import ROOT, COLORS, dump, read, csvout, sha, weights, new_run
from experiments.mask_similarity_and_persistence import diagrams, iou
from experiments.region_correspondence import forest, pair_metrics
from experiments.persistent_homology_analysis import family_features, h0, summary as ph_summary
from tgfv.topology import bottleneck, rips, finite
from tgfv.graphons import kernel, neighborhood

from lab.core import CONFIG
MODEL=CONFIG.ollama_model
API=CONFIG.ollama_base_url
BAD={'unknown','food','english food name','food name','name','none','n/a','plate','background','dish','ingredient','unidentified','not sure','...'}
ALIASES={'red beans':'beans','kidney beans':'beans','cooked red beans':'beans','fried egg':'egg','sunny side up egg':'egg','cooked white rice':'rice','white rice':'rice','cooked rice':'rice','fried ripe plantain':'fried plantain','sweet fried plantain':'fried plantain'}
def clean(x):
    if not isinstance(x,str): return ''
    x=' '.join(x.lower().strip().replace('-',' ').split()).strip(' .,:;')
    if x in BAD or not x or len(x)>65 or not re.fullmatch(r"[a-z][a-z0-9 /'&]*",x): return ''
    return ALIASES.get(x,x)

def uniq(xs): return list(dict.fromkeys(y for x in xs if (y:=clean(x))))
def norm(z):
    z=np.asarray(z,float); return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
def relative(v):
    v=np.asarray(v,float); a,b=v.min(),v.max(); return (v-a)/(b-a) if b-a>1e-12 else np.full_like(v,.5)
def qwen_call(session,out,key,img,prompt):
    buf=io.BytesIO(); img.save(buf,format='PNG'); payload={'model':MODEL,'stream':False,'think':False,'keep_alive':'30m','format':'json','options':{'temperature':0,'seed':42,'num_ctx':4096,'num_predict':512},'messages':[{'role':'user','content':prompt,'images':[base64.b64encode(buf.getvalue()).decode()]}]}
    dump(out/f'{key}_request.json',payload); print('Qwen 4:',key,flush=True); t=time.perf_counter(); r=session.post(API+'/api/chat',json=payload,timeout=(10,1800)); r.raise_for_status(); raw=r.json(); dump(out/f'{key}_raw.json',raw)
    if raw.get('model')!=MODEL: raise RuntimeError('El modelo que respondió no coincide: '+str(raw.get('model')))
    try: data=json.loads(raw['message']['content']); assert isinstance(data,dict)
    except (ValueError,KeyError,TypeError,AssertionError): data={}
    ok=bool(raw.get('done')) and raw.get('done_reason')!='length' and bool(data)
    rec={'task':key,'requested_model':MODEL,'response_model':raw.get('model'),'valid_json':bool(data),'complete':ok,'wall_s':time.perf_counter()-t,'done_reason':raw.get('done_reason')}
    for a,b in [('total_duration','total_s'),('load_duration','load_s'),('prompt_eval_duration','input_s'),('eval_duration','generation_s')]: rec[b]=raw[a]/1e9 if isinstance(raw.get(a),(int,float)) else None
    rec['output_tokens']=raw.get('eval_count'); rec['input_tokens']=raw.get('prompt_eval_count'); rec['tokens_s']=rec['output_tokens']/rec['generation_s'] if rec['output_tokens'] is not None and rec['generation_s'] else None
    dump(out/f'{key}_telemetry.json',rec); return data if ok else {}

def session_qwen():
    import requests
    s=requests.Session(); s.trust_env=False; r=s.get(API+'/api/tags',timeout=(10,60)); r.raise_for_status(); record=next((x for x in r.json()['models'] if MODEL in (x.get('name'),x.get('model'))),None)
    if not record: s.close(); raise RuntimeError('Qwen 4 no está instalado en Ollama')
    return s,record

def unload(s):
    r=s.post(API+'/api/generate',json={'model':MODEL,'prompt':'','stream':False,'keep_alive':0},timeout=(10,180)); r.raise_for_status()

def stage_qwen_global(out):
    from lab.qwen_telemetry import snapshot
    folder=out/'qwen';folder.mkdir(exist_ok=True); dump(folder/'qwen_state_before.json',snapshot()); s,record=session_qwen(); dump(folder/'installed_model.json',record)
    try:
        data=qwen_call(s,folder,'global',Image.open(out/'original.png').convert('RGB'),'Identify the distinct edible foods visible in this photograph. Return a JSON object with one key foods, whose value is a list of short English food names as strings. No plate, background or invented ingredients. Return an empty list if uncertain.'); foods=data.get('foods',[]); dump(out/'qwen_global.json',uniq(foods) if isinstance(foods,list) else [])
    finally:
        try: unload(s) # explicit phase boundary, avoids Qwen + PyTorch memory pressure
        finally: s.close(); dump(folder/'qwen_state_after_global.json',snapshot())

def stage_siglip_global(out):
    from experiments.qwen_siglip_image_recognition import siglip
    folder=out/'siglip_global';folder.mkdir(exist_ok=True)
    names=siglip(out/'original.png',folder,{'catalog':'expanded','top_k':read(out/'options.json')['global_k']});dump(out/'siglip_global.json',uniq(names))

def stage_segment(out,expert):
    opt=read(out/'options.json'); folder=out/expert;folder.mkdir(exist_ok=True); source=out/'original.png'; names=read(out/'concepts.json')
    if expert=='mask2former':
        from experiments.mask2former_food_segmentation import run
        run(source,folder,{'size':384})
    else:
        from experiments.sam3_yoloe_image_segmentation import run
        run('SAM 3' if expert=='sam3' else 'YOLOE',source,folder,{'concepts':names,'confidence':opt['sam_conf'] if expert=='sam3' else opt['yolo_conf'],'size':644 if expert=='sam3' else 640,'agnostic':False,'iou':.7,'prompt_free':expert=='yolo_pf'})

def nodes_from(out,im,min_area):
    nodes=[]
    def add(expert,cat,m,s=None):
        m=np.asarray(m,bool)
        if m.shape!=im.shape[:2]: raise ValueError('Máscara desalineada')
        if m.sum()<min_area or m.all():return
        y,x=np.nonzero(m);nodes.append({'id':f'N{len(nodes):03d}','expert':expert,'category':cat,'mask':m,'area':int(m.sum()),'confidence':s,'x':float(x.mean()),'y':float(y.mean())})
    for folder,expert in [('sam3','SAM 3'),('yoloe','YOLOE'),('yolo_pf','YOLOE')]:
        p=out/folder/'masks.npz'
        if not p.exists():continue
        with np.load(p,allow_pickle=False) as z:
            for m,c,s in zip(z['masks'],z['class_ids'],z['confidences']): add(expert,clean(str(z['classes'][c])) or 'unknown',m,float(s))
    n=len(nodes)
    if not (out/'mask2former'/'semantic_map.npy').exists():return nodes,n,None
    native=np.load(out/'mask2former'/'semantic_map.npy',allow_pickle=False)
    if native.shape!=im.shape[:2]:raise ValueError('Mapa M2F desalineado')
    for c in np.unique(native):
        if c==0:continue
        a,k=label(native==c,structure=np.ones((3,3),int))
        for i in range(1,k+1):add('Mask2Former',f'native {c}',a==i)
    with np.load(out/'mask2former'/'normalized_scores.npz',allow_pickle=False) as z:fg=1-z['scores'][0]
    if fg.shape!=im.shape[:2] or not np.isfinite(fg).all():raise ValueError('Campo M2F inválido')
    return nodes,n,np.clip(fg,0,1)

def graph_signature(mask,rgb):
    """Two finite samples of a spatial/color kernel, not a convergence proof."""
    xy=np.argwhere(mask); h,w=mask.shape; all_desc=[]; matrices={}
    for size in (16,32):
        for seed in (7,19):
            ix=np.random.default_rng(seed).choice(len(xy),min(size,len(xy)),replace=False); coords=xy[ix]; W=kernel(coords/np.array([h,w]),rgb[coords[:,0],coords[:,1]].astype(float)/255); deg=W.mean(1); n=len(W)
            all_desc.append([W.mean(),*np.quantile(deg,[.25,.5,.75]),deg.std(),np.trace(W@W@W)/n**3]); matrices[f'n{size}_seed{seed}']=W
    a=np.asarray(all_desc); return np.r_[a.mean(0),a.std(0)],matrices

def geometry(im,nodes,n,fg,opt,out):
    cache={}; graph_arrays={}; pd_arrays={}; res=opt['resolution']; wt=opt['tda']; wg=opt['graphon']; threshold=opt['threshold']
    def feat(m):
        key=np.packbits(m).tobytes()
        if key not in cache:
            ds=diagrams(m,res); g,ws=graph_signature(m,im); ident=f'F{len(cache):04d}';cache[key]=(ds,g,ident)
            graph_arrays.update({ident+'_'+k:v for k,v in ws.items()});pd_arrays.update({ident+f'_H{k}':v for k,v in enumerate(ds)})
        return cache[key]
    def compare(m,q):
        a,g,_=feat(m);b,h,_=feat(q); d0=bottleneck(a[0],b[0]); d1=bottleneck(a[1],b[1]); gd=float(np.linalg.norm(g-h)/np.sqrt(len(g)));return d0,d1,float(np.exp(-(d0+d1)/.05)),float(np.exp(-gd/.15))
    edges=[];aux=[]
    for i,a in enumerate(nodes):
        for j in range(i+1,len(nodes)):
            b=nodes[j]
            if a['expert']==b['expert']:continue
            jac,contain,inter=pair_metrics(a,b)
            if contain<.20:continue
            d0,d1,t,g=compare(a['mask'],b['mask']); spatial=.65*jac+.35*contain; affinity=spatial*((1-wt-wg)+wt*t+wg*g)
            row=dict(i=i,j=j,left=a['id'],right=b['id'],iou=jac,containment=contain,spatial=spatial,tda_similarity=t,graphon_similarity=g,dB_H0=d0,dB_H1=d1,affinity=affinity,accepted=affinity>=threshold)
            (edges if j<n else aux).append(row)
    groups,events=forest(n,edges,threshold); _,all_events=forest(n,edges); owners=defaultdict(set); groupof={i:k for k,g in enumerate(groups) for i in g}
    for e in aux:
        if e['accepted']:owners[e['j']].add(groupof[e['i']])
    # Do not allow M2F to bridge ingredients; unattached components become uncertain proposals.
    for j in range(n,len(nodes)):
        if not owners[j] and not any(e['j']==j and e['containment']>=.5 for e in aux):groups.append([j])
    rows=[]; masks=[]; selected=[]; candidates={}; groups_out=[]
    for k,g in enumerate(groups):
        reg=f'R{k:02d}'; ns=[nodes[i] for i in g]; per={ex:np.logical_or.reduce([a['mask'] for a in ns if a['expert']==ex]) for ex in sorted({a['expert'] for a in ns})}; refs=list(per.values()); opts={**per,'union':np.logical_or.reduce(refs),'intersection':np.logical_and.reduce(refs)}
        for j,own in owners.items():
            if own=={k}:opts['M2F_'+nodes[j]['id']]=nodes[j]['mask']
        if fg is not None:opts.update({name+'_fg':m&(fg>=.5) for name,m in list(opts.items()) if not name.startswith('M2F')})
        rr=[]
        for name,m in opts.items():
            if not m.any():continue
            a=float(np.mean([iou(m,q) for q in refs])); cm=np.asarray([compare(m,q) for q in refs]);t=float(cm[:,2].mean());gr=float(cm[:,3].mean()); f=float(fg[m].mean()) if fg is not None else 0.; ds,graph,ident=feat(m)
            # M2F contributes weak foreground evidence only; no unverified native class votes.
            rho=.15 if fg is not None else 0.
            score=(1-rho)*((1-wt-wg)*a+wt*t+wg*gr)+rho*f
            row=dict(region=reg,candidate=name,key=f'{reg}_{len(rr):02d}',feature_id=ident,area=int(m.sum()),agreement=a,tda_similarity=t,graphon_similarity=gr,foreground_support=f if fg is not None else None,score=score,**ph_summary(ds));rr.append(row);candidates[row['key']]=m
        if not rr:continue
        best=max(x['score'] for x in rr);ties=[x for x in rr if abs(x['score']-best)<1e-9]; b=max(ties,key=lambda x:(x['foreground_support'] or 0.,x['agreement']));m=candidates[b['key']];base=max(rr,key=lambda x:x['agreement']); rows.extend(rr);masks.append(m);selected.append(b)
        labels=sorted({a['category'] for a in ns if a['expert']!='Mask2Former' and a['category']!='unknown'});links=[e for e in edges if e['accepted'] and e['i'] in g and e['j'] in g];possible=sum(nodes[i]['expert']!=nodes[j]['expert'] for pos,i in enumerate(g) for j in g[pos+1:]);groups_out.append(dict(region=reg,members=[a['id'] for a in ns],labels=labels,expert_labels={ex:sorted({a['category'] for a in ns if a['expert']==ex}) for ex in per if ex!='Mask2Former'},experts=list(per),chain_warning=possible>len(links),ties=[x['candidate'] for x in ties],selected=b['candidate'],selected_key=b['key'],baseline=base['candidate']))
    csvout(out/'geometry_scores.csv',rows);csvout(out/'correspondence.csv',edges+aux);csvout(out/'H0_events.csv',all_events);dump(out/'groups.json',groups_out);np.savez_compressed(out/'geometry_candidates.npz',**candidates);np.savez_compressed(out/'geometry_graphons.npz',**graph_arrays);np.savez_compressed(out/'geometry_persistence.npz',**pd_arrays);np.savez_compressed(out/'regions.npz',masks=np.asarray(masks,bool).reshape(-1,*im.shape[:2]),regions=np.array([r['region'] for r in groups_out],dtype=str));return groups_out

def stage_geometry(out):
    im=np.asarray(Image.open(out/'original.png').convert('RGB')); opt=read(out/'options.json'); nodes,n,fg=nodes_from(out,im,opt['min_area']);
    if len(nodes)>180:raise ValueError('Más de 180 regiones; aumente área mínima o confianza para limitar coste de PH')
    dump(out/'nodes.json',[{k:v for k,v in r.items() if k!='mask'} for r in nodes]);np.savez_compressed(out/'nodes.npz',masks=np.asarray([r['mask'] for r in nodes],bool).reshape(-1,*im.shape[:2])); geometry(im,nodes,n,fg,opt,out)

def load_regions(out):
    with np.load(out/'regions.npz',allow_pickle=False) as z:return z['masks'],z['regions'].tolist()

def stage_qwen_regions(out):
    from lab.qwen_telemetry import snapshot
    from experiments.siglip_prompts_and_views import make_views
    masks,ids=load_regions(out);folder=out/'qwen';s,record=session_qwen();rows=[]
    try:
        if len(masks):
            for reg,mode,_,im,_ in make_views(Image.open(out/'original.png').convert('RGB'),masks,ids):
                if mode!='isolated':continue
                data=qwen_call(s,folder,reg,im,'Identify the main edible food visible in this isolated region. Gray is masked-out background. Return a JSON object with keys name (short English name or unknown), alternative_names (list of up to two plausible English names), visual_evidence (brief text). Do not guess if unclear.'); alt=data.get('alternative_names',[]);rows.append(dict(region=reg,name=clean(data.get('name')) or 'unknown',alternatives=uniq(alt) if isinstance(alt,list) else [],evidence=str(data.get('visual_evidence',''))));dump(out/'qwen_regions.json',rows)
    finally:
        if read(out/'options.json')['release_after']:
            try:unload(s)
            finally:s.close()
        else:s.close()
        dump(folder/'qwen_state_after_regions.json',snapshot())
    dump(out/'qwen_regions.json',rows)

def stage_siglip_regions(out):
    from experiments.qwen_siglip_image_recognition import siglip,bank_for
    masks,ids=load_regions(out);folder=out/'siglip_regions';folder.mkdir(exist_ok=True);bank={}
    for c,ps in bank_for({'catalog':'expanded'}).items():
        name=clean(c)
        if name:bank.setdefault(name,[]).extend(ps)
    for c in read(out/'concepts.json')+ [v for r in read(out/'qwen_regions.json') for v in [r['name'],*r['alternatives']]]:
        name=clean(c)
        if name:bank.setdefault(name,[]).append(name)
    for c in bank:
        # Family size held fixed for comparable connectivity; generic variants may be redundant.
        ps=list(dict.fromkeys([c,*bank[c],f'a serving of {c}',f'{c} on a plate']));bank[c]=ps[:3]
    siglip(out/'original.png',folder,{'catalog':'custom','families':'\n'.join(c+': '+', '.join(ps) for c,ps in bank.items()),'top_k':5},(masks,ids) if len(masks) else None)

def semantic_rows(out,opt):
    folder=out/'siglip_regions'; groups=read(out/'groups.json'); qs={r['region']:r for r in read(out/'qwen_regions.json')}; views=read(folder/'views.json'); prompts=read(folder/'prompts.json'); labs=np.array([p['class'] for p in prompts]); classes=sorted(set(labs)); rows=[]; final=[]; arrays={};view_rows=[]
    with np.load(folder/'embeddings.npz',allow_pickle=False) as z:vi=norm(z['image_normalized']);txt=norm(z['text_normalized'])
    for group in groups:
        reg=group['region']; q=qs.get(reg,{}); votes=group['expert_labels']; views_ix=[v['index'] for v in views if v['region']==reg and v['mode'] in ('crop','isolated')]; rr=[]
        if not views_ix:raise ValueError('No hay embedding regional: '+reg)
        # Shared kernel on visual and textual nodes, row metric on the same domain.
        for ix in views_ix:
            z=vi[ix]; X=np.vstack([z,txt]);D=cdist(X,X);W=np.exp(-D**2/(2*.6**2));R=neighborhood(W); arrays[f'{reg}_{ix}_W']=W.astype('float32');arrays[f'{reg}_{ix}_distances']=D.astype('float32');arrays[f'{reg}_{ix}_row_distances']=R.astype('float32');arrays[f'{reg}_{ix}_H0']=h0(D); 
            for c in classes:
                ind=np.flatnonzero(labs==c); f=family_features(z,txt[ind]); sub=D[np.ix_(np.r_[0,ind+1],np.r_[0,ind+1])];pd=rips(sub);pdt=rips(sub[1:,1:]);h1=bottleneck(pd[1],pdt[1]);arrays[f'{reg}_{ix}_family{int(ind[0])}_H0']=pd[0];arrays[f'{reg}_{ix}_family{int(ind[0])}_H1']=pd[1];arrays[f'{reg}_{ix}_family{int(ind[0])}_reference_H0']=pdt[0];arrays[f'{reg}_{ix}_family{int(ind[0])}_reference_H1']=pdt[1];rr.append(dict(region=reg,view=ix,category=c,mean_cosine=f['mean_cosine'],first=f['first'],majority=f['majority'],full=f['full'],H1_discrepancy=h1,graphon_row_distance=float(R[0,ind+1].mean()),family_size=len(ind)))
        view_rows.extend(rr)
        agg=[]
        for c in classes:
            a=[r for r in rr if r['category']==c]; rec={k:float(np.mean([r[k] for r in a])) for k in ('mean_cosine','first','majority','full','H1_discrepancy','graphon_row_distance')};rec.update(region=reg,category=c,qwen_vote=1. if c==q.get('name') else .4 if c in q.get('alternatives',[]) else 0.,segmenter_vote=float(np.mean([c in vs for vs in votes.values()])) if votes else 0.);agg.append(rec)
        cos=relative([r['mean_cosine'] for r in agg]);t=relative([-r['majority']-.25*r['full']-.1*r['H1_discrepancy'] for r in agg]);g=relative([-r['graphon_row_distance'] for r in agg]);
        for i,r in enumerate(agg):
            r.update(cosine_relative=float(cos[i]),tda_relative=float(t[i]),graphon_relative=float(g[i]));r['score']=float(.75*((1-opt['tda']-opt['graphon'])*cos[i]+opt['tda']*t[i]+opt['graphon']*g[i])+.15*r['qwen_vote']+.10*r['segmenter_vote']);r['baseline_score']=float(.75*cos[i]+.15*r['qwen_vote']+.10*r['segmenter_vote'])
        agg.sort(key=lambda r:-r['score']);rows.extend(agg);best=agg[0];margin=best['score']-agg[1]['score'] if len(agg)>1 else 0.;final.append(dict(region=reg,label=best['category'],score=best['score'],margin=margin,baseline=max(agg,key=lambda x:x['baseline_score'])['category'],qwen=q.get('name','unknown'),siglip=max(agg,key=lambda x:x['mean_cosine'])['category'],geometry=group['selected'],review=bool(margin<.05 or group['chain_warning'] or len(group['ties'])>1 or len(group['experts'])<2 or q.get('name','unknown')!=best['category'])))
    csvout(out/'semantic_scores.csv',rows);csvout(out/'semantic_view_scores.csv',view_rows);np.savez_compressed(out/'semantic_graphons.npz',**arrays);return final

def stage_final(out):
    opt=read(out/'options.json');final=semantic_rows(out,opt);masks,ids=load_regions(out);im=np.asarray(Image.open(out/'original.png').convert('RGB'));overlay=im.copy();count=np.zeros(im.shape[:2],np.uint16);folder=out/'final_regions';folder.mkdir(exist_ok=True)
    for i,(row,m) in enumerate(zip(final,masks)):
        assert row['region']==ids[i]; color=np.array(COLORS[i%len(COLORS)]);overlay[m]=(.55*im[m]+.45*color).astype('uint8');count+=m;row['area_pixels']=int(m.sum());row['image_area_pct']=float(100*m.mean());Image.fromarray(m.astype('uint8')*255).save(folder/f'{ids[i]}_mask.png'); y,x=np.nonzero(m);Image.fromarray(np.where(m[...,None],im,127).astype('uint8')).crop((int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1)).save(folder/f'{ids[i]}_crop.png')
    for row,m in zip(final,masks):
        row['overlap_pixels']=int((m&(count>1)).sum());row['review']=bool(row['review'] or row['overlap_pixels']>0)
    canvas=Image.fromarray(overlay);d=ImageDraw.Draw(canvas)
    for row,m in zip(final,masks):
        y,x=np.nonzero(m);d.text((int(x.min()),max(0,int(y.min())-12)),row['region']+' '+row['label'],fill='white',stroke_width=1,stroke_fill='black')
    canvas.save(out/'prediction.png');Image.fromarray((count>1).astype('uint8')*255).save(out/'overlap.png');dump(out/'prediction.json',final);csvout(out/'prediction.csv',final);dump(out/'summary.json',{'trained':False,'ground_truth':False,'regions':len(final),'review_regions':sum(x['review'] for x in final),'overlapping_pixels':int((count>1).sum()),'coverage_pct':float(100*(count>0).mean()),'limitations':['heuristic relative scores, not calibrated probabilities','M2F background 0 and preprocessing provisional; native labels not used','SAM3/YOLOE conditioned by automatically discovered candidates; PF optional','graphon finite kernel samples, not proven graph-limit convergence','geometric PH reduced resolution; finite-bar distances','no guarantee of correct classification or coverage','overlaps preserved for review; masks not mutually exclusive','no M4 training yet']})

STAGES={'qwen_global':stage_qwen_global,'siglip_global':stage_siglip_global,'sam3':lambda o:stage_segment(o,'sam3'),'yoloe':lambda o:stage_segment(o,'yoloe'),'yolo_pf':lambda o:stage_segment(o,'yolo_pf'),'mask2former':lambda o:stage_segment(o,'mask2former'),'geometry':stage_geometry,'qwen_regions':stage_qwen_regions,'siglip_regions':stage_siglip_regions,'final':stage_final}

from experiments.evidence import tracked
@tracked(lambda source,out,opt:out)
def run(source,out,opt):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);opt={**opt};start=time.perf_counter(); meta={**identity('m4'),'complete':False,'source_sha256':sha(source),'stages':[],'requested_qwen':MODEL};dump(out/'options.json',opt);Image.open(source).convert('RGB').save(out/'original.png')
    def stage(name):
        t=time.perf_counter();print('\nM4 > '+name,flush=True);p=subprocess.run([sys.executable,'-u','-m','experiments.m4_image_fusion','--stage',name,'--out',str(out)],cwd=ROOT);meta['stages'].append({'stage':name,'seconds':time.perf_counter()-t,'returncode':p.returncode});dump(out/'metadata.json',meta)
        if p.returncode:raise RuntimeError('Etapa fallida: '+name)
    try:
        if not 0<=opt['tda']+opt['graphon']<=1 or min(opt['tda'],opt['graphon'])<0:raise ValueError('Pesos TDA + graphon deben sumar <=1')
        with Image.open(out/'original.png') as im:
            if im.width*im.height>1_000_000:raise ValueError('Use una copia de hasta 1 megapíxel para esta versión')
        stage('qwen_global');stage('siglip_global');
        # Interleave both sources so a long Qwen list cannot consume the entire budget.
        from itertools import zip_longest
        q=read(out/'qwen_global.json');v=read(out/'siglip_global.json');names=uniq(opt.get('extra',[])+[x for pair in zip_longest(q,v) for x in pair if x is not None])[:opt['max_concepts']];dump(out/'concepts.json',names)
        if not names:raise RuntimeError('No se generaron conceptos candidatos')
        stage('sam3');stage('yoloe');
        if opt.get('prompt_free'):stage('yolo_pf')
        stage('mask2former');stage('geometry');stage('qwen_regions')
        # SigLIP CPU may need memory while Qwen is resident. Release after region phase by default.
        stage('siglip_regions');stage('final');meta['complete']=True
    except Exception as e:meta['error']=str(e);(out/'error.txt').write_text(traceback.format_exc(),encoding='utf8');raise
    finally:meta['wall_s']=time.perf_counter()-start;dump(out/'metadata.json',meta)

DEFAULT=dict(tda=.20,graphon=.15,threshold=.30,resolution=40,min_area=20,sam_conf=.25,yolo_conf=.05,global_k=8,max_concepts=16,prompt_free=False,release_after=True,extra=[])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=STAGES);p.add_argument('--out',type=Path);p.add_argument('--image',type=Path);p.add_argument('--options',type=Path);a=p.parse_args()
    if a.stage:STAGES[a.stage](a.out)
    else:
        if not a.image:p.error('--image requerido')
        out=a.out or new_run('M4_live');run(a.image,out,{**DEFAULT,**(read(a.options) if a.options else {})});print(out)
