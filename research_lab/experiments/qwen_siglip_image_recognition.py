import time,base64,re
import numpy as np
from PIL import Image
from lab.core import *
from experiments.siglip_prompts_and_views import BANK,REF,make_views
from experiments.qwen_prompt_tasks import TASKS,OPTIONS,parse_content,validate,draw_boxes

def bank_for(opts):
    kind=opts.get('catalog','diagnostic')
    if kind=='diagnostic': return BANK.copy()
    if kind=='vocabulary':
        return {**{v:[v] for v in read(ROOT/'catalogs'/'food_vocabulary.json')},'fried plantain':BANK['fried plantain']}
    if kind=='expanded':
        b=bank_for({'catalog':'vocabulary'}); b.update(BANK); b.update({x:[x] for x in ['lentils','chickpeas','black beans','cassava','fried cassava','boiled potato','mashed potato','pork belly','chorizo','empanada','tamale','soup','salad','pasta','fried fish','scrambled egg','boiled egg','fried green plantain','sliced tomato','corn tortilla']}); return b
    b={}
    for line in opts.get('families','').splitlines():
        if not line.strip(): continue
        name,sep,terms=line.partition(':'); name=name.strip(); ps=concepts(terms) if sep else [name]
        if name and ps: b[name]=ps
    if not b: b={c:[c] for c in opts.get('concepts',[])}
    if not b: raise ValueError('Catálogo vacío')
    return b

def siglip(source,out,opts,regions=None):
    import torch
    from transformers import AutoModel,AutoProcessor
    t0=time.perf_counter(); t=t0; path=CONFIG.model_path('siglip2'); im=Image.open(source).convert('RGB'); bank=bank_for(opts)
    names=list(bank); prompt_labels=[c for c in names for _ in bank[c]]; prompts=[f'this is a photo of {p}.' for c in names for p in bank[c]]
    views=make_views(im,*regions) if regions is not None and np.any(regions[0]) else [('global','global','',im,None)]
    (out/'views').mkdir(exist_ok=True); vr=[]
    for i,(reg,mode,ref,img,box) in enumerate(views):
        f=f'{reg}_{mode}.png'; img.save(out/'views'/f); vr.append(dict(index=i,region=reg,mode=mode,sam3_reference=ref,bbox_xyxy=box,file=f))
    dump(out/'views.json',vr); dump(out/'prompts.json',[dict(index=i,**{'class':c},text=p) for i,(c,p) in enumerate(zip(prompt_labels,prompts))]); proc=AutoProcessor.from_pretrained(str(path),local_files_only=True,use_fast=False); m=AutoModel.from_pretrained(str(path),local_files_only=True,use_safetensors=True).eval().to('cpu'); timing={'loading_s':time.perf_counter()-t}; t=time.perf_counter(); a=[]; b=[]
    with torch.inference_mode():
        for i in range(0,len(prompts),16): a.append(m.get_text_features(**proc(text=prompts[i:i+16],padding='max_length',max_length=64,truncation=True,return_tensors='pt')).float().cpu())
        timing['text_encoding_s']=time.perf_counter()-t; t=time.perf_counter()
        for i,(_,_,_,img,_) in enumerate(views):
            b.append(m.get_image_features(**proc(images=img,return_tensors='pt')).float().cpu()); print('SigLIP vista',i+1,'/',len(views),flush=True)
        rawi=torch.cat(b); rawt=torch.cat(a); zi=torch.nn.functional.normalize(rawi,dim=-1).numpy(); zt=torch.nn.functional.normalize(rawt,dim=-1).numpy(); cosine=zi@zt.T; logits=cosine*m.logit_scale.exp().item()+m.logit_bias.item(); scores=torch.from_numpy(logits).sigmoid().numpy()
    timing['image_encoding_s']=time.perf_counter()-t
    groups=[np.flatnonzero(np.array(prompt_labels)==c) for c in names]; cc=np.column_stack([cosine[:,g].mean(1) for g in groups]); cs=np.column_stack([scores[:,g].mean(1) for g in groups]); np.savez_compressed(out/'embeddings.npz',image_raw=rawi.numpy(),text_raw=rawt.numpy(),image_normalized=zi,text_normalized=zt); np.savez_compressed(out/'similarities.npz',cosine=cosine,logits=logits,sigmoid_scores=scores,class_cosine=cc,class_mean_sigmoid=cs,classes=np.array(names)); from scipy.spatial.distance import cdist
    z=np.concatenate([zi,zt]); np.save(out/'joint_distances.npy',cdist(z,z)); rows=[]; summary=[]
    for i,v in enumerate(vr):
        order=np.argsort(-cc[i]); ref=REF.get(v['sam3_reference'],v['sam3_reference']); rank=None
        for r,j in enumerate(order,1):
            g=groups[j]; values=cosine[i,g]; rows.append({'view_index':i,'region':v['region'],'mode':v['mode'],'rank':r,'class':names[j],'mean_cosine':float(cc[i,j]),'mean_sigmoid':float(cs[i,j]),'prompt_cosine_std':float(values.std()),'prompt_cosine_min':float(values.min()),'prompt_cosine_max':float(values.max())})
            if names[j]==ref: rank=r
        top=[names[j] for j in order[:3]]; summary.append(dict(view_index=i,region=v['region'],mode=v['mode'],sam3_reference=v['sam3_reference'],top1=top[0],top2=top[1] if len(top)>1 else None,top3=top[2] if len(top)>2 else None,margin_cosine=float(cc[i,order[0]]-cc[i,order[1]]) if len(order)>1 else None,reference_rank=rank))
    csvout(out/'rankings.csv',rows); csvout(out/'summary.csv',summary); agreement={}
    for mode in ['crop','isolated','contextual']:
        rr=[r for r in summary if r['mode']==mode]; n=len(rr)
        if n: agreement[mode]={'n':n,'reference_in_catalog':sum(r['reference_rank'] is not None for r in rr),'top1_agreement':sum(r['reference_rank']==1 for r in rr)/n,'top3_agreement':sum(r['reference_rank'] is not None and r['reference_rank']<=3 for r in rr)/n}
    dump(out/'agreement.json',agreement); timing['total_s']=time.perf_counter()-t0; dump(out/'timing.json',timing); dump(out/'limitations.json',{'scores_calibrated':False,'reference_is_ground_truth':False,'catalog':opts.get('catalog'),'global_top_k':'fixed number of hypotheses, not proof of presence'})
    return [names[j] for j in np.argsort(-cc[0])[:opts.get('top_k',4)]]

def qwen(source,out,opts,regions=None):
    import requests
    session=requests.Session(); session.trust_env=False; api=CONFIG.ollama_base_url; model=CONFIG.ollama_model; tags=session.get(api+'/api/tags',timeout=(10,60)); tags.raise_for_status()
    if model not in [m['name'] for m in tags.json().get('models',[])]: raise RuntimeError('Qwen no disponible. Inicie Ollama con el modelo existente.')
    dump(out/'installed_model.json',next((m for m in tags.json().get('models',[]) if m['name']==model),{}))
    dump(out/'qwen_model.json',{'model':model,'think':False,'num_ctx':4096,'num_predict':1024,'temperature':OPTIONS['temperature'],'seed':OPTIONS['seed']})
    try:
        im=Image.open(source).convert('RGB'); rows=[]; discovered=[]
        def query(key,img,prompt,task=None):
            import io
            buf=io.BytesIO(); img.save(buf,format='PNG'); payload=dict(model=model,stream=False,think=False,keep_alive='30m',format='json',options={**OPTIONS,'num_ctx':4096,'num_predict':1024},messages=[dict(role='user',content=prompt,images=[base64.b64encode(buf.getvalue()).decode()])]); dump(out/f'{key}_request.json',payload); t=time.perf_counter(); print('Qwen',key,flush=True)
            r=session.post(api+'/api/chat',json=payload,timeout=(10,1800)); r.raise_for_status(); raw=r.json(); dump(out/f'{key}_raw.json',raw); content=raw.get('message',{}).get('content',''); (out/f'{key}_response.txt').write_text(content,encoding='utf8'); status='ok'; data={}
            try:
                data=parse_content(content)
                if task: validate(task,data)
                if not raw.get('done') or raw.get('done_reason')=='length': status='review'
            except (ValueError,TypeError,KeyError): status='review'
            dump(out/f'{key}_parsed.json',data); rec=dict(task=key,status=status,wall_s=time.perf_counter()-t,load_s=raw.get('load_duration',0)/1e9,prompt_eval_s=raw.get('prompt_eval_duration',0)/1e9,eval_s=raw.get('eval_duration',0)/1e9,output_tokens=raw.get('eval_count')); rows.append(rec); csvout(out/'timing.csv',rows); return data
        if regions is None:
            for key in opts.get('qwen_tasks',list(TASKS)):
                _,prompt=TASKS[key]; data=query(key,im,prompt,key)
                if key=='004C' and isinstance(data.get('regions'),list):
                    try: draw_boxes(im,data['regions'],out)
                    except (KeyError,TypeError,ValueError): pass
                if key=='004A': discovered=[r['name'] for r in data.get('foods',[]) if isinstance(r,dict) and isinstance(r.get('name'),str) and r['name'].strip() and r['name'].lower() not in ('english food name','unknown','food')]
            dump(out/'discovered_concepts.json',discovered)
        else:
            rr=[]; (out/'views').mkdir(exist_ok=True)
            views=make_views(im,*regions) if np.any(regions[0]) else []
            for reg,mode,ref,img,_ in views:
                if mode not in opts.get('region_modes',['crop']): continue
                key=f'{reg}_{mode}'; img.save(out/'views'/f'{key}.png'); data=query(key,img,'Identify the primary visible food in the target region. If uncertain, say unknown. Return a JSON object with keys name, alternative_names, visual_evidence, uncertainty. Do not invent ingredients. For a contextual view focus on the region that has not been faded.'); rr.append(dict(region=reg,mode=mode,reference=ref,prediction=data.get('name','unknown'),alternatives=json.dumps(data.get('alternative_names',[]),ensure_ascii=False),uncertainty=data.get('uncertainty',''),evidence=data.get('visual_evidence','')))
            csvout(out/'results.csv',rr); dump(out/'limitations.json',{'reference_is_ground_truth':False,'labels_sent_to_qwen':False,'no_calibrated_confidence':True})
        return list(dict.fromkeys(discovered))
    finally:
        session.close()
