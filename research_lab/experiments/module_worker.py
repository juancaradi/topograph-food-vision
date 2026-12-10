"""Run one scientific module from fresh or frozen upstream evidence.
All outputs are local; upstream runs are read-only. No model weights are changed.
"""
import argparse,shutil,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
from PIL import Image
from lab.core import ROOT,read,dump,sha,image_copy,new_run
from experiments import m4_image_fusion as m4
from experiments.registry import identity

MODULES={
 'tda_geometry':'TDA_geometrica','tda_semantic':'TDA_semantica',
 'graphon_geometry':'Graphons_geometricos','graphon_semantic':'Graphons_semanticos',
 'correspondence':'Correspondencia_geometrica','fusion_geometry':'Fusion_geometrica',
 'fusion_semantic':'Fusion_semantica','m4':'M4_live'}
EXPERTS={'sam3':'SAM_3','yoloe':'YOLOE','mask2former':'Mask2Former'}
GEOMETRY={'tda_geometry','graphon_geometry'}; SEMANTIC={'tda_semantic','graphon_semantic'}
VARIANTS=('baseline','tda','graphons','tda_graphons')


def pixels(p):
    return np.asarray(Image.open(p).convert('RGB'))


def source_run(p):
    p=Path(p).resolve()
    if not p.is_relative_to((ROOT/'outputs').resolve()): raise ValueError('Seleccione una ejecución local de outputs')
    if not read(p/'metadata.json').get('complete'): raise ValueError('Ejecución fuente incompleta: '+str(p))
    if (p/'scientific_manifest.json').exists():
        from experiments.scientific_store import verify_science
        if verify_science(p):raise ValueError('Evidencia científica fuente modificada')
    if (p/'manifest.json').exists():
        from experiments.evidence import digest
        hashes={r['path']:r['sha256'] for r in read(p/'manifest.json')['files']}
        if hashes.get('original.png')!=digest(p/'original.png'):raise ValueError('Imagen fuente modificada respecto al manifiesto')
    return p


def check_image(p,original):
    if not np.array_equal(pixels(p/'original.png'),pixels(original)): raise ValueError('Las fuentes deben corresponder a la misma imagen (píxeles RGB exactos).')


def copy_files(src,dst,names):
    dst.mkdir(parents=True,exist_ok=True)
    from experiments.evidence import digest
    manifest_root=next((d for d in (src,*src.parents) if (d/'scientific_manifest.json').is_file() or (d/'manifest.json').is_file()),None)
    manifest_name='scientific_manifest.json' if manifest_root and (manifest_root/'scientific_manifest.json').is_file() else 'manifest.json'
    hashes={r['path']:r['sha256'] for r in read(manifest_root/manifest_name)['files']} if manifest_root else {}
    for name in names:
        p=src/name
        if not p.is_file(): raise FileNotFoundError(str(p))
        if manifest_root:
            key=p.relative_to(manifest_root).as_posix()
            if key not in hashes or digest(p)!=hashes[key]:raise ValueError('Evidencia fuente modificada o no indexada: '+key)
        shutil.copy2(p,dst/name)


def copy_expert(src,out,expert):
    # Use only the tensors the downstream engine actually reads.
    names=['semantic_map.npy','normalized_scores.npz'] if expert=='mask2former' else ['masks.npz']
    copy_files(src,out/expert,names)


def copy_semantic(src,out):
    copy_files(src,out,['embeddings.npz','views.json','prompts.json'])
    if (src/'views').is_dir(): shutil.copytree(src/'views',out/'views',dirs_exist_ok=True)


from experiments.evidence import tracked
@tracked(lambda job:job['output'])
def execute(job):
    kind=job['module'];out=Path(job['output']).resolve();out.mkdir(parents=True,exist_ok=True);opt={**m4.DEFAULT,**job.get('options',{})}; meta={**identity(kind),'complete':False,'requested_qwen':m4.MODEL,'module':kind,'options':opt,'stages':[],'sources':{},'ground_truth':False};start=time.perf_counter();dump(out/'metadata.json',meta)
    selected=job.get('geometry_experts',list(EXPERTS))
    def stage(name):
        t=time.perf_counter();print('MODULE > '+name,flush=True);p=subprocess.run([sys.executable,'-u','-m','experiments.m4_image_fusion','--stage',name,'--out',str(out)],cwd=ROOT);meta['stages'].append({'stage':name,'seconds':time.perf_counter()-t,'returncode':p.returncode});dump(out/'metadata.json',meta)
        if p.returncode: raise RuntimeError('Etapa fallida: '+name)
    def record(key,p):
        from experiments.evidence import digest
        meta['sources'][key]={'path':str(p.relative_to(ROOT/'outputs')),'metadata_sha256':sha(p/'metadata.json'),'manifest_sha256':digest(p/'scientific_manifest.json') if (p/'scientific_manifest.json').exists() else digest(p/'manifest.json') if (p/'manifest.json').exists() else None,'manifest_kind':'scientific' if (p/'scientific_manifest.json').exists() else 'legacy','source_options':read(p/'metadata.json').get('options'), 'input_files':[{'path':str(f.relative_to(p)),'sha256':digest(f)} for f in sorted(p.rglob('*')) if f.is_file() and f.name in ('original.png','masks.npz','semantic_map.npy','normalized_scores.npz','regions.npz','embeddings.npz','views.json','prompts.json','qwen_regions.json','groups.json')]}
    def set_concepts(names):
        names=m4.uniq(names)
        if not names:raise ValueError('No hay conceptos válidos para los segmentadores')
        dump(out/'concepts.json',names[:opt['max_concepts']])
    def discover():
        manual=job.get('concepts',[])
        if manual:
            set_concepts(manual);dump(out/'qwen_global.json',[]);dump(out/'siglip_global.json',[]);meta['discovery']='manual';return
        stage('qwen_global');stage('siglip_global');from itertools import zip_longest
        set_concepts(opt.get('extra',[])+[x for pair in zip_longest(read(out/'qwen_global.json'),read(out/'siglip_global.json')) for x in pair if x is not None]);meta['discovery']='automatic'
    def geometry_inputs():
        if mode=='experts':
            vocabulary=[]
            for expert in selected:
                p=source_run(job['sources'][expert]);check_image(p,out/'original.png');copy_expert(p,out,expert);record(expert,p)
                if expert!='mask2former':
                    with np.load(p/'masks.npz',allow_pickle=False) as z:vocabulary.extend(z['classes'].tolist())
            if vocabulary:set_concepts(vocabulary)
            else:dump(out/'concepts.json',[])
            meta['discovery']='saved_experts'
        else:
            if selected==['mask2former']:dump(out/'concepts.json',[]);meta['discovery']='not_needed'
            else:discover()
            for expert in selected:stage(expert)
    def region_inputs():
        if mode=='geometry_run':
            p=source_run(job['sources']['geometry']);check_image(p,out/'original.png');variant=job.get('variant','tda_graphons')
            if variant not in VARIANTS:raise ValueError('Variante desconocida')
            subset=job.get('geometry_subset');node_folder=p
            if subset:
                import csv
                with (p/'subset_ablation.csv').open(encoding='utf8') as f:matches=[r for r in csv.DictReader(f) if r['experts']==subset and r['variant']==variant]
                if len(matches)!=1:raise ValueError('Subconjunto/variante no registrado')
                target=(p/matches[0]['path']).resolve()
                if not target.is_relative_to(p):raise ValueError('Ruta de variante inválida')
                node_folder=target.parent if (target.parent/'nodes.json').exists() else p
                meta['geometry_subset']=subset;meta['geometry_experts']=subset.split('+')
            else:target=p/variant;meta['geometry_experts']=read(p/'metadata.json').get('geometry_experts',list(EXPERTS))
            copy_files(target,out,['regions.npz','groups.json','geometry_scores.csv','correspondence.csv','H0_events.csv','geometry_candidates.npz','geometry_graphons.npz','geometry_persistence.npz']);copy_files(p,out,['concepts.json']);copy_files(node_folder,out,['nodes.json','nodes.npz']);record('geometry',p);meta['geometry_variant']=variant;meta['geometry_source_options']=read(p/'metadata.json')['options']
        else:
            geometry_inputs();stage('geometry')
        (out/'qwen').mkdir(exist_ok=True);stage('qwen_regions');stage('siglip_regions')
    try:
        if not isinstance(selected,list) or not selected or len(set(selected))!=len(selected) or any(x not in EXPERTS for x in selected):raise ValueError('Seleccione expertos geométricos válidos')
        if kind not in MODULES:raise ValueError('Módulo desconocido')
        if min(opt['tda'],opt['graphon'])<0 or opt['tda']+opt['graphon']>1:raise ValueError('Pesos no negativos y suma <=1')
        if not 16<=opt['resolution']<=96 or opt['min_area']<1:raise ValueError('Resolución/área inválida')
        mode=job.get('mode','fresh'); expert=job.get('expert','sam3')
        allowed={'fresh','saved'} if kind in GEOMETRY|SEMANTIC else {'fresh','experts'} if kind in ('correspondence','fusion_geometry') else {'fresh','experts','geometry_run'}|({'saved'} if kind=='fusion_semantic' else set())
        if mode not in allowed:raise ValueError('Modo no admitido por este módulo')
        if mode=='fresh': src=Path(job['image']);
        elif mode=='experts':src=source_run(job['sources'][selected[0]])/'original.png'
        elif mode=='geometry_run':src=source_run(job['sources']['geometry'])/'original.png'
        elif mode=='saved':src=source_run(job['sources']['run'])/'original.png'
        else:raise ValueError('Modo desconocido')
        with Image.open(src) as im:
            if im.width*im.height>1_000_000:raise ValueError('Use una imagen de hasta 1 megapíxel.')
        image_copy(src,out);meta['source_sha256']=sha(src);meta['image_sha256']=sha(out/'original.png');meta['input_mode']=mode;meta['geometry_experts']=selected;dump(out/'options.json',opt)
        if kind in GEOMETRY:
            if expert not in EXPERTS:raise ValueError('Experto desconocido')
            if mode=='saved':
                p=source_run(job['sources']['run']);check_image(p,out/'original.png');copy_expert(p,out,expert);record(expert,p)
            else:
                if expert=='mask2former':dump(out/'concepts.json',[])
                else:set_concepts(job.get('concepts',[]))
                stage(expert)
            from experiments.geometric_analysis import analyze
            analyze(out,expert,opt,kind)
        elif kind in SEMANTIC:
            if mode=='saved':
                p=source_run(job['sources']['run']);check_image(p,out/'original.png');f=p/'siglip_regions' if (p/'siglip_regions/embeddings.npz').exists() else p;copy_semantic(f,out/'semantic_input');record('siglip',p)
            else:stage('siglip_global')
            from experiments.semantic_analysis import analyze
            analyze(out,out/('semantic_input' if mode=='saved' else 'siglip_global'),kind)
        elif kind in ('correspondence','fusion_geometry'):
            geometry_inputs()
            if kind=='correspondence':stage('geometry')
            else:
                from experiments.fusion_experiments import geometry_ablation
                geometry_ablation(out,opt,selected=selected,all_subsets=job.get('all_subsets',False))
        elif kind=='fusion_semantic':
            if mode=='saved':
                p=source_run(job['sources']['run']);check_image(p,out/'original.png');copy_files(p,out,['regions.npz','groups.json','qwen_regions.json']);copy_semantic(p/'siglip_regions',out/'siglip_regions');record('regional_evidence',p);meta['geometry_source_options']=read(p/'metadata.json').get('options') or read(p/'options.json')
            else:region_inputs()
            from experiments.fusion_experiments import semantic_ablation
            semantic_ablation(out,opt,all_subsets=job.get('all_semantic_subsets',False))
        elif kind=='m4':
            region_inputs();stage('final')
        meta['complete']=True
    except Exception as e:meta['error']=str(e);(out/'error.txt').write_text(traceback.format_exc(),encoding='utf8');raise
    finally:meta['wall_s']=time.perf_counter()-start;dump(out/'metadata.json',meta)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True,type=Path);a=p.parse_args();execute(read(a.job))
