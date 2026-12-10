"""Common CLI for named protocols. Reuses production workers and artifact format."""
import argparse, subprocess, sys
from pathlib import Path
from experiments.registry import BY_ID, EXPERIMENTS
from lab.core import ROOT, new_run, dump, read, concepts

DEFAULT_CONCEPTS='rice, red beans, steak, fried plantain, egg'

def parser_for(e):
    p=argparse.ArgumentParser(description=f'{e.id} · {e.title}')
    p.add_argument('--image',type=Path,help='New photograph')
    p.add_argument('--options',type=Path,help='JSON object of engine parameters')
    p.add_argument('--concepts',help='English concepts separated by commas; for fusion, skip global discovery')
    if e.neural:
        if e.id=='002':p.add_argument('--task',choices=['single','sensitivity'],default='single')
        if e.id in ('004','005'):p.add_argument('--task',choices=['single','semantics_to_geometry','geometry_to_semantics'],default='single')
        if e.id=='004':p.add_argument('--queries',choices=['004A','004B','004C','004D'],nargs='+',default=['004A'])
    else:
        if e.id in ('006','008'):p.add_argument('--expert',choices=['sam3','yoloe','mask2former'],default='sam3')
        if e.id in ('006','007','008','009','012'):p.add_argument('--source-run',type=Path,help='Complete local compatible run')
        if e.id in ('010','011','012','013'):
            p.add_argument('--geometry-experts',nargs='+',choices=['sam3','yoloe','mask2former'],help='Subset; default all three')
            for expert in ('sam3','yoloe','mask2former'):p.add_argument('--'+expert+'-run',type=Path)
        if e.id=='011':p.add_argument('--all-subsets',action='store_true')
        if e.id=='012':p.add_argument('--all-semantic-subsets',action='store_true')
        if e.id in ('012','013'):
            p.add_argument('--geometry-run',type=Path);p.add_argument('--geometry-subset',help='Exact experts key from subset_ablation.csv');p.add_argument('--variant',choices=['baseline','tda','graphons','tda_graphons'],default='tda_graphons')
    return p

def build_job(e,a):
    opts=read(a.options) if a.options else {}
    if not isinstance(opts,dict):raise ValueError('--options must contain a JSON object')
    names=concepts(a.concepts) if a.concepts is not None else None
    def existing(p):
        p=p.resolve()
        if not p.exists():raise FileNotFoundError(p)
        return str(p)
    if e.neural:
        if not a.image:raise ValueError('--image is required')
        task=getattr(a,'task','single')
        defaults={'concepts':concepts(DEFAULT_CONCEPTS),'confidence':.25,'size':644 if e.id=='001' else 384 if e.id=='003' else 640,'agnostic':True,'iou':.7,'prompt_free':False}
        if e.id=='002':defaults['variants']=concepts('rice, white rice, cooked rice, cooked white rice, fried plantain')
        if e.id in ('004','005'):defaults.update(segmenter='SAM 3',region_modes=['crop'],catalog='expanded',top_k=4,size=644)
        if e.id=='004':defaults['qwen_tasks']=a.queries
        opts={**defaults,**opts}
        if names is not None:opts['concepts']=names
        if e.id=='004' and task=='semantics_to_geometry' and '004A' not in opts['qwen_tasks']:raise ValueError('004A is required for discovery')
        return {'model':e.engine,'task':task,'image':existing(a.image),'options':opts}
    runs={k:getattr(a,k+'_run',None) for k in ('sam3','yoloe','mask2former')}
    source=getattr(a,'source_run',None);geo=getattr(a,'geometry_run',None)
    if sum([bool(a.image),bool(source),bool(geo),any(runs.values())])!=1:raise ValueError('Choose exactly one input mode: image, source run, three segmenter runs, or geometry run')
    job={'module':e.engine,'options':opts,'sources':{}}
    if e.id in ('006','008'):job['expert']=a.expert
    selected=getattr(a,'geometry_experts',None) or list(runs)
    if e.id in ('010','011','012','013'):job['geometry_experts']=selected
    if e.id=='011':job['all_subsets']=a.all_subsets
    if e.id=='012':job['all_semantic_subsets']=a.all_semantic_subsets
    if a.image:
        job.update(mode='fresh',image=existing(a.image))
        if names is not None:job['concepts']=names
        elif e.id in ('006','008') and a.expert!='mask2former':job['concepts']=concepts(DEFAULT_CONCEPTS)
    elif source:job.update(mode='saved',sources={'run':existing(source)})
    elif geo:job.update(mode='geometry_run',sources={'geometry':existing(geo)},variant=a.variant,geometry_subset=getattr(a,'geometry_subset',None))
    else:
        if set(k for k,v in runs.items() if v)!=set(selected):raise ValueError('All three segmenter runs are required by default; otherwise supply exactly the selected subset')
        job.update(mode='experts',sources={k:existing(runs[k]) for k in selected})
    return job

def main(id,argv=None):
    e=BY_ID[id];p=parser_for(e);a=p.parse_args(argv)
    try:job=build_job(e,a)
    except (ValueError,OSError) as exc:p.error(str(exc))
    out=new_run(e.bucket);job.update(e.identity(),output=str(out));path=out/'job.json';dump(path,job)
    cmd=[sys.executable,'-u','-m']+(['lab.worker',str(path)] if e.neural else ['experiments.module_worker','--job',str(path)])
    print('Output:',out,flush=True)
    with (out/'execution.log').open('w',encoding='utf8') as log:
        with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace') as proc:
            for line in proc.stdout:log.write(line);log.flush();print(line,end='',flush=True)
            return proc.wait()

def catalog():
    for e in EXPERIMENTS:print(f'{e.id}  {e.title:<45} {e.script}.py')
