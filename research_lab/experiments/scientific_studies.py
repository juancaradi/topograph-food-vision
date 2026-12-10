"""Explicit batch plans over registered images; retries create new runs, never overwrite evidence."""
import argparse, json, subprocess, sys, uuid
from pathlib import Path
from experiments.scientific_store import ROOT, atomic, read, relative, new_run, utc, images, verify_science
from experiments.registry import BY_ID
from experiments.protocols.cli import build_job, parser_for


def create(root,experiment_id,image_ids,configurations,kind='benchmarks'):
    root=Path(root);e=BY_ID[experiment_id]
    if kind not in ('benchmarks','ablations','sensitivity','robustness','scalability'):raise ValueError('Invalid study kind')
    catalog={r['image_id']:r for r in images(root)}
    if not image_ids or not configurations:raise ValueError('Select images and configurations')
    if any(i not in catalog for i in image_ids):raise ValueError('Unknown image ID')
    if any(not isinstance(c,dict) or not isinstance(c.get('options',{}),dict) for c in configurations):raise ValueError('Configurations must be JSON objects with options')
    folder=root/'studies'/kind/('study_'+uuid.uuid4().hex);folder.mkdir(parents=True)
    tasks=[]
    for image_id in dict.fromkeys(image_ids):
        for i,c in enumerate(configurations):
            # Use production CLI validation/defaults. Image must be in local bank.
            args=['--image',str(root/catalog[image_id]['canonical'])]
            if c.get('concepts') is not None:args+=['--concepts',c['concepts']]
            if e.id=='011' and c.get('all_subsets'):args+=['--all-subsets']
            if e.id=='012' and c.get('all_semantic_subsets'):args+=['--all-semantic-subsets']
            if e.id in ('010','011','012','013') and c.get('geometry_experts'):args+=['--geometry-experts',*c['geometry_experts']]
            if e.id in ('006','008') and c.get('expert'):args+=['--expert',c['expert']]
            if e.id in ('002','004','005') and c.get('task'):args+=['--task',c['task']]
            a=parser_for(e).parse_args(args);job=build_job(e,a);job['options'].update(c.get('options',{}));job['image']=catalog[image_id]['canonical']
            tasks.append({'task_id':f'{len(tasks):06d}','image_id':image_id,'config_index':i,'job':job})
    atomic(folder/'study_config.json',{'schema':'topograph.study/1','experiment_id':e.id,'kind':kind,'created_utc':utc(),'configurations':configurations,'tasks':tasks});return folder


def run(root,folder):
    root=Path(root).resolve();folder=Path(folder).resolve();relative(folder,root/'studies');plan=read(folder/'study_config.json');e=BY_ID[plan['experiment_id']]
    lock=folder/'running.lock'
    try:fd=lock.open('x')
    except FileExistsError:raise RuntimeError('Study lock exists. Check no worker is running before manually removing it.')
    with fd:fd.write(utc())
    try:
        for task in plan['tasks']:
            state=folder/'tasks'/(task['task_id']+'.json');old=read(state) if state.exists() else {'attempts':[]}
            if old.get('state')=='complete':
                p=root/old['attempts'][-1]['run'];
                if (p/'scientific_manifest.json').is_file() and not verify_science(p):continue
            job=dict(task['job']);job['image']=str(root/job['image']);out=new_run(root,e.bucket);job.update(e.identity(),output=str(out));atomic(out/'job.json',job)
            old['attempts'].append({'run':relative(out,root),'started_utc':utc()});old['state']='running';atomic(state,old)
            cmd=[sys.executable,'-u','-m']+(['lab.worker',str(out/'job.json')] if e.neural else ['experiments.module_worker','--job',str(out/'job.json')]);print('Study',task['task_id'],out,flush=True)
            with (out/'execution.log').open('w',encoding='utf8') as log:
                proc=subprocess.run(cmd,cwd=ROOT.parent,stdout=log,stderr=subprocess.STDOUT)
            old['attempts'][-1]['returncode']=proc.returncode;old['state']='complete' if proc.returncode==0 and (out/'run_record.json').exists() and read(out/'run_record.json')['state']=='complete' else 'failed';atomic(state,old)
    finally:lock.unlink(missing_ok=True)
    return status(folder)


def status(folder):
    plan=read(folder/'study_config.json');rows=[]
    for t in plan['tasks']:
        p=folder/'tasks'/(t['task_id']+'.json');s=read(p) if p.exists() else {'state':'pending','attempts':[]};rows.append({k:t[k] for k in ('task_id','image_id','config_index')}|{'state':s['state'],'attempts':len(s['attempts']),'run':s['attempts'][-1]['run'] if s['attempts'] else None})
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','status']);p.add_argument('folder',type=Path);a=p.parse_args();print(json.dumps(run(ROOT,a.folder) if a.action=='run' else status(a.folder),ensure_ascii=False,indent=2))
