"""Additive, local evidence records. Never rewrite scientific outputs or upstream runs."""
import csv, hashlib, json, os, platform, sys, time, threading, traceback, subprocess, functools
from pathlib import Path
from datetime import datetime, timezone
from importlib import metadata
from lab.core import ROOT, MODELS, CONFIG, dump, read, csvout


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def utc():return datetime.now(timezone.utc).isoformat()


def file_record(p,root):
    return {'path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,'sha256':digest(p)}


def environment():
    # Source tree fingerprint works even before git init or with uncommitted changes.
    files=[]
    for base in (ROOT/'experiments',ROOT/'lab',ROOT/'tgfv',ROOT/'catalogs',ROOT.parent/'annotation_studio'/'studio'):
        for p in sorted(base.rglob('*')):
            if p.is_file() and p.suffix in ('.py','.json') and '__pycache__' not in p.parts:files.append(file_record(p,ROOT.parent))
    for p in (ROOT/'app.py',ROOT.parent/'requirements-inference.txt',ROOT.parent/'topograph_config.py',ROOT.parent/'config.example.json'):
        if p.is_file():files.append(file_record(p,ROOT.parent))
    try:
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,stderr=subprocess.DEVNULL,text=True,timeout=5).strip()
    except (OSError,subprocess.SubprocessError):commit=None
    return {'timestamp_utc':utc(),'python':sys.version,'platform':platform.platform(),'machine':platform.machine(),'logical_cpus':os.cpu_count(),'git_commit':commit,'source_files':files,'source_sha256':hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),'packages':{d.metadata['Name']:d.version for d in metadata.distributions() if d.metadata.get('Name')},'seeds_note':'See actual options, Qwen requests and graphon sample seeds. No global determinism is asserted.'}


def model_inventory():
    # Cache hashes locally by path, size, modification and creation/change times. Not an execution claim.
    cache=ROOT.parent/'.local'/'model_hash_cache.json'
    try:old=read(cache)
    except (ValueError,OSError):old={}
    new={};rows=[]
    seen=set()
    for role, asset in sorted(CONFIG.models.items()):
        candidates=sorted(asset.rglob('*')) if asset.is_dir() else [asset]
        for p in candidates:
            if not p.is_file() or p.name=='README.md':continue
            p=p.resolve()
            if p in seen:continue
            seen.add(p)
            key=str(p); s=p.stat();signature=[s.st_size,s.st_mtime_ns,s.st_ctime_ns];v=old.get(key,{})
            if v.get('stat')!=signature:v={'stat':signature,'sha256':digest(p)}
            logical=p.relative_to(MODELS).as_posix() if p.is_relative_to(MODELS) else role+'/'+(p.relative_to(asset).as_posix() if asset.is_dir() else p.name)
            new[key]=v;rows.append({'path':logical,'model_role':role,'bytes':s.st_size,'sha256':v['sha256'],'cached':old.get(key)==v})
    try:
        cache.parent.mkdir(parents=True,exist_ok=True);tmp=cache.with_name(f'{cache.name}.{os.getpid()}.tmp');dump(tmp,new);os.replace(tmp,cache)
    except OSError:pass
    return {'scope':'Inventory of local checkpoint files at run start; not proof all were loaded. Ollama digest in its own response/state files. Cached hashes keyed by file stat.','files':rows}


class Monitor:
    def __init__(self,out,interval=1.):
        self.out=out;self.interval=interval;self.rows=[];self.stop=threading.Event();self.start=time.perf_counter();self.last={};self.prev=None;self.gpu=None;self.reason=None
    def __enter__(self):
        self.out.mkdir(parents=True,exist_ok=True)
        try:
            import psutil
            self.ps=psutil;self.root=psutil.Process();psutil.cpu_percent(None)
        except ImportError:self.reason='psutil not installed';return self
        try:
            import pynvml as nv
            nv.nvmlInit();self.gpu=nv
        except Exception:self.gpu=None
        try:self.sample()
        except Exception as e:self.reason=str(e)
        self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start();return self
    def sample(self):
        ps=self.ps;now=time.perf_counter();row={'elapsed_s':now-self.start,'host_cpu_pct':ps.cpu_percent(None),'host_ram_mib':ps.virtual_memory().used/2**20,'host_ram_pct':ps.virtual_memory().percent};tree={};ollama={}
        try:procs=[self.root,*self.root.children(recursive=True)]
        except ps.Error:procs=[self.root]
        def collect(p,target):
            try:
                with p.oneshot():
                    c=p.cpu_times();target[(p.pid,p.create_time())]=(p.memory_info().rss,c.user+c.system)
            except (ps.Error,OSError):pass
        for p in procs:collect(p,tree)
        for p in ps.process_iter(['name']):
            try:
                if 'ollama' in (p.info['name'] or '').lower():collect(p,ollama)
            except ps.Error:pass
        for key,items in [('worker_tree',tree),('ollama_processes',ollama)]:
            row[key+'_rss_mib']=sum(v[0] for v in items.values())/2**20 if items else None
            old=self.last.get(key,{});common=items.keys()&old.keys();row[key+'_cpu_pct_one_core']=100*sum(max(0,items[k][1]-old[k][1]) for k in common)/(now-self.prev) if self.prev is not None and common and now>self.prev else None;self.last[key]=items
        self.prev=now
        if self.gpu:
            try:
                nv=self.gpu
                for i in range(nv.nvmlDeviceGetCount()):
                    h=nv.nvmlDeviceGetHandleByIndex(i);mem=nv.nvmlDeviceGetMemoryInfo(h);row[f'gpu{i}_vram_used_mib']=mem.used/2**20;row[f'gpu{i}_util_pct']=nv.nvmlDeviceGetUtilizationRates(h).gpu
            except Exception:pass
        self.rows.append(row)
    def loop(self):
        while not self.stop.wait(self.interval):
            try:self.sample();csvout(self.out/'resources.csv',self.rows)
            except Exception as e:self.reason=str(e)
    def __exit__(self,*_):
        self.stop.set()
        if hasattr(self,'thread'):
            self.thread.join()
            try:self.sample()
            except Exception as e:self.reason=str(e)
        if self.gpu:
            try:self.gpu.nvmlShutdown()
            except Exception:pass
        try:csvout(self.out/'resources.csv',self.rows)
        except OSError as exc:self.reason=str(exc)
        keys={k for r in self.rows for k in r if k!='elapsed_s'};peaks={k:max(r[k] for r in self.rows if r.get(k) is not None) for k in keys if any(r.get(k) is not None for r in self.rows)}
        dump(self.out/'summary.json',{'sample_interval_s':self.interval,'samples':len(self.rows),'sampled_peak':peaks,'gpu_available':any(k.startswith('gpu') for k in keys),'warning':self.reason,'scope':'RSS sum may double count shared memory. CPU tree uses one-core 100%, can exceed 100%; short-lived children may be missed. GPU is device-wide; Ollama processes include unrelated requests. Peaks sampled, not exact. Missing is unavailable, not zero.'})


def manifest(out):
    files=[]
    for p in sorted(out.rglob('*')):
        if p.is_file() and p.name not in ('manifest.json','execution.log','scientific_manifest.json','derived_manifest.json','run_record.json','status.json') and not p.is_symlink():files.append(file_record(p,out))
    dump(out/'manifest.json',{'schema':'topograph.evidence/1','created_utc':utc(),'complete':read(out/'metadata.json').get('complete',False) if (out/'metadata.json').exists() else False,'files':files,'total_bytes':sum(x['bytes'] for x in files),'excluded':['manifest.json (self)','execution.log (parent process may still write)'],'ground_truth':'Only evaluation.json in a separate evaluation directory may represent reviewed reference; model scores are diagnostics.'})


def tracked(get_out):
    """Record one worker invocation, including failures; export errors must not mask inference errors."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapped(*args,**kwargs):
            out=Path(get_out(*args,**kwargs));out.mkdir(parents=True,exist_ok=True);errors=[];t=time.perf_counter()
            if (out/'run_record.json').exists():raise FileExistsError('Finalized run is immutable; allocate a new run.')
            for name,func in [('environment',environment),('model_inventory',model_inventory)]:
                try:dump(out/(name+'.json'),func())
                except Exception as e:errors.append(name+': '+str(e))
            from experiments.scientific_store import atomic
            atomic(out/'status.json',{'state':'running','updated_utc':utc()})
            try:
                with Monitor(out/'telemetry'):return fn(*args,**kwargs)
            finally:
                try:
                    from experiments.evidence_figures import export
                    export(out,limit=int(os.getenv('TOPOGRAPH_FIGURE_LIMIT','60')))
                except Exception as e:errors.append('figures: '+str(e))
                try:
                    dump(out/'evidence_status.json',{'elapsed_including_setup_and_export_s':time.perf_counter()-t,'errors':errors,'raw_capture':'Only exposed and explicitly captured tensors. See per-expert capture records. No hidden Qwen activations.'});manifest(out)
                except Exception as e:print('Evidence manifest unavailable:',e,flush=True)
                try:
                    from experiments.scientific_store import finalize, derived_manifest
                    source = args[0].get('image') if args and isinstance(args[0],dict) else (args[0] if len(args)==3 else None)
                    finalize(out, ROOT/'outputs', source=source)
                    derived_manifest(out)
                except Exception as e:print('Scientific catalog unavailable:',e,flush=True)
        return wrapped
    return deco


def verify(out):
    out=Path(out);m=read(out/'manifest.json');return [r['path'] for r in m['files'] if not (out/r['path']).is_file() or digest(out/r['path'])!=r['sha256']]


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=['verify','figures','evaluate']);p.add_argument('run',type=Path);p.add_argument('--limit',type=int,default=0,help='0 = all figures');p.add_argument('--annotation',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.action=='verify':
        bad=verify(a.run);print('Integrity:',bad or 'OK');sys.exit(bool(bad))
    elif a.action=='figures':
        from experiments.evidence_figures import export
        from experiments.scientific_store import verify_science, derived_manifest
        if (a.run/'scientific_manifest.json').exists() and verify_science(a.run):p.error('Scientific evidence changed; refuse to regenerate figures.')
        export(a.run,a.limit);manifest(a.run);derived_manifest(a.run)
    else:
        from experiments.evidence_evaluation import evaluate
        if not a.annotation or not a.output:p.error('--annotation and --output required')
        evaluate(a.run,a.annotation,a.output)
