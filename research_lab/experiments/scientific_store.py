"""Versioned scientific catalog. Native engine artifacts remain readable in place.
SQLite is a rebuildable index; immutable manifests and content references are authoritative.
No automatic deletion, relocation of legacy runs, or implicit inference-cache hits.
"""
import argparse, hashlib, io, json, os, sqlite3, uuid
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image
from experiments.registry import EXPERIMENTS, BY_ENGINE

ROOT=Path(__file__).resolve().parents[1]/'outputs'
BUCKETS={e.bucket:e.script for e in EXPERIMENTS}
BUCKETS.update({e.engine:e.script for e in EXPERIMENTS})
BUCKETS['studio_experts']='studio_experts'
LEGACY=tuple(dict.fromkeys(e.bucket for e in EXPERIMENTS))+('studio_experts',)


def utc():return datetime.now(timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def pixel_hash(image):
    im=image.convert('RGB');return hashlib.sha256(f'RGB:{im.width}:{im.height}:'.encode()+im.tobytes()).hexdigest()
def relative(path,root):return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
def bucket_path(root,bucket):
    if bucket not in BUCKETS:raise ValueError('Unknown experiment bucket: '+bucket)
    return Path(root)/'experiments'/BUCKETS[bucket]
def new_run(root,bucket):
    p=bucket_path(root,bucket)/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+uuid.uuid4().hex[:8]);p.mkdir(parents=True,exist_ok=False)
    atomic(p/'status.json',{'state':'pending','created_utc':utc(),'schema':'topograph.store/2'});return p

def run_dirs(root,bucket=None):
    root=Path(root);buckets=[bucket] if bucket else LEGACY
    for b in buckets:
        b=next((e.bucket for e in EXPERIMENTS if e.engine==b),b)
        for base in (bucket_path(root,b),root/b):
            for p in sorted(base.glob('*'),reverse=True):
                if p.is_dir() and any((p/n).is_file() for n in ('metadata.json','status.json')):yield p

def register_image(root,data,name='image.png'):
    """Preserve exact source bytes separately from canonical RGB pixels."""
    root=Path(root);im=Image.open(io.BytesIO(data));fmt=im.format;im=im.convert('RGB');pid=pixel_hash(im);fid=hashlib.sha256(data).hexdigest();folder=root/'images'/('img_'+pid);folder.mkdir(parents=True,exist_ok=True)
    canonical=folder/'canonical.png'
    if not canonical.exists():
        tmp=folder/('.canonical_'+uuid.uuid4().hex+'.tmp');im.save(tmp,format='PNG');os.replace(tmp,canonical)
    elif pixel_hash(Image.open(canonical))!=pid:raise ValueError('Canonical image corrupted: '+pid)
    suffix={'JPEG':'.jpg','PNG':'.png','WEBP':'.webp','TIFF':'.tiff','BMP':'.bmp'}.get(fmt,'.bin');source=folder/'originals'/(fid+suffix);source.parent.mkdir(exist_ok=True)
    if not source.exists():
        tmp=source.with_name('.'+uuid.uuid4().hex+'.tmp');tmp.write_bytes(data);os.replace(tmp,source)
    elif digest(source)!=fid:raise ValueError('Original image corrupted: '+fid)
    rec={'image_id':'img_'+pid,'pixel_sha256':pid,'width':im.width,'height':im.height,'mode':'RGB','canonical_sha256':digest(canonical),'canonical':relative(canonical,root)}
    if not (folder/'metadata.json').exists():atomic(folder/'metadata.json',rec)
    side=source.with_suffix(source.suffix+'.json')
    if not side.exists():atomic(side,{'source_sha256':fid,'original_name':Path(name).name,'format':fmt,'path':relative(source,root)})
    return canonical,rec

def images(root):
    for p in sorted((Path(root)/'images').glob('*/metadata.json')):
        try:
            r=read(p)
            if (Path(root)/r['canonical']).is_file():yield r
        except (ValueError,OSError,KeyError):continue

def category(rel):
    p=Path(rel);n=p.name.lower()
    if 'figures' in p.parts:return 'figures'
    if 'telemetry' in p.parts or 'timing' in n or 'state_before' in n or 'state_after' in n:return 'telemetry'
    if n in ('execution.log','error.txt') or n.endswith('.log'):return 'logs'
    if n in ('job.json','options.json','studio_options.json','concepts.json','prompts.json'):return 'config'
    if n in ('environment.json','model_inventory.json','metadata.json','evidence_status.json'):return 'provenance'
    if n in ('original.png','studio_input.png','semantic_input.npz','semantic_input.json'):return 'input'
    if any(s in n for s in ('persistence','graphon','analysis_arrays','distance','correspondence','geometry_scores','semantic_scores','groups.json')):return 'mathematics'
    if n.startswith(('raw','embedding','visual_embedding','similarities')) or 'neural_capture' in p.parts or 'response' in n:return 'raw'
    if n in ('prediction.json','prediction.csv','prediction.png','regions.npz','semantic_result.json'):return 'predictions'
    if n.endswith('.csv') or n in ('summary.json','coverage.json','agreement.json'):return 'metrics'
    if n.endswith(('.png','.jpg','.jpeg','.svg','.webp')):return 'figures'
    return 'processed'

CONTROL={'manifest.json','scientific_manifest.json','derived_manifest.json','run_record.json','status.json'}
def science_files(out):
    for p in sorted(out.rglob('*')):
        if not p.is_file() or p.is_symlink() or p.name in CONTROL or p.name.endswith('.tmp') or 'figures' in p.relative_to(out).parts or p.name=='execution.log':continue
        yield p

def verify_science(out):
    out=Path(out);m=read(out/'scientific_manifest.json');bad=[]
    if (out/'run_record.json').exists() and read(out/'run_record.json')['science_sha256']!=digest(out/'scientific_manifest.json'):bad.append('scientific_manifest.json')
    for f in m['files']:
        p=out/f['path']
        if not p.resolve().is_relative_to(out.resolve()) or not p.is_file() or digest(p)!=f['sha256']:bad.append(f['path'])
    return bad

def finalize(out,root=ROOT,source=None):
    out=Path(out).resolve();root=Path(root).resolve()
    if not out.is_relative_to(root):return None # explicit external --out is supported by legacy engine
    meta=read(out/'metadata.json') if (out/'metadata.json').is_file() else {}
    state='complete' if meta.get('complete') else 'failed'
    if (out/'run_record.json').exists():
        if verify_science(out):raise ValueError('Scientific evidence changed; create a new run.')
        rec=read(out/'run_record.json');index_run(root,rec);return rec
    image=None
    if (out/'original.png').exists():
        actual=out/'original.png';candidate=Path(source) if source else actual
        if not candidate.is_file() or pixel_hash(Image.open(candidate))!=pixel_hash(Image.open(actual)):candidate=actual
        _,image=register_image(root,candidate.read_bytes(),candidate.name)
    job=read(out/'job.json') if (out/'job.json').exists() else {}
    exp=meta.get('experiment_id') or job.get('experiment_id')
    if not exp:
        e=next((e for e in EXPERIMENTS if out.parent.name in (e.bucket,e.script)),None);exp=e.id if e else None
    files=[{'path':relative(p,out),'sha256':digest(p),'bytes':p.stat().st_size,'category':category(relative(p,out))} for p in science_files(out)]
    atomic(out/'scientific_manifest.json',{'schema':'topograph.science/2','files':files,'complete':state=='complete'})
    dependencies=[]
    for role,v in meta.get('sources',{}).items():
        if isinstance(v,dict) and v.get('path'):dependencies.append({'role':role,**v,'path':v['path'].replace('\\','/')})
    rec={'schema':'topograph.store/2','run_id':relative(out,root),'experiment_id':exp,'state':state,'indexed_utc':utc(),'image_id':image['image_id'] if image else None,'path':relative(out,root),'science_sha256':digest(out/'scientific_manifest.json'),'dependencies':dependencies,'options':meta.get('options',job.get('options',{})),'artifact_count':len(files),'artifact_bytes':sum(f['bytes'] for f in files)}
    atomic(out/'run_record.json',rec);atomic(out/'status.json',{'state':state,'updated_utc':utc()});index_run(root,rec);return rec

SCHEMA='''CREATE TABLE IF NOT EXISTS runs(run_id TEXT PRIMARY KEY, experiment_id TEXT, image_id TEXT, state TEXT, path TEXT, record TEXT);
CREATE TABLE IF NOT EXISTS artifacts(run_id TEXT NOT NULL,path TEXT NOT NULL,sha256 TEXT NOT NULL,bytes INTEGER NOT NULL,category TEXT NOT NULL,PRIMARY KEY(run_id,path));
CREATE INDEX IF NOT EXISTS artifacts_sha ON artifacts(sha256);
CREATE TABLE IF NOT EXISTS dependencies(run_id TEXT,role TEXT,source TEXT,PRIMARY KEY(run_id,role));'''
def connect(root):
    folder=Path(root)/'registry';folder.mkdir(parents=True,exist_ok=True);db=sqlite3.connect(folder/'experiments.sqlite',timeout=30);db.executescript(SCHEMA);return db

def derived_manifest(out):
    out=Path(out);files=[]
    for p in sorted((out/'figures').rglob('*')):
        if p.is_file():files.append({'path':relative(p,out),'bytes':p.stat().st_size,'sha256':digest(p)})
    atomic(out/'derived_manifest.json',{'schema':'topograph.figures/2','files':files,'updated_utc':utc()})

def index_run(root,rec):
    root=Path(root);rid=rec['run_id'];folder=root/rec['path'];files=read(folder/'scientific_manifest.json')['files']
    # One index of immutable references, not another copy of tensors.
    atomic(root/'evidence'/'by_run'/(hashlib.sha256(rid.encode()).hexdigest()+'.json'),{'run_id':rid,'science_sha256':rec['science_sha256'],'files':[f for f in files if f['category'] in ('raw','processed','mathematics','predictions')]})
    db=connect(root)
    try:
        with db:
            db.execute('INSERT OR REPLACE INTO runs VALUES(?,?,?,?,?,?)',(rid,rec['experiment_id'],rec['image_id'],rec['state'],rec['path'],json.dumps(rec,ensure_ascii=False)))
            db.execute('DELETE FROM artifacts WHERE run_id=?',(rid,));db.execute('DELETE FROM dependencies WHERE run_id=?',(rid,))
            db.executemany('INSERT INTO artifacts VALUES(?,?,?,?,?)',[(rid,f['path'],f['sha256'],f['bytes'],f['category']) for f in files]);db.executemany('INSERT INTO dependencies VALUES(?,?,?)',[(rid,x['role'],x['path']) for x in rec['dependencies']])
    finally:db.close()

def rebuild(root):
    root=Path(root);errors=[];n=0
    # No mutation of legacy runs other than additive catalog metadata; active jobs excluded.
    for p in run_dirs(root):
        try:
            if (p/'run_record.json').exists():
                rec=read(p/'run_record.json')
                if verify_science(p):raise ValueError('Scientific manifest mismatch')
                index_run(root,rec);n+=1
            elif not (p/'status.json').exists() and (p/'metadata.json').is_file() and read(p/'metadata.json').get('complete') is True:
                if (p/'manifest.json').exists():
                    from experiments.evidence import verify
                    if verify(p):raise ValueError('Legacy manifest mismatch')
                finalize(p,root);n+=1
        except (ValueError,OSError,KeyError,sqlite3.Error) as e:errors.append({'path':relative(p,root),'error':str(e)})
    db=connect(root)
    try:
        with db:
            for rid,path in db.execute('SELECT run_id,path FROM runs').fetchall():
                if not (root/path/'run_record.json').is_file():
                    for table in ('dependencies','artifacts','runs'):db.execute('DELETE FROM '+table+' WHERE run_id=?',(rid,))
    finally:db.close()
    atomic(root/'registry'/'schema_version.json',{'schema':'topograph.store/2','indexed':n,'errors':errors,'updated_utc':utc()});return n,errors

def records(root):
    for p in run_dirs(root):
        if (p/'run_record.json').is_file():
            try:yield read(p/'run_record.json')
            except (ValueError,OSError):continue

def artifacts(root):
    db=connect(root)
    try:
        return [dict(zip(('sha256','bytes','category','references','example'),r)) for r in db.execute('SELECT sha256,MAX(bytes),MIN(category),COUNT(*),MIN(run_id || \'/\' || path) FROM artifacts GROUP BY sha256 ORDER BY MAX(bytes) DESC')]
    finally:db.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['reindex','list','verify']);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--run',type=Path);a=p.parse_args()
    if a.action=='reindex':print(rebuild(a.root))
    elif a.action=='list':print(json.dumps(list(records(a.root)),indent=2,ensure_ascii=False))
    else:
        if not a.run:p.error('--run required')
        bad=verify_science(a.run);print(bad or 'OK');raise SystemExit(bool(bad))
if __name__=='__main__':main()
