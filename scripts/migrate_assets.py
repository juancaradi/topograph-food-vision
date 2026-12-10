"""Copy only known checkpoints; never touch source or old results."""
from pathlib import Path
import argparse, hashlib, json, shutil, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from topograph_config import get_config

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def run(source, destination):
    source=source.resolve(); destination=destination.resolve()
    if not source.is_dir(): raise FileNotFoundError(source)
    if source==destination or source in destination.parents:raise ValueError('Destination must be independent of original project')
    cfg=get_config(destination)
    records=[]; missing=[]
    def copy(p,q):
        if not p.is_file() or not p.stat().st_size: return False
        if q.resolve().is_relative_to(source) and not q.exists():raise ValueError(f"Will not create files in the original project: {q}")
        q.parent.mkdir(parents=True,exist_ok=True)
        digest=sha(p)
        if q.exists():
            if sha(q)!=digest:raise FileExistsError(f'Destination differs; not overwritten: {q}')
        else:
            tmp=q.with_name(q.name+'.partial')
            if tmp.exists():raise FileExistsError(f'Remove incomplete copy after inspection: {tmp}')
            shutil.copy2(p,tmp)
            if sha(tmp)!=digest:raise IOError(f'Copy verification failed: {tmp}')
            tmp.rename(q)
        logical=q.relative_to(destination).as_posix() if q.is_relative_to(destination) else str(q)
        print('OK',logical,flush=True)
        records.append({'path':logical,'source':str(p),'size_bytes':p.stat().st_size,'sha256':digest})
        return True
    for file,sub,required in [('sam3.pt','sam3',True),('yoloe-11s-seg.pt','yoloe',True),('mobileclip_blt.ts','yoloe',True),('yoloe-11s-seg-pf.pt','yoloe',False)]:
        candidates=[source/'models'/sub/file,source/'models'/file,source/'TGFV_V0.7.1'/file,source/'TGFV_V0.6'/file,source/'TGFV_V0.7'/file,source/file]
        found=next((p for p in candidates if p.is_file() and p.stat().st_size),None)
        if found is None:
            # Search only the known model/engine directories; skip hidden caches and generated folders.
            for folder in [source/'models',source/'TGFV_V0.7.1',source/'TGFV_V0.6']:
                if not folder.is_dir():continue
                found=next((p for p in folder.rglob(file) if p.is_file() and p.stat().st_size and not any(part in {'outputs','archive','backups','.venv','data'} for part in p.relative_to(folder).parts[:-1])),None)
                if found:break
        keys={'sam3.pt':'sam3','yoloe-11s-seg.pt':'yoloe','mobileclip_blt.ts':'mobileclip','yoloe-11s-seg-pf.pt':'yoloe_prompt_free'}
        if found:copy(found,cfg.model_path(keys[file]))
        else:
            print('MISSING',file,'required' if required else 'optional');
            if required:missing.append(file)
    for rel in ['mask2former/foodseg103/mask2former','siglip2/siglip2-base-patch16-224']:
        p=source/'models'/rel
        target=cfg.model_path('mask2former' if rel.startswith('mask2former/') else 'siglip2')
        if not p.is_dir():missing.append(rel);print('MISSING',rel);continue
        for f in sorted(p.iterdir()):
            if f.is_file() and not f.name.startswith('.') and f.suffix.lower() in {'.json','.safetensors','.model','.txt','.md','.tiktoken','.bin','.vocab','.merges'}:copy(f,target/f.name)
        for name in ['config.json','model.safetensors']:
            if not (target/name).is_file():missing.append(rel+'/'+name)
        for rev in [p/'revision.txt',p.parent/'revision.txt',p.parent.parent/'revision.txt']:
            if rev.is_file() and not (target/'revision.txt').exists():copy(rev,target/'revision.txt');break
    manifest=destination/'models'/'local_manifest.json';manifest.parent.mkdir(parents=True,exist_ok=True)
    manifest.write_text(json.dumps({'files':records,'missing_required':missing,'note':'Local provenance only; SHA256 checks copied bytes, not upstream authenticity. No old results copied.'},indent=2,ensure_ascii=False),encoding='utf-8')
    print('Local assets copied:',len(records),'Missing required:',missing)
    return missing
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);a=p.parse_args();sys.exit(bool(run(a.source,ROOT)))
