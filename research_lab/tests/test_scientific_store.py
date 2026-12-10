import io
from PIL import Image
from experiments import scientific_store as s
from experiments.registry import EXPERIMENTS
from experiments import scientific_studies as studies
from lab.history import list_runs


def fixture(root,bucket='SAM_3'):
    p=s.new_run(root,bucket);Image.new('RGB',(6,5),'red').save(p/'original.png');s.atomic(p/'metadata.json',{'complete':True});(p/'raw_logits.npy').write_bytes(b'tensor');return p


def test_canonical_and_legacy_history(tmp_path,monkeypatch):
    import lab.history as h
    monkeypatch.setattr(h,'ROOT',tmp_path);root=tmp_path/'outputs';p=fixture(root);assert p.parent.name==EXPERIMENTS[0].script
    old=root/'SAM_3'/'legacy';old.mkdir(parents=True);s.atomic(old/'metadata.json',{'complete':True});assert {x[1] for x in list_runs('SAM 3')}=={p,old}
    assert len({s.bucket_path(root,e.bucket) for e in EXPERIMENTS})==13


def test_image_bank_preserves_original_and_rgb_identity(tmp_path):
    im=Image.new('RGB',(4,5),'blue');a=io.BytesIO();im.save(a,format='PNG',compress_level=0);b=io.BytesIO();im.save(b,format='PNG',compress_level=9)
    p,r=s.register_image(tmp_path,a.getvalue(),'a.png');q,t=s.register_image(tmp_path,b.getvalue(),'b.png');assert p==q and r['image_id']==t['image_id'];assert len(list((p.parent/'originals').glob('*.png')))==2
    assert {x.read_bytes() for x in (p.parent/'originals').glob('*.png')}=={a.getvalue(),b.getvalue()}


def test_finalize_reindex_and_figures(tmp_path):
    p=fixture(tmp_path);r=s.finalize(p,tmp_path);q=fixture(tmp_path);s.finalize(q,tmp_path);h=s.digest(p/'scientific_manifest.json');(p/'figures').mkdir();(p/'figures/a.svg').write_text('test');s.derived_manifest(p);assert s.digest(p/'scientific_manifest.json')==h and not s.verify_science(p)
    assert any(x['references']==2 and x['category']=='raw' for x in s.artifacts(tmp_path));assert r['experiment_id']=='001';(tmp_path/'registry/experiments.sqlite').unlink();assert s.rebuild(tmp_path)==(2,[])
    (p/'raw_logits.npy').write_bytes(b'changed');assert s.verify_science(p)==['raw_logits.npy']


def test_lineage_and_failed(tmp_path):
    p=fixture(tmp_path);s.finalize(p,tmp_path);q=fixture(tmp_path,'TDA_geometrica');s.atomic(q/'metadata.json',{'complete':False,'sources':{'sam3':{'path':s.relative(p,tmp_path),'manifest_sha256':s.digest(p/'scientific_manifest.json')}}});r=s.finalize(q,tmp_path);assert r['state']=='failed' and r['dependencies'][0]['path']==s.relative(p,tmp_path)
    assert len(list(s.records(tmp_path)))==2


def test_study_plan(tmp_path):
    p=fixture(tmp_path);r=s.finalize(p,tmp_path);d=studies.create(tmp_path,'011',[r['image_id']],[{'all_subsets':True,'concepts':'rice','options':{'tda':.2}},{'geometry_experts':['sam3'],'options':{'tda':0}}],'ablations');rows=studies.status(d);assert len(rows)==2 and all(x['state']=='pending' for x in rows);jobs=s.read(d/'study_config.json')['tasks'];assert jobs[0]['job']['all_subsets'] and jobs[1]['job']['geometry_experts']==['sam3'];assert not __import__('pathlib').Path(jobs[0]['job']['image']).is_absolute()


def test_real_worker_indexes_canonical_run(tmp_path,monkeypatch):
    from experiments import module_worker as worker, evidence
    from test_module_experiments import setup_sources
    from lab.core import read
    root,paths=setup_sources(tmp_path,monkeypatch)
    monkeypatch.setattr(evidence,'ROOT',tmp_path)
    # Index the actual legacy source, then invoke the production TDA worker.
    s.finalize(paths['sam3'],root)
    p=s.new_run(root,'TDA_geometrica')
    worker.execute({'module':'tda_geometry','output':str(p),'mode':'saved','expert':'sam3','sources':{'run':paths['sam3']},'options':{'resolution':16,'min_area':4}})
    r=read(p/'run_record.json');assert r['state']=='complete' and r['experiment_id']=='006';assert r['dependencies'][0]['manifest_kind']=='scientific';assert not s.verify_science(p)
    import pytest
    with pytest.raises(FileExistsError):worker.execute({'module':'tda_geometry','output':str(p)})


def test_study_resume_uses_new_attempts(tmp_path,monkeypatch):
    from types import SimpleNamespace
    r=s.finalize(fixture(tmp_path),tmp_path);plan=studies.create(tmp_path,'001',[r['image_id']],[{'concepts':'rice'}]);calls=[]
    def fake(cmd,**kwargs):
        from pathlib import Path
        p=Path(cmd[-1]).parent;calls.append(p);Image.new('RGB',(6,5),'red').save(p/'original.png');s.atomic(p/'metadata.json',{'complete':len(calls)>1});s.finalize(p,tmp_path);return SimpleNamespace(returncode=1 if len(calls)==1 else 0)
    monkeypatch.setattr(studies.subprocess,'run',fake)
    assert studies.run(tmp_path,plan)[0]['state']=='failed'
    assert studies.run(tmp_path,plan)[0]['state']=='complete'
    assert studies.run(tmp_path,plan)[0]['attempts']==2 and len(calls)==2 and calls[0]!=calls[1]
