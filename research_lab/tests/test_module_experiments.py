import csv
import numpy as np
from PIL import Image
import pytest
from lab.core import dump,read
from experiments import module_worker as worker
from experiments.m4_image_fusion import DEFAULT


def setup_sources(tmp,monkeypatch):
    monkeypatch.setattr(worker,'ROOT',tmp);root=tmp/'outputs';root.mkdir();im=np.full((16,20,3),120,np.uint8);a=np.zeros(im.shape[:2],bool);a[2:10,2:10]=1;b=a.copy();b[2,2]=0;c=np.zeros_like(a);c[10:15,13:18]=1
    paths={}
    for ex,m in [('sam3',a),('yoloe',b),('mask2former',c)]:
        p=root/worker.EXPERTS[ex]/'test';p.mkdir(parents=True);Image.fromarray(im).save(p/'original.png');dump(p/'metadata.json',{'complete':True});paths[ex]=str(p)
        if ex=='mask2former':
            np.save(p/'semantic_map.npy',c.astype(int));np.savez(p/'normalized_scores.npz',scores=np.stack([1-.8*c,.8*c]))
        else:np.savez(p/'masks.npz',masks=m[None],class_ids=[0],confidences=[.8],classes=['rice'])
    return root,paths


def runjob(root,kind,**kw):
    p=root/worker.MODULES[kind]/'run';worker.execute({'module':kind,'output':str(p),'options':{**DEFAULT,'resolution':16,'min_area':4},**kw});assert read(p/'metadata.json')['complete'];return p


def test_geometry_modules_and_foreground(tmp_path,monkeypatch):
    root,paths=setup_sources(tmp_path,monkeypatch)
    p=runjob(root,'tda_geometry',mode='saved',expert='mask2former',sources={'run':paths['mask2former']})
    with np.load(p/'analysis_arrays.npz') as z:assert {'R000_H0','R000_H1','foreground_H0','foreground_H1'}<=set(z.files)
    assert (p/'foreground.npy').exists();assert read(p/'summary.json')['regions']==1
    p=runjob(root,'graphon_geometry',mode='saved',expert='sam3',sources={'run':paths['sam3']})
    with np.load(p/'analysis_arrays.npz') as z: assert z['R000_n16_seed7'].shape==(16,16)
    assert read(p/'metadata.json')['sources']['sam3']['path'].endswith('test')


def test_ablation_and_mismatched_sources(tmp_path,monkeypatch):
    root,paths=setup_sources(tmp_path,monkeypatch)
    p=runjob(root,'fusion_geometry',mode='experts',sources=paths)
    rows=list(csv.DictReader((p/'ablation.csv').open()));assert [r['variant'] for r in rows]==list(worker.VARIANTS);assert float(rows[0]['union_iou_vs_baseline'])==1
    for v in worker.VARIANTS: assert (p/v/'regions.npz').exists() and (p/v/'geometry_persistence.npz').exists()
    Image.new('RGB',(20,16),'red').save(__import__('pathlib').Path(paths['yoloe'])/'original.png')
    out=root/'bad';with_job={'module':'fusion_geometry','output':str(out),'mode':'experts','sources':paths}
    with pytest.raises(ValueError,match='misma imagen'):worker.execute(with_job)
    assert not read(out/'metadata.json')['complete']


def semantic_fixture(root,regional=False):
    p=root/('M4_live' if regional else 'SigLIP_2')/'semantic';p.mkdir(parents=True);Image.new('RGB',(20,16)).save(p/'original.png');dump(p/'metadata.json',{'complete':True,'options':DEFAULT});f=p/'siglip_regions' if regional else p;f.mkdir(exist_ok=True)
    np.savez(f/'embeddings.npz',image_normalized=np.array([[1.,0,0]]),text_normalized=np.array([[1.,0,0],[.99,.01,0],[0,1.,0],[.01,.99,0]]));dump(f/'prompts.json',[{'class':x,'text':x} for x in ['rice','rice','egg','egg']]);dump(f/'views.json',[{'index':0,'region':'R00','mode':'crop'}])
    if regional:
        m=np.zeros((1,16,20),bool);m[0,2:10,2:10]=1;np.savez(p/'regions.npz',masks=m,regions=['R00']);dump(p/'groups.json',[{'region':'R00','expert_labels':{'SAM 3':['rice']},'selected':'SAM 3','chain_warning':False,'ties':[],'experts':['SAM 3']}]);dump(p/'qwen_regions.json',[{'region':'R00','name':'rice','alternatives':[]}])
    return p


def test_semantic_modules_and_fixed_ablation(tmp_path,monkeypatch):
    monkeypatch.setattr(worker,'ROOT',tmp_path);root=tmp_path/'outputs';root.mkdir();s=semantic_fixture(root)
    for kind in ['tda_semantic','graphon_semantic']:
        p=runjob(root,kind,mode='saved',sources={'run':str(s)});rows=list(csv.DictReader((p/'semantic_metrics.csv').open()));assert len(rows)==2 and read(p/'summary.json')['embedding_dimension']==3
    s=semantic_fixture(root,True);p=runjob(root,'fusion_semantic',mode='saved',sources={'run':str(s)});assert read(p/'summary.json')['fixed_geometry'];assert read(p/'baseline/prediction.json')[0]['label']=='rice';assert len(list(csv.DictReader((p/'ablation.csv').open())))==4
    # Exact equality of chosen score with the production semantic formula for the same weights.
    rows=list(csv.DictReader((p/'semantic_scores.csv').open()));prod=max(rows,key=lambda r:float(r['score']));actual=read(p/'tda_graphons/prediction.json')[0];assert actual['label']==prod['category'];assert actual['score']==pytest.approx(float(prod['score']))


def test_reject_incomplete_source(tmp_path,monkeypatch):
    root,paths=setup_sources(tmp_path,monkeypatch);from pathlib import Path
    dump(Path(paths['sam3'])/'metadata.json',{'complete':False})
    with pytest.raises(ValueError,match='incompleta'):runjob(root,'tda_geometry',mode='saved',expert='sam3',sources={'run':paths['sam3']})


def test_m4_from_saved_geometry(tmp_path,monkeypatch):
    root,paths=setup_sources(tmp_path,monkeypatch);geo=runjob(root,'fusion_geometry',mode='experts',sources=paths)
    calls=[]
    def stage(args,cwd):
        from pathlib import Path
        from types import SimpleNamespace
        from experiments import m4_image_fusion as m4
        name=args[args.index('--stage')+1];out=Path(args[args.index('--out')+1]);calls.append(name)
        masks,ids=m4.load_regions(out)
        if name=='qwen_regions':dump(out/'qwen_regions.json',[{'region':k,'name':'rice','alternatives':[]} for k in ids])
        elif name=='siglip_regions':
            f=out/'siglip_regions';f.mkdir();np.savez(f/'embeddings.npz',image_normalized=np.tile([[1.,0,0]],(len(ids),1)),text_normalized=[[1.,0,0],[0,1.,0]]);dump(f/'views.json',[{'region':k,'index':i,'mode':'crop'} for i,k in enumerate(ids)]);dump(f/'prompts.json',[{'class':'rice','text':'rice'},{'class':'egg','text':'egg'}])
        elif name=='final':m4.stage_final(out)
        else:raise AssertionError('Unexpected neural rerun')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(worker.subprocess,'run',stage)
    p=runjob(root,'m4',mode='geometry_run',variant='tda',sources={'geometry':str(geo)});assert calls==['qwen_regions','siglip_regions','final'];assert (p/'geometry_scores.csv').exists();assert (p/'prediction.png').exists();assert read(p/'metadata.json')['geometry_variant']=='tda'
