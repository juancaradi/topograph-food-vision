import csv
import numpy as np
from PIL import Image
import pytest
from lab.core import dump,read
from experiments import module_worker as worker
from experiments.evidence import manifest,verify
from experiments.evidence_figures import export
from experiments.evidence_evaluation import evaluate
from experiments.protocols.cli import parser_for,build_job
from experiments.registry import BY_ID
from test_module_experiments import setup_sources,runjob,semantic_fixture


def test_geometry_subset_suite(tmp_path,monkeypatch):
    root,paths=setup_sources(tmp_path,monkeypatch)
    p=runjob(root,'fusion_geometry',mode='experts',sources=paths,all_subsets=True)
    rows=list(csv.DictReader((p/'subset_ablation.csv').open()));assert len(rows)==28 and len({r['experts'] for r in rows})==7
    assert all((p/r['path']/'regions.npz').is_file() for r in rows)
    r=next(r for r in rows if r['experts']=='sam3');assert r['foreground_support']=='False'
    q=next(r for r in rows if r['experts']=='mask2former');assert q['foreground_support']=='True' and int(q['regions'])==1
    assert not verify(p)
    assert (p/'telemetry/resources.csv').exists() and read(p/'environment.json')['source_sha256']


def test_single_expert_and_cli(tmp_path,monkeypatch):
    root,paths=setup_sources(tmp_path,monkeypatch);e=BY_ID['011'];job=build_job(e,parser_for(e).parse_args(['--geometry-experts','sam3','--sam3-run',paths['sam3']]))
    p=runjob(root,'fusion_geometry',**{k:v for k,v in job.items() if k not in ('module','options')});assert not read(p/'summary.json')['foreground_support_retained']
    with np.load(p/'baseline/regions.npz') as z:assert len(z['masks'])==1


def test_semantic_subset_suite(tmp_path,monkeypatch):
    monkeypatch.setattr(worker,'ROOT',tmp_path);root=tmp_path/'outputs';root.mkdir();s=semantic_fixture(root,True)
    p=runjob(root,'fusion_semantic',mode='saved',sources={'run':str(s)},all_semantic_subsets=True)
    rows=list(csv.DictReader((p/'subset_ablation.csv').open()));assert len(rows)==39
    assert read(p/'subsets/yoloe_vote/baseline/prediction.json')[0]['label']=='unknown'
    assert read(p/'subsets/qwen/baseline/prediction.json')[0]['label']=='rice'
    assert read(p/'subsets/siglip+qwen+sam3_vote+yoloe_vote/tda_graphons/prediction.json')[0]['score']==pytest.approx(read(p/'tda_graphons/prediction.json')[0]['score'])


def test_figures_and_integrity(tmp_path):
    dump(tmp_path/'metadata.json',{'complete':True});np.savez(tmp_path/'analysis_arrays.npz',R_H0=[[0.,1.],[0.,np.inf]],R_H1=np.empty((0,2)),R_W=np.eye(3));export(tmp_path,limit=0);index=read(tmp_path/'figures/index.json');assert len(index['figures'])==3 and not index['errors'];assert (tmp_path/'figures/index.html').is_file();manifest(tmp_path);assert verify(tmp_path)==[];dump(tmp_path/'metadata.json',{'complete':False});assert verify(tmp_path)==['metadata.json']


def test_verified_reference_evaluation(tmp_path):
    p=tmp_path/'run';p.mkdir();ref=tmp_path/'ref';ref.mkdir();(ref/'masks').mkdir();im=Image.new('RGB',(10,10));im.save(p/'original.png');im.save(ref/'image.png');a=np.zeros((10,10),bool);a[2:6,2:6]=1;Image.fromarray(a.astype('uint8')*255).save(ref/'masks/A.png');dump(ref/'annotation.json',{'complete':True,'revision':'r','split':'test','regions':[{'id':'A','label':'rice','geometry_verified':True,'semantic_verified':True}]});np.savez(p/'regions.npz',masks=a[None],regions=['R']);dump(p/'prediction.json',[{'region':'R','label':'rice'}]);evaluate(p,ref,tmp_path/'eval');r=read(tmp_path/'eval/evaluation.json');assert r['union']['iou']==1 and r['semantic_miou']==1 and r['geometry_f1']==1
    dump(ref/'annotation.json',{'complete':False,'regions':[]})
    with pytest.raises(ValueError,match='complete'):evaluate(p,ref,tmp_path/'bad')


def test_capture_limits(tmp_path):
    torch=pytest.importorskip('torch')
    from experiments.tensor_capture import Capture
    c=Capture(tmp_path,limit=16);c.save('test',{'a':torch.ones(4),'b':torch.ones(4)});c.finish();r=read(tmp_path/'neural_capture/capture.json');assert r['stored_uncompressed_bytes']==16;assert r['records'][0]['tensors'][1]['status']=='budget exceeded'
