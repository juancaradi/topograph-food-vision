import csv
import numpy as np
import pytest
from PIL import Image
from experiments.m4_image_fusion import nodes_from, geometry, DEFAULT


def fixture(folder):
    folder.mkdir(); pred=np.zeros((20,20),np.int32); pred[2:7,2:7]=3;pred[12:17,12:17]=3
    fg=np.where(pred!=0,.9,.05).astype(np.float32)
    scores=np.zeros((4,20,20),np.float32);scores[0]=1-fg;scores[3]=fg
    np.save(folder/'semantic_map.npy',pred);np.savez(folder/'normalized_scores.npz',scores=scores)
    return pred,fg


def test_m4_aggregate_components_and_background(tmp_path):
    pred,fg=fixture(tmp_path/'mask2former');im=np.zeros((20,20,3),np.uint8)
    nodes,n,field=nodes_from(tmp_path,im,20)
    assert n==0 and len(nodes)==2 and all(x['category']=='native 3' for x in nodes)
    assert np.allclose(field,fg) and sum(x['area'] for x in nodes)==50
    groups=geometry(im,nodes,n,field,{**DEFAULT,'resolution':16},tmp_path)
    assert len(groups)==2 and all(g['labels']==[] and g['expert_labels']=={} for g in groups)


def test_foreground_clipped_candidate_and_historical_score(tmp_path):
    pred,fg=fixture(tmp_path/'mask2former');im=np.zeros((20,20,3),np.uint8);m=np.zeros((20,20),bool);m[1:8,1:8]=True
    nodes=[dict(id='N0',expert='SAM 3',category='rice',mask=m,area=int(m.sum()),confidence=.8,x=4.,y=4.)]
    opt={**DEFAULT,'resolution':16};geometry(im,nodes,1,fg,opt,tmp_path)
    with (tmp_path/'geometry_scores.csv').open() as f: rows=list(csv.DictReader(f))
    r=next(r for r in rows if r['candidate']=='SAM 3_fg');assert int(r['area'])==25
    assert np.isclose(float(r['foreground_support']),.9)
    for r in rows:
        expected=.85*((1-opt['tda']-opt['graphon'])*float(r['agreement'])+opt['tda']*float(r['tda_similarity'])+opt['graphon']*float(r['graphon_similarity']))+.15*float(r['foreground_support'])
        assert np.isclose(float(r['score']),expected)
    with np.load(tmp_path/'geometry_candidates.npz') as z: assert np.array_equal(z[next(r['key'] for r in rows if r['candidate']=='SAM 3')],m)


def test_aggregate_matches_original_formula():
    torch=pytest.importorskip('torch');import torch.nn.functional as F
    from experiments.mask2former_food_segmentation import aggregate_fields
    c=torch.tensor([[[3.,-2.,-1.],[-2.,3.,-1.]]]);m=torch.tensor([[[[6.,-6.],[6.,-6.]],[[-6.,6.],[-6.,6.]]]])
    s,n=aggregate_fields(c,m,(8,10));ref=F.interpolate(torch.einsum('bqc,bqhw->bchw',c.softmax(-1)[...,:-1],m.sigmoid()),size=(8,10),mode='bilinear',align_corners=False)[0].numpy()
    assert np.allclose(s,ref) and np.allclose(n,ref/ref.sum(0,keepdims=True))
    assert (1-n[0])[:,0].mean()<.02 and (1-n[0])[:,-1].mean()>.98


def test_adapter_exports_foreground_without_catalog(tmp_path,monkeypatch):
    torch=pytest.importorskip('torch');from types import SimpleNamespace
    from experiments import mask2former_food_segmentation as m2f
    logits=torch.tensor([[[5.,-5.,-5.],[-5.,5.,-5.]]]);masks=torch.tensor([[[[8.,-8.],[8.,-8.]],[[-8.,8.],[-8.,8.]]]])
    o=SimpleNamespace(class_queries_logits=logits,masks_queries_logits=masks,encoder_last_hidden_state=torch.zeros((1,2,2,2)))
    class Processor:
        def __call__(self,**kwargs): return {}
        def post_process_semantic_segmentation(self,o,target_sizes):return [torch.from_numpy(m2f.aggregate_fields(o.class_queries_logits,o.masks_queries_logits,target_sizes[0])[0].argmax(0))]
    monkeypatch.setattr(m2f,'load',lambda size:(lambda **kw:o,Processor()))
    source=tmp_path/'input.png';Image.new('RGB',(20,20)).save(source);out=tmp_path/'run';regions,names=m2f.run(source,out,{})
    assert names==['native 1'] and regions.shape==(1,20,20)
    fg=np.asarray(Image.open(out/'food_union.png'))>0;bg=np.asarray(Image.open(out/'background_mask.png'))>0
    assert np.array_equal(fg,~bg) and fg.sum()==200
    assert (out/'foreground_score.png').is_file() and (out/'visual_embeddings.npz').is_file()
