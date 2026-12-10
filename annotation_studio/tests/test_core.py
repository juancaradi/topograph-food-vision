import json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from studio.core import Document,Dataset,load_m4,rle,mask_iou

def doc():return Document(Image.new('RGB',(64,48),'#885522'))
def rect(d,x=4,y=4,w=20,h=20):
    m=np.zeros(d.shape,bool);m[y:y+h,x:x+w]=True;return m

def test_paint_undo_redo():
    d=doc();r=d.add('rice');d.paint(r.id,[(10,10),(30,10)],3);area=d.get(r.id).mask.sum();assert area>120;d.undo();assert not d.get(r.id).mask.any();d.redo();assert d.get(r.id).mask.sum()==area

def test_polygon_and_verify():
    d=doc();r=d.add('rice');d.polygon(r.id,[(2,2),(20,2),(20,20),(2,20)]);d.verify(r.id,True,True);d.set_complete(True);d.rename(r.id,'beans');assert not d.complete and not d.get(r.id).semantic_verified and d.get(r.id).geometry_verified

def test_merge_split():
    d=doc();a=d.add('beans',rect(d));b=d.add('beans',rect(d,35));m=d.merge([a.id,b.id],'beans');assert m.mask.sum()==800;rs=d.split_region(m.id);assert len(rs)==2 and sum(r.mask.sum() for r in rs)==800

def test_cut():
    d=doc();r=d.add('egg',rect(d));rs=d.split_region(r.id,[(12,0),(12,47)],2);assert len(rs)==2

def test_overlap_and_invalid_semantic():
    d=doc();a=d.add('unknown',rect(d));b=d.add('egg',rect(d,10));assert d.overlap().sum()>0
    with pytest.raises(ValueError):d.verify(a.id,True,True)
    with pytest.raises(ValueError):d.set_complete(True)

def test_save_and_export(tmp_path):
    ds=Dataset(tmp_path);d=doc();r=d.add('rice',rect(d));d.verify(r.id,True,True);d.set_complete(True);a=ds.save(d,'train');assert (a/'crops'/f'{r.id}.png').is_file();d2=ds.load(a);assert d2.complete and np.array_equal(d2.regions[0].mask,r.mask);b=ds.save(d2,'train');assert a!=b and len(ds.history())==2
    with pytest.raises(ValueError):ds.save(d2,'test')
    out=ds.export();c=json.loads((out/'coco_train.json').read_text());assert len(c['images'])==1 and c['annotations'][0]['area']==400

def test_partial_excluded(tmp_path):
    ds=Dataset(tmp_path);d=doc();r=d.add('egg',rect(d));d.verify(r.id,True,False);ds.save(d,'train');p=ds.export();c=json.loads((p/'coco_train.json').read_text());m=json.loads((p/'training_manifest.json').read_text());assert not c['images'] and m['samples'][0]['regions'][0]['geometry_verified']

def test_rle_roundtrip():
    d=doc();m=rect(d);m[0,0]=1;r=rle(m);values=np.repeat(np.arange(len(r['counts']))%2,r['counts']);assert np.array_equal(values.reshape(m.shape,order='F'),m)

def test_m4_import(tmp_path):
    d=doc();d.image.save(tmp_path/'original.png');m=rect(d);np.savez_compressed(tmp_path/'regions.npz',masks=m[None],regions=np.array(['R00']));(tmp_path/'metadata.json').write_text('{"complete":true}');(tmp_path/'prediction.json').write_text('[{"region":"R00","label":"egg","score":0.8}]');d=load_m4(tmp_path);assert not d.regions[0].geometry_verified and d.original[0].name=='egg';d.rename('R00','rice');assert d.original[0].name=='egg';assert mask_iou(d.original[0].mask,d.regions[0].mask)==1

def test_incomplete_m4_rejected(tmp_path):
    (tmp_path/'metadata.json').write_text('{"complete":false}')
    with pytest.raises(ValueError):load_m4(tmp_path)

def test_accept_atomic_and_undo():
    d=doc();a=d.add('rice',rect(d));b=d.add('English food name',rect(d,35));
    with pytest.raises(ValueError):d.accept([a.id,b.id])
    assert not a.geometry_verified and not b.semantic_verified
    d.accept([a.id,b.id],'egg',b.id)
    assert all(r.geometry_verified and r.semantic_verified for r in d.regions) and not d.complete
    assert d.get(b.id).name=='egg';d.undo();assert d.get(b.id).name=='English food name';assert not d.get(a.id).geometry_verified
    d.redo();assert d.get(b.id).name=='egg'

def test_accept_empty_rejected():
    d=doc();r=d.add('rice')
    with pytest.raises(ValueError):d.accept([r.id])
    assert not r.geometry_verified

def test_manual_only_roundtrip(tmp_path):
    ds=Dataset(tmp_path);d=doc();r=d.add('rice');d.polygon(r.id,[(1,1),(20,1),(20,20),(1,20)]);d.accept([r.id]);d.set_complete(True)
    p=ds.save(d,'train');saved=ds.load(p);assert saved.run is None and saved.original==[] and saved.complete;assert saved.regions[0].semantic_verified
    assert len(json.loads((ds.export()/'coco_train.json').read_text())['annotations'])==1

def test_selection_overlay_only():
    from studio.core import overlay
    d=doc();a=d.add('rice',rect(d));b=d.add('egg',rect(d,35));base=np.asarray(d.image)
    out=np.asarray(overlay(d,selected=[a.id],only_selected=True));assert np.array_equal(out[b.mask],base[b.mask]);assert not np.array_equal(out[a.mask],base[a.mask])
