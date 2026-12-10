from pathlib import Path
import sys,types
from PIL import Image
import numpy as np
import pytest
from studio.core import Document,Dataset,write,read
from studio.concepts import parse_terms,save_review,latest,active_terms,suggested
from studio.engine_worker import run

def test_validation():
    assert parse_terms('Rice, rice\nFried-plantain; egg')==['rice','fried plantain','egg']
    with pytest.raises(ValueError):parse_terms('English food name')
    with pytest.raises(ValueError):parse_terms('rice: egg')

def test_saved_review_and_undo(tmp_path):
    d=Document(Image.new('RGB',(10,10)));d.add('rice',np.ones((10,10),bool));d.verify(d.regions[0].id,True,True);d.set_complete(True)
    p=tmp_path/'qwen';p.mkdir();write(p/'metadata.json',{'complete':True,'studio_model':'Qwen 4'});write(p/'semantic_result.json',{'global_suggestions':['rice','sausage'],'regions':[]});d.event('semantic_expert',path=str(p));d.set_complete(True)
    assert suggested(d)==['rice','sausage'];v=save_review(d,['rice','fried plantain'],True);assert v['added']==['fried plantain'] and v['removed']==['sausage'];assert d.complete and d.regions[0].semantic_verified
    assert d.undo() and latest(d) is None;assert d.redo() and active_terms(d)==['rice','fried plantain']
    db=Dataset(tmp_path/'dataset');r=db.save(d,'train');restored=db.load(r);assert latest(restored)==v;assert read(p/'semantic_result.json')['global_suggestions']==['rice','sausage']

def test_guided_m4_uses_words_and_stages(tmp_path,monkeypatch):
    monkeypatch.setitem(sys.modules,'lab.core',types.SimpleNamespace(dump=write,read=read));monkeypatch.setitem(sys.modules,'lab.qwen_telemetry',types.SimpleNamespace(snapshot=lambda:{'loaded':False}));monkeypatch.setitem(sys.modules,'experiments.m4_image_fusion',types.SimpleNamespace(DEFAULT={'prompt_free':False},MODEL='qwen4:35b-a3b-q4_K_M',clean=lambda x:x))
    Image.new('RGB',(10,10)).save(tmp_path/'original.png');write(tmp_path/'studio_options.json',{'model':'M4','concepts':['fried egg','fried plantain']});calls=[]
    def stub(args,**kw):
        calls.append(args[args.index('--stage')+1]);assert read(tmp_path/'concepts.json')==['fried egg','fried plantain'];assert (tmp_path/'qwen').is_dir();return types.SimpleNamespace(returncode=0)
    monkeypatch.setattr('studio.engine_worker.subprocess.run',stub);run(tmp_path);meta=read(tmp_path/'metadata.json');assert meta['complete'] and calls==['sam3','yoloe','mask2former','geometry','qwen_regions','siglip_regions','final'];assert meta['skipped_global']==['qwen_global','siglip_global']

def test_guided_siglip_custom_catalog(tmp_path,monkeypatch):
    monkeypatch.setitem(sys.modules,'lab.core',types.SimpleNamespace(dump=write,read=read))
    def stub(src,out,opt,regions):assert opt['catalog']=='custom' and opt['concepts']==['rice','fried plantain'];return ['rice']
    monkeypatch.setitem(sys.modules,'experiments.qwen_siglip_image_recognition',types.SimpleNamespace(siglip=stub));Image.new('RGB',(10,10)).save(tmp_path/'original.png');write(tmp_path/'studio_options.json',{'model':'SigLIP 2','concepts':['rice','fried plantain']});write(tmp_path/'semantic_input.json',{'ids':[],'image_id':'test'});np.savez_compressed(tmp_path/'semantic_input.npz',masks=np.empty((0,10,10),bool));run(tmp_path);assert read(tmp_path/'semantic_result.json')['global_suggestions']==['rice']
