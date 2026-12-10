import sys,types,json
from pathlib import Path
import numpy as np
from PIL import Image
from studio.core import Document,load_m4,write,read
from studio.metrics import image_metrics,run_details
from studio.engine_worker import run

def test_image_metrics_review(tmp_path):
    d=Document(Image.new('RGB',(10,10)));m=np.zeros(d.shape,bool);m[1:9,1:9]=True;m[3:5,3:5]=False
    r=d.add('rice',m);v=image_metrics(d);assert v['coverage']==60 and v['rows'][0]['holes']==1 and v['rows'][0]['components']==1;assert 'review_miou' not in v
    d.original=[r.clone()];d.run=str(tmp_path);d.accept([r.id]);d.set_complete(True);assert image_metrics(d)['review_miou']==1
    d.rename(r.id,'egg');assert 'review_miou' not in image_metrics(d);d.accept([r.id]);d.set_complete(True);assert image_metrics(d)['review_miou']==0

def test_expert_bridge_sam_and_pf(tmp_path,monkeypatch):
    def stub(model,src,out,opt):
        assert opt['prompt_free']==(opt['concepts']==[])
        m=np.zeros((1,10,10),bool);m[:,1:5,1:5]=True;np.savez_compressed(out/'masks.npz',masks=m,class_ids=np.array([0]),classes=np.array(['rice']),confidences=np.array([.75]))
    monkeypatch.setitem(sys.modules,'lab.core',types.SimpleNamespace(dump=write,read=read));monkeypatch.setitem(sys.modules,'experiments.sam3_yoloe_image_segmentation',types.SimpleNamespace(run=stub))
    for model,concepts in [('SAM 3',['rice']),('YOLOE',['rice']),('YOLOE Prompt-Free',[])]:
        p=tmp_path/model;p.mkdir();Image.new('RGB',(10,10)).save(p/'original.png');write(p/'studio_options.json',dict(model=model,concepts=concepts,confidence=.25));run(p);d=load_m4(p);assert d.regions[0].name=='rice' and not d.regions[0].geometry_verified;assert d.regions[0].evidence['source_model']==model;assert model in run_details(d)

def test_m2f_native_unknown(tmp_path,monkeypatch):
    def stub(src,out,opt):
        native=np.zeros((10,10),int);native[1:6,1:6]=3;np.save(out/'semantic_map.npy',native);np.savez_compressed(out/'normalized_scores.npz',scores=np.full((4,10,10),.25))
    monkeypatch.setitem(sys.modules,'lab.core',types.SimpleNamespace(dump=write,read=read));monkeypatch.setitem(sys.modules,'experiments.mask2former_food_segmentation',types.SimpleNamespace(run=stub));Image.new('RGB',(10,10)).save(tmp_path/'original.png');write(tmp_path/'studio_options.json',dict(model='Mask2Former'));run(tmp_path);d=load_m4(tmp_path);assert d.regions[0].name=='unknown' and d.regions[0].evidence['native_id']==3

def test_siglip_regions_and_global(tmp_path,monkeypatch):
    def stub(src,out,opt,regions):
        if regions:
            write(out/'views.json',[dict(index=1,mode='crop',sam3_reference='U1')]);(out/'rankings.csv').write_text('view_index,rank,class,mean_cosine\n1,1,rice,0.1\n1,2,egg,0.08\n')
        return ['rice','egg']
    monkeypatch.setitem(sys.modules,'lab.core',types.SimpleNamespace(dump=write,read=read));monkeypatch.setitem(sys.modules,'experiments.qwen_siglip_image_recognition',types.SimpleNamespace(siglip=stub))
    for ids in [[],['U1']]:
        p=tmp_path/str(len(ids));p.mkdir();Image.new('RGB',(10,10)).save(p/'original.png');write(p/'studio_options.json',dict(model='SigLIP 2'));write(p/'semantic_input.json',dict(ids=ids,image_id='test'));np.savez_compressed(p/'semantic_input.npz',masks=np.ones((len(ids),10,10),bool));run(p);v=read(p/'semantic_result.json');assert len(v['regions'])==len(ids);assert not (p/'regions.npz').exists();assert v['global_suggestions']==(['rice','egg'] if not ids else [])

def test_qwen_mock(tmp_path,monkeypatch):
    monkeypatch.setitem(sys.modules,'lab.core',types.SimpleNamespace(dump=write,read=read));monkeypatch.setitem(sys.modules,'lab.qwen_telemetry',types.SimpleNamespace(snapshot=lambda:{}));monkeypatch.setitem(sys.modules,'experiments.m4_image_fusion',types.SimpleNamespace(session_qwen=lambda:(types.SimpleNamespace(close=lambda:None),{}),qwen_call=lambda *a:{'name':'rice','alternative_names':['egg']},clean=lambda x:x,uniq=lambda x:x));Image.new('RGB',(10,10)).save(tmp_path/'original.png');write(tmp_path/'studio_options.json',dict(model='Qwen 4'));write(tmp_path/'semantic_input.json',dict(ids=['U1'],image_id='test'));np.savez_compressed(tmp_path/'semantic_input.npz',masks=np.ones((1,10,10),bool));run(tmp_path);v=read(tmp_path/'semantic_result.json');assert v['regions'][0]['label']=='rice' and not (tmp_path/'regions.npz').exists()
