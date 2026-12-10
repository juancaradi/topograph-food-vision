import numpy as np
from PIL import Image
from lab.core import dump,read
from experiments.m4_image_fusion import clean,uniq,relative,geometry,graph_signature,stage_final,DEFAULT,MODEL,qwen_call

def test_normalization_and_placeholders():
    assert uniq(['English food name','fried egg','egg','red beans','unknown'])==['egg','beans']
    assert np.allclose(relative([4,4]),.5)

def test_graphon_repeatable():
    m=np.zeros((16,16),bool);m[3:12,3:12]=1;rgb=np.full((16,16,3),80,np.uint8);a,W=graph_signature(m,rgb);b,_=graph_signature(m,rgb)
    assert len(W)==4 and np.allclose(a,b) and np.isfinite(a).all()
    assert all(np.allclose(w,w.T) and (w>=0).all() and (w<=1).all() for w in W.values())

def test_live_math_end_to_end(tmp_path):
    im=np.full((24,32,3),130,np.uint8);Image.fromarray(im).save(tmp_path/'original.png');a=np.zeros(im.shape[:2],bool);a[3:12,3:13]=1;b=a.copy();b[3,3]=0;c=np.zeros_like(a);c[15:22,20:29]=1
    def node(id,expert,cat,m):
        y,x=np.nonzero(m);return dict(id=id,expert=expert,category=cat,mask=m,confidence=.8,area=int(m.sum()),x=float(x.mean()),y=float(y.mean()))
    nodes=[node('a','SAM 3','rice',a),node('b','YOLOE','egg',b),node('c','Mask2Former','native 7',c)]
    opt={**DEFAULT,'resolution':24};dump(tmp_path/'options.json',opt);groups=geometry(im,nodes,2,np.ones_like(a,float)*.8,opt,tmp_path);assert len(groups)==2;assert set(groups[0]['labels'])=={'rice','egg'};assert groups[1]['experts']==['Mask2Former']
    q=[dict(region='R00',name='rice',alternatives=[],evidence='test'),dict(region='R01',name='egg',alternatives=[],evidence='test')];dump(tmp_path/'qwen_regions.json',q);s=tmp_path/'siglip_regions';s.mkdir();txt=np.array([[1.,0,0],[.99,.01,0],[.98,.02,0],[0,1.,0],[.01,.99,0],[.02,.98,0]]);vi=np.array([[1.,0,0],[1.,0,0],[0,1.,0],[0,1.,0]]);np.savez(s/'embeddings.npz',image_normalized=vi,text_normalized=txt);dump(s/'prompts.json',[{'class':'rice' if i<3 else 'egg'} for i in range(6)]);dump(s/'views.json',[{'region':f'R{i//2:02d}','index':i,'mode':['crop','isolated'][i%2]} for i in range(4)]);stage_final(tmp_path);r=read(tmp_path/'prediction.json');assert [x['label'] for x in r]==['rice','egg'];assert (tmp_path/'prediction.png').exists();assert not read(tmp_path/'summary.json')['trained'];assert r[1]['review']

def test_qwen_requested_and_returned_model(tmp_path):
    class Response:
        def raise_for_status(self):pass
        def json(self):return {'model':MODEL,'done':True,'done_reason':'stop','message':{'content':'{"foods":["rice"]}'},'eval_count':12,'eval_duration':2_000_000_000,'load_duration':5_000_000_000}
    class Session:
        def post(self,url,json,timeout):
            assert json['model']==MODEL and json['keep_alive']=='30m' and json['think'] is False
            return Response()
    assert qwen_call(Session(),tmp_path,'global',Image.new('RGB',(4,4)),'test')['foods']==['rice'];r=read(tmp_path/'global_telemetry.json');assert r['response_model']==MODEL and r['tokens_s']==6 and r['load_s']==5
