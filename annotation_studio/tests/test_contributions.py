from studio.core import Document,write,read
from studio.contributions import report,render_report
from PIL import Image
import numpy as np

def test_manual_no_attribution():
    d=Document(Image.new('RGB',(10,10)));d.add('rice',np.ones(d.shape,bool));r=report(d);assert not r['runs'];assert 'Edición manual' in render_report(r)

def test_m4_provenance(tmp_path):
    d=Document(Image.new('RGB',(10,10)));d.run=str(tmp_path);write(tmp_path/'metadata.json',{'complete':True});write(tmp_path/'options.json',{'tda':.2,'graphon':.15});write(tmp_path/'qwen_global.json',['rice']);write(tmp_path/'siglip_global.json',['egg']);write(tmp_path/'concepts.json',['rice','egg']);write(tmp_path/'groups.json',[{'region':'R00','members':['N0'],'expert_labels':{'SAM 3':['rice']},'selected_key':'R00_00','baseline':'SAM 3'}]);write(tmp_path/'nodes.json',[{'id':'N0','expert':'SAM 3','category':'rice','area':10}]);write(tmp_path/'prediction.json',[{'region':'R00','label':'rice','siglip':'rice','baseline':'egg','geometry':'SAM 3'}]);(tmp_path/'sam3').mkdir();(tmp_path/'sam3/predictions.csv').write_text('class_name,instances\nrice,2\negg,0\n');(tmp_path/'siglip_regions').mkdir();write(tmp_path/'siglip_regions/prompts.json',[{'class':'rice','text':'white rice'}]);(tmp_path/'geometry_scores.csv').write_text('region,key,candidate,agreement,tda_similarity,graphon_similarity,foreground_support,score\nR00,R00_00,SAM 3,1,1,1,1,1\n');(tmp_path/'semantic_scores.csv').write_text('region,category,mean_cosine,cosine_relative,tda_relative,graphon_relative,qwen_vote,segmenter_vote,score,baseline_score\nR00,rice,.1,1,1,1,1,1,1,1\n');r=report(d);s=render_report(r);assert r['runs'][0]['regions'][0]['members'][0]['id']=='N0';assert 'Desglose score G' in s and 'Desglose score S' in s and 'rice,2' not in s;assert "'rice': '2'" in s;assert 'ontología formal' in s;write(tmp_path/'report.json',r)
