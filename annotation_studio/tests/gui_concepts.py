"""GUI smoke with simulated Qwen record and no neural inference."""
import tempfile
from pathlib import Path
from PIL import Image, ImageGrab
from studio.app import Studio
from studio.core import Document,write,read
from studio.concepts import active_terms,latest
import numpy as np

def main(preview=None):
    with tempfile.TemporaryDirectory() as td:
        p=Path(td);app=Studio(dataset=p/'data');app.geometry('1440x860+0+0');d=Document(Image.new('RGB',(100,80),'#a3835d'));d.add('rice',np.ones(d.shape,bool));app.set_doc(d)
        try:
            q=p/'demo_qwen';q.mkdir();write(q/'metadata.json',{'complete':True,'studio_model':'Qwen 4'});(q/'expert').mkdir();write(q/'expert'/'global_raw.json',{'message':{'content':'{"foods":["rice","red beans","sausage","fried egg"]}'}});write(q/'semantic_result.json',{'image_id':d.image_id,'model':'Qwen 4','regions':[],'global_suggestions':['rice','beans','sausage','egg']})
            app.apply_semantic(q);app.update();assert app.tabs.index(app.tabs.select())==5;assert 'sausage' in app.concept_text.get('1.0','end');assert len(d.regions)==1
            app._set_concepts(['rice','red beans','fried plantain','fried egg']);app.concept_guided.set(True);assert app.concept_dirty();assert app.commit_concepts();assert active_terms(d)==['rice','red beans','fried plantain','fried egg'];assert 'sausage' in latest(d)['removed'];assert 'fried plantain' in app.entry['values'];assert not d.regions[0].semantic_verified
            app.split.set('train');assert app.save();r=app.dataset.load(app.dataset.history()[0]['path']);assert active_terms(r)==active_terms(d)
            assert read(q/'semantic_result.json')['global_suggestions']==['rice','beans','sausage','egg'];app.update()
            if preview:
                ImageGrab.grab(bbox=(app.winfo_rootx(),app.winfo_rooty(),app.winfo_rootx()+app.winfo_width(),app.winfo_rooty()+app.winfo_height())).save(preview)
            print('GUI concepts OK: import suggestions, edit, apply, label selector, save and reload')
        finally:app.destroy()
if __name__=='__main__':
    import sys
    main(sys.argv[1] if len(sys.argv)>1 else None)
