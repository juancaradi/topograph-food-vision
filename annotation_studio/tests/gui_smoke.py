"""Run with graphical desktop or xvfb-run. No neural checkpoints or network needed."""
import tempfile
from unittest.mock import patch
from pathlib import Path
import numpy as np
from PIL import Image
from studio.app import Studio
from studio.core import Document,load_m4

def main():
    with tempfile.TemporaryDirectory() as tmp:
        app=Studio(dataset=Path(tmp)/'dataset');app.geometry('1280x720');d=Document(Image.new('RGB',(96,64),'#946b40'))
        try:
            app.set_doc(d);app.update();before=app.canvas.winfo_width()
            app.toggle_inspector();app.update();assert app.canvas.winfo_width()>before
            app.toggle_inspector();app.update();assert app.tree.winfo_ismapped()
            with patch('studio.app.simpledialog.askstring',return_value='rice'):app.add()
            r=app.active();assert app.tool.get()=='polygon';app.points=[(5,5),(25,5),(25,25),(5,25)];app.finish_points();assert r.mask.sum()>0
            app.name.set('white rice');app.accept_selected();assert d.get(r.id).name=='white rice' and d.get(r.id).geometry_verified and d.get(r.id).semantic_verified
            assert not d.complete;app.undo();assert d.get(r.id).name=='rice';app.redo();assert d.get(r.id).name=='white rice'
            app.split.set('train');assert app.save();assert len(app.dataset.history())==1
            run=Path(tmp)/'run';run.mkdir();d.image.save(run/'original.png');np.savez_compressed(run/'regions.npz',masks=np.stack([r.mask]),regions=np.array(['R00']));(run/'metadata.json').write_text('{"complete":true}');(run/'prediction.json').write_text('[{"region":"R00","label":"egg"}]')
            imported=load_m4(run);app.set_doc(imported);assert app.selected==['R00'] and not imported.regions[0].semantic_verified
            app.name.set('rice');app.accept_selected();assert imported.regions[0].name=='rice' and imported.original[0].name=='egg';app.only_selected.set(True);app.render();app.update();assert app.photo.width()>0
            print('GUI smoke OK: manual, selection, inspector, acceptance, save, M4 import')
        finally:app.destroy()
if __name__=='__main__':main()
