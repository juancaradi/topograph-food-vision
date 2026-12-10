"""Best-effort capture of tensors exposed by the installed Ultralytics version.
No extra inference, no monkeypatch of model math. Explicit limits and provenance.
"""
import os,time
import numpy as np
from lab.core import dump

class Capture:
    def __init__(self,out,limit=None):
        self.out=out/'neural_capture';self.out.mkdir(exist_ok=True);self.limit=int(os.getenv('TOPOGRAPH_TENSOR_MIB','256'))*2**20 if limit is None else limit;self.used=0;self.records=[];self.hooks=[];self.serial=0;self.seconds=0.
    def save(self,name,value):
        import torch
        start=time.perf_counter()
        arrays={};records=[]
        def visit(k,v,depth=0):
            if depth>12:return
            if isinstance(v,torch.Tensor):
                size=v.numel()*v.element_size();rec={'key':k,'shape':list(v.shape),'torch_dtype':str(v.dtype),'native_bytes':size}
                try:
                    if v.is_sparse or v.is_quantized:rec['status']='unsupported layout'
                    elif self.used+size>self.limit:rec['status']='budget exceeded'
                    else:
                        a=v.detach().cpu();a=a.float() if a.dtype==torch.bfloat16 else a;a=a.numpy();
                        if self.used+a.nbytes>self.limit:rec['status']='budget exceeded after conversion'
                        else:arrays[k]=a.copy();self.used+=a.nbytes;rec.update(status='captured',stored_dtype=str(a.dtype))
                except Exception as exc:rec['status']=str(exc)
                records.append(rec)
            elif isinstance(v,dict):
                for key,x in v.items():visit(k+'/'+str(key),x,depth+1)
            elif isinstance(v,(tuple,list)):
                for i,x in enumerate(v):visit(k+'/'+str(i),x,depth+1)
        try:
            visit('tensor',value);file=f'{self.serial:04d}.npz';self.serial+=1
            if arrays:np.savez_compressed(self.out/file,**arrays)
            self.records.append({'source':name,'file':file if arrays else None,'tensors':records,'status':'recorded' if arrays else 'no tensors saved'})
        except Exception as exc:self.records.append({'source':name,'status':'capture error','error':str(exc)})
        finally:self.seconds+=time.perf_counter()-start
    def hook(self,module,name):
        if hasattr(module,'register_forward_hook'):
            self.hooks.append(module.register_forward_hook(lambda m,a,r:self.save(name,r)))
    def finish(self):
        for h in self.hooks:h.remove()
        dump(self.out/'capture.json',{'capture_wall_s':self.seconds,'budget_bytes':self.limit,'stored_uncompressed_bytes':self.used,'records':self.records,'limitations':'Hook outputs/attributes reflect installed implementation; not guaranteed pre-NMS logits or all activations. No extra inference. Nested structures are inspected up to depth 12. Unsupported/missing tensors explicitly noted.'})
