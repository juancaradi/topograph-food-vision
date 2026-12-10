import time,os
# Also protect direct/CLI calls, not only the Streamlit launcher.
os.environ['YOLO_AUTOINSTALL']='false'
import numpy as np
from PIL import Image
from lab.core import *

def run(model,source,out,opts):
    import torch
    if model=='SAM 3' or not opts.get('prompt_free',False):
        try:
            import clip
            if not callable(getattr(clip,'tokenize',None)):
                raise ImportError('clip.tokenize unavailable')
        except ImportError as exc:
            raise RuntimeError('Falta CLIP de Ultralytics. Instale requirements-inference.txt antes de la inferencia.') from exc
    from experiments.tensor_capture import Capture
    capture=Capture(out)
    start=time.perf_counter(); t=start; im=Image.open(source).convert('RGB'); h,w=im.height,im.width
    names=list(opts['concepts']); masks=[]; ids=[]; conf=[]; boxes=[]; timing={}
    def collect(r,fixed=None):
        if r.masks is None: return
        a=r.masks.data.detach().cpu().numpy(); b=r.boxes
        if len(a)!=len(b): raise ValueError('Máscaras y cajas no corresponden')
        for m,k,s,box in zip(a,b.cls.cpu().numpy(),b.conf.cpu().numpy(),b.xyxy.cpu().numpy()):
            if m.shape!=(h,w): raise ValueError(f'Máscara no alineada: {m.shape} vs {(h,w)}. No se redimensiona a ciegas.')
            if fixed is None and opts.get('prompt_free'):
                label=str(r.names[int(k)])
                if label not in names: names.append(label)
                idx=names.index(label)
            else: idx=fixed if fixed is not None else int(k)
            masks.append(m>.5); ids.append(idx); conf.append(float(s)); boxes.append(box.tolist())
    if model=='SAM 3':
        from ultralytics.models.sam import SAM3SemanticPredictor
        if not names: raise ValueError('Se requiere al menos un concepto')
        p=SAM3SemanticPredictor(overrides=dict(model=str(weights('sam3.pt')),device='cpu',task='segment',mode='predict',imgsz=opts.get('size',644),conf=opts['confidence'],verbose=False,save=False))
        p.setup_model(); timing['loading_s']=time.perf_counter()-t; t=time.perf_counter(); p.set_image(str(source)); timing['image_encoding_s']=time.perf_counter()-t
        capture.save('SAM3 predictor.features after set_image',getattr(p,'features',None))
        for name,module in getattr(p.model,'named_modules',lambda:[])():
            if name.split('.')[-1] in ('text_encoder','language_encoder','text_backbone','mask_decoder'):capture.hook(module,'SAM3 '+name)
        for i,c in enumerate(names):
            t=time.perf_counter(); print('SAM 3:',c,flush=True); collect(p(text=[c])[0],i); capture.save(f'SAM3 prompt {i}: predictor.text_features',getattr(p,'text_features',None)); timing[f'prompt_{i:03d}_s']=time.perf_counter()-t
        del p
    else:
        from ultralytics import YOLOE
        pf=opts.get('prompt_free',False); names=[] if pf else names
        if not pf and not names: raise ValueError('Se requiere al menos un concepto')
        p=YOLOE(str(weights('yoloe-11s-seg-pf.pt' if pf else 'yoloe-11s-seg.pt'))); timing['loading_s']=time.perf_counter()-t
        if not pf:
            t=time.perf_counter(); clip=weights('mobileclip_blt.ts'); old=Path.cwd()
            try:
                os.chdir(clip.parent); pe=p.get_text_pe(names)
            finally: os.chdir(old)
            np.save(out/'text_embeddings.npy',pe.detach().cpu().numpy()); p.set_classes(names,pe); timing['text_encoding_s']=time.perf_counter()-t
        try:capture.hook(p.model.model[-1],'YOLOE detection/segmentation head output')
        except (AttributeError,IndexError,TypeError):capture.save('YOLOE head unavailable',None)
        t=time.perf_counter(); r=p.predict(str(source),device='cpu',conf=opts['confidence'],imgsz=opts.get('size',640),agnostic_nms=opts.get('agnostic',True),iou=opts.get('iou',.7),retina_masks=True,verbose=False,save=False)[0]; collect(r); timing['prediction_s']=time.perf_counter()-t; del p,r
    capture.finish()
    timing['tensor_capture_s']=capture.seconds  # overlaps some stages; not additive
    t=time.perf_counter()
    result=mask_bundle(out,im,names,masks,ids,conf,boxes)
    timing['artifact_output_s']=time.perf_counter()-t
    timing['total_s']=time.perf_counter()-start
    dump(out/'timing.json',timing); return result
