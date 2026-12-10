import time
import numpy as np
from PIL import Image
from lab.core import CONFIG, COLORS, dump, csvout

def load(size):
    from transformers import Mask2FormerForUniversalSegmentation,Mask2FormerImageProcessor
    path=CONFIG.model_path('mask2former')
    model=Mask2FormerForUniversalSegmentation.from_pretrained(str(path),local_files_only=True,use_safetensors=True).eval().to('cpu')
    proc=Mask2FormerImageProcessor(size={'height':size,'width':size},do_resize=True,do_rescale=True,rescale_factor=1/255,do_normalize=True,image_mean=[.485,.456,.406],image_std=[.229,.224,.225],do_reduce_labels=False)
    return model,proc

def aggregate_fields(class_logits, mask_logits, shape):
    """Historical Mask2Former semantic aggregation, without interpreting food IDs.
    ID 0 is provisionally background; this is not calibrated food probability.
    """
    import torch
    import torch.nn.functional as F
    cls=class_logits.softmax(-1)[...,:-1]
    scores=torch.einsum('bqc,bqhw->bchw',cls,mask_logits.sigmoid())
    scores=F.interpolate(scores,size=shape,mode='bilinear',align_corners=False)[0].cpu().numpy()
    norm=scores/np.maximum(scores.sum(0,keepdims=True),1e-12)
    return scores,norm


def run(source,out,opts):
    import torch
    start=time.perf_counter(); im=Image.open(source).convert('RGB'); h,w=im.height,im.width
    if h*w>1_000_000: raise ValueError('Mask2Former: use an image of at most 1 megapixel')
    out.mkdir(parents=True,exist_ok=True)
    m,p=load(opts.get('size',384)); loading=time.perf_counter()-start; t=time.perf_counter()
    with torch.inference_mode():
        o=m(**p(images=im,return_tensors='pt'),output_hidden_states=True)
        scores,norm=aggregate_fields(o.class_queries_logits,o.masks_queries_logits,(h,w)); pred=p.post_process_semantic_segmentation(o,target_sizes=[(h,w)])[0].cpu().numpy()
    elapsed=time.perf_counter()-t
    np.savez_compressed(out/'raw_logits.npz',class_logits=o.class_queries_logits.cpu().numpy(),mask_logits=o.masks_queries_logits.cpu().numpy()); np.savez_compressed(out/'semantic_scores.npz',scores=scores); np.savez_compressed(out/'normalized_scores.npz',scores=norm); np.save(out/'semantic_map.npy',pred)
    em={}
    for k in ('encoder_last_hidden_state','pixel_decoder_last_hidden_state','transformer_decoder_last_hidden_state','encoder_hidden_states','pixel_decoder_hidden_states'):
        v=getattr(o,k,None)
        if isinstance(v,(tuple,list)): em.update({f'{k}_{i}':x.cpu().numpy() for i,x in enumerate(v) if x is not None})
        elif v is not None: em[k]=v.cpu().numpy()
    np.savez_compressed(out/'visual_embeddings.npz',**em); dump(out/'embedding_shapes.json',{k:list(v.shape) for k,v in em.items()})
    ids=[int(i) for i in np.unique(pred) if i!=0]; names=[f'native {i}' for i in ids]; cm=np.array([pred==i for i in ids],bool).reshape(-1,h,w); rgb=np.asarray(im); ov=rgb.copy(); palette=np.zeros_like(rgb); rows=[]
    for i,raw in enumerate(ids):
        mask=cm[i]; color=np.array(COLORS[i%len(COLORS)]); ov[mask]=(.55*rgb[mask]+.45*color).astype('uint8'); palette[mask]=color; Image.fromarray(mask.astype('uint8')*255).save(out/f'native_{raw:03d}_mask.png'); rows.append({'native_id':raw,'area_pixels':int(mask.sum()),'mean_normalized_score':float(norm[raw][mask].mean())})
    Image.fromarray(ov).save(out/'segmentation_clean.png'); Image.fromarray(palette).save(out/'native_regions.png'); Image.fromarray((pred!=0).astype('uint8')*255).save(out/'food_union.png'); Image.fromarray((np.clip(1-norm[0],0,1)*255).astype('uint8')).save(out/'foreground_score.png')
    Image.fromarray((pred==0).astype('uint8')*255).save(out/'background_mask.png')
    np.savez_compressed(out/'class_masks.npz',masks=cm,classes=np.array(names,dtype=str)); csvout(out/'native_predictions.csv',rows,['native_id','area_pixels','mean_normalized_score']); dump(out/'timing.json',dict(loading_s=loading,inference_s=elapsed,total_s=time.perf_counter()-start)); dump(out/'limitations.json',{'preprocessing':'provisional','mode':'aggregate_geometry','semantic_labels':None,'foreground':'ID 0 provisionally assumed background; normalized score is not calibrated; no IoU without annotation'}); return cm,names
