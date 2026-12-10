"""One worker per execution; subprocess releases memory on exit."""
import sys,traceback
from pathlib import Path
from lab.core import *
from experiments.registry import identity

from experiments.evidence import tracked
@tracked(lambda job:job['output'])
def execute(job):
    out=Path(job['output']); out.mkdir(parents=True,exist_ok=True); opts=job['options']; model=job['model']; task=job['task']; start=time.perf_counter(); meta={**identity(model),'model':model,'task':task,'options':opts,'complete':False}; dump(out/'metadata.json',meta)
    try:
        if model=='Qwen-VL':
            from lab.qwen_telemetry import save_snapshot
            save_snapshot(out,'before')
        if task in ('mapping','validation'): raise ValueError('Retired Mask2Former ID diagnostics')
        src=Path(job['image']); meta['source_sha256']=sha(src); source,im=image_copy(src,out); meta['image_sha256']=sha(source)
        from experiments.sam3_yoloe_image_segmentation import run as segment
        if model in ('SAM 3','YOLOE'):
            if task=='sensitivity':
                cases=[('A_baseline',opts['concepts'],.25,True),('B_low_conf',opts['concepts'],.05,True),('C_class_aware',opts['concepts'],.05,False)]+[(f'prompt_{i:02d}',[p],.05,True) for i,p in enumerate(opts['variants'])]; records=[]
                for name,cs,c,a in cases:
                    sub=out/name; sub.mkdir(); segment(model,source,sub,{**opts,'concepts':cs,'confidence':c,'agnostic':a,'prompt_free':False});
                    import csv
                    for r in csv.DictReader((sub/'predictions.csv').open(encoding='utf8')): records.append({'experiment':name,'threshold':c,'agnostic_nms':a,**r})
                csvout(out/'summary.csv',records)
            else: segment(model,source,out,opts)
        elif model=='Mask2Former':
            from experiments.mask2former_food_segmentation import run
            run(source,out,opts)
        else:
            from experiments.qwen_siglip_image_recognition import qwen,siglip
            semantic=qwen if model=='Qwen-VL' else siglip
            if task=='geometry_to_semantics':
                sub=out/'geometry'; segmenter=opts['segmenter']
                sub.mkdir(); region_opts={**opts,'prompt_free':False}; regions=segment(segmenter,source,sub,region_opts)
                semantic(source,out,opts,regions)
            else:
                names=semantic(source,out,opts)
                if task=='semantics_to_geometry' and names:
                    sub=out/'geometry'; sub.mkdir(); segmenter=opts['segmenter']; segment(segmenter,source,sub,{**opts,'concepts':names,'prompt_free':False}); dump(out/'selected_concepts.json',names)
                elif task=='semantics_to_geometry': dump(out/'selected_concepts.json',[]); meta['warning']='No se generaron conceptos; no se ejecutó segmentación.'
        meta['complete']=True
    except Exception as e:
        meta['error']=str(e); (out/'error.txt').write_text(traceback.format_exc(),encoding='utf8'); raise
    finally:
        if model=='Qwen-VL':
            try:
                from lab.qwen_telemetry import save_snapshot
                save_snapshot(out,'after')
            except Exception as exc:
                print('Telemetría final no disponible:',exc,flush=True)
        meta['wall_s']=time.perf_counter()-start; dump(out/'metadata.json',meta)

if __name__=='__main__': execute(read(sys.argv[1]))
