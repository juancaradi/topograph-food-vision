"""Read-only provenance, from recorded output artifacts; no invented attribution."""
import csv,json
from pathlib import Path
from collections import defaultdict
from .core import read

def report(d):
    paths=list(dict.fromkeys(([d.run] if d.run else [])+[e['path'] for e in d.events if e.get('action')=='semantic_expert' and e.get('path')]))
    runs=[]
    for name in paths:
        p=Path(name); issues=[]; files=[]
        def get(f,default=None):
            q=p/f
            if not q.is_file():return default
            try:
                v=read(q);files.append(f);return v
            except (OSError,ValueError,TypeError) as e:issues.append(f'{f}: {e}');return default
        def table(f):
            q=p/f
            if not q.is_file():return []
            try:
                with q.open(encoding='utf-8-sig',newline='') as h:r=list(csv.DictReader(h))
                files.append(f);return r
            except (OSError,ValueError,csv.Error) as e:issues.append(f'{f}: {e}');return []
        meta=get('metadata.json',{}) or {}; model=meta.get('studio_model','M4'); opts=get('options.json',{}) or get('studio_options.json',{}) or {}; final=get('prediction.json',[]) or []; groups=get('groups.json',[]) or []; nodes=get('nodes.json',[]) or []; qglobal=get('qwen_global.json');sglobal=get('siglip_global.json');concepts=get('concepts.json');qregions=get('qwen_regions.json',[]) or [];prompts=get('siglip_regions/prompts.json',[]) or get('expert/prompts.json',[]) or []; sem=get('semantic_result.json',{}) or {}; raw=get('qwen/global_raw.json') or get('expert/global_raw.json') or {}; rawfoods=None
        if raw:
            try:rawfoods=json.loads(raw['message']['content']).get('foods')
            except (KeyError,ValueError,TypeError,AttributeError):pass
        families=defaultdict(list)
        for x in prompts:families[x['class']].append(x['text'])
        experts={}
        for folder,label in [('sam3','SAM 3'),('yoloe','YOLOE'),('yolo_pf','YOLOE Prompt-Free'),('mask2former','Mask2Former'),('expert',model)]:
            if not (p/folder).is_dir():continue
            det=table(folder+'/predictions.csv'); instances=table(folder+'/instances.csv'); native=table(folder+'/native_predictions.csv');timing=get(folder+'/timing.json');lim=get(folder+'/limitations.json');rank=table(folder+'/rankings.csv') if label in ('SigLIP 2',) else []
            experts[label]={'detections':det,'instances':instances,'native_regions_or_classes':native,'query_diagnostics':table(folder+'/query_diagnostics.csv'),'timing':timing,'limitations':lim,'rankings':rank}
        telemetry=[]
        for t in sorted(p.glob('qwen/*_telemetry.json'))+sorted(p.glob('expert/*_telemetry.json')):
            v=get(t.relative_to(p).as_posix())
            if v:telemetry.append(v)
        qwen_state={f:get(f) for f in ('qwen/qwen_state_before.json','qwen/qwen_state_before_guided.json','qwen/qwen_state_after_global.json','qwen/qwen_state_after_regions.json','expert/qwen_state_before.json','expert/qwen_state_after.json') if (p/f).is_file()}
        ranking=table('siglip_global/rankings.csv');gs=table('geometry_scores.csv');ss=table('semantic_scores.csv');ns={n['id']:n for n in nodes};qby={r['region']:r for r in qregions};by={r['region']:r for r in final};regions=[]
        def number(x,key):
            try:return float(x.get(key,'nan'))
            except (ValueError,TypeError):return float('-inf')
        for g in groups:
            rid=g['region']; f=by.get(rid,{}); geom=[r for r in gs if r.get('region')==rid];semrows=[r for r in ss if r.get('region')==rid];selected=next((r for r in geom if r.get('key')==g.get('selected_key')),None);chosen=next((r for r in semrows if r.get('category')==f.get('label')),None)
            regions.append({'id':rid,'members':[ns[x] for x in g.get('members',[]) if x in ns],'expert_labels':g.get('expert_labels',{}),'experts':g.get('experts',[]),'qwen':qby.get(rid),'final':f,'geometry_selected':selected,'geometry_candidates':geom,'geometry_baseline':g.get('baseline'),'ties':g.get('ties',[]),'chain_warning':g.get('chain_warning'),'semantic_selected':chosen,'semantic_candidates':sorted(semrows,key=lambda x:number(x,'score'),reverse=True)})
        runs.append({'path':name,'model':model,'complete':meta.get('complete'),'options':opts,'concept_review':get('concept_review.json'),'concept_mode':meta.get('concept_mode'),'skipped_global':meta.get('skipped_global',[]),'stages':meta.get('stages',[]),'qwen_raw_foods':rawfoods,'qwen_global':qglobal,'siglip_global':sglobal,'segmenter_concepts':concepts,'families':dict(families),'global_rankings':ranking,'qwen_telemetry':telemetry,'qwen_state':qwen_state,'experts':experts,'regions':regions,'prediction':final,'semantic_only':sem,'files_read':files,'issues':issues})
    return {'image_id':d.image_id,'runs':runs,'current_regions':[{'id':r.id,'label':r.name,'parents':r.parents,'geometry_verified':r.geometry_verified,'semantic_verified':r.semantic_verified} for r in d.regions]}

def render_report(r,run_index=0,region='Todas'):
    if not r['runs']:return 'Edición manual. No hay ejecución neuronal asociada a esta imagen. No se atribuyen aportes a modelos.'
    a=r['runs'][run_index];o=a['options']; lines=[f"{a['model']} · {'completado' if a['complete'] else 'estado no confirmado'}",a['path'],'','01 / CONCEPTOS Y FAMILIAS']
    def names(v):return ' · '.join(map(str,v)) if v else ('Sin candidatos registrados' if v==[] else 'No disponible / no ejecutado')
    lines+=['Qwen 4 — nombres originales: '+names(a['qwen_raw_foods']),'Qwen 4 — candidatos normalizados: '+names(a['qwen_global'] if a['model']=='M4' else a['semantic_only'].get('global_suggestions') if a['model']=='Qwen 4' else None),'SigLIP 2 — candidatos globales: '+names(a['siglip_global']),'Conceptos enviados a segmentadores: '+names(a['segmenter_concepts'] if a['segmenter_concepts'] is not None else o.get('concepts')),'Familias textuales del catálogo + candidatos: '+str(len(a['families']))+' categorías. No equivalen a una ontología formal generada por Qwen.']
    if region=='Todas':
        for c,ps in sorted(a['families'].items()):lines.append('  '+c+': '+' | '.join(ps))
    else:
        rr=next((x for x in a['regions'] if x['id']==region),{});cs=set([x.get('category') for x in rr.get('semantic_candidates',[])[:5]])
        for c,ps in sorted(a['families'].items()):
            if c in cs:lines.append('  '+c+': '+' | '.join(ps))
    if a['global_rankings']:
        lines.append('SigLIP global — primeras hipótesis por similitud media:')
        for x in a['global_rankings'][:8]:lines.append('  '+str(x.get('class'))+' | coseno '+str(x.get('mean_cosine')))
    if a.get('concept_review'):
        v=a['concept_review'];lines+=['','Banco humano registrado: '+names(v.get('terms')),'Añadidos: '+names(v.get('added')),'Retirados: '+names(v.get('removed')),'Modo: '+str(a.get('concept_mode') or ('guiado' if o.get('concept_mode')=='human_guided' else 'automático'))]
        if a.get('skipped_global'):lines.append('Descubrimiento global omitido por decisión humana: '+', '.join(a['skipped_global']))
    lines+=['','02 / APORTES DE EXPERTOS']
    for ex,e in a['experts'].items():
        lines.append(ex)
        if e['detections']:
            counts={x.get('class_name',x.get('class','sin etiqueta')):x.get('instances','—') for x in e['detections']};lines.append('  Instancias por concepto: '+str(counts))
            for x in e['detections']:lines.append('  '+str(x))
        elif ex in ('SAM 3','YOLOE','YOLOE Prompt-Free'):lines.append('  Sin filas de detección disponibles (no implica ausencia de alimentos).')
        for x in e['native_regions_or_classes']:lines.append('  Consulta geométrica: '+str(x) if 'query_id' in x else '  ID/campo nativo (sin nombre): '+str(x))
        if e.get('query_diagnostics'):
            counts=defaultdict(int)
            for x in e['query_diagnostics']:counts[x.get('status','unknown')]+=1
            lines.append('  Filtrado de consultas: '+str(dict(counts)))
        if e['rankings']:
            for x in e['rankings']:
                if str(x.get('rank')) in ('1','2','3') and region in ('Todas',x.get('region')):lines.append('  Ranking: '+str(x))
        if e['timing']:lines.append('  Tiempos (s): '+str(e['timing']))
        if e['limitations']:lines.append('  Limitaciones: '+str(e['limitations']))
    for q in a['qwen_telemetry']:lines.append('  Qwen '+str(q.get('task',''))+' | modelo '+str(q.get('response_model','—'))+' | carga '+str(q.get('load_s','—'))+' s | generación '+str(q.get('tokens_s','—'))+' t/s')
    if a['semantic_only']:
        s=a['semantic_only'];lines+=['',f"{s.get('model')} — propuestas de etiqueta, sin generar máscaras",'Global: '+names(s.get('global_suggestions'))]
        for x in s.get('regions',[]):
            if region in ('Todas',x['id']):lines.append('  '+str(x))
    lines+=['','03 / DECISIONES DE M4 POR REGIÓN','Pesos registrados: TDA='+str(o.get('tda','—'))+' | Graphons='+str(o.get('graphon','—')),'Los scores son heurísticos; no son probabilidades ni evidencia causal aislada.']
    for x in a['regions']:
        if region not in ('Todas',x['id']):continue
        f=x['final'];lines+=['',x['id']+' → '+str(f.get('label','sin decisión final')),'  Miembros geométricos: '+str([(n.get('id'),n.get('expert'),n.get('category'),n.get('area')) for n in x['members']]),'  Etiquetas de segmentadores: '+str(x['expert_labels']),'  Qwen regional: '+str(x['qwen']),'  SigLIP regional (máxima similitud media): '+str(f.get('siglip','—')),'  Baseline geométrico (sólo acuerdo, sin término M2F): '+str(x['geometry_baseline'])+' → seleccionada: '+str(f.get('geometry') or (x['geometry_selected'] or {}).get('candidate')),'  Empates: '+str(x['ties'])+' | alerta encadenamiento: '+str(x['chain_warning'])]
        g=x['geometry_selected'] or {};s=x['semantic_selected'] or {}
        if g:lines.append('  Geometría: '+ ' | '.join(k+'='+str(g.get(k,'—')) for k in ('agreement','tda_similarity','graphon_similarity','proposal_support','m2f_weight','foreground_support','score')))
        if s:lines.append('  Semántica: '+ ' | '.join(k+'='+str(s.get(k,'—')) for k in ('mean_cosine','tda_relative','graphon_relative','qwen_vote','segmenter_vote','score','baseline_score')))
        if g and 'tda' in o and 'graphon' in o:
            try:
                t=float(o['tda']);w=float(o['graphon']);mw=float(g.get('m2f_weight',.15));support=float(g.get('proposal_support',g.get('foreground_support',0)));parts=[(1-mw)*(1-t-w)*float(g['agreement']),(1-mw)*t*float(g['tda_similarity']),(1-mw)*w*float(g['graphon_similarity']),mw*support];lines.append('  Desglose score G: acuerdo / TDA / graphons / M2F = '+str([round(v,5) for v in parts]))
            except (KeyError,ValueError,TypeError):pass
        if s and 'tda' in o and 'graphon' in o:
            try:
                t=float(o['tda']);w=float(o['graphon']);parts=[.75*(1-t-w)*float(s['cosine_relative']),.75*t*float(s['tda_relative']),.75*w*float(s['graphon_relative']),.15*float(s['qwen_vote']),.10*float(s['segmenter_vote'])];lines.append('  Desglose score S: coseno / TDA / graphons / Qwen / segmentadores = '+str([round(v,5) for v in parts]))
            except (KeyError,ValueError,TypeError):pass
        lines.append('  Etiqueta baseline sin TDA/graphons: '+str(f.get('baseline','—'))+' → '+str(f.get('label','—'))+' | revisar: '+str(f.get('review','—')))
        for y in x['semantic_candidates'][:5]:lines.append('    '+str(y.get('category'))+' | score '+str(y.get('score'))+' | cos '+str(y.get('mean_cosine')))
    if not a['regions']:
        for f in a['prediction']:
            if region in ('Todas',f.get('region')):lines.append('  Propuesta individual: '+str(f))
    lines+=['','04 / REVISIÓN HUMANA ACTUAL']
    for x in r['current_regions']:
        if region in ('Todas',x['id']) or region in x['parents']:lines.append(f"  {x['id']} · {x['label']} | origen {x['parents']} | G {x['geometry_verified']} · S {x['semantic_verified']}")
    lines+=['','05 / TRAZABILIDAD','Etapas: '+str(a['stages']),'Archivos leídos: '+', '.join(a['files_read'])]
    if a['issues']:lines+=['Advertencias: '+str(a['issues'])]
    return '\n'.join(lines)
