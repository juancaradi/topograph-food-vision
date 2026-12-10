"""Image-scoped human candidate vocabulary, separate from labels and truth."""
import copy,re
from .core import now
BAD={'unknown','food','english food name','food name','name','none','n/a','plate','background','dish','ingredient','unidentified','not sure','...'}
def parse_terms(text):
    result=[]
    for item in re.split(r'[,;\n]+',text):
        s=' '.join(item.strip().lower().replace('-',' ').split())
        if not s:continue
        if s in BAD or len(s)>65 or not re.fullmatch(r"[a-z][a-z0-9 /'&]*",s):
            raise ValueError('Concepto no válido: '+s+'. Use nombres de alimentos en inglés.')
        if s not in result:result.append(s)
    if len(result)>64:raise ValueError('Máximo 64 conceptos por imagen.')
    return result

def safe_terms(values):
    result=[]
    for item in values or []:
        if not isinstance(item,str):continue
        try:
            for s in parse_terms(item):
                if s not in result:result.append(s)
        except ValueError:pass
    return result[:64]

def latest(d):
    return next((copy.deepcopy(e['review']) for e in reversed(d.events) if e.get('action')=='concept_review'),None)

def sources(d):
    from .contributions import report
    out=[]
    for r in report(d)['runs']:
        if r.get('model') not in ('Qwen 4','M4'):continue
        s=r.get('semantic_only') or {}; q=r.get('qwen_global')
        values=list(q or s.get('global_suggestions') or [])
        rows=[x.get('qwen') or {} for x in r.get('regions',[])]+s.get('regions',[])
        for x in rows:values.extend([x.get('name') or x.get('label'),*(x.get('alternatives') or [])])
        raw=r.get('qwen_raw_foods')
        if values or raw is not None:out.append({'path':r['path'],'original':raw,'normalized':safe_terms(values)})
    prev=latest(d)
    # Preserve earlier source snapshots even if a new segmentation supersedes the run.
    for r in (prev or {}).get('sources',[]):
        if not any(x['path']==r['path'] for x in out):out.append(r)
    return out

def suggested(d):
    return safe_terms([x for r in sources(d) for x in r['normalized']])

def save_review(d,terms,enabled):
    terms=parse_terms('\n'.join(terms)); prev=latest(d)
    if enabled and not terms:raise ValueError('Añada al menos un concepto para activar el modo guiado.')
    src=sources(d);original=safe_terms([x for r in src for x in r['normalized']]);review=dict(terms=terms,enabled=bool(enabled),sources=src,added=[x for x in terms if x not in original],removed=[x for x in original if x not in terms])
    if prev==review:return review
    d.checkpoint();complete=d.complete;d.event('concept_review',review=review);d.complete=complete
    return review

def active_terms(d):
    v=latest(d);return list(v['terms']) if v and v['enabled'] else []
