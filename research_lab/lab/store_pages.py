"""Cross-cutting scientific management pages. Existing experiment pages are unchanged."""
import json, subprocess, sys
from pathlib import Path
import pandas as pd
import streamlit as st
from lab.core import ROOT
from lab.styles import hero, chart
from experiments import scientific_store as store
from experiments.registry import EXPERIMENTS
from experiments import scientific_studies as studies

PAGES=['Banco de imágenes','Banco de evidencia','Catálogo experimental','Estudios y ablaciones','Linaje experimental','Evaluación supervisada','Análisis estadístico','Telemetría','Almacenamiento','Reportes y exportación']
OUT=ROOT/'outputs'

def table(rows):
    if not rows:st.info('Todavía no hay registros.');return
    st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)

def run_picker(recs,key):
    if not recs:st.info('No hay ejecuciones indexadas.');return None
    return st.selectbox('Ejecución',recs,format_func=lambda r:r['run_id'],key=key)

def evaluations():
    for base in (OUT/'evaluations'/'per_image',OUT/'Evaluations'):
        for p in sorted(base.rglob('evaluation.json')):
            try:
                r=store.read(p);yield {'path':str(p.relative_to(OUT)), 'run':r.get('prediction_relative_path') or r.get('prediction_path'), 'reference':r.get('reference_sha256'),'split':r.get('reference_split'),**r.get('union',{}),'semantic_miou':r.get('semantic_miou'),'geometry_f1':r.get('geometry_f1')}
            except (OSError,ValueError):continue

def render(page):
    hero('SCIENTIFIC STORE / V2',page,'Gestión local de evidencia, ejecuciones y estudios reproducibles.')
    recs=list(store.records(OUT));imgs=list(store.images(OUT))
    if page=='Banco de imágenes':
        table(imgs)
        if imgs:
            i=st.selectbox('Imagen',imgs,format_func=lambda r:r['image_id'][:24]+' · '+str(r['width'])+'×'+str(r['height']));st.image(str(OUT/i['canonical']),width=350)
        st.caption('Cargue imágenes en la barra lateral. Se conservan bytes originales y RGB canónico.')
    elif page=='Banco de evidencia':
        st.caption('Referencias verificables por SHA-256. Los tensores nativos no se copian al índice.')
        rows=store.artifacts(OUT);table([r for r in rows if r['category'] in ('raw','processed','mathematics','predictions')])
    elif page=='Catálogo experimental':
        if st.button('Reconstruir índice (sin inferencia)'):
            n,errors=store.rebuild(OUT);st.write({'indexed':n,'errors':errors});recs=list(store.records(OUT))
        exp=st.selectbox('Protocolo',['Todos']+[e.id for e in EXPERIMENTS]);im=st.selectbox('Imagen',['Todas']+[i['image_id'] for i in imgs]);state=st.selectbox('Estado',['Todos','complete','failed']);filtered=[r for r in recs if (exp=='Todos' or r['experiment_id']==exp) and (im=='Todas' or r['image_id']==im) and (state=='Todos' or r['state']==state)];table([{k:v for k,v in r.items() if k not in ('dependencies','options')} for r in filtered]);r=run_picker(filtered,'catalog_run')
        if r:
            st.json(r);p=OUT/r['path'];table(store.read(p/'scientific_manifest.json')['files'])
            if st.button('Verificar integridad'):st.write(store.verify_science(p) or 'OK')
        st.caption('Las ejecuciones interrumpidas sin cierre conservan status.json; no se confunden con resultados finalizados.')
    elif page=='Linaje experimental':
        r=run_picker(recs,'lineage_run')
        if r:
            seen=set();rows=[]
            def visit(rec,depth=0):
                if rec['run_id'] in seen:return
                seen.add(rec['run_id'])
                for d in rec['dependencies']:
                    p=OUT/d['path'];rows.append({'depth':depth,'child':rec['run_id'],'role':d['role'],'source':d['path'],'present':p.is_dir(),'manifest_sha256':d.get('manifest_sha256')})
                    if (p/'run_record.json').exists():visit(store.read(p/'run_record.json'),depth+1)
            visit(r);table(rows);st.json(r['dependencies'])
    elif page=='Estudios y ablaciones':
        e=st.selectbox('Protocolo',EXPERIMENTS,format_func=lambda e:e.id+' · '+e.title);ids=st.multiselect('Imágenes registradas',[r['image_id'] for r in imgs]);kind=st.selectbox('Tipo',['benchmarks','ablations','sensitivity','robustness','scalability']);cfg=st.text_area('Configuraciones JSON','[{"options": {}}]',height=120)
        if st.button('Crear estudio (sin ejecutar)'):
            try:folder=studies.create(OUT,e.id,ids,json.loads(cfg),kind);st.success(str(folder))
            except (ValueError,OSError,SystemExit) as exc:st.error(str(exc))
        plans=sorted((OUT/'studies').glob('*/*/study_config.json'))
        if plans:
            p=st.selectbox('Estudio',plans,format_func=lambda p:str(p.parent.relative_to(OUT)));table(studies.status(p.parent))
            st.code('python -m experiments.scientific_studies run "'+str(p.parent)+'"',language='powershell');st.caption('Ejecute desde research_lab con el entorno raíz activo. Se procesan tareas secuencialmente; reanudar evita repetir tareas completas verificadas. Cada intento fallido se conserva.')
    elif page=='Evaluación supervisada':
        from lab.evidence_compare import render as compare
        compare()
    elif page=='Análisis estadístico':
        rows=list(evaluations());table(rows)
        if rows:
            df=pd.DataFrame(rows);st.caption('Resumen descriptivo de evaluaciones existentes; no es inferencia poblacional. Seleccione un split.');split=st.selectbox('Split',list(df['split'].dropna().unique())+['Todos']);d=df if split=='Todos' else df[df['split']==split];cols=[c for c in ['iou','dice','boundary_f1_2px','semantic_miou','geometry_f1'] if c in d];st.dataframe(d[cols].apply(pd.to_numeric,errors='coerce').describe())
            st.caption('Las filas pueden compartir imágenes o revisiones. No se asumen independientes ni se calculan p-valores.')
    elif page=='Telemetría':
        r=run_picker(recs,'telemetry_run')
        if r:
            from lab.evidence_view import render_evidence
            render_evidence(OUT/r['path'],'store_telemetry')
    elif page=='Almacenamiento':
        rows=store.artifacts(OUT);logical=sum(r['bytes']*r['references'] for r in rows);unique=sum(r['bytes'] for r in rows);a,b,c=st.columns(3);a.metric('Archivos indexados',sum(r['references'] for r in rows));b.metric('MiB lógicos',f'{logical/2**20:.2f}');c.metric('MiB únicos por contenido',f'{unique/2**20:.2f}');st.caption('Diferencia teórica, no espacio liberado. No se eliminan ni sustituyen archivos nativos.');table(rows)
    else:
        r=run_picker(recs,'report_run')
        if r:
            p=OUT/r['path'];st.download_button('Manifiesto científico',(p/'scientific_manifest.json').read_bytes(),file_name='scientific_manifest.json');st.download_button('Registro de ejecución',(p/'run_record.json').read_bytes(),file_name='run_record.json');fig=p/'figures'/'index.html'
            if fig.exists():st.caption('Galería local: '+str(fig));st.download_button('Índice de figuras', (p/'figures'/'index.json').read_bytes(),file_name='figures.json')
            st.code('python -m experiments.evidence figures "'+str(p)+'" --limit 0',language='powershell')
        rows=list(evaluations())
        if rows:st.download_button('Evaluaciones CSV',pd.DataFrame(rows).to_csv(index=False).encode('utf8'),file_name='evaluations.csv')
