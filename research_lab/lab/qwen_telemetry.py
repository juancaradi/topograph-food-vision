"""Read-only Ollama status and experiment telemetry. No inference is triggered."""
from datetime import datetime, timezone
import json
from pathlib import Path
from lab.core import CONFIG
MODEL=CONFIG.ollama_model
API=CONFIG.ollama_base_url

def snapshot(model=MODEL):
    import requests
    result={'timestamp':datetime.now(timezone.utc).isoformat(),'requested_model':model,'loaded':None}
    with requests.Session() as s:
        s.trust_env=False
        for endpoint in ('ps','tags','version'):
            try:
                r=s.get(f'{API}/api/{endpoint}',timeout=(2,4)); r.raise_for_status(); data=r.json()
                if endpoint=='ps':
                    record=next((m for m in data['models'] if model in (m.get('name'),m.get('model'))),None)
                    result.update(loaded=record is not None,running_model=record,other_running=[m.get('name') for m in data['models'] if m is not record])
                elif endpoint=='tags':
                    record=next((m for m in data['models'] if model in (m.get('name'),m.get('model'))),None)
                    result.update(installed=record is not None,installed_digest=record.get('digest') if record else None)
                else: result['ollama_version']=data.get('version')
            except (requests.RequestException,ValueError,KeyError,TypeError) as exc: result[endpoint+'_error']=str(exc)
    return result

def save_snapshot(folder,stage,model=MODEL):
    p=Path(folder)/f'qwen_state_{stage}.json'; p.write_text(json.dumps(snapshot(model),ensure_ascii=False,indent=2),encoding='utf8')

def telemetry(folder):
    folder=Path(folder); records=[]
    for p in sorted(folder.glob('*_raw.json')):
        raw=json.loads(p.read_text(encoding='utf-8-sig'))
        if not isinstance(raw,dict) or 'message' not in raw: continue
        key=p.name[:-9]; request=folder/f'{key}_request.json'
        req=json.loads(request.read_text(encoding='utf-8-sig')) if request.exists() else {}
        row={'task':key,'requested_model':req.get('model'),'response_model':raw.get('model'),'done':raw.get('done'),'done_reason':raw.get('done_reason')}
        for src,dst in [('total_duration','total_s'),('load_duration','load_s'),('prompt_eval_duration','input_s'),('eval_duration','generation_s')]:
            val=raw.get(src); row[dst]=val/1e9 if isinstance(val,(int,float)) else None
        row['input_tokens']=raw.get('prompt_eval_count'); row['output_tokens']=raw.get('eval_count'); row['cached_input_tokens']=raw.get('prompt_eval_cached_count')
        row['tokens_s']=row['output_tokens']/row['generation_s'] if row['output_tokens'] is not None and row['generation_s'] else None
        row['model_match']=row['requested_model']==row['response_model'] if row['requested_model'] and row['response_model'] else None
        records.append(row)
    return records

def render_status():
    import streamlit as st
    st.subheader('Estado actual de Qwen 4')
    s=snapshot(); state=s['loaded']; st.write('Modelo:',MODEL)
    if state is True: st.success('Cargado en memoria')
    elif state is False: st.info('No cargado en memoria')
    else: st.warning('Estado desconocido: Ollama no respondió correctamente.')
    st.caption(f"Consulta: {s['timestamp']} UTC · Ollama: {s.get('ollama_version') or 'no disponible'}")
    r=s.get('running_model') or {}; a,b,c=st.columns(3)
    a.metric('Tamaño reportado',f"{r['size']/2**30:.2f} GiB" if isinstance(r.get('size'),(int,float)) else '—')
    b.metric('VRAM reportada',f"{r['size_vram']/2**30:.2f} GiB" if isinstance(r.get('size_vram'),(int,float)) else '—')
    c.metric('Contexto',r.get('context_length') or '—')
    st.write('Instalado:',{True:'Sí',False:'No'}.get(s.get('installed'),'Desconocido')); st.write('Vencimiento:',r.get('expires_at') or '—'); st.caption('Tamaños de Ollama: no equivalen al consumo físico total del sistema.')
    if s.get('other_running'): st.write('Otros modelos:',s['other_running'])
    st.button('Actualizar estado de Ollama',key='qwen_refresh_status')

def render_experiment(folder):
    import pandas as pd
    import streamlit as st
    from plotly.express import bar
    from lab.styles import chart
    st.subheader('Telemetría de inferencia Qwen')
    rows=telemetry(folder)
    if not rows: st.info('No hay respuestas completas de Ollama para medir.')
    else:
        df=pd.DataFrame(rows)
        def total(col): return df[col].sum(min_count=1)
        def fmt(v): return f'{v:.2f} s' if pd.notna(v) else '—'
        a,b,c,d=st.columns(4); a.metric('Total Ollama',fmt(total('total_s'))); b.metric('Carga',fmt(total('load_s'))); c.metric('Generación',fmt(total('generation_s')))
        gen=total('generation_s'); tok=total('output_tokens'); d.metric('Tokens/s',f'{tok/gen:.2f}' if pd.notna(tok) and pd.notna(gen) and gen>0 else '—')
        st.write('Modelos que respondieron:',', '.join(sorted(set(df.response_model.dropna()))) or 'No registrado')
        if any(v is False for v in df.model_match): st.warning('Hay una discrepancia entre modelo solicitado y devuelto.')
        st.dataframe(df,use_container_width=True,hide_index=True)
        chart(bar(df,x='task',y=['load_s','input_s','generation_s'],title='Duración de las fases (s)',barmode='stack'))
        st.download_button('Descargar telemetría CSV',df.to_csv(index=False).encode('utf8'),file_name='qwen_telemetry.csv',key=str(folder)+'_telemetry_csv')
    for stage in ('before','after'):
        p=Path(folder)/f'qwen_state_{stage}.json'
        if p.exists():
            s=json.loads(p.read_text(encoding='utf8')); st.write(f"Estado {'inicial' if stage=='before' else 'final'}: "+{True:'Cargado',False:'No cargado'}.get(s.get('loaded'),'Desconocido')+f" · {s['timestamp']}")
            with st.expander('Detalle '+stage): st.json(s)
