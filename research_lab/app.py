"""TopoGraph Food Vision — local experimental laboratory."""
import sys,subprocess,os,hashlib
# Must precede imports that may transitively import Ultralytics.
os.environ['YOLO_AUTOINSTALL']='false'
from pathlib import Path
import streamlit as st
from PIL import Image
from lab.core import ROOT,BASE,CONFIG,concepts,new_run,dump,weights,read
from lab.history import list_runs
from lab.views import results
from lab.qwen_telemetry import render_status
from lab.styles import apply, brand, hero, note
from lab.research import overview, roadmap
from lab.module_pages import PAGES, render as render_module
from experiments.registry import identity, navigation_label
from experiments import scientific_store as store
from lab.store_pages import PAGES as STORE_PAGES, render as render_store
st.set_page_config(page_title='TopoGraph Food Vision · Experimental Lab',page_icon='🔬',layout='wide')
apply()
brand()
MODELS=['SAM 3','YOLOE','Mask2Former','Qwen-VL','SigLIP 2','Comparación']
FINDINGS={
'SAM 3':('Segmentación condicionada por texto','Las máscaras y las puntuaciones describen una propuesta; sin referencia independiente no son exactitud.'),
'YOLOE':('Sensibilidad a prompts y NMS','Evalúa diferentes umbrales y vocabularios; las puntuaciones no están calibradas.'),
'Mask2Former':('Geometría alimento/fondo','Se recuperan los campos agregados por ID sin asignar nombres. ID 0 se supone fondo; preprocesamiento y fondo requieren validación.'),
'Qwen-VL':('Descubrimiento semántico generativo','Qwen 4 puede omitir o inventar conceptos. La incertidumbre verbal no es una probabilidad calibrada.'),
'SigLIP 2':('Semántica vectorial','Compara familias de prompts; el catálogo es una hipótesis, no una lista comprobada de alimentos.'),
'Comparación':('Acuerdo entre expertos','El acuerdo no implica exactitud.')}
with st.sidebar:
    st.markdown('**RESEARCH LAB**')
    groups={'General':['Inicio','Banco de imágenes','Banco de evidencia','Catálogo experimental'],'Expertos neuronales':MODELS[:5],'Análisis topológico':list(PAGES)[:2],'Análisis relacional':list(PAGES)[2:4],'Correspondencia y fusión':list(PAGES)[4:7],'Modelo integral':list(PAGES)[7:],'Investigación':['Comparación','Estudios y ablaciones','Evaluación supervisada','Análisis estadístico','Linaje experimental'],'Administración':['Telemetría','Almacenamiento','Reportes y exportación','Qué sigue · M4']}
    section=st.selectbox('Área',list(groups),filter_mode=None)
    model=st.selectbox('Navegación',groups[section],format_func=lambda m:navigation_label(PAGES.get(m,m), 'Qwen 4' if m=='Qwen-VL' else m),key='nav_'+section,filter_mode=None)
    if model=='Inicio':
        st.caption('Resultados experimentales y visión general.')
    if model=='Qué sigue · M4':
        st.caption('Arquitectura propuesta · TDA · graphons · aprendizaje.')
    if model not in ('Inicio','Qué sigue · M4','Comparación') and model not in STORE_PAGES:
        mode=st.radio('Modo',['Historial','En vivo'],horizontal=True)
    st.divider(); st.subheader('Imagen compartida')
    upload=st.file_uploader('Cargar una fotografía',type=['jpg','jpeg','png','webp'],key='shared_image')
    source=None
    if upload is not None:
        try:
            source,_=store.register_image(ROOT/'outputs',upload.getvalue(),upload.name)
        except Exception as e: st.error(f'Imagen inválida: {e}'); st.stop()
    registered=list(store.images(ROOT/'outputs'))
    if registered:
        chosen=st.selectbox('Imagen del banco (opcional)',[None]+registered,format_func=lambda r: 'Usar carga actual' if r is None else r['image_id'][:24]+' · '+str(r['width'])+'×'+str(r['height']),key='bank_image')
        if chosen is not None:source=ROOT/'outputs'/chosen['canonical']
    if source is not None: st.image(str(source),caption=source.name,use_container_width=True)
    else: st.caption('Carga una imagen para ejecutar una prueba nueva.')
    st.caption('La imagen se conserva al cambiar de modelo. Historial muestra la imagen de cada ejecución, no la entrada actual.')
    st.divider(); st.caption('Entorno compartido: ../.venv · pesos locales · ejecución CPU (Ollama gestiona su dispositivo)')
    if st.button('Revisar disponibilidad local'):
        for f in ['sam3.pt','yoloe-11s-seg.pt','mobileclip_blt.ts','yoloe-11s-seg-pf.pt']:
            try: st.success(str(weights(f)))
            except FileNotFoundError: st.warning(f+' no encontrado')
        for p in [CONFIG.model_path('mask2former')/'model.safetensors',CONFIG.model_path('siglip2')/'config.json']:
            st.write(('✓ ' if p.exists() else '✗ ')+str(p))
        try:
            import requests
            r=requests.get(CONFIG.ollama_base_url+'/api/tags',timeout=3); r.raise_for_status(); st.write([x['name'] for x in r.json().get('models',[])])
        except Exception: st.warning('Ollama no responde. Inicie start_ollama.ps1.')
if model in STORE_PAGES:
    render_store(model); st.stop()
if model=='Inicio':
    overview(); st.stop()
if model=='Qué sigue · M4':
    roadmap(); st.stop()
if model in PAGES:
    render_module(model,mode,source); st.stop()
if model=='Comparación':
    from lab.compare import render
    hero('EXPERIMENTAL LAB / Comparación','Comparación de expertos','Acuerdo geométrico sobre resultados nuevos'); render(); st.stop()
hero('EXPERIMENTAL LAB / '+model,model,FINDINGS[model][0])
if model=='Qwen-VL':
    render_status()
if mode=='Historial':
    runs=list_runs(model)
    if not runs: st.info('No hay ejecuciones. Cambie a En vivo para crear una.'); st.stop()
    selected=st.selectbox('Experimento',range(len(runs)),format_func=lambda i:runs[i][0],key='history_'+model)
    title,folder,origin=runs[selected]; st.caption(origin)
    tab1,tab2=st.tabs(['Resultados','Interpretación y limitaciones'])
    with tab1: results(folder,model)
    with tab2: note('Interpretación',FINDINGS[model][1]); st.caption('Resultados de ejecuciones locales; La fusión M4 se puede ejecutar desde su módulo o Annotation Studio.')
else:
    st.write('Configure y ejecute una prueba real. Los expertos se ejecutan en un proceso independiente; Qwen 4 permanece en Ollama hasta 30 minutos. Libere Qwen manualmente antes de otros expertos si falta memoria.')
    task='single'; opts={'concepts':[],'confidence':.25,'size':640,'agnostic':True,'iou':.7,'prompt_free':False}; default='rice, red beans, steak, fried plantain, egg'
    if model=='YOLOE':
        kind=st.radio('Experimento',['Detección y segmentación','Sensibilidad semántica (umbrales, NMS, prompts)'],horizontal=True); task='sensitivity' if kind.startswith('Sensibilidad') else 'single'
        if task=='single': opts['prompt_free']=st.checkbox('Modo sin prompts · vocabulario incorporado (checkpoint PF)',False)
        if opts['prompt_free']: st.info('Requiere yoloe-11s-seg-pf.pt. Si falta, consulte docs/MODELS.md.')
    if model=='Mask2Former':
        st.warning('Geometría agregada original: ID 0 se supone fondo. No se interpretan nombres de alimentos ni se usan tablas de calibración.')
        opts['size']=st.selectbox('Resolución',[384,512])
    if model in ('Qwen-VL','SigLIP 2'):
        direction=st.radio('Dirección experimental',['Solo semántica global','Semántica → Geometría','Segmentación condicionada → Reclasificación'],horizontal=True); task={'Solo semántica global':'single','Semántica → Geometría':'semantics_to_geometry','Segmentación condicionada → Reclasificación':'geometry_to_semantics'}[direction]
        if task!='single':
            opts['segmenter']=st.selectbox('Segmentador',['SAM 3','YOLOE']); st.caption('En geometría→semántica, las etiquetas del segmentador se conservan como referencias, no como entradas a Qwen.')
        if model=='Qwen-VL':
            opts['qwen_model']=CONFIG.ollama_model
            st.caption('Modelo en vivo: Qwen 4 35B-A3B | thinking desactivado | contexto 4096. Los resultados nuevos registran el modelo solicitado y el modelo efectivo.')
            if task=='geometry_to_semantics': opts['region_modes']=st.multiselect('Vistas regionales',['crop','isolated','contextual'],default=['crop'])
            else:
                opts['qwen_tasks']=st.multiselect('Consultas independientes',['004A','004B','004C','004D'],default=['004A'],format_func=lambda v:{'004A':'004-A Reconocimiento','004B':'004-B Descripción','004C':'004-C Localización','004D':'004-D Prompts'}[v]);
                if task=='semantics_to_geometry' and '004A' not in opts['qwen_tasks']: st.warning('Se necesita 004-A para transferir conceptos.')
            st.caption('Ollama debe estar activo. Qwen 4 requiere mucha memoria; las consultas seleccionadas son independientes. Evite ejecutar CareerAgent al mismo tiempo.')
        else:
            automatic=st.checkbox('Catálogo automático (sin escribir candidatos)',True)
            if automatic: opts['catalog']=st.selectbox('Catálogo',['diagnostic','vocabulary','expanded'],format_func=lambda x:{'diagnostic':'Diagnóstico 005 · 21 categorías','vocabulary':'Vocabulario alimentario independiente','expanded':'TopoGraph ampliado (provisional)'}[x])
            else:
                opts['catalog']='custom'; opts['families']=st.text_area('Familias (una por línea: clase: prompt 1, prompt 2)', 'rice: rice, cooked white rice, steamed white rice\nbeans: beans, cooked red beans\nfried plantain: fried plantain, fried ripe plantain\negg: egg, fried egg',height=125)
            if task=='semantics_to_geometry': opts['top_k']=st.slider('Número de conceptos candidatos Top-K',1,20,4); st.caption('Top-K fijo es una hipótesis de presencia, no un estimador calibrado del número de alimentos.')
    needs_prompts=(model=='SAM 3' or (model=='YOLOE' and not opts['prompt_free']) or (task=='geometry_to_semantics' ))
    if needs_prompts: opts['concepts']=concepts(st.text_area('Conceptos del segmentador (en inglés, separados por coma)',default))
    if task=='sensitivity': opts['variants']=concepts(st.text_area('Variantes individuales','rice, white rice, cooked rice, cooked white rice, fried plantain'))
    if model in ('SAM 3','YOLOE') or task in ('semantics_to_geometry','geometry_to_semantics'):
        segmenter=opts.get('segmenter',model)
        cols=st.columns(3 if segmenter=='YOLOE' else 2)
        opts['confidence']=cols[0].slider('Confianza mínima',.01,.95,.25,.01)
        opts['size']=cols[1].selectbox('Resolución',[644,896,1008] if segmenter=='SAM 3' else [640,512,768])
        if segmenter=='YOLOE':
            opts['agnostic']=cols[2].checkbox('NMS agnóstico (YOLOE)',True)
            opts['iou']=cols[2].slider('IoU NMS (YOLOE)',.1,.95,.7,.05)
    st.caption('No se entrenan ni modifican pesos. La instalación automática de paquetes de Ultralytics está desactivada; si falta una dependencia, ejecute setup.ps1.')
    if st.button('Ejecutar experimento',type='primary',use_container_width=True):
        if source is None: st.error('Carga una imagen antes de ejecutar.')
        elif needs_prompts and not opts['concepts']: st.error('Ingrese conceptos para el segmentador.')
        elif model=='Qwen-VL' and task=='semantics_to_geometry' and '004A' not in opts['qwen_tasks']: st.error('Seleccione 004-A.')
        elif model=='Qwen-VL' and (not opts.get('region_modes', ['crop']) or not opts.get('qwen_tasks',['004A'])): st.error('Seleccione al menos una consulta o vista.')
        else:
            folder=new_run(model.replace(' ','_')); st.session_state['last_'+model]=str(folder); job=folder/'job.json'; dump(job,{**identity(model),'model':model,'task':task,'image':str(source) if source else None,'output':str(folder),'options':opts}); log=folder/'execution.log'; status=st.empty(); status.info('Ejecutando inferencia real…'); terminal=st.empty()
            with log.open('w',encoding='utf8') as f:
                proc=subprocess.Popen([sys.executable,'-u','-m','lab.worker',str(job)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace'); lines=[]
                for line in proc.stdout:
                    f.write(line); f.flush(); lines.append(line.rstrip()); terminal.code('\n'.join(lines[-16:]))
                rc=proc.wait()
            if rc==0: status.success('Ejecución terminada. Consulte las predicciones y sus limitaciones.')
            else: status.error('Ejecución incompleta. Consulte execution.log y error.txt.')
    previous=st.session_state.get('last_'+model)
    if previous and Path(previous).is_dir():
        folder=Path(previous); st.caption('Última ejecución de este modelo: '+folder.name); results(folder,model)
    with st.expander('Hallazgos y limitaciones'): st.write(FINDINGS[model][1])
