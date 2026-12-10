"""Streamlit module pages: common live/history workflow and real artifact visualizations."""
import subprocess,sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from lab.core import ROOT,read,dump,new_run,concepts,COLORS
from lab.history import list_runs,table
from lab.styles import hero,chart,note
from lab.views import dfshow,heat,display_json,gallery
from experiments.module_worker import MODULES,EXPERTS,GEOMETRY,SEMANTIC,VARIANTS
from experiments.registry import identity, navigation_label

PAGES={
 'TDA geométrica':'tda_geometry','TDA semántica':'tda_semantic',
 'Graphons geométricos':'graphon_geometry','Graphons semánticos':'graphon_semantic',
 'Correspondencia de regiones':'correspondence','Fusión geométrica':'fusion_geometry',
 'Fusión semántica':'fusion_semantic','M4 · Fusión integral':'m4'}
DESCRIPTIONS={
 'tda_geometry':'Homología persistente H0/H1 de las máscaras y del campo alimento/fondo.',
 'tda_semantic':'Conectividad Vietoris–Rips entre regiones y familias de prompts en el espacio original.',
 'graphon_geometry':'Núcleos finitos sobre coordenadas y RGB; firmas de grado y triángulos.',
 'graphon_semantic':'Núcleo sobre embeddings y distancias entre filas para evaluar vecindarios.',
 'correspondence':'Afinidad espacial, topológica y relacional; agrupación entre expertos.',
 'fusion_geometry':'Ablación sobre máscaras fijas de los expertos: convencional, TDA, graphons y ambos.',
 'fusion_semantic':'Ablación con geometría, embeddings y votos fijos; sólo cambian las ponderaciones.',
 'm4':'Inferencia integral con los cinco expertos y refinamiento geométrico y semántico.'}


def runs(bucket,required=()):
    answer=[]
    for _,p,_ in list_runs(bucket):
        try:
            if read(p/'metadata.json').get('complete') and (p/'original.png').is_file() and all((p/f).is_file() for f in required):answer.append(p)
        except (OSError,ValueError):continue
    return answer


def pick(label,choices,key):
    if not choices:st.info('No hay ejecuciones compatibles para '+label+'. Ejecuta primero el módulo correspondiente.');return None
    return st.selectbox(label,choices,format_func=lambda p:f'{p.parent.name} · {p.name}',key=key)


def frame(path):
    if not path.exists():return pd.DataFrame()
    return table(path)


def table_chart(path,key,x=None,ys=()):
    df=frame(path)
    if not len(df):st.caption('Sin filas en '+path.name);return
    if x in df:
        metrics=[v for v in ys if v in df]
        if metrics:
            y=st.selectbox('Métrica',metrics,key=key+'_metric');chart(px.bar(df,x=x,y=y,color=x if x=='variant' else None,title=y),key=key+'_bar')
    dfshow(df)
    st.download_button('CSV · '+path.name,path.read_bytes(),file_name=path.name,key=key+'_csv')


def persistence_plots(d,key):
    d=np.asarray(d,float).reshape(-1,2);f=d[np.isfinite(d).all(1)];essential=d[~np.isfinite(d[:,1])];st.caption(f'{len(f)} intervalos finitos · {len(essential)} esenciales (no se representan como muertes finitas).')
    if not len(d):st.info('Diagrama vacío');return
    lo=float(d[:,0].min());hi=float(max(d[:,0].max(),f[:,1].max() if len(f) else lo));hi=max(hi,lo+1e-6);cap=hi+.08*(hi-lo)
    fig=go.Figure();fig.add_scatter(x=[lo,cap],y=[lo,cap],mode='lines',name='Diagonal',line=dict(dash='dot',color='#64748b'))
    if len(f):fig.add_scatter(x=f[:,0],y=f[:,1],mode='markers',name='Finito',marker=dict(color='#00FFCC',size=8))
    if len(essential):fig.add_scatter(x=essential[:,0],y=[cap]*len(essential),mode='markers',name='Esencial (∞)',marker=dict(symbol='triangle-up',color='#F5B95B'))
    fig.update_layout(title='Diagrama de persistencia',xaxis_title='Nacimiento',yaxis_title='Muerte');chart(fig,key=key+'_diagram')
    bars=sorted(d.tolist(),key=lambda a:(-(a[1]-a[0]),a[0]))[:100];fig=go.Figure()
    for i,(b,e) in enumerate(bars):fig.add_scatter(x=[b,e if np.isfinite(e) else cap],y=[i,i],mode='lines',line=dict(color='#00FFCC' if np.isfinite(e) else '#F5B95B',dash='solid' if np.isfinite(e) else 'dash'),showlegend=False,hovertext='∞' if not np.isfinite(e) else f'{e-b:.5f}')
    fig.update_layout(title='Barcode · hasta 100 intervalos de mayor duración',xaxis_title='Filtración',yaxis_title='Intervalo');chart(fig,key=key+'_barcode')
    t=np.linspace(lo,cap,120);b=np.sum((d[:,0,None]<=t)&(t<d[:,1,None]),axis=0);chart(px.line(x=t,y=b,labels={'x':'Filtración','y':'Betti'},title='Curva de Betti'),key=key+'_betti')


def arrays_view(path,key):
    if not path.exists():return
    with np.load(path,allow_pickle=False) as z:
        keys=[k for k in z.files if not k.endswith('_descriptor')]
        if not keys:st.info('No hay arrays');return
        chosen=st.selectbox('Tensor / diagrama',keys,key=key+'_array');a=z[chosen];st.caption(f'{chosen} · shape {a.shape}');
        if chosen.endswith(('_H0','_H1')):persistence_plots(a,key)
        elif a.ndim==2 and a.size:
            chart(px.imshow(a,aspect='auto',color_continuous_scale=['#111827','#194b78','#138b91','#00ffcc'],title=chosen),key=key+'_heat')
            if not chosen.endswith(('row_distances',)) and a.shape[0]==a.shape[1]:chart(px.histogram(x=a.mean(1),labels={'x':'Grado medio de fila'},title='Distribución de grados del núcleo'),key=key+'_degree')
        else:st.write(a.tolist())


def mask_preview(out,key):
    p=out/'analysis_masks.npz'
    if not p.exists():return
    with np.load(p,allow_pickle=False) as z:
        k=st.selectbox('Región',z.files,key=key+'_mask') if z.files else None;m=z[k].astype(bool) if k else None
    if m is not None:
        im=np.asarray(Image.open(out/'original.png').convert('RGB'));ov=im.copy();ov[m]=(.55*im[m]+.45*np.array(COLORS[0])).astype('uint8');a,b=st.columns(2);a.image(ov,caption=k,use_container_width=True);b.image(m.astype('uint8')*255,caption='Máscara binaria',use_container_width=True)
    else:st.info('No hay regiones aceptadas por el área mínima.')
    if (out/'foreground.npy').exists():
        f=np.load(out/'foreground.npy',allow_pickle=False);t=st.slider('Umbral de soporte alimento/fondo',0.,1.,.5,.01,key=key+'_fg');a,b=st.columns(2);a.image(f,caption='Campo continuo (ID 0 provisional)',clamp=True,use_container_width=True);b.image((f>=t).astype('uint8')*255,caption=f'Supernivel · cobertura {100*(f>=t).mean():.2f}%',use_container_width=True)


def score_view(out,key):
    if (out/'geometry_scores.csv').exists():
        d=frame(out/'geometry_scores.csv');
        if len(d):
            reg=st.selectbox('Región geométrica',d.region.unique(),key=key+'_g');df=d[d.region==reg];metrics=['agreement','tda_similarity','graphon_similarity','foreground_support','score'];chart(px.bar(df,x='candidate',y=metrics,barmode='group',title='Evidencias y puntuación de los candidatos'),key=key+'_gbar');dfshow(df)
        table_chart(out/'correspondence.csv',key+'_edges','left',('iou','containment','affinity','dB_H0','dB_H1','tda_similarity','graphon_similarity'))
        table_chart(out/'H0_events.csv',key+'_h0')
        if (out/'groups.json').exists():display_json(read(out/'groups.json'))
    if (out/'semantic_scores.csv').exists():
        d=frame(out/'semantic_scores.csv')
        if len(d):
            reg=st.selectbox('Región semántica',d.region.unique(),key=key+'_s');df=d[d.region==reg].sort_values('score',ascending=False);cols=[c for c in ['score','baseline_score','cosine_relative','tda_relative','graphon_relative','qwen_vote','segmenter_vote'] if c in df];chart(px.bar(df.head(12),x='category',y=cols,barmode='group',title='Descomposición de puntuaciones · primeros 12 candidatos'),key=key+'_sbar');dfshow(df)
    if (out/'prediction.json').exists():display_json(read(out/'prediction.json'))


def render_result(out,kind):
    key=str(out); meta=read(out/'metadata.json'); st.caption(out.name+' · '+('Completa' if meta.get('complete') else 'Incompleta'))
    if not meta.get('complete'):
        st.warning('Ejecución incompleta: sólo se muestran archivos disponibles.')
        if (out/'error.txt').exists():st.code((out/'error.txt').read_text(encoding='utf8'))
    if (out/'original.png').exists():st.image(str(out/'original.png'),caption='Imagen de la ejecución',width=300)
    tabs=st.tabs(['Resumen y resultados','Visualización matemática','Trazabilidad y archivos'])
    with tabs[0]:
        if (out/'summary.json').exists():display_json(read(out/'summary.json'))
        if kind in GEOMETRY:mask_preview(out,key);table_chart(out/'region_metrics.csv',key+'_regions','region',('area_pixels','coverage_pct','H0_finite','H1_finite','H0_total','H1_total','kernel_mean','degree_std','triangle_density'));table_chart(out/'pair_metrics.csv',key+'_pairs','left',('iou','dB_H0','dB_H1','descriptor_distance'))
        elif kind in SEMANTIC:
            df=frame(out/'semantic_metrics.csv')
            if len(df):
                folder=out/('semantic_input' if (out/'semantic_input').exists() else 'siglip_global')
                v=st.selectbox('Vista',df.view.unique(),key=key+'_view');d=df[df.view==v];metrics=[c for c in ('mean_cosine','first','majority','full','H1_discrepancy','graphon_row_distance','mean_kernel') if c in d];y=st.selectbox('Métrica',metrics,key=key+'_semmetric');lower=y in ('first','majority','full','H1_discrepancy','graphon_row_distance');d=d.sort_values(y,ascending=lower);chart(px.bar(d.head(20),x='category',y=y,title='Primeros 20 candidatos · '+y),key=key+'_sem');dfshow(d)
                if (folder/'views.json').exists():
                    view=next((x for x in read(folder/'views.json') if x['index']==v),None)
                    if view and view.get('file') and (folder/'views'/view['file']).exists():st.image(str(folder/'views'/view['file']),caption=f'{view["region"]} · {view["mode"]}',width=240)
                if (folder/'prompts.json').exists():
                    with st.expander('Familias de prompts (orden de family0, family1, …)'):
                        pp=read(folder/'prompts.json');families=sorted({x['class'] for x in pp});dfshow(pd.DataFrame([{'family':i,'category':c,'prompts':' · '.join(x['text'] for x in pp if x['class']==c)} for i,c in enumerate(families)]))
                st.download_button('Exportar métricas completas',(out/'semantic_metrics.csv').read_bytes(),file_name='semantic_metrics.csv',key=key+'_export')
        elif kind in ('fusion_geometry','fusion_semantic'):
            table_chart(out/'ablation.csv',key+'_ablation','variant',('regions','coverage_pct','overlapping_pixels','union_iou_vs_baseline','changed_labels_vs_baseline','mean_margin','wall_s'))
            if (out/'subset_ablation.csv').exists():
                st.subheader('Ablaciones por subconjuntos');df=frame(out/'subset_ablation.csv');dfshow(df);path=st.selectbox('Detalle de configuración',df.path.tolist(),key=key+'_subsetdetail');sub=out/path;st.image(str(sub/'prediction.png'),use_container_width=True);score_view(sub,key+'_subset_scores')
            choices=[v for v in VARIANTS if (out/v/'prediction.png').exists()]
            if choices:
                st.caption('Baseline: acuerdo y soporte alimento/fondo en geometría; coseno y votos en semántica. Los tiempos geométricos incluyen cálculo de descriptores aun con peso cero.')
                cols=st.columns(2)
                for i,v in enumerate(choices):cols[i%2].image(str(out/v/'prediction.png'),caption=v,use_container_width=True)
                v=st.selectbox('Detalle de la variante',choices,key=key+'_variant');score_view(out/v,key+'_'+v)
        else:
            if (out/'prediction.png').exists():st.image(str(out/'prediction.png'),caption='Predicción M4',use_container_width=True)
            elif (out/'regions.npz').exists():
                with np.load(out/'regions.npz',allow_pickle=False) as z:
                    im=np.asarray(Image.open(out/'original.png').convert('RGB')).copy();
                    for i,m in enumerate(z['masks']):im[m]=(.55*im[m]+.45*np.array(COLORS[i%len(COLORS)])).astype('uint8')
                    st.image(im,caption='Grupos geométricos seleccionados',use_container_width=True)
            score_view(out,key)
            if kind=='m4':
                for f in ('concepts.json','qwen_global.json','siglip_global.json','qwen_regions.json','nodes.json'):
                    if (out/f).exists():
                        with st.expander(f):display_json(read(out/f))
    with tabs[1]:
        target=out
        if kind=='fusion_geometry':
            choices=[v for v in VARIANTS if (out/v/'geometry_persistence.npz').exists()]
            if choices:target=out/st.selectbox('Variante matemática',choices,key=key+'_mathvariant')
        files=[p for p in (target/'analysis_arrays.npz',target/'geometry_persistence.npz',target/'geometry_graphons.npz',target/'semantic_graphons.npz') if p.exists()]
        if files:
            p=st.selectbox('Colección',files,format_func=lambda p:p.name,key=key+'_collection');arrays_view(p,key+'_math')
        else:st.info('No hay tensores matemáticos disponibles todavía.')
    with tabs[2]:
        from lab.evidence_view import render_evidence
        render_evidence(out,key+'_evidence')
        display_json(meta)
        if (out/'execution.log').exists():
            with st.expander('Registro de ejecución'):st.code((out/'execution.log').read_text(encoding='utf8',errors='replace')[-16000:])
        files=sorted(p for p in out.rglob('*') if p.is_file());dfshow(pd.DataFrame([{'archivo':str(p.relative_to(out)),'MiB':round(p.stat().st_size/2**20,4)} for p in files]));st.caption(str(out))
        with st.expander('Galería de evidencia'):gallery(out,key+'_gallery')
    note('Interpretación','Acuerdo, similitud, margen y cobertura son diagnósticos, no exactitud frente a una referencia humana. El fondo ID 0 es provisional; los graphons son aproximaciones finitas y M4 aún no está entrenado.')


def render(page,mode,source):
    kind=PAGES[page]; bucket=MODULES[kind]; hero('EXPERIMENTAL LAB / '+page,navigation_label(kind,page),DESCRIPTIONS[kind]);key='module_'+kind
    if mode=='Historial':
        allruns=list_runs(bucket)
        if not allruns:st.info('Sin ejecuciones. Utiliza En vivo para generar la primera.');return
        p=st.selectbox('Ejecución',[r[1] for r in allruns],format_func=lambda p:p.name,key=key+'_history');render_result(p,kind);return
    st.caption('Ejecuta el módulo sobre una entrada nueva o reutiliza evidencia guardada. Las ejecuciones anteriores no se modifican.')
    opt={};job={**identity(kind),'module':kind,'options':opt,'sources':{}};ready=True;types={'Nueva imagen':'fresh'}
    if kind in GEOMETRY or kind in SEMANTIC or kind=='fusion_semantic':types['Ejecución guardada']='saved'
    if kind in ('correspondence','fusion_geometry','fusion_semantic','m4'):types['Segmentadores guardados']='experts'
    if kind in ('fusion_semantic','m4'):types['Fusión geométrica guardada']='geometry_run'
    entry=st.radio('Fuente de evidencia',list(types),horizontal=True,key=key+'_source');mode=types[entry];job['mode']=mode
    if mode=='fresh':job['image']=str(source) if source else None;ready=source is not None
    if kind in GEOMETRY:
        ex=st.selectbox('Experto geométrico',list(EXPERTS),format_func=lambda k:EXPERTS[k].replace('_',' '),key=key+'_expert');job['expert']=ex
        if mode=='saved':p=pick('Inferencia del experto',runs(EXPERTS[ex],('normalized_scores.npz','semantic_map.npy') if ex=='mask2former' else ('masks.npz',)),key+'_saved');ready=p is not None;job['sources']['run']=str(p) if p else None
        elif ex!='mask2former':job['concepts']=concepts(st.text_area('Conceptos en inglés','rice, red beans, fried plantain, egg',key=key+'_concepts'));ready=ready and bool(job['concepts'])
    elif kind in SEMANTIC and mode=='saved':
        p=pick('Embeddings SigLIP',runs('SigLIP 2',('embeddings.npz','prompts.json','views.json'))+runs('M4_live',('siglip_regions/embeddings.npz',))+runs('Fusion_semantica',('siglip_regions/embeddings.npz',)),key+'_saved');ready=p is not None;job['sources']['run']=str(p) if p else None
    elif kind=='fusion_semantic' and mode=='saved':
        req=('regions.npz','groups.json','qwen_regions.json','siglip_regions/embeddings.npz');p=pick('Evidencia regional M4',runs('M4_live',req)+runs('Fusion_semantica',req),key+'_saved');ready=p is not None;job['sources']['run']=str(p) if p else None
    if kind in ('correspondence','fusion_geometry','fusion_semantic','m4') and mode in ('fresh','experts'):
        chosen=st.multiselect('Expertos geométricos',list(EXPERTS),default=list(EXPERTS),key=key+'_subset');job['geometry_experts']=chosen;ready=ready and bool(chosen)
    if kind=='fusion_geometry':job['all_subsets']=st.checkbox('Evaluar todos los subconjuntos y las 4 variantes (hasta 28)',False,key=key+'_allgeo')
    if kind=='fusion_semantic':job['all_semantic_subsets']=st.checkbox('Ablación de votos y embeddings sobre evidencia fija (39 configuraciones)',False,key=key+'_allsem')
    if mode=='experts':
        for ex in job.get('geometry_experts',list(EXPERTS)):
            b=EXPERTS[ex]
            p=pick(b.replace('_',' '),runs(b,('normalized_scores.npz','semantic_map.npy') if ex=='mask2former' else ('masks.npz',)),key+'_'+ex);ready=ready and p is not None;job['sources'][ex]=str(p) if p else None
        st.caption('Las ejecuciones seleccionadas deben tener los mismos píxeles RGB; se valida antes de fusionar.')
    elif mode=='geometry_run':
        p=pick('Fusión geométrica',runs('Fusion_geometrica',('tda_graphons/regions.npz',)),key+'_georun');ready=p is not None;job['sources']['geometry']=str(p) if p else None;job['variant']=st.selectbox('Variante de geometría fija',VARIANTS,index=3,key=key+'_geovar')
        if p and (p/'subset_ablation.csv').exists():
            keys=frame(p/'subset_ablation.csv').experts.unique().tolist();choice=st.selectbox('Subconjunto geométrico',['Principal']+keys,key=key+'_geomsubset');job['geometry_subset']=None if choice=='Principal' else choice
    elif mode=='fresh' and kind not in GEOMETRY|SEMANTIC:
        if st.checkbox('Usar conceptos manuales (omitir descubrimiento global)',False,key=key+'_manual'):job['concepts']=concepts(st.text_area('Conceptos','rice, red beans, fried plantain, egg',key=key+'_concepts'));ready=ready and bool(job['concepts'])
        else:st.caption('Se ejecutará Qwen global + SigLIP global antes de los segmentadores.')
    if kind in GEOMETRY or (kind not in SEMANTIC and mode not in ('saved','geometry_run')):
        c,d=st.columns(2);opt['min_area']=c.number_input('Área mínima (px)',1,100000,20,key=key+'_minarea')
        if kind!='graphon_geometry':opt['resolution']=d.select_slider('Resolución PH',options=[24,32,40,48,64],value=40,key=key+'_resolution')
    if kind not in GEOMETRY|SEMANTIC:
        a,b,c=st.columns(3);opt['tda']=a.slider('Peso TDA',0.,1.,.2,.05,key=key+'_tda');opt['graphon']=b.slider('Peso graphons',0.,1.,.15,.05,key=key+'_graphon');ready=ready and opt['tda']+opt['graphon']<=1
        if mode not in ('saved','geometry_run'):opt['threshold']=c.slider('Umbral de correspondencia',.05,.95,.30,.05,key=key+'_threshold')
        else:c.caption('Geometría fija; sólo se repondera la semántica.')
        if opt['tda']+opt['graphon']>1:st.warning('La suma de pesos no puede superar 1.')
    if mode=='fresh' and kind not in SEMANTIC:
        a,b=st.columns(2)
        if kind not in GEOMETRY or job.get('expert')=='sam3':opt['sam_conf']=a.slider('Confianza SAM 3',.01,.95,.25,.01,key=key+'_sam')
        if kind not in GEOMETRY or job.get('expert')=='yoloe':opt['yolo_conf']=b.slider('Confianza YOLOE',.01,.95,.05,.01,key=key+'_yolo')
    if kind in SEMANTIC and mode=='fresh':st.caption('La prueba nueva usa la vista global de SigLIP. Para análisis regional reutiliza una ejecución con vistas regionales.')
    if kind in ('fusion_semantic','m4') and mode!='saved':st.caption('La etapa regional requiere Ollama/Qwen y SigLIP. Se ejecutarán en procesos separados.')
    if st.button('Ejecutar módulo',type='primary',disabled=not ready,key=key+'_run'):
        out=new_run(bucket);job['output']=str(out);dump(out/'job.json',job);st.session_state[key+'_last']=str(out);status=st.empty();status.info('Ejecutando módulo real…');terminal=st.empty()
        with (out/'execution.log').open('w',encoding='utf8') as f:
            p=subprocess.Popen([sys.executable,'-u','-m','experiments.module_worker','--job',str(out/'job.json')],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace');lines=[]
            for line in p.stdout:f.write(line);f.flush();lines.append(line.rstrip());terminal.code('\n'.join(lines[-16:]))
            rc=p.wait()
        if rc:status.error('Ejecución incompleta. Consulte trazabilidad y registro.')
        else:status.success('Módulo ejecutado. Disponible también en Historial.')
    if st.session_state.get(key+'_last'):
        out=Path(st.session_state[key+'_last']);
        if (out/'metadata.json').exists():render_result(out,kind)
