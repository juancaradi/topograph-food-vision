import io,json,os,subprocess,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from PIL import Image
from lab.core import read,ROOT
from lab.styles import chart
from lab.history import images,table,compare_agreement

def dfshow(df):
    if len(df): st.dataframe(df,use_container_width=True,hide_index=True)
    else: st.info('Sin filas en esta salida.')
def plot(df,x,ys,title):
    if len(df) and x in df and ys:
        chart(px.bar(df,x=x,y=ys,barmode='group',title=title))
def heat(a,title,x=None,y=None):
    chart(px.imshow(a,x=x,y=y,aspect='auto',color_continuous_scale=['#111827','#194b78','#138b91','#00ffcc'],title=title))
def display_json(obj):
    if isinstance(obj,list) and all(isinstance(r,dict) for r in obj):
        dfshow(pd.DataFrame([{k:(' · '.join(map(str,v)) if isinstance(v,list) else json.dumps(v,ensure_ascii=False) if isinstance(v,dict) else v) for k,v in r.items()} for r in obj])); return
    if isinstance(obj,dict):
        for k,v in obj.items():
            if isinstance(v,(dict,list)):
                st.markdown(f'**{k}**'); display_json(v)
            else: st.write(f'**{k}:** {v}')
    elif isinstance(obj,list): st.write(' · '.join(map(str,obj)))
    else: st.write(obj)

def render_preview(path, caption, max_edge=1400, native=False):
    from lab.image_preview import preview_png, preview_html
    try:
        data=preview_png(path,max_edge)
    except (OSError,ValueError,Image.DecompressionBombError) as exc:
        st.error(f'No se puede abrir {path.name}: {exc}')
        return False
    if native:
        st.image(data,caption=caption,width='stretch')
    else:
        st.markdown(preview_html(data,caption),unsafe_allow_html=True)
        st.caption(caption)
    return True


def gallery(folder,key,food_only=False):
    files=images(folder)
    if food_only:
        from lab.instance_preview import segmentation_images
        files=segmentation_images(folder,files)
    if not files:
        st.info('No hay imágenes para esta ejecución. Los diagnósticos pueden contener solo matrices y tablas.')
        return
    key=f'{key}_gallery_v3' if food_only else f'{key}_gallery_v2'
    folders=sorted({p.parent.relative_to(folder).as_posix() for p in files})
    group=st.selectbox('Carpeta de imágenes',['Todas']+folders,key=key+'_group',format_func=lambda v:'Resultados principales' if v=='.' else v)
    files=[p for p in files if group=='Todas' or p.parent.relative_to(folder).as_posix()==group]
    labels=[p.relative_to(folder).as_posix() for p in files]
    ident=f'{key}_{group}'
    # Store only the selected label. Clamp stale state before widget creation.
    if st.session_state.get(ident) not in labels:
        st.session_state[ident]=next((x for x in labels if x=='segmentation_labels.png'),labels[0])
    def move(delta):
        current=st.session_state.get(ident,labels[0])
        idx=labels.index(current) if current in labels else 0
        st.session_state[ident]=labels[(idx+delta)%len(labels)]
    a,b=st.columns(2)
    a.button('‹ Anterior',key=ident+'_prev',on_click=move,args=(-1,))
    b.button('Siguiente ›',key=ident+'_next',on_click=move,args=(1,))
    chosen=st.selectbox('Imagen',labels,key=ident)
    idx=labels.index(chosen)
    native=st.checkbox('Usar visor nativo de Streamlit',False,key=ident+'_native',help='Alternativa al visor integrado si el navegador no muestra la imagen.')
    render_preview(files[idx],f'{idx+1}/{len(files)} · {chosen}',native=native)
    if st.checkbox('Comparar dos imágenes',False,key=ident+'_show_compare') and len(files)>1:
        other=st.selectbox('Segunda imagen',labels,index=(idx+1)%len(labels),key=ident+'_compare')
        c1,c2=st.columns(2)
        with c1: render_preview(files[idx],chosen,max_edge=900,native=native)
        with c2: render_preview(files[labels.index(other)],other,max_edge=900,native=native)
    if st.checkbox('Mostrar miniaturas',False,key=ident+'_show_thumbs'):
        page_size=8
        pages=(len(files)+page_size-1)//page_size
        page=st.selectbox('Página de miniaturas',range(pages),format_func=lambda n:f'{n+1}/{pages}',key=ident+'_page')
        start=page*page_size
        for row in range(start,min(start+page_size,len(files)),4):
            cols=st.columns(4)
            for j,p in enumerate(files[row:min(row+4,start+page_size)]):
                with cols[j]:
                    render_preview(p,p.name,max_edge=280,native=native)
                    def pick(i=row+j): st.session_state[ident]=labels[i]
                    st.button('Ver',key=f'{ident}_thumb{row+j}',on_click=pick)

def instance_gallery(folder,key):
    from lab.instance_preview import load_instances,instance_image
    from lab.image_preview import preview_image_png,preview_html
    try:
        data=load_instances(folder)
    except (OSError,ValueError,KeyError,zipfile.BadZipFile) as exc:
        st.error(f'No se pueden recuperar las instancias: {exc}')
        return
    rgb,masks,ids,scores,boxes,classes=data
    if not len(masks):
        st.info('No se detectaron instancias individuales.'); return
    counts=np.bincount(ids,minlength=len(classes))
    choices=[int(i) for i in np.flatnonzero(counts)]
    c=st.selectbox('Alimento',choices,format_func=lambda i:f'{classes[i]} · {counts[i]} instancias',key=key+'_class')
    indices=np.flatnonzero(ids==c).tolist()
    ident=f'{key}_instance_{c}'
    if st.session_state.get(ident) not in indices: st.session_state[ident]=indices[0]
    def move(delta):
        pos=indices.index(st.session_state[ident]); st.session_state[ident]=indices[(pos+delta)%len(indices)]
    a,b=st.columns(2)
    a.button('‹ Instancia anterior',key=ident+'_prev',on_click=move,args=(-1,))
    b.button('Instancia siguiente ›',key=ident+'_next',on_click=move,args=(1,))
    i=st.selectbox('Instancia',indices,format_func=lambda j:f'{indices.index(j)+1}/{len(indices)} · ID {j} · {scores[j]:.4f}',key=ident)
    mode=st.radio('Vista de instancia',['Superposición con etiqueta','Superposición','Máscara binaria','Alimento aislado','Recorte aislado'],key=key+'_mode')
    st.caption(f'{classes[c]} · Instancia {indices.index(i)+1}/{len(indices)} · ID {i} · Confianza {scores[i]:.4f} · Área {int(masks[i].sum())} px²')
    native=st.checkbox('Usar visor nativo para instancias',False,key=key+'_native')
    def show(j,max_edge=1400):
        label=f'{classes[c]} · ID {j} · {scores[j]:.4f}'
        png=preview_image_png(instance_image(data,j,mode),max_edge,nearest=mode=='Máscara binaria')
        if native: st.image(png,caption=label,width='stretch')
        else: st.markdown(preview_html(png,label),unsafe_allow_html=True); st.caption(label)
    show(i)
    st.write('Caja xyxy:',[round(float(v),4) for v in boxes[i]])
    if st.checkbox('Mostrar miniaturas de instancias',False,key=key+'_thumbs'):
        page=st.selectbox('Página de instancias',range((len(indices)+7)//8),format_func=lambda p:f'{p+1}/{(len(indices)+7)//8}',key=ident+'_page')
        batch=indices[page*8:(page+1)*8]
        for start in range(0,len(batch),4):
            cols=st.columns(4)
            for col,j in zip(cols,batch[start:start+4]):
                with col:
                    show(j,280)
                    def pick(j=j): st.session_state[ident]=j
                    st.button('Ver instancia',key=f'{ident}_pick_{j}',on_click=pick)
    st.caption('Vistas reconstruidas desde original.png y masks.npz; no se modifica la evidencia ni se ejecuta el modelo.')


def segmentation(folder):
    for p in (folder/'predictions.csv',folder/'native_predictions.csv',folder/'coverage.json'):
        if not p.exists(): continue
        if p.suffix=='.json': display_json(read(p)); continue
        df=table(p); st.markdown(f'**{p.name}**'); dfshow(df); name=next((x for x in ('class_name','class','native_id','query_id') if x in df),None)
        if name:
            for col,title in [('area_pixels','Área de la máscara (px²)'),('instances','Número de instancias'),('max_confidence','Puntuación máxima (no calibrada)')]:
                if col in df: plot(df,name,[col],title)
    if (folder/'class_masks.npz').exists():
        with np.load(folder/'class_masks.npz',allow_pickle=False) as z:
            m=z['masks'].astype(bool); names=z['classes'].astype(str).tolist()
            if len(m):
                st.caption(f'Unión de las regiones: {m.any(0).sum():,} píxeles · Píxeles de solapamiento: {(m.sum(0)>1).sum():,}.')
                if len(m)<=50: a=m.reshape(len(m),-1).astype('int64'); heat(a@a.T,'Intersección de máscaras (píxeles)',names,names)
    if (folder/'instances.csv').exists():
        with st.expander('Instancias individuales'): dfshow(table(folder/'instances.csv'))

def mask2former_features(folder):
    if (folder/'embedding_shapes.json').exists():
        data=read(folder/'embedding_shapes.json'); dfshow(pd.DataFrame([{'tensor':k,'shape':str(v)} for k,v in data.items()]))
    if (folder/'normalized_scores.npz').exists():
        with st.expander('Campos continuos por ID nativo',expanded=True):
            with np.load(folder/'normalized_scores.npz',allow_pickle=False) as z:
                a=z['scores']; k=st.number_input('ID nativo',0,len(a)-1,0,key=str(folder)+'_scoreid'); heat(1-a[0] if k==0 else a[k],'Puntuación alimento/fondo (1 − fondo)' if k==0 else f'Campo normalizado ID {k}')
        st.caption('ID 0 se supone fondo; puntuaciones no calibradas. Los IDs no son nombres de alimentos.')
    if (folder/'query_diagnostics.csv').exists():
        with st.expander('Diagnóstico de todas las consultas'): dfshow(table(folder/'query_diagnostics.csv'))
    if (folder/'query_fields.npz').exists():
        with st.expander('Campos continuos de consultas aceptadas'):
            with np.load(folder/'query_fields.npz',allow_pickle=False) as z:
                ids=z['query_ids'].tolist()
                if ids:
                    k=st.selectbox('Consulta',ids,key=str(folder)+'_query'); heat(z['fields'][ids.index(k)],f'Campo de máscara Q{k}')
                else: st.info('No hay consultas aceptadas.')
    if (folder/'geometry_proposals.npz').exists():
        with np.load(folder/'geometry_proposals.npz',allow_pickle=False) as z: heat(z['support'],'Soporte geométrico de consultas (no probabilidad de alimento)')
    if (folder/'geometry_proposals.npz').exists(): st.caption('Ejecución histórica por consultas: el filtro de fondo aparente es heurístico.')
    if (folder/'visual_embeddings.npz').exists():
        with st.expander('Características visuales profundas'):
            with np.load(folder/'visual_embeddings.npz',allow_pickle=False) as z:
                keys=list(z.files)
                if keys:
                    k=st.selectbox('Tensor',keys,key=str(folder)+'_embedding'); a=z[k]; st.write('Forma:',a.shape)
                    if a.ndim==4:
                        channel=st.number_input('Canal',0,a.shape[1]-1,0,key=str(folder)+'_channel_'+k); heat(a[0,channel],f'{k} · canal {channel}')
                    elif a.ndim==3: heat(a[0],k)

def qwen(folder):
    parsed=sorted(folder.glob('*_parsed.json'))+sorted(folder.glob('*_result.json'))
    if parsed:
        f=st.selectbox('Respuesta semántica',parsed,format_func=lambda p:p.name,key=str(folder)+'_q'); display_json(read(f))
    if (folder/'results.csv').exists():
        df=compare_agreement(folder); dfshow(df)
        if 'exact_or_alias_agreement' in df: st.metric('Acuerdo exacto o alias con segmentador',f'{df.exact_or_alias_agreement.mean():.0%}'); st.caption('No es precisión contra anotación independiente.')
    if (folder/'selected_concepts.json').exists(): st.write('**Conceptos enviados al segmentador:**',read(folder/'selected_concepts.json'))
    st.caption('La incertidumbre declarada por Qwen no es una probabilidad calibrada. Una respuesta JSON válida no implica acierto.')

def siglip(folder):
    if not (folder/'rankings.csv').exists(): return
    df=table(folder/'rankings.csv'); summary=table(folder/'summary.csv'); dfshow(summary)
    if len(df):
        ids=df[['view_index','region','mode']].drop_duplicates(); choices=ids.view_index.tolist(); mapping={r.view_index:f'{r.region} · {r.mode}' for r in ids.itertuples()}; v=st.selectbox('Vista semántica',choices,format_func=lambda i:mapping[i],key=str(folder)+'_rank'); r=df[df.view_index==v].sort_values('rank'); views=read(folder/'views.json'); view=next((x for x in views if x['index']==v),None)
        if view: st.image(str(folder/'views'/view['file']),width=240,caption=mapping[v]);
        plot(r.head(15),'class',['mean_cosine'],'Similitud coseno media por familia'); plot(r.head(15),'class',['prompt_cosine_std'],'Sensibilidad a prompts'); dfshow(r)
    if (folder/'agreement.json').exists():
        a=read(folder/'agreement.json'); rows=[{'mode':k,**v} for k,v in a.items()]; d=pd.DataFrame(rows)
        if len(d): dfshow(d); plot(d,'mode',['top1_agreement','top3_agreement'],'Acuerdo con referencia regional')
    if (folder/'similarities.npz').exists():
        with np.load(folder/'similarities.npz',allow_pickle=False) as z:
            c=z['cosine']; labels=[p['class'] for p in read(folder/'prompts.json')]; heat(c,'Similitudes imagen–prompt');
            if len(df):
                lam=st.slider('Penalización de dispersión λ',0.,3.,0.,.1,key=str(folder)+'_lam'); rr=r.copy(); rr['penalized']=rr.mean_cosine-lam*rr.prompt_cosine_std; dfshow(rr.sort_values('penalized',ascending=False)[['class','mean_cosine','prompt_cosine_std','penalized']].head(10))
                methods={'Media':np.mean,'Mínimo':np.min,'Máximo':np.max,'Mediana':np.median}; names=list(dict.fromkeys(labels)); rows=[]
                for i in summary.view_index:
                    row={'view_index':i,'region':summary.loc[summary.view_index==i,'region'].iloc[0],'mode':summary.loc[summary.view_index==i,'mode'].iloc[0]}
                    for name,fun in methods.items(): row[name]=max(names,key=lambda n:fun(c[int(i),np.array(labels)==n]))
                    rows.append(row)
                with st.expander('Comparación de agregadores'): dfshow(pd.DataFrame(rows))
    if (folder/'embeddings.npz').exists():
        with np.load(folder/'embeddings.npz',allow_pickle=False) as z:
            a=z['image_normalized']; b=z['text_normalized']; x=np.concatenate([a,b]); from sklearn.decomposition import PCA
            if len(x)>=2:
                y=PCA(n_components=2).fit_transform(x); d=pd.DataFrame({'PC1':y[:,0],'PC2':y[:,1],'tipo':['Imagen']*len(a)+['Texto']*len(b),'etiqueta':[f'{v["region"]} {v["mode"]}' for v in read(folder/'views.json')]+[p['text'] for p in read(folder/'prompts.json')]}); chart(px.scatter(d,x='PC1',y='PC2',color='tipo',hover_name='etiqueta',title='PCA de embeddings (solo visualización)'))
            st.caption(f'Embeddings visuales {a.shape} · textuales {b.shape}.')
    if (folder/'joint_distances.npy').exists(): heat(np.load(folder/'joint_distances.npy',allow_pickle=False),'Distancias en el espacio original normalizado')
    st.caption('Catálogo candidato predefinido; similitudes y sigmoid no son probabilidades calibradas. La referencia regional procede del segmentador.')

def results(folder,model):
    key=str(folder); st.markdown('<div class="tg-label">VISUAL EVIDENCE / ANALYTICS</div>',unsafe_allow_html=True); left,right=st.columns([1,1.15]);
    with left:
        food_only=model in ('SAM 3','YOLOE','Mask2Former')
        if food_only and (folder/'masks.npz').is_file() and (folder/'original.png').is_file() and (folder/'instances.csv').is_file() and model in ('SAM 3','YOLOE'):
            view=st.radio('Evidencia visual',['Imagen y máscaras por clase','Instancias individuales'],horizontal=True,key=key+'_visual_mode')
            if view=='Instancias individuales': instance_gallery(folder,key+'_instances')
            else: gallery(folder,key,food_only=True)
        else: gallery(folder,key,food_only=food_only)
    with right:
        if (folder/'error.txt').exists(): st.error('Ejecución incompleta'); st.code((folder/'error.txt').read_text(encoding='utf8'))
        if model in ('SAM 3','YOLOE','Mask2Former'): segmentation(folder)
        if model=='Mask2Former':
            mask2former_features(folder)
        if model=='YOLOE' and (folder/'summary.csv').exists():
            d=table(folder/'summary.csv'); dfshow(d); c='class' if 'class' in d else 'class_name';
            if c in d: chart(px.bar(d,x='experiment',y='max_confidence',color=c,barmode='group',title='Sensibilidad semántica'))
        if model=='Qwen-VL':
            from lab.qwen_telemetry import render_experiment
            render_experiment(folder)
            qwen(folder)
        if model=='SigLIP 2': siglip(folder)
        if (folder/'geometry').exists(): st.subheader('Segmentación vinculada'); segmentation(folder/'geometry')
        if model=='Comparación' and (folder/'comparison.csv').exists():
            d=table(folder/'comparison.csv'); dfshow(d); plot(d,'clase',['iou','dice'],'Acuerdo geométrico entre expertos (no ground truth)')
        for p in sorted(folder.glob('timing.*')):
            st.markdown('**Tiempos**')
            if p.suffix=='.csv':
                d=table(p); dfshow(d); plot(d,'task',['wall_s'] if 'wall_s' in d else [],'Tiempo por consulta (s)')
            else:
                a=read(p); d=pd.DataFrame([{'stage':k,'seconds':v} for k,v in a.items() if isinstance(v,(int,float))]); dfshow(d); plot(d,'stage',['seconds'],'Tiempos registrados (s)')
                st.caption('Los tiempos total_s y tensor_capture_s pueden incluir etapas ya medidas. No sumar todas las filas; las ejecuciones antiguas pueden incluir preparación extraordinaria del entorno.')
    from lab.evidence_view import render_evidence
    render_evidence(folder,key+'_evidence')
    if st.checkbox('Mostrar archivos técnicos y exportación',False,key=key+'_show_technical'):
        files=sorted(p for p in folder.rglob('*') if p.is_file()); f=st.selectbox('Archivo',files,format_func=lambda p:str(p.relative_to(folder)),key=key+'_file') if files else None
        if f:
            if f.suffix=='.json': st.json(read(f),expanded=False)
            elif f.suffix=='.csv': dfshow(table(f))
            elif f.suffix=='.npy':
                a=np.load(f,allow_pickle=False); st.write('Forma:',a.shape,'Tipo:',str(a.dtype))
            elif f.suffix=='.npz':
                with np.load(f,allow_pickle=False) as z: st.write('Claves:',list(z.files))
            elif f.suffix=='.txt': st.code(f.read_text(encoding='utf8',errors='replace'))
            if st.button('Preparar descarga de archivo',key=key+'_download_file'): st.download_button('Descargar '+f.name,f.read_bytes(),file_name=f.name,key=key+'_download_ready')
        a,b=st.columns(2)
        if a.button('Abrir carpeta de resultados',key=key+'_open'):
            if os.name=='nt': os.startfile(str(folder.resolve()))
            else: st.info(str(folder.resolve()))
        if b.button('Preparar ZIP',key=key+'_zip'):
            buf=io.BytesIO()
            with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
                for p in files: z.write(p,p.relative_to(folder))
            st.download_button('Descargar ZIP',buf.getvalue(),file_name=folder.name+'.zip',mime='application/zip',key=key+'_zipready')
        st.caption(str(folder.resolve()))
