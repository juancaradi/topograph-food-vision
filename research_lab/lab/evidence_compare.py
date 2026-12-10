from pathlib import Path
import numpy as np
from PIL import Image
from lab.core import ROOT,BASE,CONFIG,read
from experiments.evidence_evaluation import prediction,measures,evaluate


def compatible_runs():
    from experiments.scientific_store import run_dirs
    for p in run_dirs(ROOT/'outputs'):
        if not (p/'metadata.json').is_file() or not (p/'original.png').is_file():continue
        try:
            if not read(p/'metadata.json').get('complete'):continue
        except (OSError,ValueError):continue
        candidates=[p]
        for sub in p.glob('*/regions.npz'):candidates.append(sub.parent)
        for sub in p.glob('subsets/*/*/regions.npz'):candidates.append(sub.parent)
        for sub in candidates:
            if (sub/'original.png').is_file() and any((sub/x).is_file() for x in ('regions.npz','masks.npz','semantic_map.npy')):yield sub


def compare(paths):
    from itertools import combinations
    data=[];base=None
    for p in paths:
        im=np.asarray(Image.open(p/'original.png').convert('RGB'))
        if base is None:base=im
        if not np.array_equal(base,im):raise ValueError('Todas las ejecuciones deben ser de la misma imagen RGB exacta.')
        m,_=prediction(p,im.shape[:2]);data.append((p,m))
    rows=[]
    for (p,a),(q,b) in combinations(data,2):rows.append({'left':str(p.relative_to(ROOT/'outputs')),'right':str(q.relative_to(ROOT/'outputs')),**measures(a.any(0),b.any(0))})
    return rows


def render():
    import streamlit as st
    import pandas as pd
    import plotly.express as px
    from datetime import datetime
    choices=list(compatible_runs());st.subheader('Comparación multiejecución · variantes y referencia humana')
    if not choices:st.info('Ejecuta un segmentador o una fusión primero.');return
    chosen=st.multiselect('Ejecuciones o variantes (misma imagen)',choices,format_func=lambda p:str(p.relative_to(ROOT/'outputs')),key='evidence_compare_runs')
    if chosen:
        try:rows=compare(chosen)
        except ValueError as e:st.warning(str(e));return
        for p in chosen:
            im=next((p/n for n in ('prediction.png','native_regions.png','segmentation_clean.png','original.png') if (p/n).exists()),None)
            if im:st.image(str(im),caption=str(p.relative_to(ROOT/'outputs')),width=280)
        if rows:
            df=pd.DataFrame(rows);st.dataframe(df,use_container_width=True,hide_index=True);st.download_button('Descargar acuerdos CSV',df.to_csv(index=False).encode(),file_name='run_agreement.csv');st.caption('Acuerdo de uniones, no exactitud.')
        refs=[]
        for p in sorted((CONFIG.dataset/'samples').glob('*/*/annotation.json')):
            try:
                if read(p).get('complete') and np.array_equal(np.asarray(Image.open(p.parent/'image.png').convert('RGB')),np.asarray(Image.open(chosen[0]/'original.png').convert('RGB'))):refs.append(p)
            except (ValueError,OSError):continue
        if refs:
            ref=st.selectbox('Revisión humana de referencia',refs,format_func=lambda p:str(p.relative_to(BASE/'data/TopoGraphDataset')),key='evidence_ref')
            if st.button('Evaluar selección contra revisión humana',key='evidence_eval'):
                stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f');root=ROOT/'outputs'/'evaluations'/'per_image'/stamp;results=[]
                for i,p in enumerate(chosen):
                    d=root/f'{i:03d}';evaluate(p,ref,d);r=read(d/'evaluation.json');results.append({'run':str(p.relative_to(ROOT/'outputs')),**r['union'],'semantic_miou':r['semantic_miou'],'geometry_f1':r['geometry_f1']})
                df=pd.DataFrame(results);df.to_csv(root/'comparison.csv',index=False);st.dataframe(df,use_container_width=True,hide_index=True);st.success('Evaluación guardada: '+str(root))
        else:st.caption('Sin revisión humana completa de esta misma fotografía. Sólo se puede estudiar acuerdo.')
