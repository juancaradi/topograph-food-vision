"""Compare new local runs only; agreement is not ground truth."""
import numpy as np
from PIL import Image
import pandas as pd
from lab.history import list_runs

def compare_masks(left,right):
    if not np.array_equal(np.asarray(Image.open(left/'original.png').convert('RGB')),np.asarray(Image.open(right/'original.png').convert('RGB'))):
        raise ValueError('Las ejecuciones deben corresponder a la misma imagen exacta.')
    def load(folder):
        with np.load(folder/'class_masks.npz',allow_pickle=False) as z:
            return {str(c):m.astype(bool) for c,m in zip(z['classes'],z['masks'])}
    a,b=load(left),load(right); rows=[]
    for name in sorted(a.keys() & b.keys()):
        if name.startswith(('query ','native ','ID ')): continue
        x,y=a[name],b[name]; inter=int((x&y).sum()); union=int((x|y).sum()); size=int(x.sum()+y.sum())
        rows.append({'concepto':name,'area_a':int(x.sum()),'area_b':int(y.sum()),'IoU':inter/union if union else None,'Dice':2*inter/size if size else None})
    if a or b:
        shape=np.asarray(Image.open(left/'original.png')).shape[:2]; empty=np.zeros(shape,bool)
        x,y=np.logical_or.reduce(list(a.values())) if a else empty,np.logical_or.reduce(list(b.values())) if b else empty; inter=int((x&y).sum()); union=int((x|y).sum()); size=int(x.sum()+y.sum())
        rows.append({'concepto':'Unión de regiones (no semántica)','area_a':int(x.sum()),'area_b':int(y.sum()),'IoU':inter/union if union else None,'Dice':2*inter/size if size else None})
    return rows

def render():
    import streamlit as st
    from lab.evidence_compare import render as render_multi
    render_multi()
    st.divider()
    st.caption('Selecciona dos ejecuciones nuevas sobre la misma imagen. El acuerdo no es exactitud. Los IDs de Mask2Former no son etiquetas verificadas. ID 0 se supone fondo; la unión es una propuesta geométrica.')
    runs=[(m,p) for m in ('SAM 3','YOLOE','Mask2Former') for _,p,_ in list_runs(m) if (p/'class_masks.npz').is_file() and (p/'original.png').is_file()]
    if len(runs)<2: st.info('Ejecuta al menos dos segmentadores para comenzar.');return
    fmt=lambda i:f'{runs[i][0]} · {runs[i][1].name}'
    a=st.selectbox('Ejecución A',range(len(runs)),format_func=fmt);b=st.selectbox('Ejecución B',range(len(runs)),index=1,format_func=fmt)
    if a==b:st.warning('Selecciona ejecuciones distintas.');return
    try: rows=compare_masks(runs[a][1],runs[b][1])
    except ValueError as e:st.warning(str(e));return
    c,d=st.columns(2)
    for col,(_,p) in zip((c,d),(runs[a],runs[b])):col.image(str(p/'segmentation_clean.png' if (p/'segmentation_clean.png').exists() else p/'original.png'),use_container_width=True)
    st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
