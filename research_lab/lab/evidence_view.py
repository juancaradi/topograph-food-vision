"""Common evidence panel for live/history neural and mathematical modules."""
import streamlit as st
import plotly.express as px
from lab.core import read
from lab.history import table


def render_evidence(out,key):
    with st.expander('Evidencia reproducible · telemetría y figuras',expanded=False):
        if not (out/'manifest.json').exists():st.info('Esta ejecución no tiene manifiesto de evidencia.');return
        m=read(out/'manifest.json');st.metric('Archivos indexados',len(m['files']));st.caption(f"{m['total_bytes']/2**20:.2f} MiB · SHA-256 por archivo; execution.log se cierra externamente.")
        for name in ('evidence_status.json','telemetry/summary.json'):
            if (out/name).exists():st.json(read(out/name),expanded=False)
        p=out/'telemetry/resources.csv'
        if p.exists():
            df=table(p)
            if len(df):
                cols=[c for c in df if c!='elapsed_s' and df[c].notna().any()];selected=st.selectbox('Serie de recursos (unidades independientes)',cols,key=key+'_resource') if cols else None
                if selected:st.plotly_chart(px.line(df,x='elapsed_s',y=selected),use_container_width=True,key=key+'_resource_plot')
                st.download_button('Descargar telemetría CSV',p.read_bytes(),file_name='resources.csv',key=key+'_csv')
        idx=out/'figures/index.json'
        if idx.exists():
            obj=read(idx);figs=obj['figures'];st.caption(f"Figuras exportadas: {len(figs)}; pendientes por límite: {len(obj.get('skipped_due_to_limit',[]))}")
            if figs:
                i=st.selectbox('Figura',range(len(figs)),format_func=lambda i:figs[i]['source'],key=key+'_figure');r=figs[i];st.image(str(out/'figures'/r['png']),use_container_width=True);st.download_button('Descargar SVG',(out/'figures'/r['svg']).read_bytes(),file_name=r['svg'],key=key+'_svg')
        st.download_button('Descargar manifiesto',(out/'manifest.json').read_bytes(),file_name='manifest.json',key=key+'_manifest')
