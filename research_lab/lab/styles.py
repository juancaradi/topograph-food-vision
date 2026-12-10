"""Presentation-only theme and visual helpers. No neural model imports."""
from pathlib import Path
import base64
from html import escape
import streamlit as st
import plotly.io as pio
import plotly.graph_objects as go
ASSETS=Path(__file__).resolve().parents[1]/'assets'
PALETTE=['#00FFCC','#3B82F6','#A78BFA','#F5B95B','#EF7893','#57C7E3','#8EE3A2']
def apply():
    st.markdown('<style>'+ (ASSETS/'styles.css').read_text(encoding='utf-8')+'</style>',unsafe_allow_html=True)
    pio.templates['topograph']=go.layout.Template(layout=dict(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font=dict(family='Inter, Segoe UI, sans-serif',color='#DDE7EF',size=12),colorway=PALETTE,title=dict(font=dict(size=16,color='#F1F6FA')),xaxis=dict(gridcolor='rgba(149,170,192,.13)',zerolinecolor='rgba(149,170,192,.2)'),yaxis=dict(gridcolor='rgba(149,170,192,.13)',zerolinecolor='rgba(149,170,192,.2)'),hoverlabel=dict(bgcolor='#161B22',font_color='#F1F6FA'),margin=dict(l=28,r=24,t=62,b=44)))
    pio.templates.default='topograph'
def brand():
    logo=base64.b64encode((ASSETS/'logo.svg').read_bytes()).decode()
    st.markdown(f'<div class="tg-brand"><img alt="TopoGraph" src="data:image/svg+xml;base64,{logo}"><div><small>Research &amp; Development · Experimental Lab</small><strong>TopoGraph Food Vision</strong></div><span class="tg-version">RESEARCH EDITION</span></div>',unsafe_allow_html=True)
def hero(tag,title,desc):
    st.markdown(f'<div class="tg-hero"><div class="tg-eyebrow">{escape(tag)}</div><h2>{escape(title)}</h2><p>{escape(desc)}</p></div>',unsafe_allow_html=True)
def note(title,body):
    st.markdown(f'<div class="tg-note"><b>{escape(title)}</b><br>{escape(body)}</div>',unsafe_allow_html=True)
def chart(fig,**kwargs):
    fig.update_layout(template='topograph',legend_title_text='',hovermode='closest')
    st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False,'responsive':True},**kwargs)
