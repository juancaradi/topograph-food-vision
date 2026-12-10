"""Research communication: read-only historical evidence and proposed mathematics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.express as px
from scipy.ndimage import label
from lab.core import ROOT, read
from lab.history import list_runs
from lab.styles import hero,note,chart,ASSETS


def overview():
    hero('01 / Research overview','TopoGraph Food Vision','Laboratorio de inferencia, análisis topológico y fusión multimodal.')
    experts=['SAM 3','YOLOE','Mask2Former','Qwen-VL','SigLIP 2']
    from experiments.module_worker import MODULES
    runs=[r for m in experts+list(MODULES.values()) for r in list_runs(m)]
    a,b,c=st.columns(3); a.metric('Expertos','5'); b.metric('Ejecuciones locales',len(runs)); c.metric('M4','Heurístico')
    st.info('Carga una imagen y ejecuta un experto o módulo matemático; el historial se llena con resultados nuevos.')
    st.dataframe(pd.DataFrame([('SAM 3','Máscaras y conceptos'),('YOLOE','Detección y sensibilidad'),('Mask2Former','Campos y geometría'),('Qwen 4','Descubrimiento semántico'),('SigLIP 2','Embeddings y rankings')],columns=['Experto','Evidencia']),hide_index=True,use_container_width=True)
    note('M4 y Annotation Studio','El motor integrado se utiliza desde su página de Streamlit o Annotation Studio. La fusión es heurística, no un modelo supervisado validado. Consulta Qué sigue · M4 para las hipótesis y el plan de entrenamiento.')


def pipeline():
    components.html((ASSETS/'pipeline.html').read_text(encoding='utf-8'),height=825,scrolling=True)


def topology_demo():
    st.markdown('**Microlaboratorio · filtración por supernivel**')
    st.caption('Campo sintético de tres regiones. Se calcula H₀ con conectividad de cuatro vecinos y se muestran las fusiones al variar el umbral. No es una predicción de un experto.')
    x,y=np.meshgrid(np.linspace(0,1,64),np.linspace(0,1,44)); f=np.maximum.reduce([.96*np.exp(-((x-.26)**2+(y-.40)**2)/.022),.90*np.exp(-((x-.52)**2+(y-.45)**2)/.025),.80*np.exp(-((x-.78)**2+(y-.70)**2)/.015)]); t=st.slider('Umbral de pertenencia t',.05,.95,.45,.05,key='tda_demo_t'); binary=f>=t; ids,b=label(binary)
    a,c,d=st.columns(3); a.metric('Umbral',f'{t:.2f}'); c.metric('β₀ · componentes',b); d.metric('Cobertura',f'{binary.mean():.1%}')
    a,c=st.columns(2)
    with a: chart(px.imshow(f,aspect='equal',color_continuous_scale=['#101722','#24598c','#00ffcc'],title='Campo F(p)',zmin=0,zmax=1))
    with c: chart(px.imshow(ids,aspect='equal',color_continuous_scale=['#101722','#3b82f6','#00ffcc','#a78bfa'],title='Componentes por supernivel'))
    ts=np.linspace(1,0,101); bs=[label(f>=v)[1] for v in ts]; fig=px.line(x=ts,y=bs,labels={'x':'Umbral t','y':'β₀'},title='Curva de Betti H₀'); fig.update_xaxes(autorange='reversed'); fig.add_vline(x=t,line_dash='dash',line_color='#00ffcc'); chart(fig)
    st.caption('La curva de Betti cuenta componentes, pero no identifica sus intervalos de nacimiento y muerte. Para los diagramas de persistencia se utilizará una filtración cubical completa.')


def graphon_demo():
    st.markdown('**Microlaboratorio · de píxeles a un graphon escalonado**')
    st.caption('Ejemplo sintético. Los nodos son parches, las aristas son afinidades simétricas; el grafo es ponderado y denso. Cambia la escala y observa las relaciones.')
    n=st.select_slider('Resolución de muestreo por eje',options=[4,6,8,10],value=6,key='graphon_demo_n'); sigma=st.slider('Escala espacial σg',.08,.6,.22,.02,key='graphon_demo_sigma'); alpha=st.slider('Escala de características σz',.08,1.,.3,.02,key='graphon_demo_alpha'); p=np.array([(i/(n-1),j/(n-1)) for i in range(n) for j in range(n)]); z=np.sin(3*p[:,0])+0.4*np.cos(5*p[:,1]); dp=((p[:,None]-p[None,:])**2).sum(-1); dz=(z[:,None]-z[None,:])**2; w=np.exp(-dp/(2*sigma**2)-dz/(2*alpha**2)); deg=w.mean(1); tri=np.trace(w@w@w)/len(w)**3
    a,b,c=st.columns(3); a.metric('Nodos',len(w)); b.metric('Densidad ponderada',f'{w.mean():.4f}'); c.metric('t(K₃,W)',f'{tri:.4f}')
    a,b=st.columns(2)
    with a: chart(px.scatter(x=p[:,0],y=p[:,1],color=deg,color_continuous_scale=['#1a365d','#00ffcc'],title='Parches · grado medio',labels={'x':'x','y':'y','color':'Grado'}))
    with b: chart(px.imshow(w,zmin=0,zmax=1,aspect='equal',color_continuous_scale=['#101722','#246398','#00ffcc'],title='Graphon escalonado Wₙ'))
    st.caption('La matriz se interpreta como función constante por bloques de tamaño 1/nodos. La densidad triangular incluye las contribuciones del graphon escalonado; no es un conteo de triángulos simples. Variar la resolución no demuestra convergencia.')


def roadmap():
    hero('02 / Research roadmap','Qué sigue: M4 — TopoGraph','Arquitectura propuesta de inferencia iterativa. Geometría y semántica se contrastan mutuamente; TDA y graphons se convierten en características, restricciones y criterios de refinamiento.')
    note('Estado: propuesta de investigación','Los cinco expertos están implementados; los resultados deben generarse localmente. El diagrama representa la arquitectura objetivo, no una cadena M4 entrenada. Pasa el cursor por los módulos y las conexiones, o selecciona un nodo para fijar su explicación.')
    pipeline()
    tabs=st.tabs(['Fundamento y necesidad','TDA · persistencia','Graphons · relaciones','Entrenamiento M4','Validación y ablaciones'])
    with tabs[0]:
        st.subheader('¿Por qué una fusión convencional no basta?')
        st.markdown('**Geometría ≠ semántica.** Las máscaras pueden coincidir sin compartir la etiqueta correcta. Una buena separación alimento/fondo no implica una separación fiable de ingredientes. Además, la estabilidad de un error no lo convierte en verdad. M4 debe aprender a resolver conflictos y abstenerse cuando falte evidencia.')
        st.latex(r'v_i=(m_i,c_i,M_i,s_i,z_i),\qquad d_J(M_i,M_j)=1-\operatorname{IoU}(M_i,M_j)')
        st.markdown('Cada propuesta se representa mediante experto, concepto, máscara, puntuación y embedding. Se buscan correspondencias físicas antes de resolver la identidad semántica. Se consideran relaciones uno-a-muchos (por ejemplo, los fríjoles fragmentados) y regiones sin correspondencia.')
        st.latex(r'U_t=\{p:F_{\mathrm{food}}(p)\ge t\}\setminus\bigcup_{i=1}^kM_{c_i}')
        st.markdown('Las regiones residuales persistentes activarán nuevas hipótesis y prompts. Qwen propone conceptos; SigLIP contrasta un catálogo ampliado; SAM 3 y YOLOE generan nuevas máscaras. Se limita el número de iteraciones y se conserva la posibilidad de desconocido.')
        st.markdown('**Teoría de categorías.** Las ontologías se pueden modelar inicialmente como categorías de órdenes parciales, con morfismos de especialización. Las traducciones entre vocabularios serán funtores solo si preservan identidades y composición. La filtración sí induce un funtor de un poset de índices a complejos y, por homología, a espacios vectoriales. La integración categórica de expertos es una línea por formalizar, no un resultado demostrado.')
        st.latex(r'(\mathbb R,\le)\xrightarrow{K}\mathbf{Simp}\xrightarrow{H_k}\mathbf{Vect}_{\mathbb F}')
    with tabs[1]:
        st.subheader('01 · Homología persistente espacial y semántica')
        st.markdown('A partir de campos continuos alineados (logits o puntuaciones transformadas) se forma una filtración cubical sobre la cuadrícula. Para superniveles, los conjuntos crecen al reducir el umbral. Se estudian componentes H₀ y agujeros H₁ sin imponer una topología universal a todos los alimentos.')
        st.latex(r'K_t^{(c)}=\{p\in\Omega:F_c(p)\ge t\},\quad t_1\ge t_2\Rightarrow K_{t_1}\subseteq K_{t_2}')
        st.latex(r'D_k(F_c)=\{(b_i,d_i)\},\qquad \ell_i=|d_i-b_i|')
        st.markdown('**Características para M4:** Betti por escala, persistencia máxima y total, entropía de persistencia, paisajes o imágenes de persistencia, distancias entre diagramas, fragmentación y estabilidad ante prompts. Las clases esenciales se tratan por separado. Una barra larga indica estabilidad respecto a la filtración, no corrección semántica.')
        st.latex(r'd_B(D_k(f),D_k(g))\le\|f-g\|_\infty')
        st.caption('Teorema de estabilidad para funciones comparables sobre el mismo dominio bajo las hipótesis de regularidad correspondientes (Cohen-Steiner, Edelsbrunner y Harer). No es una garantía de precisión del clasificador.')
        topology_demo()
        st.subheader('02 · Persistencia de familias textuales y regiones')
        st.markdown('SigLIP aporta embeddings visuales y textuales calculados en cada ejecución. Normalizamos y construimos Vietoris–Rips en dimensión ambiente 768; PCA se reserva para visualización. Se estudiará la unión de regiones y familias de prompts, conectividad relativa, puentes y ambigüedad semántica. La métrica euclídea normalizada no distingue modalidades por sí sola, por lo que se debe contrastar con baselines y calibrar las distancias imagen–texto.')
        st.latex(r'd(z_i,z_j)=\sqrt{2-2\langle\hat z_i,\hat z_j\rangle},\quad \mathrm{VR}_\varepsilon(X)=\{\sigma\subseteq X:\operatorname{diam}(\sigma)\le\varepsilon\}')
        st.markdown('Los descriptores se concatenarán con las características de confianza, tamaño, margen y similitud de cada región. Otra vía es una pérdida topológica diferenciable: se compara la persistencia de la predicción con la anotación, evitando penalizar formas naturalmente fragmentadas. Son dos mecanismos independientes que deberán probarse por ablación.')
    with tabs[2]:
        st.subheader('01 · Una máscara es una matriz, pero no cualquier matriz es una adyacencia')
        st.markdown('Una máscara H×W es un campo sobre píxeles, normalmente rectangular; no es directamente una matriz de adyacencia. Se construye un grafo con vértices en píxeles, parches o regiones y aristas ponderadas por posición, similitud visual y evidencia semántica. Usaremos características multiescala de Mask2Former, embeddings de SigLIP y máscaras de SAM 3/YOLOE.')
        st.latex(r'A_{ij}=\exp\left(-\frac{\|p_i-p_j\|^2}{2\sigma_g^2}-\frac{\|z_i-z_j\|^2}{2\sigma_z^2}\right)')
        st.markdown('Para una partición de [0,1] en intervalos de igual longitud, la matriz de afinidad define un graphon escalonado. Se pueden construir sucesiones por resolución, por prompt o por experto. Las sucesiones por resolución son candidatas a un límite denso; variar umbrales a tamaño fijo define una familia de grafos, no automáticamente un límite de grafos.')
        st.latex(r'W_n(x,y)=\sum_{i,j=1}^{n} A_{ij}\mathbf1_{I_i}(x)\mathbf1_{I_j}(y)')
        st.latex(r't(F,W)=\int_{[0,1]^{V(F)}}\prod_{uv\in E(F)}W(x_u,x_v)\,dx')
        st.markdown('**Características:** densidad de aristas, momentos del grado, densidades de motivos (triángulos, caminos), espectro del operador o de la matriz normalizada, distancia entre filas y estabilidad entre escalas. La distancia de corte se estudiará con alineación espacial o módulo reetiquetado; conservar posiciones evita perder información importante de localización. Si usamos grafos locales dispersos, no podemos presuponer un límite denso no trivial.')
        graphon_demo()
        st.subheader('02 · Estructura relacional como regularización')
        st.latex(r'\mathcal L_{\mathrm{graphon}}=\frac{1}{n^2}\sum_{i,j}A_{ij}\|P_i-P_j\|^2')
        st.markdown('Las predicciones P deberían ser compatibles entre nodos muy afines. Se incorporarán restricciones de borde y afinidades aprendidas para evitar unir alimentos vecinos distintos. Los pesos contextuales de coocurrencia son otra relación y pueden introducir sesgos. Se investigará la aproximación por bloques o parches para evitar el coste cuadrático a nivel de píxel.')
    with tabs[3]:
        st.subheader('De las características al aprendizaje')
        st.markdown('Primero congelaremos los expertos preentrenados y entrenaremos el fusionador M4. Cada propuesta tendrá un vector de características con geometría, evidencia semántica, incertidumbre, persistencia y relaciones. Las puntuaciones de los expertos se alinearán y calibrarán; una clase no soportada no debe tratarse como una predicción negativa.')
        st.latex(r'\phi_i=[\phi_i^{G},\phi_i^{S},\phi_i^{\mathrm{TDA}},\phi_i^{\mathrm{graphon}},\phi_i^{\mathrm{contexto}}]')
        st.latex(r'w_{m,c}^{G}(p),\;w_{m,c}^{S}(R)\ge0,\quad\sum_m w_{m,c}^{G}=\sum_m w_{m,c}^{S}=1')
        st.markdown('M4 aprenderá pesos diferentes para contornos y etiquetas. Los expertos sin un campo por píxel participan en la rama semántica regional. El fusionador puede usar un MLP para puntuaciones y un refinador espacial para máscaras; la decisión final deberá permitir desconocido y calibración de incertidumbre.')
        st.latex(r'\mathcal L=\lambda_1\mathcal L_{CE}+\lambda_2\mathcal L_{Dice}+\lambda_3\mathcal L_{boundary}+\lambda_4\mathcal L_{topo}+\lambda_5\mathcal L_{graphon}+\lambda_6\mathcal L_{sem}')
        st.markdown('**Dos vías para TDA y graphons:** (1) características precomputadas como entradas de M4; (2) pérdidas diferenciables que modifican los parámetros entrenables. Las características discretas fijas no necesitan gradiente; las pérdidas sí deben tener un gradiente válido respecto a la salida. Un ajuste fino de los expertos solo se considerará después de medir la fusión congelada. Qwen vía Ollama no expone un mecanismo de entrenamiento extremo a extremo en este laboratorio.')
        note('Resultado esperado, no demostrado','Mejorar segmentación y clasificación respecto a E1, controlar fragmentación, reducir falsos positivos y cuantificar incertidumbre. Los resultados se medirán sobre imágenes independientes.')
    with tabs[4]:
        st.subheader('Diseño experimental · comparar antes de afirmar')
        rows=[('E0','Fusión uniforme','Referencia convencional'),('E1','Pesos aprendidos','Control sin TDA/graphons'),('E2','E1 + TDA','Efecto topológico'),('E3','E1 + graphons','Efecto relacional'),('E4','E1 + TDA + graphons','Interacción de ambas fuentes'),('E5','E4 + semántica multimodal','Información contextual y vectorial'),('E6','E5 + retroalimentación','Arquitectura completa')]; st.dataframe(pd.DataFrame(rows,columns=['Variante','Componentes','Objetivo']),hide_index=True,use_container_width=True)
        st.latex(r'\Delta_{TDA}=mIoU(E2)-mIoU(E1),\quad \Delta_{W}=mIoU(E3)-mIoU(E1)')
        st.markdown('Mantener el mismo conjunto de candidatos, expertos y presupuesto en E0–E4; en E5–E6 medir también el coste adicional. Separar entrenamiento, validación y prueba por imagen (o fuente) sin reutilizar los diagnósticos como test independiente. Se requieren máscaras y etiquetas anotadas, controlar clases ausentes, evaluar por clase y usar intervalos de incertidumbre cuando haya suficientes muestras.')
        st.markdown('**Métricas:** mIoU y Dice por ingrediente, IoU alimento/fondo, Boundary F1, precisión/recall/F1 semánticos, acuerdo entre expertos (no exactitud), calibración, cobertura de abstención, latencia y memoria. Usar perturbaciones de prompts, umbrales y resolución con protocolos comunes.')
        st.dataframe(pd.DataFrame([('006–007','Persistencia espacial y semántica','Implementación experimental'),('008–009','Graphons geométricos y semánticos','Implementación experimental'),('010','Correspondencia de regiones','Integrada'),('011–012','Ablaciones geométrica y semántica','Implementadas; falta evaluación independiente'),('013','Integración de M4','Heurística'),('Futuro','Entrenamiento supervisado','Pendiente')],columns=['Experimento','Objetivo','Estado']),hide_index=True,use_container_width=True)
        st.markdown('Masa, nutrición y coste son etapas posteriores: necesitan escala física, estimación de volumen/densidad y fuentes nutricionales/económicas. El área en píxeles no basta para estimar masa.')
    with st.expander('Referencias matemáticas y antecedentes'):
        st.markdown('''- Cohen-Steiner, Edelsbrunner y Harer (2007). [Stability of Persistence Diagrams](https://doi.org/10.1007/s00454-006-1276-5).\n- Lovász y Szegedy (2006). [Limits of dense graph sequences](https://arxiv.org/abs/math/0408173).\n- Clough et al. (2022). [A Topological Loss Function for Deep-Learning Based Image Segmentation Using Persistent Homology](https://doi.org/10.1109/TPAMI.2020.3013679).\n\nEstas referencias fundamentan los métodos generales. Su eficacia para TopoGraph Food Vision todavía debe comprobarse.''')
