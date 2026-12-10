# Experimentos y módulos

Los motores reutilizables viven en `research_lab/experiments/`. Los protocolos ejecutables, numerados de forma estable, están en `research_lab/experiments/protocols/`. Comparten motores, opciones y formato de resultados con Streamlit. Annotation Studio conserva `studio/engine_worker.py`.

## Catálogo oficial de experimentos

| ID | Script en `experiments/protocols/` | Página / finalidad | Carpeta de resultados (`outputs/`) |
|---|---|---|---|
| 001 | `exp_001_sam3_image_segmentation.py` | SAM 3 · Segmentación de imagen | `SAM_3/` |
| 002 | `exp_002_yoloe_image_segmentation.py` | YOLOE · Segmentación y sensibilidad | `YOLOE/` |
| 003 | `exp_003_mask2former_food_foreground.py` | Mask2Former · Alimento y fondo | `Mask2Former/` |
| 004 | `exp_004_qwen4_food_recognition.py` | Qwen 4 · Reconocimiento alimentario | `Qwen-VL/` |
| 005 | `exp_005_siglip2_semantic_analysis.py` | SigLIP 2 · Análisis semántico | `SigLIP_2/` |
| 006 | `exp_006_geometric_persistent_homology.py` | TDA geométrica | `TDA_geometrica/` |
| 007 | `exp_007_semantic_persistent_homology.py` | TDA semántica | `TDA_semantica/` |
| 008 | `exp_008_geometric_graphon_analysis.py` | Graphons geométricos | `Graphons_geometricos/` |
| 009 | `exp_009_semantic_graphon_analysis.py` | Graphons semánticos | `Graphons_semanticos/` |
| 010 | `exp_010_cross_expert_region_correspondence.py` | Correspondencia de regiones | `Correspondencia_geometrica/` |
| 011 | `exp_011_geometric_fusion_ablation.py` | Fusión geométrica · Ablaciones | `Fusion_geometrica/` |
| 012 | `exp_012_semantic_fusion_ablation.py` | Fusión semántica · Ablaciones | `Fusion_semantica/` |
| 013 | `exp_013_m4_full_image_fusion.py` | M4 · Fusión integral | `M4_live/` |

La comparación de expertos se conserva como herramienta transversal de inspección, sin ID propio. «Qué sigue · M4» es la hoja de ruta. Los subexperimentos anteriores de Qwen (004A–D, reclasificación regional) y el barrido de YOLOE conservan sus claves originales en los archivos de salida. Los identificadores nuevos 006–013 son los protocolos de esta edición, no una reinterpretación retroactiva de resultados antiguos. El registro central está en `experiments/registry.py`.

## Ejecutar un protocolo desde PowerShell

Desde `D:\GitHub\topograph-food-vision`, activar el entorno principal y entrar a `research_lab`:

```powershell
& .\.venv\Scripts\Activate.ps1
cd research_lab
python -m experiments.protocols
python -m experiments.protocols.exp_001_sam3_image_segmentation --help
python -m experiments.protocols.exp_001_sam3_image_segmentation --image "D:\ruta\plato.jpg" --concepts "rice, red beans, fried plantain, egg"
python -m experiments.protocols.exp_002_yoloe_image_segmentation --image "D:\ruta\plato.jpg" --task sensitivity
python -m experiments.protocols.exp_004_qwen4_food_recognition --image "D:\ruta\plato.jpg" --queries 004A 004B 004C 004D
```

El argumento `--options <archivo.json>` permite ajustar opciones admitidas por cada motor; `--help` muestra las modalidades disponibles. Por ejemplo, una configuración de SAM 3 puede contener `{"confidence": 0.25, "size": 644}`. Los protocolos por terminal no cargan Streamlit.

Reutilización de una ejecución completa (sustituya `<run_id>` por la carpeta real):

```powershell
python -m experiments.protocols.exp_006_geometric_persistent_homology --expert sam3 --source-run ".\outputs\SAM_3\<run_id>"
python -m experiments.protocols.exp_007_semantic_persistent_homology --source-run ".\outputs\SigLIP_2\<run_id>"
python -m experiments.protocols.exp_011_geometric_fusion_ablation --sam3-run ".\outputs\SAM_3\<run_id>" --yoloe-run ".\outputs\YOLOE\<run_id>" --mask2former-run ".\outputs\Mask2Former\<run_id>"
python -m experiments.protocols.exp_012_semantic_fusion_ablation --geometry-run ".\outputs\Fusion_geometrica\<run_id>" --variant tda_graphons
python -m experiments.protocols.exp_013_m4_full_image_fusion --image "D:\ruta\plato.jpg"
```

Las opciones `--image` y de reutilización son alternativas, no simultáneas. Para 011–012 una ejecución produce cuatro subdirectorios: `baseline`, `tda`, `graphons`, `tda_graphons`; no son cuatro modelos neuronales nuevos. Las fuentes deben ser completas y corresponder a los mismos píxeles. Si falta evidencia semántica regional, 012/013 ejecutan Qwen y SigLIP.

Todas las ejecuciones nuevas iniciadas desde estos protocolos o las páginas Streamlit guardan `experiment_id`, `experiment_name`, `experiment_title` y `protocol` en `job.json` y `metadata.json`. Las carpetas de resultados existentes no se renombran ni se modifican; siguen visibles en Historial. Los códigos internos de los motores y las opciones no cambian.


| Módulo | Responsabilidad |
|---|---|
| `sam3_yoloe_image_segmentation.py` | Segmentación por conceptos con SAM 3 y YOLOE, máscaras y puntuaciones. |
| `mask2former_food_segmentation.py` | Regiones nativas, campo alimento/fondo, logits y embeddings. ID 0 provisional; no asigna nombres alimentarios. |
| `qwen_siglip_image_recognition.py` | Reconocimiento global y regional con Qwen y SigLIP. |
| `qwen_prompt_tasks.py` | Prompts de reconocimiento, descripción, localización y generación de conceptos; análisis de respuestas. |
| `siglip_prompts_and_views.py` | Familias textuales y vistas regionales. |
| `persistent_homology_analysis.py` | Resúmenes de persistencia, H0 y características de familias semánticas. |
| `mask_similarity_and_persistence.py` | IoU y diagramas de persistencia de máscaras. |
| `region_correspondence.py` | Afinidades y agrupación de propuestas entre expertos. |
| `m4_image_fusion.py` | Inferencia integral, fusión geométrica/semántica, TDA y graphons. |

## Ejecutar

Desde la raíz del repositorio, `& .\scripts\launch_lab.ps1` abre el laboratorio. Seleccione un experto, modo En vivo, imagen y parámetros. Los resultados se guardan en `research_lab/outputs/` y se consultan desde el historial. Los identificadores de tareas (p. ej., 004A) y las rutas de resultados no cambian.

M4 desde PowerShell, con Ollama activo y el entorno principal instalado:

```powershell
& .\.venv\Scripts\Activate.ps1
cd research_lab
python -m experiments.m4_image_fusion --image "D:\ruta\foto.jpg"
```

También se ejecuta desde Annotation Studio, que permite editar conceptos y máscaras. Las anotaciones se guardan en `data/TopoGraphDataset/`.

Los nombres nuevos no modifican algoritmos, parámetros, pesos ni formatos de datos. Graphons se implementan en `tgfv/graphons.py` y se integran en M4. El campo alimento/fondo sigue siendo experimental y M4 no es un fusionador entrenado.

## Laboratorio modular: ejecución en vivo e historial

El menú conserva los cinco expertos y añade ocho páginas ejecutables: TDA geométrica, TDA semántica, graphons geométricos, graphons semánticos, correspondencia de regiones, fusión geométrica, fusión semántica y M4 integral. La página «Qué sigue · M4» sigue siendo la hoja de ruta, no la ejecución.

| Módulo nuevo | Entradas y salidas |
|---|---|
| `geometric_analysis.py` | Máscaras de un experto; PH cubical H0/H1 de distancia firmada, distancias bottleneck, IoU; si es Mask2Former, también PH de 1 − soporte alimento/fondo (ID 0 provisional). Graphons: mismas firmas RGB/posición que M4, muestras 16/32 con semillas 7/19, matrices, grados y densidad triangular. |
| `semantic_analysis.py` | Embeddings normalizados de SigLIP globales o regionales; conectividad minimax por familia, H0/H1 Vietoris–Rips, diferencia H1, similitud coseno, núcleos semánticos y distancia media entre filas. No usa PCA como métrica ni inventa embeddings Qwen. |
| `fusion_experiments.py` | Cuatro configuraciones de puntuación: baseline, TDA, graphons, TDA + graphons. Geometría: mismos segmentadores, cambia la agrupación/selección. Semántica: las mismas regiones, embeddings y votos. No interpreta IDs alimentarios de Mask2Former. |
| `module_worker.py` | Orquestación de cada módulo en procesos independientes. Permite reutilizar ejecuciones completas y valida igualdad exacta de píxeles RGB. Copia los tensores necesarios a la ejecución nueva; registra fuentes y opciones. |
| `lab/module_pages.py` | Historial y controles, visualización de máscaras, matrices, diagramas/barcodes/Betti, descomposición de scores, comparación de variantes, CSV, trazabilidad y log. |

### Flujo recomendado

1. Cargar la misma foto y ejecutar los cinco expertos. TDA/graphons geométricos pueden reutilizar SAM 3, YOLOE o Mask2Former por separado; TDA/graphons semánticos reutilizan SigLIP global o regional (también desde M4).
2. En correspondencia o fusión geométrica, seleccionar las tres inferencias guardadas. Sólo las salidas simples de SAM/YOLOE y Mask2Former son elegibles; un barrido de sensibilidad debe ejecutarse como prueba simple si se desea reutilizar. La alternativa «Nueva imagen» prepara las inferencias necesarias, con conceptos manuales o descubrimiento global. Los conceptos guardados se normalizan como en M4.
3. En fusión semántica elegir la variante de geometría guardada; se ejecutan Qwen regional y SigLIP regional. También se puede reutilizar evidencia regional de un M4/fusión semántica terminados, sin inferencia neuronal nueva.
4. En M4 elegir nueva imagen, tres segmentadores guardados o una variante de geometría guardada. Si se reutilizan máscaras fijas, los pesos del formulario afectan únicamente la fase semántica; las opciones geométricas originales quedan registradas. El flujo de una nueva imagen usa las etapas originales de M4; Annotation Studio conserva su propio modo guiado.

### Interpretación y limitaciones

- Baseline geométrico = 0.85 × acuerdo + 0.15 × soporte alimento/fondo; correspondencia espacial sin ponderación TDA/graphon. Baseline semántico = 0.75 × coseno relativo + 0.15 × voto Qwen + 0.10 × voto segmentadores. Los otros tres casos activan respectivamente TDA, graphons, o ambos; no son modelos entrenados.
- Las cuatro variantes geométricas recalculan descriptores y correspondencias incluso con peso cero. Tiempo de ejecución es el de ese procedimiento, no un benchmark del coste marginal de activar TDA. Las variantes semánticas reutilizan los mismos descriptores.
- Los nombres Rxx no son identificadores estables entre agrupaciones geométricas. Se compara cobertura, solapamiento e IoU de la unión, no etiquetas por ID. El IoU de unión respecto al baseline no es precisión contra verdad de terreno; IoU de dos conjuntos vacíos vale 1 por convención.
- El campo alimento/fondo y su umbral se conservan. Las gráficas de filtración binaria usan distancia firmada; el campo continuo de M2F se analiza con 1 − F (subnivel). Los descriptores topológicos tienen resolución limitada. Las clases esenciales se presentan por separado.
- Los graphons son núcleos escalonados finitos; no hay demostración de convergencia ni métrica de corte. El modo conjunto actual combina scores TDA y graphon, no aplica automáticamente PH sobre la métrica de filas del graphon.
- Las métricas son descriptivas, no calibradas. El siguiente paso científico es evaluación contra anotaciones independientes, ablation de extremo a extremo con geometría cambiante y entrenamiento. No se copian resultados antiguos ni se modifica ningún peso.

Cada página guarda sus propias ejecuciones en `research_lab/outputs/{TDA_geometrica,TDA_semantica,Graphons_geometricos,Graphons_semanticos,Correspondencia_geometrica,Fusion_geometrica,Fusion_semantica,M4_live}/<run_id>/`. `job.json`, `metadata.json`, `options.json`, `execution.log` y los CSV/NPZ/PNG permiten inspeccionar y repetir el trabajo. No se versionan los resultados en Git. Para ejecutar un job desde CLI, desde `research_lab`: `python -m experiments.module_worker --job <ruta-job.json>` (usar un directorio de salida nuevo en el job para no sobrescribir una ejecución).

## Reproducible evidence and subset suites

See [EVIDENCE_AND_ABLATIONS.md](EVIDENCE_AND_ABLATIONS.md) for output schemas, 28 geometric and 39 conditional semantic configurations, figures and reviewed-reference evaluation.

## Output paths (V2)

The numbered protocol names are now the canonical directory names under `research_lab/outputs/experiments/`. Examples elsewhere in this document using old bucket names refer to the legacy layout; those folders are still supported. See [Scientific Store V2](SCIENTIFIC_STORE_V2.md).
