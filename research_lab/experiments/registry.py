"""Stable experiment IDs; engine names and artifact buckets remain independent."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Experiment:
    id: str
    slug: str
    title: str
    engine: str
    bucket: str
    neural: bool = False

    @property
    def script(self):
        return f'exp_{self.id}_{self.slug}'

    def identity(self):
        return {'experiment_id': self.id, 'experiment_name': self.slug,
                'experiment_title': self.title, 'protocol': 'experiments.protocols.'+self.script}

EXPERIMENTS = (
    Experiment('001','sam3_image_segmentation','SAM 3 · Segmentación de imagen','SAM 3','SAM_3',True),
    Experiment('002','yoloe_image_segmentation','YOLOE · Segmentación y sensibilidad','YOLOE','YOLOE',True),
    Experiment('003','mask2former_food_foreground','Mask2Former · Alimento y fondo','Mask2Former','Mask2Former',True),
    Experiment('004','qwen4_food_recognition','Qwen 4 · Reconocimiento alimentario','Qwen-VL','Qwen-VL',True),
    Experiment('005','siglip2_semantic_analysis','SigLIP 2 · Análisis semántico','SigLIP 2','SigLIP_2',True),
    Experiment('006','geometric_persistent_homology','TDA geométrica','tda_geometry','TDA_geometrica'),
    Experiment('007','semantic_persistent_homology','TDA semántica','tda_semantic','TDA_semantica'),
    Experiment('008','geometric_graphon_analysis','Graphons geométricos','graphon_geometry','Graphons_geometricos'),
    Experiment('009','semantic_graphon_analysis','Graphons semánticos','graphon_semantic','Graphons_semanticos'),
    Experiment('010','cross_expert_region_correspondence','Correspondencia de regiones','correspondence','Correspondencia_geometrica'),
    Experiment('011','geometric_fusion_ablation','Fusión geométrica · Ablaciones','fusion_geometry','Fusion_geometrica'),
    Experiment('012','semantic_fusion_ablation','Fusión semántica · Ablaciones','fusion_semantic','Fusion_semantica'),
    Experiment('013','m4_full_image_fusion','M4 · Fusión integral','m4','M4_live'),
)
BY_ID = {e.id:e for e in EXPERIMENTS}
BY_ENGINE = {e.engine:e for e in EXPERIMENTS}

def identity(engine):
    return BY_ENGINE[engine].identity() if engine in BY_ENGINE else {}

def navigation_label(engine,label=None):
    e=BY_ENGINE.get(engine)
    return f'{e.id} · {label or e.title}' if e else (label or engine)
