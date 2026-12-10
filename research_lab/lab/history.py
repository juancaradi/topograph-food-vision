"""Read historic and fresh artifacts without loading neural models."""
from pathlib import Path
import numpy as np
import pandas as pd
from lab.core import ROOT,read

def list_runs(model):
    from experiments.scientific_store import run_dirs
    return [(p.name,p,'Ejecución local · '+p.parent.name) for p in run_dirs(ROOT/'outputs',model.replace(' ','_')) if (p/'metadata.json').is_file()]


def images(p):
    return sorted((f for f in p.rglob('*') if f.is_file() and f.suffix.lower() in ('.png','.jpg','.jpeg','.webp')),key=lambda f:(0 if f.stem=='original' else 1 if f.stem.startswith('segmentation') else 2,str(f.relative_to(p))))

def table(p):
    try: return pd.read_csv(p)
    except pd.errors.EmptyDataError: return pd.DataFrame()

def compare_agreement(folder):
    df=table(folder/'results.csv'); ref='sam3_reference' if 'sam3_reference' in df else 'reference'; pred='food' if 'food' in df else 'prediction'
    if not len(df) or ref not in df or pred not in df: return pd.DataFrame()
    normalize=lambda x: {'red beans':'beans','fried egg':'egg','white rice':'rice'}.get(str(x).strip().lower(),str(x).strip().lower())
    df=df.copy(); df['exact_or_alias_agreement']=[normalize(a)==normalize(b) for a,b in zip(df[ref],df[pred])]; return df
