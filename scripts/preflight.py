"""Inspect local files and Ollama, without loading any model or downloading."""
from pathlib import Path
import importlib.util
import json
import sys
import urllib.request
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from topograph_config import get_config
cfg=get_config()
required=[cfg.model_path(k) for k in ('sam3','yoloe','mobileclip')]+[cfg.model_path(k)/name for k in ('mask2former','siglip2') for name in ('config.json','model.safetensors')]
optional=[cfg.model_path('yoloe_prompt_free')]
failed=[]
for p in required+optional:
    ok=p.is_file() and p.stat().st_size>0
    print(('OK' if ok else 'MISSING (optional)' if p in optional else 'MISSING'),p)
    if not ok and p in required:failed.append(str(p))
for name in ['torch','transformers','ultralytics','clip','sentencepiece','streamlit','gudhi','ripser']:
    ok=importlib.util.find_spec(name) is not None; print('OK' if ok else 'MISSING',name)
    if not ok:failed.append(name)
try:
    with urllib.request.urlopen(cfg.ollama_base_url+'/api/tags',timeout=4) as r: names=[m['name'] for m in json.load(r)['models']]
    ok=cfg.ollama_model in names; print('Ollama model',cfg.ollama_model, 'installed' if ok else 'missing')
    if not ok:failed.append('Qwen 4')
except Exception as exc:print('Ollama unavailable:',exc);failed.append('Ollama')
print('Preflight checks file presence/import availability, not inference or integrity.')
sys.exit(bool(failed))
