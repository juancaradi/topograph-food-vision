"""Machine-local configuration. No model loads, downloads or network calls."""
import argparse
import copy
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

DEFAULTS = {'paths': {'models': 'models', 'dataset': 'data/TopoGraphDataset', 'inference_python': None}, 'models': {'sam3': 'sam3/sam3.pt', 'yoloe': 'yoloe/yoloe-11s-seg.pt', 'yoloe_prompt_free': 'yoloe/yoloe-11s-seg-pf.pt', 'mobileclip': 'yoloe/mobileclip_blt.ts', 'mask2former': 'mask2former/foodseg103/mask2former', 'siglip2': 'siglip2/siglip2-base-patch16-224'}, 'ollama': {'executable': None, 'models_directory': None, 'base_url': 'http://127.0.0.1:11434', 'model': 'qwen4:35b-a3b-q4_K_M'}}


def project_root():
    if os.environ.get('TOPOGRAPH_HOME'):
        return Path(os.environ['TOPOGRAPH_HOME']).expanduser().resolve()
    if not getattr(sys, 'frozen', False):
        return Path(__file__).resolve().parent
    home = Path(sys.executable).resolve().parent
    for p in (home, *home.parents):
        if (p / 'research_lab' / 'experiments' / 'm4_image_fusion.py').is_file():
            return p
    return home


def _merge(defaults, supplied, prefix=''):
    if not isinstance(supplied, dict):
        raise ValueError(f'{prefix or "config"} must be an object')
    for key, val in supplied.items():
        name = prefix + key
        if key not in defaults:
            raise ValueError(f'Unknown configuration key: {name}')
        if isinstance(defaults[key], dict):
            _merge(defaults[key], val, name + '.')
        else:
            if val is None and defaults[key] is None:
                continue
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f'{name} must be a nonempty string')
            defaults[key] = val


def _path(value, base, *, follow_symlinks=True):
    p = Path(os.path.expandvars(value)).expanduser()
    p = p if p.is_absolute() else base / p
    return p.resolve() if follow_symlinks else Path(os.path.abspath(p))


class Config:
    def __init__(self, root=None, file=None):
        self.root = Path(root).resolve() if root is not None else project_root()
        self.file = _path(str(file or os.environ.get('TOPOGRAPH_CONFIG') or 'config.local.json'), self.root)
        d = copy.deepcopy(DEFAULTS)
        if self.file.is_file():
            _merge(d, json.loads(self.file.read_text(encoding='utf-8-sig')))
        elif file or os.environ.get('TOPOGRAPH_CONFIG'):
            raise FileNotFoundError(self.file)
        self.models_directory = _path(d['paths']['models'], self.root)
        self.dataset = _path(d['paths']['dataset'], self.root)
        self.inference_python = _path(d['paths']['inference_python'] or ('.venv/Scripts/python.exe' if os.name == 'nt' else '.venv/bin/python'), self.root, follow_symlinks=False)
        self.models = {k: _path(v, self.models_directory) for k,v in d['models'].items()}
        # Ultralytics opens this exact basename in the working directory.
        if self.models['mobileclip'].name != 'mobileclip_blt.ts':
            raise ValueError('models.mobileclip must retain the filename mobileclip_blt.ts')
        o = d['ollama']
        self.ollama_executable = _path(o['executable'], self.root) if o['executable'] else None
        self.ollama_models_directory = _path(o['models_directory'], self.root) if o['models_directory'] else None
        self.ollama_base_url = o['base_url'].rstrip('/')
        u = urlsplit(self.ollama_base_url)
        if u.scheme not in ('http','https') or not u.hostname or u.username or u.password or u.path or u.query or u.fragment:
            raise ValueError('ollama.base_url must be an HTTP(S) origin without credentials or path')
        _ = u.port
        self.ollama_model = o['model']

    def model_path(self, key):
        return self.models[key]

    def as_dict(self):
        return {'root':str(self.root),'file':str(self.file),'paths':{'models':str(self.models_directory),'dataset':str(self.dataset),'inference_python':str(self.inference_python)},'models':{k:str(v) for k,v in self.models.items()},'ollama':{'executable':str(self.ollama_executable) if self.ollama_executable else None,'models_directory':str(self.ollama_models_directory) if self.ollama_models_directory else None,'base_url':self.ollama_base_url,'model':self.ollama_model}}


def get_config(root=None, file=None):
    return Config(root, file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='Print resolved configuration as JSON')
    args = parser.parse_args()
    print(json.dumps(get_config().as_dict(), indent=2, ensure_ascii=True))
