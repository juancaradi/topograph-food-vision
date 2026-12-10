import json
from pathlib import Path
import pytest
from lab.core import get_config

def test_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv('TOPOGRAPH_CONFIG', raising=False)
    c=get_config(tmp_path)
    assert c.model_path('sam3') == tmp_path/'models/sam3/sam3.pt'
    assert c.dataset == tmp_path/'data/TopoGraphDataset'

def test_partial_overrides_and_absolute_paths(tmp_path, monkeypatch):
    monkeypatch.delenv('TOPOGRAPH_CONFIG', raising=False)
    ext=tmp_path/'another disk'/'checkpoint.pt'
    (tmp_path/'config.local.json').write_text(json.dumps({'paths':{'models':'external'},'models':{'sam3':str(ext)},'ollama':{'base_url':'http://localhost:12345/','model':'custom:tag'}}))
    c=get_config(tmp_path)
    assert c.model_path('sam3')==ext
    assert c.model_path('yoloe')==tmp_path/'external/yoloe/yoloe-11s-seg.pt'
    assert c.ollama_base_url=='http://localhost:12345'
    assert c.ollama_model=='custom:tag'

def test_explicit_config_and_validation(tmp_path, monkeypatch):
    monkeypatch.setenv('TOPOGRAPH_CONFIG',str(tmp_path/'missing.json'))
    with pytest.raises(FileNotFoundError): get_config(tmp_path)
    p=tmp_path/'alternate.json';p.write_text('{"models":{"typo":"x"}}')
    with pytest.raises(ValueError): get_config(tmp_path,p)
    p.write_text('{"ollama":{"base_url":"http://user:secret@localhost:1234"}}')
    with pytest.raises(ValueError): get_config(tmp_path,p)
    p.write_text('{"models":{"mobileclip":"wrong.ts"}}')
    with pytest.raises(ValueError): get_config(tmp_path,p)


def test_inference_python_keeps_venv_symlink(tmp_path, monkeypatch):
    monkeypatch.delenv('TOPOGRAPH_CONFIG', raising=False)
    target=tmp_path/'system-python'; target.touch()
    executable=tmp_path/'venv-python'
    try: executable.symlink_to(target)
    except OSError: pytest.skip('Symlink unavailable')
    (tmp_path/'config.local.json').write_text(json.dumps({'paths':{'inference_python':'venv-python'}}))
    assert get_config(tmp_path).inference_python==executable
