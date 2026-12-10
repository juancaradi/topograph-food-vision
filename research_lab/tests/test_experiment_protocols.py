from pathlib import Path
import importlib
import pytest
from experiments.registry import EXPERIMENTS,BY_ID,identity,navigation_label
from experiments.protocols.cli import parser_for,build_job
from experiments.module_worker import MODULES
from lab.core import dump


def test_registry_matches_engines_and_scripts():
    assert [e.id for e in EXPERIMENTS]==[f'{i:03d}' for i in range(1,14)]
    assert len({e.script for e in EXPERIMENTS})==13
    for e in EXPERIMENTS:
        assert e.bucket==(e.engine.replace(' ','_') if e.neural else MODULES[e.engine])
        assert identity(e.engine)['experiment_id']==e.id
        assert navigation_label(e.engine).startswith(e.id+' · ')
        assert callable(importlib.import_module('experiments.protocols.'+e.script).main)


def test_fresh_jobs_for_every_protocol(tmp_path):
    image=tmp_path/'image.png';image.touch()
    for e in EXPERIMENTS:
        a=parser_for(e).parse_args(['--image',str(image)])
        job=build_job(e,a)
        assert job['image']==str(image)
        if e.neural:assert job['model']==e.engine and job['task']=='single'
        else:assert job['module']==e.engine and job['mode']=='fresh'
    e=BY_ID['003'];assert build_job(e,parser_for(e).parse_args(['--image',str(image)]))['options']['size']==384


def test_options_and_subtasks(tmp_path):
    im=tmp_path/'image.png';im.touch();opts=tmp_path/'opts.json';dump(opts,{'confidence':.12,'size':512})
    e=BY_ID['002'];job=build_job(e,parser_for(e).parse_args(['--image',str(im),'--task','sensitivity','--concepts','rice,egg','--options',str(opts)]));assert job['task']=='sensitivity' and job['options']['confidence']==.12 and job['options']['concepts']==['rice','egg']
    e=BY_ID['004'];args=parser_for(e).parse_args(['--image',str(im),'--task','semantics_to_geometry','--queries','004C'])
    with pytest.raises(ValueError,match='004A'):build_job(e,args)


def test_reuse_modes_and_input_conflicts(tmp_path):
    e=BY_ID['006'];p=parser_for(e);j=build_job(e,p.parse_args(['--source-run',str(tmp_path),'--expert','mask2former']));assert j['mode']=='saved' and j['expert']=='mask2former'
    with pytest.raises(ValueError,match='exactly one'):build_job(e,p.parse_args(['--source-run',str(tmp_path),'--image',str(tmp_path)]))
    e=BY_ID['011'];p=parser_for(e)
    with pytest.raises(ValueError,match='All three'):build_job(e,p.parse_args(['--sam3-run',str(tmp_path)]))
    j=build_job(e,p.parse_args(sum(([f'--{k}-run',str(tmp_path)] for k in ('sam3','yoloe','mask2former')),[])));assert j['mode']=='experts'
    e=BY_ID['013'];j=build_job(e,parser_for(e).parse_args(['--geometry-run',str(tmp_path),'--variant','tda']));assert j['mode']=='geometry_run' and j['variant']=='tda'
