import numpy as np
from PIL import Image
from lab.core import read,mask_bundle,load_regions
from experiments.qwen_siglip_image_recognition import bank_for

def test_bundle(tmp_path):
    im=Image.new('RGB',(16,12)); m=np.zeros((2,12,16),bool); m[0,:5,:5]=1; m[1,3:7,3:7]=1
    mask_bundle(tmp_path,im,['a','b','c'],m,[0,1],[.8,.7],[[0,0,5,5],[3,3,7,7]])
    a,n=load_regions(tmp_path,im); assert n==['a','b','c']; assert a.sum()==41 and a.any(0).sum()==37
    assert read(tmp_path/'coverage.json')['conflicting_pixels']==4

def test_empty(tmp_path):
    im=Image.new('RGB',(16,12)); a,n=mask_bundle(tmp_path,im,[],[],[],[],[]); assert a.shape==(0,12,16); assert read(tmp_path/'coverage.json')['instances']==0

def test_bank():
    assert len(bank_for({'catalog':'diagnostic'}))==21
    assert len(bank_for({'catalog':'vocabulary'}))>=100
    assert bank_for({'catalog':'custom','families':'rice: rice, cooked rice\negg'})=={'rice':['rice','cooked rice'],'egg':['egg']}


def test_empty_history(tmp_path,monkeypatch):
    import lab.history as h
    monkeypatch.setattr(h,'ROOT',tmp_path)
    assert h.list_runs('SAM 3')==[]

def test_compare_fresh_masks(tmp_path):
    from lab.compare import compare_masks
    import pytest
    a,b=tmp_path/'a',tmp_path/'b';a.mkdir();b.mkdir()
    im=Image.new('RGB',(4,4));m=np.ones((1,4,4),bool)
    for folder in (a,b):
        im.save(folder/'original.png')
        np.savez_compressed(folder/'class_masks.npz',masks=m,classes=np.array(['rice']))
    assert compare_masks(a,b)[0]['IoU']==1
    Image.new('RGB',(4,4),'red').save(b/'original.png')
    with pytest.raises(ValueError,match='misma imagen'):compare_masks(a,b)
