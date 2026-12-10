"""Regression checks for individual masks and separate food/analytics galleries."""
import hashlib
import io
import numpy as np
import pytest
from PIL import Image
from lab.core import mask_bundle
from lab.history import images
from lab.instance_preview import load_instances, instance_image, segmentation_images
from lab.image_preview import preview_image_png


def fixture_run(folder):
    im=Image.new('RGB',(40,30),(240,210,150)); im.save(folder/'original.png')
    m=np.zeros((3,30,40),bool)
    m[0,2:8,3:9]=True; m[1,10:15,12:19]=True; m[2,20:27,25:33]=True
    mask_bundle(folder,im,['rice','red beans'],m,[0,1,1],[.9,.7,.4],[[3,2,9,8],[12,10,19,15],[25,20,33,27]])
    (folder/'figures').mkdir(); im.save(folder/'figures'/'area.png')
    return m


def test_food_gallery_excludes_analytics(tmp_path):
    fixture_run(tmp_path)
    paths=segmentation_images(tmp_path,images(tmp_path))
    assert tmp_path/'segmentation_labels.png' in paths
    assert tmp_path/'masks'/'001_mask.png' in paths
    assert tmp_path/'figures'/'area.png' not in paths


def test_individual_instances_exact_and_read_only(tmp_path):
    m=fixture_run(tmp_path)
    before={p:hashlib.sha256(p.read_bytes()).digest() for p in tmp_path.rglob('*') if p.is_file()}
    data=load_instances(tmp_path)
    assert np.flatnonzero(data[2]==1).tolist()==[1,2]
    for i in (1,2):
        assert np.array_equal(np.asarray(instance_image(data,i,'Máscara binaria'))>0,m[i])
        iso=np.asarray(instance_image(data,i,'Alimento aislado'))
        assert np.all(iso[~m[i]]==127) and np.array_equal(iso[m[i]],data[0][m[i]])
        assert instance_image(data,i,'Recorte aislado').width<40
        assert instance_image(data,i,'Superposición con etiqueta').size==(40,30)
        assert np.array_equal(np.asarray(instance_image(data,i,'Superposición'))[~m[i]],data[0][~m[i]])
        with Image.open(io.BytesIO(preview_image_png(instance_image(data,i,'Máscara binaria'),10,nearest=True))) as preview:
            assert set(np.unique(np.asarray(preview)))<={0,255}
    assert before=={p:hashlib.sha256(p.read_bytes()).digest() for p in tmp_path.rglob('*') if p.is_file()}


def test_invalid_instance_alignment(tmp_path):
    fixture_run(tmp_path)
    Image.new('RGB',(41,30)).save(tmp_path/'original.png')
    with pytest.raises(ValueError,match='Dimensiones'): load_instances(tmp_path)
