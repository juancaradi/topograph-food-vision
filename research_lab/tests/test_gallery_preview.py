"""Regression tests for read-only historical image rendering."""
import io
import os
from pathlib import Path
import hashlib
import pytest
from PIL import Image
from lab.image_preview import preview_png, preview_html


def test_preview_bounds_and_original_bytes(tmp_path):
    path=tmp_path/'mask.png'
    Image.new('RGB',(2400,1200),'red').save(path)
    original=hashlib.sha256(path.read_bytes()).digest()
    data=preview_png(path,400)
    with Image.open(io.BytesIO(data)) as preview:
        assert preview.format=='PNG'
        assert preview.size==(400,200)
        assert preview.getpixel((100,100))==(255,0,0)
    assert hashlib.sha256(path.read_bytes()).digest()==original


def test_preview_accepts_small_and_transparent_masks(tmp_path):
    path=tmp_path/'mask.png'
    Image.new('RGBA',(20,10),(1,2,3,0)).save(path)
    with Image.open(io.BytesIO(preview_png(path,400))) as preview:
        assert preview.size==(20,10)
        assert preview.mode=='RGBA'
        assert preview.getpixel((0,0))==(1,2,3,0)


def test_preview_reports_invalid_file(tmp_path):
    path=tmp_path/'broken.png'; path.write_bytes(b'not a PNG')
    with pytest.raises(OSError): preview_png(path)
    with pytest.raises(OSError): preview_png(tmp_path/'missing.png')
    with pytest.raises(ValueError): preview_png(path,0)
    with pytest.raises(ValueError): preview_png(tmp_path/'array.npz')


def test_html_uses_png_and_escapes_label(tmp_path):
    path=tmp_path/'original.png'; Image.new('RGB',(3,3)).save(path)
    html=preview_html(preview_png(path),'a" onerror="bad <b>')
    assert 'data:image/png;base64,' in html
    assert 'onerror=&quot;' in html
    assert '" onerror="' not in html and '<b>' not in html


def _app_test(folder):
    pytest.importorskip('streamlit')
    pytest.importorskip('plotly')
    from streamlit.testing.v1 import AppTest
    source=f'''from pathlib import Path
from lab.styles import apply
from lab.views import results
apply()
results(Path({str(folder)!r}), 'SAM 3')
'''
    return AppTest.from_string(source,default_timeout=30).run()


def _preview_count(at):
    return sum('data:image/png;base64,' in str(m.value) for m in at.markdown)


def test_gallery_lazy_render_and_navigation(tmp_path):
    pytest.importorskip('streamlit')
    pytest.importorskip('plotly')
    import numpy as np
    from lab.core import mask_bundle
    im=Image.new('RGB',(40,30),'white'); im.save(tmp_path/'original.png')
    m=np.zeros((1,30,40),bool); m[0,2:10,3:14]=True
    mask_bundle(tmp_path,im,['rice'],m,[0],[.9],[[3,2,14,10]])
    at=_app_test(tmp_path)
    assert not at.exception
    assert _preview_count(at)==1
    assert len(at.dataframe)>=1
    selector=next(w for w in at.selectbox if w.label=='Imagen')
    assert selector.value=='segmentation_labels.png'
    assert not any('figures/' in str(x) for x in selector.options)
    next(w for w in at.button if w.label=='Siguiente ›').click().run()
    assert not at.exception
    assert next(w for w in at.selectbox if w.label=='Imagen').value!='segmentation_labels.png'
    next(w for w in at.checkbox if w.label=='Comparar dos imágenes').check().run()
    assert not at.exception and _preview_count(at)==3
    next(w for w in at.checkbox if w.label=='Mostrar miniaturas').check().run()
    assert not at.exception and 3<_preview_count(at)<=11
    # A damaged preview is reported; the predictions remain available.
    (tmp_path/'segmentation_labels.png').write_bytes(b'invalid')
    next(w for w in at.selectbox if w.label=='Imagen').select('segmentation_labels.png').run()
    assert not at.exception and len(at.error)>=1 and len(at.dataframe)>=1


def test_actual_sam3_history_when_requested():
    """Optional replay of real artifacts, with zero model inference."""
    location=os.getenv('TOPOGRAPH_TEST_SAM3_RUN')
    if not location: pytest.skip('Set TOPOGRAPH_TEST_SAM3_RUN to replay a real SAM3 run')
    folder=Path(location).resolve()
    assert (folder/'predictions.csv').is_file() and (folder/'segmentation_labels.png').is_file()
    at=_app_test(folder)
    assert not at.exception and not at.error
    assert _preview_count(at)==1 and len(at.dataframe)>=1
    assert not any('figures/' in str(x) for x in next(w for w in at.selectbox if w.label=='Imagen').options)
    from lab.instance_preview import load_instances
    import numpy as np
    data=load_instances(folder)
    if len(data[1]):
        next(w for w in at.radio if w.label=='Evidencia visual').set_value('Instancias individuales').run()
        c=int(np.argmax(np.bincount(data[2],minlength=len(data[5]))))
        next(w for w in at.selectbox if w.label=='Alimento').select(c).run()
        assert not at.exception and not at.error and _preview_count(at)==1
        ids=np.flatnonzero(data[2]==c)
        assert len(next(w for w in at.selectbox if w.label=='Instancia').options)==len(ids)
        if len(ids)>1:
            next(w for w in at.button if w.label=='Instancia siguiente ›').click().run()
            assert not at.exception and next(w for w in at.selectbox if w.label=='Instancia').value==int(ids[1])


def test_instance_view_navigation_and_separation(tmp_path):
    from test_instance_preview import fixture_run
    fixture_run(tmp_path)
    at=_app_test(tmp_path)
    assert not at.exception
    assert not any('figures/' in str(x) for x in next(w for w in at.selectbox if w.label=='Imagen').options)
    next(w for w in at.radio if w.label=='Evidencia visual').set_value('Instancias individuales').run()
    next(w for w in at.selectbox if w.label=='Alimento').select(1).run()
    assert not at.exception and not at.error
    assert next(w for w in at.selectbox if w.label=='Instancia').value==1
    next(w for w in at.button if w.label=='Instancia siguiente ›').click().run()
    assert not at.exception and next(w for w in at.selectbox if w.label=='Instancia').value==2
    next(w for w in at.radio if w.label=='Vista de instancia').set_value('Máscara binaria').run()
    assert not at.exception and _preview_count(at)==1
    next(w for w in at.checkbox if w.label=='Mostrar miniaturas de instancias').check().run()
    assert not at.exception and _preview_count(at)==3
