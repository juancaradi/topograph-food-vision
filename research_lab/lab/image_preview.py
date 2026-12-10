"""Bounded, read-only previews for scientific artifacts (no model imports)."""
import base64
import io
from html import escape
from pathlib import Path
from PIL import Image

IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp'}


def preview_png(path, max_edge=1400):
    """Validate and decode locally, resize only the display copy, never source evidence."""
    if not 1 <= max_edge <= 2048:
        raise ValueError('Invalid preview size')
    path = Path(path)
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError('Unsupported preview format')
    with Image.open(path) as image:
        image.load()
        return preview_image_png(image,max_edge)


def preview_image_png(image,max_edge=1400,*,nearest=False):
    if not 1 <= max_edge <= 2048:
        raise ValueError('Invalid preview size')
    image = image.convert('RGBA' if 'A' in image.getbands() or 'transparency' in image.info else 'RGB')
    image.thumbnail((max_edge,max_edge),Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS)
    result=io.BytesIO()
    image.save(result,format='PNG')
    return result.getvalue()


def preview_html(data, label):
    # A bounded, locally decoded PNG data URI avoids the Streamlit media-file endpoint.
    uri = base64.b64encode(data).decode('ascii')
    return f'<img src="data:image/png;base64,{uri}" alt="{escape(str(label), quote=True)}" style="display:block;width:100%;height:auto;object-fit:contain;border-radius:12px;">'
