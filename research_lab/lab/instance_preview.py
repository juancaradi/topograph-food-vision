"""Read and visualize saved instance masks without changing scientific evidence."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from lab.core import COLORS


def segmentation_images(folder, files):
    """Keep generated analytical figures and telemetry out of the food gallery."""
    return [p for p in files if not any(part.lower() in {'figures','telemetry','tensors'}
                                        for part in p.relative_to(folder).parts[:-1])]


def load_instances(folder):
    folder=Path(folder)
    with Image.open(folder/'original.png') as source:
        rgb=np.asarray(source.convert('RGB'))
    with np.load(folder/'masks.npz',allow_pickle=False) as z:
        masks=z['masks']; ids=z['class_ids']; scores=z['confidences']; boxes=z['boxes']; classes=z['classes']
    n=len(masks)
    if masks.shape!=(n,*rgb.shape[:2]) or ids.shape!=(n,) or scores.shape!=(n,) or boxes.shape!=(n,4) or classes.ndim!=1:
        raise ValueError('Dimensiones de imagen, máscaras y metadatos incompatibles.')
    if ids.dtype.kind not in 'iu' or np.any((ids<0)|(ids>=len(classes))):
        raise ValueError('Identificadores de clase inválidos.')
    if not np.isfinite(scores).all() or not np.isfinite(boxes).all():
        raise ValueError('Puntuaciones o cajas no finitas.')
    if masks.dtype.kind not in 'bui' or not np.all((masks==0)|(masks==1)):
        raise ValueError('Las máscaras almacenadas no son binarias.')
    return rgb,masks.astype(bool,copy=False),ids,scores,boxes,classes.astype(str)


def instance_image(data,index,mode):
    rgb,masks,ids,scores,boxes,classes=data
    if not 0<=index<len(masks): raise IndexError('Instancia fuera de rango')
    m=masks[index]; color=COLORS[int(ids[index])%len(COLORS)]
    if mode=='Máscara binaria': return Image.fromarray(m.astype(np.uint8)*255)
    if mode=='Alimento aislado': return Image.fromarray(np.where(m[...,None],rgb,127).astype(np.uint8))
    if mode=='Recorte aislado':
        image=Image.fromarray(np.where(m[...,None],rgb,127).astype(np.uint8))
        ys,xs=np.nonzero(m)
        if len(xs): return image.crop((max(0,int(xs.min())-4),max(0,int(ys.min())-4),min(image.width,int(xs.max())+5),min(image.height,int(ys.max())+5)))
        return image
    if mode not in ('Superposición','Superposición con etiqueta'): raise ValueError('Vista desconocida')
    overlay=rgb.copy(); overlay[m]=(.55*rgb[m]+.45*np.asarray(color)).astype(np.uint8)
    image=Image.fromarray(overlay)
    if mode=='Superposición con etiqueta':
        # Drawing uses the recorded detector box; mask pixels remain unchanged.
        x0,y0,x1,y1=map(float,boxes[index]); draw=ImageDraw.Draw(image)
        if x1>=x0 and y1>=y0: draw.rectangle((x0,y0,x1,y1),outline=color,width=2)
        draw.text((max(0,x0),max(0,y0-12)),f'{classes[ids[index]]} #{index} {scores[index]:.4f}',fill='white',stroke_width=1,stroke_fill='black')
    return image
