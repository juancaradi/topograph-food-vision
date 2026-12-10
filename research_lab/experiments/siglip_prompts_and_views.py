"""005: region/text embeddings and context sensitivity, on fixed SAM3 proposals."""
import numpy as np
from PIL import Image

# Fixed candidate bank shared by all views. Reference labels are not used
# to select candidates per region. This is a diagnostic, not blind discovery.
BANK = {
    'rice': ['rice', 'cooked white rice', 'steamed white rice'],
    'beans': ['beans', 'cooked red beans', 'stewed kidney beans'],
    'fried plantain': ['fried plantain', 'fried ripe plantain', 'caramelized sweet plantain'],
    'egg': ['egg', 'fried egg', 'sunny-side-up egg'],
    'steak': ['steak', 'grilled beef', 'cooked beef steak'],
    'sausage': ['sausage', 'fried sausage', 'grilled sausage'],
    'banana': ['banana', 'ripe banana', 'banana slices'],
    'french fries': ['french fries', 'fried potatoes', 'potato fries'],
    'carrot': ['carrot', 'cooked carrot', 'carrot slices'],
    'peanut': ['peanuts', 'roasted peanuts', 'peanut kernels'],
    'peanut butter': ['peanut butter', 'peanut spread', 'creamy peanut butter'],
    'rice cake': ['rice cake', 'fried rice cake', 'round rice cake'],
    'cupcake': ['cupcake', 'frosted cupcake', 'small cake'],
    'orange': ['orange fruit', 'orange slices', 'peeled orange'],
    'walnut': ['walnut', 'walnut kernels', 'walnut pieces'],
    'lemon': ['lemon', 'lemon slices', 'lemon wedges'],
    'chicken': ['chicken', 'cooked chicken', 'fried chicken'],
    'bread': ['bread', 'bread roll', 'toasted bread'],
    'arepa': ['arepa', 'corn arepa', 'grilled corn cake'],
    'avocado': ['avocado', 'avocado slices', 'ripe avocado'],
    'plate': ['empty plate', 'ceramic plate', 'white dinner plate'],
}
REF = {'red beans': 'beans'}

def make_views(image, masks, labels):
    rgb = np.asarray(image)
    h, w = rgb.shape[:2]
    views = [('global', 'global', '', image.copy(), None)]
    for i, (mask, label) in enumerate(zip(masks, labels)):
        mask = mask > 0
        ys, xs = np.where(mask)
        if not xs.size:
            continue
        x0,y0,x1,y1 = int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1
        pad = max(2, round(.10 * max(x1-x0, y1-y0)))
        box = (max(0,x0-pad), max(0,y0-pad), min(w,x1+pad), min(h,y1+pad))
        crop = image.crop(box)
        scale = max(1, 224 / max(crop.size))
        def enlarge(im):
            return im.resize(tuple(round(v*scale) for v in im.size), Image.Resampling.BICUBIC) if scale > 1 else im
        isolated = np.where(mask[...,None], rgb, 127).astype(np.uint8)
        contextual = np.where(mask[...,None], rgb, np.round(.35*rgb+.65*127)).astype(np.uint8)
        # Full frame, pixels outside region faded: preserves some context.
        region = f'R{i:02d}'
        views.extend([
            (region,'crop',label,enlarge(crop),box),
            (region,'isolated',label,enlarge(Image.fromarray(isolated).crop(box)),box),
            (region,'contextual',label,Image.fromarray(contextual),(0,0,w,h)),
        ])
    if len(views)==1: raise ValueError('No nonempty masks')
    return views
