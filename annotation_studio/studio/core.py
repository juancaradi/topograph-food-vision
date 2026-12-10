"""Annotation data model. Masks are native-resolution, boolean and lossless."""
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, shutil, sqlite3, uuid, copy, os, re
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label as cc_label, binary_erosion

COLORS = ['#3B82F6','#A78BFA','#00B894','#F59E0B','#EC4899','#22D3EE','#84CC16','#F87171']

def now(): return datetime.now(timezone.utc).isoformat()
def uid(): return uuid.uuid4().hex
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p, v): Path(p).write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def image_id(im):
    a=np.asarray(im.convert('RGB')); return hashlib.sha256(f'{im.width}x{im.height}:RGB:'.encode()+a.tobytes()).hexdigest()
def load_image(p):
    with Image.open(p) as im: return im.convert('RGB') # same orientation as M4 v0.8

def bbox(m):
    y,x=np.nonzero(m)
    return [int(x.min()),int(y.min()),int(x.max()-x.min()+1),int(y.max()-y.min()+1)] if len(x) else [0,0,0,0]
def rle(m):
    a=np.asarray(m,dtype=np.uint8).ravel(order='F'); changes=np.flatnonzero(np.diff(a))+1
    counts=np.diff(np.r_[0,changes,len(a)]).tolist()
    if len(a) and a[0]: counts.insert(0,0)
    return {'size':list(m.shape),'counts':counts}
def mask_iou(a,b):
    u=np.count_nonzero(a|b);return float(np.count_nonzero(a&b)/u) if u else 1.0

@dataclass
class Region:
    id:str
    name:str
    mask:np.ndarray
    color:str
    geometry_verified:bool=False
    semantic_verified:bool=False
    parents:list=field(default_factory=list)
    evidence:dict=field(default_factory=dict)
    def clone(self): return Region(self.id,self.name,self.mask.copy(),self.color,self.geometry_verified,self.semantic_verified,list(self.parents),copy.deepcopy(self.evidence))
    def record(self):
        return dict(id=self.id,label=self.name,color=self.color,geometry_verified=self.geometry_verified,semantic_verified=self.semantic_verified,parents=self.parents,evidence=self.evidence,area_pixels=int(self.mask.sum()),bbox=bbox(self.mask))

class Document:
    def __init__(self, image, source=None):
        self.image=image.convert('RGB'); self.image_id=image_id(self.image); self.source=str(source or ''); self.source_sha256=digest(source) if source and Path(source).is_file() else None
        self.regions=[]; self.original=[];self.run=None;self.run_manifest={};self.events=[];self.complete=False;self.split='unassigned';self.revision=None;self.dirty=False;self.undo_stack=[];self.redo_stack=[]
    @property
    def shape(self): return (self.image.height,self.image.width)
    def state(self): return ([r.clone() for r in self.regions],self.complete,copy.deepcopy(self.events))
    def restore(self,s): self.regions,self.complete,self.events=s;self.dirty=True
    def checkpoint(self):
        self.undo_stack.append(self.state());self.undo_stack=self.undo_stack[-20:];self.redo_stack.clear()
        while len(self.undo_stack)>1 and sum(r.mask.nbytes for st in self.undo_stack for r in st[0])>128*1024**2:self.undo_stack.pop(0)
    def event(self,action,**details):
        self.events.append(dict(time=now(),action=action,**details));self.complete=False;self.dirty=True
    def undo(self):
        if self.undo_stack:self.redo_stack.append(self.state());self.restore(self.undo_stack.pop());return True
        return False
    def redo(self):
        if self.redo_stack:self.undo_stack.append(self.state());self.restore(self.redo_stack.pop());return True
        return False
    def add(self,name='unknown',mask=None):
        self.checkpoint();r=Region('U'+uid()[:12],name,np.zeros(self.shape,bool) if mask is None else np.asarray(mask,bool).copy(),COLORS[len(self.regions)%len(COLORS)])
        if r.mask.shape!=self.shape:raise ValueError('Máscara no alineada')
        self.regions.append(r);self.event('add',region=r.id);return r
    def get(self,i):return next(r for r in self.regions if r.id==i)
    def delete(self,ids):
        self.checkpoint();self.regions=[r for r in self.regions if r.id not in ids];self.event('delete',regions=list(ids))
    def rename(self,i,name):
        name=' '.join(name.split())
        if not name or len(name)>120:raise ValueError('Etiqueta vacía o demasiado larga')
        r=self.get(i)
        if r.name!=name:self.checkpoint();old=r.name;r.name=name;r.semantic_verified=False;self.event('rename',region=i,old=old,new=name)
    def verify(self,i,geometry,semantic):
        r=self.get(i)
        if geometry and not r.mask.any():raise ValueError('No se puede verificar una máscara vacía')
        if semantic and r.name.casefold() in {'unknown','desconocido','food','english food name','food name','?',''}:raise ValueError('Asigne una etiqueta concreta antes de verificar la semántica')
        self.checkpoint();r.geometry_verified=bool(geometry);r.semantic_verified=bool(semantic);self.event('verify',region=i,geometry=bool(geometry),semantic=bool(semantic))
    def accept(self,ids,name=None,rename_id=None):
        """Atomically confirm reviewed masks and labels. Does not certify image completeness."""
        rs=[self.get(i) for i in dict.fromkeys(ids)]
        if not rs:raise ValueError('Seleccione al menos una región')
        proposed={r.id:(' '.join(name.split()) if name is not None and r.id==rename_id else r.name) for r in rs}
        for r in rs:
            if not r.mask.any():raise ValueError('No se puede aceptar una máscara vacía')
            label=proposed[r.id]
            if len(label)>120 or label.casefold() in {'unknown','desconocido','food','english food name','food name','?',''}:raise ValueError('Asigne una etiqueta concreta antes de aceptar: '+r.name)
        self.checkpoint()
        changes=[]
        for r in rs:
            if r.name!=proposed[r.id]:changes.append(dict(region=r.id,old=r.name,new=proposed[r.id]));r.name=proposed[r.id]
            r.geometry_verified=True;r.semantic_verified=True
        self.event('accept_regions',regions=[r.id for r in rs],label_changes=changes)
    def paint(self,i,points,radius,erase=False,begin=True):
        r=self.get(i)
        if begin:self.checkpoint();self.event('erase' if erase else 'paint',region=i)
        # PIL draws a continuous stroke at native resolution; no resampling of masks.
        im=Image.fromarray(r.mask.astype('uint8')*255);d=ImageDraw.Draw(im);v=0 if erase else 255;rad=max(1,int(radius));pts=[tuple(map(int,p)) for p in points]
        if len(pts)>1:d.line(pts,fill=v,width=2*rad+1)
        for x,y in pts:d.ellipse((x-rad,y-rad,x+rad,y+rad),fill=v)
        r.mask=np.asarray(im)>0;r.geometry_verified=False;r.semantic_verified=False;self.complete=False;self.dirty=True
    def polygon(self,i,points,erase=False):
        if len(points)<3:raise ValueError('Se necesitan al menos tres vértices')
        self.checkpoint();r=self.get(i);im=Image.fromarray(r.mask.astype('uint8')*255);ImageDraw.Draw(im).polygon(points,fill=0 if erase else 255);r.mask=np.asarray(im)>0;r.geometry_verified=False;r.semantic_verified=False;self.event('polygon_subtract' if erase else 'polygon_add',region=i,vertices=[list(p) for p in points])
    def merge(self,ids,name):
        rs=[self.get(i) for i in ids]
        if len(rs)<2:raise ValueError('Seleccione al menos dos regiones')
        if not name.strip():raise ValueError('Etiqueta requerida')
        self.checkpoint();r=Region('U'+uid()[:12],name.strip(),np.logical_or.reduce([x.mask for x in rs]),rs[0].color,parents=list(ids));self.regions=[x for x in self.regions if x.id not in ids]+[r];self.event('merge',regions=list(ids),new=r.id);return r
    def split_region(self,i,points=None,width=2,min_area=1):
        r=self.get(i);m=r.mask.copy()
        if points:
            cut=Image.new('L',(self.shape[1],self.shape[0]));ImageDraw.Draw(cut).line(points,fill=255,width=max(1,int(width)));m &= np.asarray(cut)==0
        labs,n=cc_label(m,structure=np.ones((3,3),int));parts=[labs==k for k in range(1,n+1) if np.count_nonzero(labs==k)>=min_area]
        if len(parts)<2:raise ValueError('El corte no produjo dos componentes. Cruce completamente la región o use separar componentes.')
        self.checkpoint();new=[Region('U'+uid()[:12],r.name,p,COLORS[(len(self.regions)+j)%len(COLORS)],parents=[i]) for j,p in enumerate(parts)]
        self.regions=[x for x in self.regions if x.id!=i]+new;self.event('split',region=i,new=[x.id for x in new],cut=bool(points));return new
    def overlap(self):
        count=np.zeros(self.shape,np.uint16)
        for r in self.regions:count+=r.mask
        return count>1
    def can_complete(self):return all(r.mask.any() and r.geometry_verified and r.semantic_verified for r in self.regions) and not self.overlap().any()
    def set_complete(self,flag):
        if flag and not self.can_complete():raise ValueError('Para completar: todas las regiones deben estar verificadas, no vacías y sin solapamientos.')
        self.checkpoint();self.complete=bool(flag);self.events.append(dict(time=now(),action='complete',value=self.complete));self.dirty=True


def load_m4(run):
    run=Path(run).resolve();meta=read(run/'metadata.json')
    if meta.get('complete') is not True:raise ValueError('La ejecución M4 no está completa. No se importa como predicción final.')
    d=Document(load_image(run/'original.png'),run/'original.png');rows=read(run/'prediction.json')
    with np.load(run/'regions.npz',allow_pickle=False) as z:
        masks=z['masks'];ids=[str(x) for x in z['regions'].tolist()]
    if any(not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',i) for i in ids):raise ValueError('ID de región no válido')
    if masks.shape!=(len(ids),*d.shape) or len(set(ids))!=len(ids) or len(rows)!=len(ids):raise ValueError('Máscaras o IDs M4 inconsistentes')
    by={str(r['region']):r for r in rows}
    if set(by)!=set(ids):raise ValueError('Las etiquetas M4 no coinciden con las máscaras')
    for j,(i,m) in enumerate(zip(ids,masks)):
        rr=by[i];d.regions.append(Region(i,str(rr['label']),np.asarray(m,bool).copy(),COLORS[j%len(COLORS)],parents=[i],evidence=rr))
    d.original=[r.clone() for r in d.regions];d.run=str(run);d.run_manifest={}
    for filename in ('original.png','regions.npz','prediction.json','metadata.json','options.json','groups.json','nodes.npz','nodes.json','geometry_scores.csv','semantic_scores.csv','geometry_candidates.npz','geometry_persistence.npz','geometry_graphons.npz','semantic_graphons.npz','siglip_regions/embeddings.npz','qwen_regions.json','qwen_global.json','siglip_global.json','concepts.json','siglip_regions/prompts.json','siglip_global/rankings.csv','sam3/predictions.csv','yoloe/predictions.csv','mask2former/native_predictions.csv','studio_options.json','concept_review.json','expert/masks.npz','expert/semantic_map.npy','expert/normalized_scores.npz','expert/geometry_proposals.npz','expert/query_diagnostics.csv','expert/raw_logits.npz','mask2former/geometry_proposals.npz','mask2former/query_diagnostics.csv','mask2former/raw_logits.npz','mask2former/semantic_map.npy','mask2former/normalized_scores.npz','mask2former/foreground_score.png','mask2former/food_union.png','expert/foreground_score.png','expert/food_union.png','mask2former/geometry_options.json','expert/geometry_options.json','expert/timing.json'):
        p=run/filename
        if p.is_file():d.run_manifest[filename]=digest(p)
    d.events=[dict(time=now(),action='import_m4',path=str(run),model=meta.get('studio_model','M4'))];d.dirty=True;return d


def overlay(d,opacity=.4,selected=(),original=False,show_overlap=False,only_selected=False):
    a=np.asarray(d.image).copy();rs=d.original if original else d.regions
    if only_selected and selected:rs=[r for r in rs if r.id in selected]
    rs=sorted(rs,key=lambda r:r.id in selected)
    for r in rs:
        color=np.array([int(r.color[j:j+2],16) for j in (1,3,5)])
        a[r.mask]=((1-opacity)*a[r.mask]+opacity*color).astype('uint8')
        edge=r.mask&~binary_erosion(r.mask);a[edge]=[255,255,255] if r.id in selected else color
    if show_overlap and not original:a[d.overlap()]=[255,70,85]
    return Image.fromarray(a)

class Dataset:
    def __init__(self,root):
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True);(self.root/'samples').mkdir(exist_ok=True);self.db=self.root/'dataset.sqlite'
        with self.connect() as c:c.executescript('''CREATE TABLE IF NOT EXISTS images(id TEXT PRIMARY KEY, split TEXT NOT NULL);CREATE TABLE IF NOT EXISTS revisions(id TEXT PRIMARY KEY,image_id TEXT NOT NULL,created TEXT NOT NULL,path TEXT NOT NULL,complete INTEGER NOT NULL,regions INTEGER NOT NULL,parent TEXT,FOREIGN KEY(image_id) REFERENCES images(id));''')
    def connect(self):
        c=sqlite3.connect(self.db);c.row_factory=sqlite3.Row;return c
    def split_for(self,i):
        with self.connect() as c:r=c.execute('SELECT split FROM images WHERE id=?',(i,)).fetchone();return r['split'] if r else 'unassigned'
    def save(self,d,split):
        if split not in ('unassigned','train','val','test'):raise ValueError('Split inválido')
        if d.complete and not d.can_complete():raise ValueError('Revisión completa inválida')
        if any(not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',r.id) for r in d.regions+d.original):raise ValueError('ID de región no válido')
        if any(r.mask.shape!=d.shape for r in d.regions+d.original):raise ValueError('Máscaras desalineadas')
        rev=uid();dest=self.root/'samples'/d.image_id/rev;tmp=dest.with_name('.'+rev+'.tmp');tmp.mkdir(parents=True)
        try:
            d.image.save(tmp/'image.png');(tmp/'masks').mkdir();(tmp/'crops').mkdir();(tmp/'original_masks').mkdir()
            for r in d.regions:
                Image.fromarray(r.mask.astype('uint8')*255).save(tmp/'masks'/f'{r.id}.png')
                if r.mask.any():
                    x,y,w,h=bbox(r.mask);im=np.asarray(d.image);Image.fromarray(np.where(r.mask[...,None],im,127).astype('uint8')).crop((x,y,x+w,y+h)).save(tmp/'crops'/f'{r.id}.png')
            for r in d.original:Image.fromarray(r.mask.astype('uint8')*255).save(tmp/'original_masks'/f'{r.id}.png')
            overlay(d).save(tmp/'overlay.png');Image.fromarray(d.overlap().astype('uint8')*255).save(tmp/'overlap.png')
            created=now();record=dict(schema='topograph.annotation/1',revision=rev,parent_revision=d.revision,image_id=d.image_id,created=created,width=d.image.width,height=d.image.height,source=d.source,source_sha256=d.source_sha256,m4_run=d.run,m4_manifest=d.run_manifest,split=split,complete=d.complete,source_type='human_review',regions=[r.record() for r in d.regions],original_predictions=[r.record() for r in d.original],events=d.events,overlap_pixels=int(d.overlap().sum()))
            write(tmp/'annotation.json',record)
            with self.connect() as c:
                c.execute('BEGIN IMMEDIATE');row=c.execute('SELECT split FROM images WHERE id=?',(d.image_id,)).fetchone()
                if row and row['split'] not in ('unassigned',split):raise ValueError(f'La imagen ya pertenece a {row["split"]}; no puede cambiar de split.')
                c.execute('INSERT INTO images(id,split) VALUES (?,?) ON CONFLICT(id) DO UPDATE SET split=excluded.split',(d.image_id,split))
                os.replace(tmp,dest);c.execute('INSERT INTO revisions VALUES (?,?,?,?,?,?,?)',(rev,d.image_id,created,str(dest.relative_to(self.root)),int(d.complete),len(d.regions),d.revision))
        except Exception:
            shutil.rmtree(tmp,ignore_errors=True);shutil.rmtree(dest,ignore_errors=True);raise
        d.revision=rev;d.split=split;d.dirty=False;return dest
    def history(self):
        with self.connect() as c:return [dict(r) for r in c.execute('SELECT r.*,i.split FROM revisions r JOIN images i ON i.id=r.image_id ORDER BY created DESC')]
    def load(self,path):
        p=Path(path);p=p if p.is_absolute() else self.root/p;v=read(p/'annotation.json');d=Document(load_image(p/'image.png'))
        if d.image_id!=v['image_id']:raise ValueError('Imagen de revisión alterada')
        def regions(rows,folder):
            result=[]
            for r in rows:
                if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',r['id']):raise ValueError('ID de región no válido')
                m=np.asarray(Image.open(p/folder/(r['id']+'.png')).convert('L'))>0
                if m.shape!=d.shape:raise ValueError('Máscara desalineada')
                result.append(Region(r['id'],r['label'],m,r['color'],r['geometry_verified'],r['semantic_verified'],r['parents'],r['evidence']))
            return result
        d.regions=regions(v['regions'],'masks');d.original=regions(v['original_predictions'],'original_masks');d.source=v['source'];d.source_sha256=v.get('source_sha256');d.run=v['m4_run'];d.run_manifest=v['m4_manifest'];d.events=v['events'];d.complete=v['complete'];d.revision=v['revision'];d.split=self.split_for(d.image_id);return d
    def export(self):
        folder=self.root/'exports'/uid();folder.mkdir(parents=True);latest={}
        for r in self.history():latest.setdefault(r['image_id'],r)
        records=[];labels=set()
        for row in latest.values():
            d=self.load(row['path']);p=self.root/row['path'];v=read(p/'annotation.json');usable=d.complete and d.can_complete() and row['split']!='unassigned'
            records.append(dict(image_id=d.image_id,revision=d.revision,split=row['split'],annotation=str((p/'annotation.json').relative_to(self.root)),image=str((p/'image.png').relative_to(self.root)),complete=d.complete,eligible_full=usable,regions=[dict(id=r.id,label=r.name,mask=str((p/'masks'/f'{r.id}.png').relative_to(self.root)),geometry_verified=r.geometry_verified,semantic_verified=r.semantic_verified) for r in d.regions],m4_run=d.run))
            if usable:labels.update(r.name for r in d.regions)
        cats={x:i+1 for i,x in enumerate(sorted(labels))}
        write(folder/'training_manifest.json',dict(schema='topograph.training_manifest/1',dataset_root=str(self.root),created=now(),note='Only complete assigned images in COCO. Partial reviewed regions are flagged in manifest; no implicit background supervision.',samples=records))
        for split in ('train','val','test'):
            images=[];anns=[]
            for rec in records:
                if rec['split']!=split or not rec['eligible_full']:continue
                d=self.load(Path(rec['annotation']).parent);i=len(images)+1;images.append(dict(id=i,file_name=rec['image'],width=d.image.width,height=d.image.height,topograph_image_id=d.image_id))
                for r in d.regions:anns.append(dict(id=len(anns)+1,image_id=i,category_id=cats[r.name],segmentation=rle(r.mask),area=int(r.mask.sum()),bbox=bbox(r.mask),iscrowd=0))
            write(folder/f'coco_{split}.json',dict(images=images,annotations=anns,categories=[dict(id=i,name=n) for n,i in cats.items()]))
        return folder
