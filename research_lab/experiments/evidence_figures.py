"""Rebuild publication figures from saved evidence, not neural inference."""
import csv,html,re,hashlib
import numpy as np
from pathlib import Path
from lab.core import dump


def export(out,limit=60):
    out=Path(out);folder=out/'figures';folder.mkdir(exist_ok=True);entries=[];skipped=[];errors=[]
    if limit<0:dump(folder/'index.json',{'figures':[],'disabled':True});return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def draw(name,fn):
        if limit and len(entries)>=limit:skipped.append(name);return
        token=re.sub('[^a-zA-Z0-9_-]+','_',name)[:95]+'_'+hashlib.sha256(name.encode()).hexdigest()[:9];fig=None
        try:
            fig=fn();fig.suptitle(name,fontsize=9);fig.tight_layout();fig.savefig(folder/(token+'.png'),dpi=130);fig.savefig(folder/(token+'.svg'));entries.append({'source':name,'png':token+'.png','svg':token+'.svg'})
        except Exception as e:errors.append({'source':name,'error':str(e)})
        finally:
            if fig is not None:plt.close(fig)
    def ph(a):
        fig,axs=plt.subplots(1,3,figsize=(10,3.2));finite=a[np.isfinite(a[:,1])];vals=a[np.isfinite(a)];lo=float(vals.min()) if vals.size else 0.;hi=float(vals.max()) if vals.size else 1.;hi=hi+max(.01,(hi-lo)*.1);d=np.where(np.isinf(a[:,1]),hi,a[:,1]);axs[0].scatter(a[:,0],d,s=12);axs[0].plot([lo,hi],[lo,hi],'--');axs[0].set(xlabel='Birth',ylabel='Death',title='Persistence (∞ at top)');axs[1].hlines(np.arange(len(a)),a[:,0],d);axs[1].set(title='Barcode (∞ clipped)',xlabel='Filtration');x=np.linspace(lo,hi,160);axs[2].step(x,((a[:,0,None]<=x)&(a[:,1,None]>x)).sum(0),where='post');axs[2].set(title='Betti curve',xlabel='Filtration');return fig
    def heat(a):
        fig,ax=plt.subplots(figsize=(5,4));fig.colorbar(ax.imshow(a,aspect='auto',interpolation='nearest'),ax=ax);return fig
    def line(x,y,label,kind='line'):
        fig,ax=plt.subplots(figsize=(7,3.5));ax.plot(x,y) if kind=='line' else ax.bar(x,y);ax.set_ylabel(label);ax.tick_params(axis='x',labelrotation=45);return fig
    # Prioritize resource telemetry and aggregate metrics before hundreds of per-family charts.
    files=[p for p in sorted(out.rglob('*')) if p.is_file() and folder not in p.parents]
    for p in files:
        if p.name not in ('ablation.csv','subset_ablation.csv','timing.csv','resources.csv','predictions.csv','native_predictions.csv','region_metrics.csv','semantic_metrics.csv','semantic_scores.csv','geometry_scores.csv','rankings.csv','prediction.csv'):continue
        try:
            with p.open(encoding='utf8') as f:rows=list(csv.DictReader(f))
            if not rows:continue
            labels=[str(r.get('variant') or r.get('category') or r.get('class_name') or r.get('region') or i) for i,r in enumerate(rows)]
            for col in ('host_cpu_pct','host_ram_mib','worker_tree_rss_mib','ollama_processes_rss_mib','gpu0_util_pct','gpu0_vram_used_mib','wall_s','coverage_pct','area_pixels','max_confidence','mean_cosine','score','union_iou_vs_baseline','changed_labels_vs_baseline','H0_total','H1_total','kernel_mean'):
                rr=[(i,float(r[col])) for i,r in enumerate(rows) if r.get(col) not in (None,'')]
                if not rr:continue
                if p.name=='resources.csv':x=[float(rows[i]['elapsed_s']) for i,_ in rr];kind='line'
                else:x=[labels[i] for i,_ in rr] if len(rr)<=30 else [i for i,_ in rr];kind='bar' if len(rr)<=30 else 'line'
                draw(p.relative_to(out).as_posix()+':'+col,lambda x=x,rr=rr,col=col,kind=kind:line(x,[v for _,v in rr],col,kind))
        except Exception as e:errors.append({'source':str(p.relative_to(out)),'error':str(e)})
    for p in files:
        if p.name not in ('analysis_arrays.npz','geometry_persistence.npz','geometry_graphons.npz','semantic_graphons.npz','similarities.npz','joint_distances.npy','class_overlap_matrix.npy','foreground.npy'):continue
        try:
            if p.suffix=='.npy':draw(str(p.relative_to(out)),lambda p=p:heat(np.load(p,allow_pickle=False)));continue
            with np.load(p,allow_pickle=False) as z:
                for k in z.files:
                    name=str(p.relative_to(out))+':'+k
                    if re.search(r'_H[01]$',k):draw(name,lambda k=k:ph(z[k]))
                    elif re.search(r'_W$|_row_distances$|_seed\d+$',k) or k in ('cosine','logits','sigmoid_scores','class_cosine','class_mean_sigmoid'):draw(name,lambda k=k:heat(z[k]))
        except Exception as e:errors.append({'source':str(p.relative_to(out)),'error':str(e)})
    dump(folder/'index.json',{'figures':entries,'skipped_due_to_limit':skipped,'errors':errors,'limit':limit,'note':'All numerical evidence remains in the original arrays/tables. HTML is a static gallery. Run figures --limit 0 to export all supported plots.'})
    (folder/'index.html').write_text('<meta charset="utf-8"><title>TopoGraph evidence</title><h1>TopoGraph evidence</h1>'+''.join(f'<h3>{html.escape(r["source"])}</h3><a href="{r["svg"]}"><img width="650" src="{r["png"]}"></a>' for r in entries),encoding='utf8')
