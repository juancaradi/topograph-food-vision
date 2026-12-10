"""Native desktop annotation editor. Inference is delegated to the existing M4 CLI."""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog, font
from pathlib import Path
import sys, subprocess, threading, queue, os, uuid, traceback, time
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFilter
from .core import Document, Dataset, load_image, load_m4, overlay, bbox, mask_iou, COLORS, write, read, digest
from .metrics import image_metrics, run_details
from .contributions import report, render_report
from .concepts import parse_terms, latest as latest_review, sources as concept_sources, suggested, save_review, active_terms

BG='#0B0F19'; PANEL='#161B22'; PANEL2='#111B29'; BORDER='#303946'; FG='#EEF5FA'; MUTED='#A7B0BE'; ACCENT='#00FFCC'; BLUE='#3B82F6'; GREEN='#00B894'; RED='#F87171'
HOME=Path(sys.executable).resolve().parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parents[1]
BASE=Path(os.environ['TOPOGRAPH_HOME']).resolve() if os.environ.get('TOPOGRAPH_HOME') else next((p for p in (HOME,*HOME.parents) if (p/'research_lab'/'experiments'/'m4_image_fusion.py').is_file()),HOME if getattr(sys,'frozen',False) else HOME.parent)
if not getattr(sys,'frozen',False) and str(BASE) not in sys.path: sys.path.insert(0,str(BASE))
from topograph_config import get_config
CONFIG=get_config(BASE)
DEFAULT_PROJECT=BASE/'research_lab'; DEFAULT_DATA=CONFIG.dataset

class Studio(tk.Tk):
    def __init__(self,project=DEFAULT_PROJECT,dataset=DEFAULT_DATA):
        super().__init__();self.title('TopoGraph | Annotation Studio 0.9.2');self.geometry('1440x860');self.minsize(1120,660);self.configure(bg=BG)
        self.project=Path(project);self.dataset=Dataset(dataset);self.doc=None;self.job=None;self.bus=queue.Queue();self.job_active=False;self.selected=[];self.tool=tk.StringVar(value='select');self.view=tk.StringVar(value='edited');self.opacity=tk.DoubleVar(value=.4);self.radius=tk.IntVar(value=10);self.zoom=1.;self.pan=[0.,0.];self.points=[];self.drag=None;self.photo=None;self.render_pending=False;self.refreshing=False;self.last_dir=BASE;self.status=tk.StringVar(value='Abra una imagen o importe una ejecución M4.');self.split=tk.StringVar(value='unassigned');self.name=tk.StringVar();self.gv=tk.BooleanVar();self.sv=tk.BooleanVar();self.full=tk.BooleanVar();self.only_selected=tk.BooleanVar(value=False);self.inspector_visible=True;self.model=tk.StringVar(value='M4');self.last_concepts='';self.force_global=False;self.icons={};self.tool_buttons={};self.tool_hint=tk.StringVar(value='Seleccionar · clic sobre una región');self.metric_vars=[tk.StringVar(value='—') for _ in range(4)];self.fontname='Inter' if 'Inter' in font.families() else 'Segoe UI' if 'Segoe UI' in font.families() else 'DejaVu Sans';self.setup_style();self.build();self.bind_all('<Control-s>',lambda e:self.save());self.bind_all('<Control-z>',lambda e:self.undo());self.bind_all('<Control-y>',lambda e:self.redo());self.bind_all('<Escape>',lambda e:self.cancel_points());self.protocol('WM_DELETE_WINDOW',self.close);self.after(150,self.poll);self.bind_all('<Control-o>',lambda e:self.open_image());self.bind_all('<Control-n>',lambda e:self.add());self.bind_all('<Control-d>',lambda e:self.infer());self.tool.trace_add('write',lambda *a:self.sync_tools());self.sync_tools()
    def setup_style(self):
        s=ttk.Style(self);s.theme_use('clam');self.option_add('*Font',(self.fontname,10));self.option_add('*TCombobox*Listbox.background',PANEL);self.option_add('*TCombobox*Listbox.foreground',FG)
        s.configure('.',background=PANEL,foreground=FG,font=(self.fontname,10),bordercolor=BORDER,lightcolor=BORDER,darkcolor=BORDER,fieldbackground=BG)
        s.configure('TFrame',background=BG);s.configure('Panel.TFrame',background=PANEL);s.configure('Side.TFrame',background=PANEL2);s.configure('TLabel',background=BG,foreground=FG);s.configure('Panel.TLabel',background=PANEL,foreground=FG);s.configure('Muted.TLabel',background=PANEL,foreground=MUTED,font=(self.fontname,9));s.configure('Accent.TLabel',background=PANEL,foreground=ACCENT,font=(self.fontname,10,'bold'))
        s.configure('TButton',background=PANEL,foreground=FG,padding=(10,6),borderwidth=1,relief='flat');s.map('TButton',background=[('active','#203D43'),('disabled','#1B2028')],foreground=[('disabled','#617080')],bordercolor=[('active',ACCENT)])
        s.configure('Primary.TButton',background=ACCENT,foreground=BG,font=(self.fontname,10,'bold'));s.map('Primary.TButton',background=[('active','#10D9BC'),('disabled','#23433F')],foreground=[('disabled',MUTED)])
        s.configure('Tool.TRadiobutton',background=PANEL,foreground=FG,padding=(8,5),indicatorcolor=PANEL);s.map('Tool.TRadiobutton',background=[('selected','#20433F'),('active','#25313F')],foreground=[('selected',ACCENT)],indicatorcolor=[('selected',ACCENT)])
        s.configure('TCheckbutton',background=PANEL,foreground=FG,indicatorcolor=BG);s.map('TCheckbutton',indicatorcolor=[('selected',GREEN)],background=[('active',PANEL)])
        s.configure('TEntry',fieldbackground=BG,foreground=FG,insertcolor=ACCENT,padding=6);s.configure('TCombobox',fieldbackground=BG,foreground=FG,padding=5,arrowcolor=ACCENT);s.map('TCombobox',fieldbackground=[('readonly',BG)],foreground=[('readonly',FG)])
        s.configure('Treeview',background=BG,fieldbackground=BG,foreground=FG,rowheight=25,borderwidth=0);s.configure('Treeview.Heading',background=PANEL2,foreground=MUTED,font=(self.fontname,9,'bold'));s.map('Treeview',background=[('selected','#254448')],foreground=[('selected',ACCENT)])
        s.configure('TNotebook',background=BG,borderwidth=0);s.configure('TNotebook.Tab',padding=(15,9),background=PANEL,foreground=MUTED);s.map('TNotebook.Tab',background=[('selected',PANEL2)],foreground=[('selected',ACCENT)])
        s.configure('Vertical.TScrollbar',background='#283544',troughcolor=BG,arrowcolor=MUTED,bordercolor=PANEL,lightcolor='#283544',darkcolor='#283544');s.configure('Horizontal.TScale',background=PANEL,troughcolor=BG);s.configure('TProgressbar',background=ACCENT,troughcolor=BG)
    def label(self,parent,text=None,var=None,size=10,color=FG,bold=False,bg=PANEL):
        return tk.Label(parent,text=text,textvariable=var,bg=bg,fg=color,font=(self.fontname,size,'bold' if bold else 'normal'),anchor='w')
    def button(self,parent,text,cmd,primary=False,**pack):
        b=ttk.Button(parent,text=text,command=cmd,style='Primary.TButton' if primary else 'TButton');b.pack(**pack);return b
    def section(self,parent,title):self.label(parent,title,size=9,color=ACCENT,bold=True).pack(fill='x',pady=(8,4))
    def scroll_panel(self,parent,column,width,padx):
        outer=ttk.Frame(parent,style='Panel.TFrame');outer.grid(row=1,column=column,sticky='nsew',padx=padx)
        canvas=tk.Canvas(outer,bg=PANEL,width=width,highlightthickness=0);bar=ttk.Scrollbar(outer,orient='vertical',command=canvas.yview);canvas.configure(yscrollcommand=bar.set);bar.pack(side='right',fill='y');canvas.pack(side='left',fill='both',expand=True)
        inner=ttk.Frame(canvas,style='Panel.TFrame',padding=9);item=canvas.create_window((0,0),window=inner,anchor='nw')
        inner.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')));canvas.bind('<Configure>',lambda e:canvas.itemconfigure(item,width=e.width))
        # Each panel has its own scrollbar; mouse wheel remains zoom on the image.
        return inner
    def glyph(self,key,color):
        cache=(key,color)
        if cache in self.icons:return self.icons[cache]
        im=Image.new('RGBA',(96,96));d=ImageDraw.Draw(im)
        def line(pts,w=2):d.line([(int(x*4),int(y*4)) for x,y in pts],fill=color,width=w*4,joint='curve')
        def rect(x,y,X,Y):d.rectangle((x*4,y*4,X*4,Y*4),outline=color,width=6)
        def circle(x,y,r=2):d.ellipse(((x-r)*4,(y-r)*4,(x+r)*4,(y+r)*4),outline=color,width=5)
        if key=='select':line([(5,3),(5,20),(10,15),(14,21),(17,19),(13,13),(20,12),(5,3)])
        elif key=='brush':line([(5,19),(9,15),(17,4),(20,7),(12,18),(5,19)]);line([(5,19),(3,21),(9,21),(12,18)])
        elif key=='erase':line([(3,14),(13,4),(21,12),(12,21),(9,21),(3,14)]);line([(7,10),(16,18)])
        elif key in ('polygon','subtract'):
            pts=[(4,6),(15,3),(20,12),(13,21),(4,17),(4,6)];line(pts,1)
            for x,y in pts[:-1]:rect(x-1,y-1,x+1,y+1)
            line([(9,12),(15,12)],1)
            if key=='polygon':line([(12,9),(12,15)],1)
        elif key=='cut':circle(5,18,3);circle(19,18,3);line([(7,15),(19,3)]);line([(17,15),(5,3)])
        elif key=='pan':line([(8,20),(4,13),(6,10),(9,13),(9,4),(12,3),(13,10),(15,6),(17,8),(18,10),(20,10),(20,16),(16,21),(8,20)])
        elif key=='add':rect(3,3,21,21);line([(7,12),(17,12)]);line([(12,7),(12,17)])
        elif key=='delete':line([(4,6),(20,6)]);line([(8,6),(8,3),(16,3),(16,6)]);line([(6,7),(7,21),(17,21),(18,7)]);line([(10,10),(10,17)],1);line([(14,10),(14,17)],1)
        elif key=='merge':rect(3,3,14,14);rect(10,10,21,21)
        elif key=='split':rect(3,5,9,19);rect(15,5,21,19);line([(12,3),(12,21)],1)
        elif key=='fit':
            for x,y,dx,dy in [(3,3,1,1),(21,3,-1,1),(3,21,1,-1),(21,21,-1,-1)]:line([(x+6*dx,y),(x,y),(x,y+6*dy)])
        elif key=='undo':line([(9,5),(3,11),(9,17)]);line([(3,11),(15,11),(20,14),(20,19)])
        elif key=='redo':line([(15,5),(21,11),(15,17)]);line([(21,11),(9,11),(4,14),(4,19)])
        elif key=='settings':circle(12,12,5);circle(12,12,2);line([(12,2),(12,5)]);line([(12,19),(12,22)]);line([(2,12),(5,12)]);line([(19,12),(22,12)])
        self.icons[cache]=ImageTk.PhotoImage(im.resize((24,24),Image.Resampling.LANCZOS));return self.icons[cache]
    def tip(self,widget,text):
        state={'after':None,'win':None}
        def hide(e=None):
            if state['after'] is not None:widget.after_cancel(state['after']);state['after']=None
            if state['win'] is not None:state['win'].destroy();state['win']=None
        def show():
            state['after']=None;w=tk.Toplevel(self);w.wm_overrideredirect(True);w.wm_geometry(f'+{widget.winfo_rootx()+widget.winfo_width()+5}+{widget.winfo_rooty()}');tk.Label(w,text=text,bg='#243342',fg=FG,padx=8,pady=5,font=(self.fontname,9)).pack();state['win']=w
        widget.bind('<Enter>',lambda e:state.update(after=widget.after(500,show)),add='+');widget.bind('<Leave>',hide,add='+');widget.bind('<ButtonPress>',hide,add='+')
    def icon_button(self,parent,key,text,command,tool=False,side='top'):
        b=tk.Button(parent,image=self.glyph(key,MUTED),command=command,bg=PANEL2,activebackground='#20433F',relief='flat',bd=0,highlightthickness=0,width=38,height=31,cursor='hand2');b.pack(side=side,padx=3,pady=1);self.tip(b,text)
        if tool:self.tool_buttons[key]=(b,text)
        return b
    def sync_tools(self):
        for key,(button,text) in self.tool_buttons.items():
            selected=self.tool.get()==key;button.configure(image=self.glyph(key,ACCENT if selected else MUTED),bg='#20433F' if selected else PANEL2)
            if selected:self.tool_hint.set(text)
    def set_tool(self,key):
        self.cancel_points();self.tool.set(key)
        if key not in ('select','pan'):self.view.set('edited')
    def toggle_inspector(self):
        self.inspector_visible=not self.inspector_visible
        if self.inspector_visible:self.right_outer.grid()
        else:self.right_outer.grid_remove()
        self.request_render()
    def build(self):
        header=tk.Frame(self,bg=PANEL2,highlightbackground=BORDER,highlightthickness=1);header.pack(fill='x',padx=8,pady=(8,4));brand=tk.Frame(header,bg=PANEL2);brand.pack(side='left',padx=12,pady=6)
        self.label(brand,'TOPOGRAPH / V0.9.2',size=9,color=ACCENT,bold=True,bg=PANEL2).pack(anchor='w');self.label(brand,'Annotation Studio',size=19,bold=True,bg=PANEL2).pack(anchor='w')
        actions=tk.Frame(header,bg=PANEL2);actions.pack(side='right',padx=6,pady=6)
        for text,cmd,prim in [('Abrir',self.open_image,False),('Importar',self.import_run,False),('Guardar',self.save,True)]:self.button(actions,text,cmd,prim,side='left',padx=3)
        ttk.Combobox(actions,textvariable=self.model,values=['M4','SAM 3','YOLOE','YOLOE Prompt-Free','Mask2Former','Qwen 4','SigLIP 2'],state='readonly',width=17).pack(side='left',padx=3);self.button(actions,'Detectar / etiquetar',self.infer,True,side='left',padx=3)
        for key,text,cmd in [('undo','Deshacer · Ctrl+Z',self.undo),('redo','Rehacer · Ctrl+Y',self.redo),('settings','Configuración',self.settings)]:self.icon_button(actions,key,text,cmd,side='left')
        self.tabs=ttk.Notebook(self);self.tabs.pack(fill='both',expand=True,padx=8,pady=(0,4));edit=ttk.Frame(self.tabs);history=ttk.Frame(self.tabs);logs=ttk.Frame(self.tabs);self.tabs.add(edit,text='  Editor  ');self.tabs.add(history,text='  Dataset e historial  ');self.tabs.add(logs,text='  Inferencia y registro  ');metrics=ttk.Frame(self.tabs);self.tabs.add(metrics,text='  Métricas de imagen  ');self.build_metrics(metrics);contrib=ttk.Frame(self.tabs);self.tabs.add(contrib,text='  Aportes de modelos  ');self.build_contributions(contrib);vocab=ttk.Frame(self.tabs);self.tabs.add(vocab,text='  Conceptos · Qwen  ');self.build_concepts(vocab);self.tabs.bind('<<NotebookTabChanged>>',self.on_tab)
        edit.columnconfigure(1,weight=1);edit.rowconfigure(0,weight=1)
        left=tk.Frame(edit,bg=PANEL2,highlightthickness=1,highlightbackground=BORDER);left.grid(row=0,column=0,sticky='ns',padx=(0,5),pady=(4,0))
        for key,text in [('select','Seleccionar · V'),('brush','Pincel + · B'),('erase','Borrador − · E'),('polygon','Polígono + · P'),('subtract','Polígono − · X'),('cut','Cortar región · C'),('pan','Mover imagen · H')]:self.icon_button(left,key,text,lambda k=key:self.set_tool(k),True)
        ttk.Separator(left,orient='horizontal').pack(fill='x',padx=5,pady=3)
        for key,text,cmd in [('add','Nueva región · Ctrl+N',self.add),('delete','Eliminar selección',self.delete),('merge','Fusionar selección',self.merge),('split','Separar componentes',self.split_components),('fit','Ajustar imagen · F',self.fit)]:self.icon_button(left,key,text,cmd)
        middle=ttk.Frame(edit,style='Panel.TFrame',padding=4);middle.grid(row=0,column=1,sticky='nsew',pady=(4,0));middle.columnconfigure(0,weight=1);middle.rowconfigure(1,weight=1)
        ctr=ttk.Frame(middle,style='Panel.TFrame');ctr.grid(row=0,column=0,sticky='ew',pady=(0,4));ttk.Combobox(ctr,values=['edited','original','image','overlap'],state='readonly',textvariable=self.view,width=9).pack(side='left');self.view.trace_add('write',lambda *x:self.request_render());self.label(ctr,'Opacidad',color=MUTED,size=9).pack(side='left',padx=(6,2));ttk.Scale(ctr,from_=0,to=.85,variable=self.opacity,command=lambda v:self.request_render(),length=60).pack(side='left');self.label(ctr,'Pincel px',color=MUTED,size=9).pack(side='left',padx=(6,2));ttk.Scale(ctr,from_=1,to=80,variable=self.radius,length=60).pack(side='left');self.zoomlabel=self.label(ctr,'100%',size=9,color=ACCENT);self.zoomlabel.pack(side='right',padx=4);self.button(ctr,'Inspector',self.toggle_inspector,side='right',padx=3)
        self.canvas=tk.Canvas(middle,bg='#080D15',highlightthickness=1,highlightbackground=BORDER,cursor='crosshair');self.canvas.grid(row=1,column=0,sticky='nsew');self.canvas.bind('<Configure>',lambda e:self.request_render());self.canvas.bind('<Button-1>',self.press);self.canvas.bind('<B1-Motion>',self.motion);self.canvas.bind('<ButtonRelease-1>',self.release);self.canvas.bind('<Button-3>',lambda e:self.finish_points());self.canvas.bind('<Return>',lambda e:self.finish_points());self.canvas.bind('<MouseWheel>',lambda e:self.wheel(e,1 if e.delta>0 else -1));self.canvas.bind('<Button-4>',lambda e:self.wheel(e,1));self.canvas.bind('<Button-5>',lambda e:self.wheel(e,-1));self.canvas.bind('<Button-2>',self.pan_start);self.canvas.bind('<B2-Motion>',self.pan_move);self.canvas.bind('<ButtonRelease-2>',lambda e:setattr(self,'drag',None));self.canvas.bind('<Motion>',self.hover)
        for key,tool in [('v','select'),('b','brush'),('e','erase'),('p','polygon'),('x','subtract'),('c','cut'),('h','pan')]:self.canvas.bind('<Key-'+key+'>',lambda e,k=tool:self.set_tool(k))
        self.canvas.bind('<Key-f>',lambda e:self.fit())
        bottom=ttk.Frame(middle,style='Panel.TFrame');bottom.grid(row=2,column=0,sticky='ew');self.canvas_info=self.label(bottom,'Sin imagen',size=9,color=MUTED);self.canvas_info.pack(side='left');self.label(bottom,var=self.tool_hint,size=9,color=ACCENT).pack(side='right')
        # Independent, collapsible inspector. Its internal scroll preserves all controls at low heights.
        right=self.scroll_panel(edit,2,276,(5,0));self.right_outer=right.master.master;self.right_outer.grid_configure(row=0,pady=(4,0));self.section(right,'REGIONES  /  REVISIÓN')
        summary=ttk.Frame(right,style='Panel.TFrame');summary.pack(fill='x',pady=(0,3))
        for j,n in enumerate(['Total','Geom.','Sem.','Solap.']):
            summary.columnconfigure(j,weight=1);f=ttk.Frame(summary,style='Panel.TFrame');f.grid(row=0,column=j,sticky='ew');self.label(f,n,size=8,color=MUTED).pack();self.label(f,var=self.metric_vars[j],size=10,color=ACCENT,bold=True).pack()
        treebox=ttk.Frame(right,style='Panel.TFrame');treebox.pack(fill='x');self.tree=ttk.Treeview(treebox,columns=('label','g','s'),show='tree headings',height=5,selectmode='extended');self.tree.heading('#0',text='');self.tree.column('#0',width=23,minwidth=23,stretch=False)
        for c,n,w in [('label','Etiqueta',150),('g','G',28),('s','S',28)]:self.tree.heading(c,text=n);self.tree.column(c,width=w,minwidth=22,stretch=c=='label',anchor='w' if c=='label' else 'center')
        self.tree.pack(side='left',fill='both',expand=True);treebar=ttk.Scrollbar(treebox,orient='vertical',command=self.tree.yview);treebar.pack(side='right',fill='y');self.tree.configure(yscrollcommand=treebar.set);self.tree.bind('<<TreeviewSelect>>',self.select_tree)
        ttk.Checkbutton(right,text='Mostrar sólo selección',variable=self.only_selected,command=self.request_render).pack(anchor='w',pady=3)
        self.section(right,'REGIÓN SELECCIONADA');self.entry=ttk.Combobox(right,textvariable=self.name,width=23,state='normal');self.entry.pack(fill='x');self.entry.bind('<Return>',lambda e:self.rename());self.button(right,'Aplicar etiqueta',self.rename,fill='x',pady=3)
        self.crop=tk.Label(right,bg=BG,text='Sin selección',fg=MUTED,font=(self.fontname,9));self.crop.pack(fill='x',pady=3)
        self.detail=self.label(right,'Seleccione una región.',size=9,color=MUTED);self.detail.configure(wraplength=247,justify='left');self.detail.pack(fill='x',pady=3)
        ttk.Checkbutton(right,text='Geometría verificada',variable=self.gv,command=self.verify).pack(anchor='w');ttk.Checkbutton(right,text='Semántica verificada',variable=self.sv,command=self.verify).pack(anchor='w');self.button(right,'Aceptar selección',self.accept_selected,True,fill='x',pady=3)
        self.section(right,'SUPERVISIÓN');self.button(right,'Aceptar todas las regiones',self.accept_all,fill='x',pady=2);ttk.Checkbutton(right,text='Imagen completamente revisada',variable=self.full,command=self.complete).pack(anchor='w');self.label(right,'Split del dataset',size=9,color=MUTED).pack(anchor='w',pady=(3,2));ttk.Combobox(right,state='readonly',values=['unassigned','train','val','test'],textvariable=self.split,width=20).pack(fill='x')
        hf=ttk.Frame(history,style='Panel.TFrame',padding=16);hf.pack(fill='both',expand=True,pady=8);self.label(hf,'Dataset versionado',size=19,bold=True).pack(fill='x');self.dataset_label=self.label(hf,str(self.dataset.root),color=MUTED,size=9);self.dataset_label.pack(fill='x',pady=(0,12));hb=ttk.Frame(hf,style='Panel.TFrame');hb.pack(fill='x',pady=6);self.button(hb,'Actualizar',self.refresh_history,side='left',padx=4);self.button(hb,'Abrir revisión',self.open_revision,side='left',padx=4);self.button(hb,'Exportar COCO + manifest',self.export,True,side='left',padx=4)
        self.hist=ttk.Treeview(hf,columns=('created','image','split','state','count'),show='headings');
        for c,n,w in [('created','Fecha UTC',245),('image','Imagen',210),('split','Split',100),('state','Revisión',120),('count','Regiones',90)]:self.hist.heading(c,text=n);self.hist.column(c,width=w)
        self.hist.pack(fill='both',expand=True,pady=8);self.hist.bind('<Double-1>',lambda e:self.open_revision());self.label(hf,'Cada guardado crea una revisión inmutable. Sólo las imágenes completas y asignadas entran al COCO de entrenamiento.',size=9,color=MUTED).pack(fill='x')
        lf=ttk.Frame(logs,style='Panel.TFrame',padding=16);lf.pack(fill='both',expand=True,pady=8);self.label(lf,'Expert inference · Execution log',size=19,bold=True).pack(fill='x');self.label(lf,'Se ejecuta el experto seleccionado o M4. Los resultados y errores quedan en el directorio de la ejecución.',color=MUTED,size=9).pack(fill='x');lb=ttk.Frame(lf,style='Panel.TFrame');lb.pack(fill='x',pady=8);self.button(lb,'Cancelar inferencia',self.cancel_job,side='left');self.progress=ttk.Progressbar(lb,mode='indeterminate');self.progress.pack(side='left',fill='x',expand=True,padx=12);self.log=tk.Text(lf,bg=BG,fg='#C5D4DF',insertbackground=ACCENT,font=('Consolas',10),wrap='word',relief='flat',state='disabled');self.log.pack(fill='both',expand=True)
        foot=tk.Frame(self,bg=PANEL2);foot.pack(fill='x',side='bottom',before=self.tabs);self.label(foot,var=self.status,bg=PANEL2,color=MUTED,size=9).pack(side='left',padx=16,pady=7);self.label(foot,'LOCAL WORKSPACE  ·  M4',bg=PANEL2,color=ACCENT,size=9,bold=True).pack(side='right',padx=16);self.refresh_history()
    def on_tab(self,event=None):
        ix=self.tabs.index(self.tabs.select())
        if ix==3:self.refresh_metrics()
        if ix==4:self.refresh_contributions()
        if ix==5:self.refresh_concepts()
    def build_concepts(self,parent):
        f=ttk.Frame(parent,style='Panel.TFrame',padding=16);f.pack(fill='both',expand=True)
        self.label(f,'Banco de conceptos · Human-in-the-loop',size=19,bold=True).pack(fill='x')
        self.label(f,'Revise las hipótesis de Qwen, añada alimentos omitidos y reutilice sus conceptos sin verificar automáticamente ninguna máscara.',color=MUTED).pack(fill='x',pady=(0,10))
        bar=ttk.Frame(f,style='Panel.TFrame');bar.pack(fill='x',pady=4)
        self.button(bar,'Consultar Qwen · imagen completa',self.discover_concepts,True,side='left',padx=3)
        self.button(bar,'Copiar sugerencias',self.copy_suggestions,side='left',padx=3)
        self.button(bar,'Añadir sugerencias nuevas',self.append_suggestions,side='left',padx=3)
        self.button(bar,'Añadir etiquetas actuales',self.append_labels,side='left',padx=3)
        body=ttk.Frame(f,style='Panel.TFrame');body.pack(fill='both',expand=True,pady=8);body.columnconfigure(0,weight=1);body.columnconfigure(1,weight=1);body.rowconfigure(1,weight=1)
        self.label(body,'01 / SUGERENCIAS ORIGINALES · sólo lectura',color=ACCENT,bold=True).grid(row=0,column=0,sticky='w',pady=5)
        self.label(body,'02 / CONCEPTOS EDITABLES · inglés, uno por línea',color=ACCENT,bold=True).grid(row=0,column=1,sticky='w',padx=8,pady=5)
        self.concept_original=tk.Text(body,bg=BG,fg=MUTED,wrap='word',relief='flat',padx=10,pady=10,state='disabled',width=35,height=10);self.concept_original.grid(row=1,column=0,sticky='nsew',padx=(0,5))
        self.concept_text=tk.Text(body,bg=BG,fg=FG,insertbackground=ACCENT,wrap='word',relief='flat',padx=10,pady=10,width=35,height=10,undo=True);self.concept_text.grid(row=1,column=1,sticky='nsew',padx=(5,0))
        self.concept_guided=tk.BooleanVar(value=False);self.concept_msg=tk.StringVar(value='Sin imagen');self.concept_owner=None;self.cached_suggestions=[];self.concept_baseline=('',False)
        ttk.Checkbutton(f,text='Usar banco editado en la próxima inferencia compatible',variable=self.concept_guided).pack(anchor='w',pady=3)
        self.label(f,'M4 guiado: SAM 3 / YOLOE reciben los términos aprobados; Qwen y SigLIP regionales siguen abiertos a otras etiquetas. SigLIP individual usa el catálogo editado.',size=9,color=MUTED).pack(fill='x')
        a=ttk.Frame(f,style='Panel.TFrame');a.pack(fill='x',pady=6)
        self.button(a,'Aplicar banco',self.commit_concepts,True,side='left',padx=3);self.button(a,'Aplicar y detectar / etiquetar',self.infer_concepts,True,side='left',padx=3)
        self.button(a,'Volver al editor',lambda:self.tabs.select(0),side='left',padx=3)
        self.label(f,var=self.concept_msg,color=ACCENT,size=9).pack(fill='x',pady=4)
    def _set_concepts(self,terms):
        self.concept_text.delete('1.0','end');self.concept_text.insert('1.0','\n'.join(terms))
    def refresh_concepts(self,reset=False):
        d=self.doc;owner=d.image_id if d else None;review=latest_review(d) if d else None
        self.concept_original.configure(state='normal');self.concept_original.delete('1.0','end')
        self.cached_suggestions=[]
        if d:
            srcs=concept_sources(d);self.cached_suggestions=list(dict.fromkeys(x for src in srcs for x in src['normalized']))
            for src in srcs:
                self.concept_original.insert('end',Path(src['path']).name+'\nOriginal: '+str(src.get('original'))+'\nNormalizado: '+', '.join(src['normalized'])+'\n\n')
            if not self.concept_original.get('1.0','end').strip():self.concept_original.insert('end','No hay sugerencias de Qwen registradas para esta fotografía.')
        else:self.concept_original.insert('end','Abra una imagen.')
        self.concept_original.configure(state='disabled')
        if reset or owner!=self.concept_owner:
            self._set_concepts(review['terms'] if review else self.cached_suggestions);self.concept_guided.set(bool(review and review['enabled']));self.concept_owner=owner;self.concept_baseline=(self.concept_text.get('1.0','end-1c'),self.concept_guided.get())
        self.concept_msg.set(('Banco aplicado: '+str(len(review['terms']))+' conceptos · '+('guiado' if review['enabled'] else 'automático')) if review else 'Edite y aplique el banco antes de utilizarlo. Puede añadir, reemplazar o borrar líneas.')
    def concept_dirty(self):
        return self.doc is not None and self.concept_owner==self.doc.image_id and self.concept_baseline!=(self.concept_text.get('1.0','end-1c'),self.concept_guided.get())
    def copy_suggestions(self):
        if self.doc and self.guard():
            if self.concept_text.get('1.0','end').strip() and not messagebox.askyesno('Conceptos','¿Reemplazar el texto editable por las sugerencias originales?'):return
            self._set_concepts(suggested(self.doc))
    def append_suggestions(self):
        if self.doc and self.guard():
            try:self._set_concepts(list(dict.fromkeys(parse_terms(self.concept_text.get('1.0','end'))+suggested(self.doc))))
            except ValueError as e:self.error(e)
    def append_labels(self):
        if self.doc and self.guard():
            from .concepts import safe_terms
            try:self._set_concepts(list(dict.fromkeys(parse_terms(self.concept_text.get('1.0','end'))+safe_terms([r.name for r in self.doc.regions]))))
            except ValueError as e:self.error(e)
    def commit_concepts(self):
        if not self.doc or not self.guard():return False
        try:
            review=save_review(self.doc,parse_terms(self.concept_text.get('1.0','end')),self.concept_guided.get());self._set_concepts(review['terms']);self.concept_baseline=(self.concept_text.get('1.0','end-1c'),self.concept_guided.get());self.refresh_concepts();self.entry.configure(values=review['terms']);self.status.set('Banco aplicado · guarde una revisión para conservarlo');return True
        except Exception as e:self.error(e);return False
    def infer_concepts(self):
        self.concept_guided.set(True)
        if self.commit_concepts():self.infer()
    def discover_concepts(self):
        if not self.doc or not self.guard():return
        old=self.model.get();self.model.set('Qwen 4');self.force_global=True
        try:self.infer()
        finally:self.force_global=False;self.model.set(old)
    def build_contributions(self,parent):
        f=ttk.Frame(parent,style='Panel.TFrame',padding=14);f.pack(fill='both',expand=True)
        self.label(f,'Aportes de cada modelo',size=19,bold=True).pack(fill='x')
        self.label(f,'Conceptos, familias textuales, detecciones, evidencia matemática y decisiones registradas para esta fotografía.',color=MUTED,size=10).pack(fill='x',pady=(0,8))
        bar=ttk.Frame(f,style='Panel.TFrame');bar.pack(fill='x',pady=4)
        self.contrib_run=ttk.Combobox(bar,state='readonly',width=36);self.contrib_run.pack(side='left',padx=(0,6));self.contrib_run.bind('<<ComboboxSelected>>',lambda e:self.show_contributions(True))
        self.contrib_region=ttk.Combobox(bar,state='readonly',width=14);self.contrib_region.pack(side='left',padx=6);self.contrib_region.bind('<<ComboboxSelected>>',lambda e:self.show_contributions())
        self.button(bar,'Actualizar',self.refresh_contributions,side='left',padx=6);self.button(bar,'Exportar aportes JSON',self.export_contributions,side='left',padx=6)
        frame=ttk.Frame(f,style='Panel.TFrame');frame.pack(fill='both',expand=True);self.contrib_text=tk.Text(frame,bg=BG,fg=FG,font=(self.fontname,10),wrap='word',relief='flat',padx=12,pady=10);sb=ttk.Scrollbar(frame,orient='vertical',command=self.contrib_text.yview);sb.pack(side='right',fill='y');self.contrib_text.configure(yscrollcommand=sb.set);self.contrib_text.pack(fill='both',expand=True);self.contrib_text.configure(state='disabled');self.contrib_data=None
    def refresh_contributions(self):
        if not self.doc:return
        if not self.commit_label():return
        self.contrib_data=report(self.doc);a=self.contrib_data['runs'];self.contrib_run.configure(values=[f"{i+1:02d} · {r['model']} · {Path(r['path']).name}" for i,r in enumerate(a)])
        if a:self.contrib_run.current(0)
        else:self.contrib_run.set('Sin ejecución')
        self.show_contributions(True)
    def show_contributions(self,reset=False):
        if self.contrib_data is None:return
        a=self.contrib_data['runs'];ix=max(0,self.contrib_run.current());region=self.contrib_region.get() or 'Todas'
        if reset:
            r=a[ix] if a else {};ids=list(dict.fromkeys([x['id'] for x in r.get('regions',[])]+[x['region'] for x in r.get('prediction',[])]+[x['id'] for x in r.get('semantic_only',{}).get('regions',[])]));self.contrib_region.configure(values=['Todas',*ids]);self.contrib_region.current(0);region='Todas'
        self.contrib_text.configure(state='normal');self.contrib_text.delete('1.0','end');self.contrib_text.insert('end',render_report(self.contrib_data,ix,region));self.contrib_text.configure(state='disabled')
    def export_contributions(self):
        if not self.doc or not self.guard() or not self.commit_label():return
        p=filedialog.asksaveasfilename(defaultextension='.json',filetypes=[('JSON','*.json')],initialfile='model_contributions.json')
        if p:write(p,report(self.doc));self.status.set('Aportes exportados: '+p)
    def build_metrics(self,parent):
        f=ttk.Frame(parent,style='Panel.TFrame',padding=12);f.pack(fill='both',expand=True)
        self.label(f,'Métricas de la fotografía',size=19,bold=True).pack(fill='x');self.metrics_caption=self.label(f,'Abra una imagen.',color=ACCENT,size=11);self.metrics_caption.pack(fill='x',pady=6)
        bar=ttk.Frame(f,style='Panel.TFrame');bar.pack(fill='x');self.button(bar,'Actualizar',self.refresh_metrics,side='left');self.button(bar,'Exportar métricas JSON',self.export_metrics,side='left',padx=8)
        self.label(f,'IoU = coincidencia con propuesta original; no exactitud independiente. Los scores dependen del experto.',color=MUTED,size=9).pack(fill='x',pady=5)
        tb=ttk.Frame(f,style='Panel.TFrame');tb.pack(fill='both',expand=True);cols=('id','label','area','pct','b0','b1','iou','score','g','s');self.metrics_tree=ttk.Treeview(tb,columns=cols,show='headings',height=7)
        for c,n,w in zip(cols,['ID','Etiqueta','Área px','% imagen','β₀','β₁','IoU original','Score bruto','G','S'],[100,180,85,85,55,55,100,110,45,45]):self.metrics_tree.heading(c,text=n);self.metrics_tree.column(c,width=w,minwidth=45,stretch=c=='label')
        sb=ttk.Scrollbar(tb,orient='vertical',command=self.metrics_tree.yview);sb.pack(side='right',fill='y');self.metrics_tree.configure(yscrollcommand=sb.set);self.metrics_tree.pack(fill='both',expand=True);self.metrics_tree.bind('<Double-1>',self.metric_select)
        self.label(f,'Evidencia de ejecución / telemetría / revisión',size=11,bold=True).pack(fill='x',pady=(10,3));lf=ttk.Frame(f,style='Panel.TFrame');lf.pack(fill='both',expand=True);self.metrics_log=tk.Text(lf,bg=BG,fg=FG,wrap='word',height=9,font=(self.fontname,10),relief='flat');sb=ttk.Scrollbar(lf,orient='vertical',command=self.metrics_log.yview);sb.pack(side='right',fill='y');self.metrics_log.configure(yscrollcommand=sb.set);self.metrics_log.pack(fill='both',expand=True);self.metrics_log.configure(state='disabled')
    def metric_select(self,e=None):
        ids=self.metrics_tree.selection()
        if ids and self.doc:self.choose(list(ids));self.tabs.select(0)
    def refresh_metrics(self):
        if not hasattr(self,'metrics_tree'):return
        self.metrics_tree.delete(*self.metrics_tree.get_children());self.metrics_log.configure(state='normal');self.metrics_log.delete('1.0','end')
        if self.doc is None:self.metrics_caption.configure(text='Abra una imagen.');self.metrics_log.configure(state='disabled');return
        if not self.commit_label():self.metrics_log.configure(state='disabled');return
        r=image_metrics(self.doc);self.metrics_caption.configure(text=f"{self.doc.image.width} × {self.doc.image.height} px | {r['regions']} regiones | cobertura {r['coverage']:.2f}% | solapamiento {r['overlap']:,} px | G {r['geometry_verified']}/{r['regions']} · S {r['semantic_verified']}/{r['regions']}")
        def fmt(v):return '—' if v is None else f'{v:.4f}' if isinstance(v,(int,float)) else str(v)
        for a in r['rows']:self.metrics_tree.insert('','end',iid=a['id'],values=(a['id'],a['label'],a['area'],f"{a['coverage']:.2f}",a['components'],a['holes'],fmt(a['iou']),fmt(a['score']),'✓' if a['geometry'] else '—','✓' if a['semantic'] else '—'))
        text='β₀/β₁: máscara actual, conectividad 4/8; no son intervalos de persistencia.\n'
        if 'review_miou' in r:text+='mIoU propuesta vs revisión humana completa (no independiente): '+fmt(r['review_miou'])+'\n'+str(r['review_iou'])+'\n'
        else:text+='mIoU frente a revisión: no disponible sin propuesta y revisión completa.\n'
        text+='\n'+ '\n'.join(f"{a['id']}: {a['source']} | {a['score_type'] if a['score'] is not None else 'sin score'} | semántica: {a['semantic_suggestion']}" for a in r['rows'])+'\n\n'+run_details(self.doc);self.metrics_log.insert('end',text);self.metrics_log.configure(state='disabled')
    def export_metrics(self):
        if not self.doc or not self.guard() or not self.commit_label():return
        p=filedialog.asksaveasfilename(defaultextension='.json',filetypes=[('JSON','*.json')],initialfile='image_metrics.json')
        if p:write(p,dict(image_id=self.doc.image_id,metrics=image_metrics(self.doc),execution=run_details(self.doc)));self.status.set('Métricas exportadas: '+p)
    def guard(self):
        if self.job_active:messagebox.showinfo('M4','Hay una inferencia activa. Espere a que termine o cancélela.');return False
        return True
    def ask_discard(self):
        if not self.guard():return False
        if self.doc and (self.doc.dirty or self.concept_dirty() or (self.active() and self.name.get()!=self.active().name)):
            a=messagebox.askyesnocancel('Cambios sin guardar','¿Guardar la revisión antes de continuar?')
            if a is None:return False
            if a:return self.save()
        return True
    def error(self,e):messagebox.showerror('TopoGraph',str(e));self.status.set(str(e))
    def set_doc(self,d):
        self.doc=d;self.last_concepts='';self.refresh_concepts(reset=True);self.selected=[d.regions[0].id] if d.regions else [];self.points=[];self.only_selected.set(False);self.tool.set('select');self.view.set('edited');self.split.set(self.dataset.split_for(d.image_id));self.fit();self.refresh();self.tabs.select(0);self.status.set(f'Imagen {d.image.width} × {d.image.height} · {len(d.regions)} regiones')
    def open_image(self):
        if not self.ask_discard():return
        p=filedialog.askopenfilename(title='Abrir imagen',initialdir=str(self.last_dir),filetypes=[('Imágenes','*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff'),('Todos','*.*')]);
        if p:
            try:self.last_dir=Path(p).parent;self.set_doc(Document(load_image(p),p))
            except Exception as e:self.error(e)
    def import_run(self):
        if not self.ask_discard():return
        p=filedialog.askdirectory(title='Seleccionar ejecución de segmentación (contiene prediction.json)',initialdir=str(self.project/'outputs'))
        if p:
            try:self.set_doc(load_m4(p))
            except Exception as e:self.error(e)
    def active(self):return self.doc.get(self.selected[0]) if self.doc and len(self.selected)==1 else None
    def refresh(self):
        if not self.doc:return
        d=self.doc;review=latest_review(d);self.entry.configure(values=review['terms'] if review else self.cached_suggestions);self.refreshing=True;valid={r.id for r in d.regions};self.selected=[i for i in self.selected if i in valid];self.tree.delete(*self.tree.get_children())
        for r in d.regions:
            key=('swatch',r.color)
            if key not in self.icons:self.icons[key]=ImageTk.PhotoImage(Image.new('RGB',(13,13),r.color))
            self.tree.insert('', 'end',iid=r.id,image=self.icons[key],values=(r.name,'✓' if r.geometry_verified else '—','✓' if r.semantic_verified else '—'))
        if self.selected:self.tree.selection_set(self.selected);self.tree.see(self.selected[0])
        self.refreshing=False;self.update_inspector();self.metric_vars[0].set(str(len(d.regions)));self.metric_vars[1].set(f'{sum(r.geometry_verified for r in d.regions)}/{len(d.regions)}');self.metric_vars[2].set(f'{sum(r.semantic_verified for r in d.regions)}/{len(d.regions)}');self.metric_vars[3].set(f'{int(d.overlap().sum()):,} px');self.full.set(d.complete);self.request_render()
    def update_inspector(self):
        r=self.active();self.name.set(r.name if r else '');self.gv.set(r.geometry_verified if r else False);self.sv.set(r.semantic_verified if r else False)
        if not r:self.detail.configure(text=f'{len(self.selected)} regiones seleccionadas' if self.selected else 'Seleccione una región.');self.crop.configure(image='',text='Sin selección');return
        x,y,w,h=bbox(r.mask);orig=next((a for a in self.doc.original if a.id==r.id),None);info=f'{r.id} · {int(r.mask.sum()):,} px\nCaja: {w} × {h} px'
        if orig is not None:info+=f'\nIoU con propuesta: {mask_iou(r.mask,orig.mask):.4f}\nOriginal: {orig.name}'
        if r.evidence:info+=f'\nQwen: {r.evidence.get("qwen","—")} · SigLIP: {r.evidence.get("siglip","—")}'
        if r.evidence.get('native_id') is not None:info+=f'\nID nativo: {r.evidence["native_id"]} (sin etiqueta fiable)'
        if r.evidence.get('query_id') is not None:info+=f'\nConsulta geométrica: {r.evidence["query_id"]} (sin categoría)'
        if (ss:=r.evidence.get('semantic_suggestion')):info+=f'\n{ss["source_model"]}: {ss["label"]} | alternativas: {", ".join(ss.get("alternatives",[]))}'
        self.detail.configure(text=info)
        if w and h:
            a=np.asarray(self.doc.image);crop=Image.fromarray(np.where(r.mask[...,None],a,36).astype('uint8')).crop((x,y,x+w,y+h));crop.thumbnail((222,92));self.crop_photo=ImageTk.PhotoImage(crop);self.crop.configure(image=self.crop_photo,text='')
        else:self.crop.configure(image='',text='Máscara vacía · dibuje la región')
    def select_tree(self,e=None):
        if self.refreshing or not self.doc:return
        ids=list(self.tree.selection())
        if ids==self.selected:return
        if not self.commit_label():
            self.tree.selection_set(self.selected);return
        self.selected=ids;self.cancel_points();self.update_inspector();self.request_render()
    def commit_label(self):
        r=self.active()
        if r and self.name.get()!=r.name:
            if self.job_active:return False
            try:
                self.doc.rename(r.id,self.name.get());self.tree.set(r.id,'label',r.name);self.tree.set(r.id,'s','—');self.metric_vars[2].set(f'{sum(x.semantic_verified for x in self.doc.regions)}/{len(self.doc.regions)}');self.full.set(self.doc.complete)
            except Exception as e:self.error(e);return False
        return True
    def choose(self,ids):
        if not self.commit_label():return
        self.selected=list(ids);self.tree.selection_set(ids);
        if ids:self.tree.see(ids[0])
        self.update_inspector();self.request_render()
    def edit_ok(self):return self.guard() and self.doc is not None and self.view.get()=='edited'
    def add(self):
        if not self.doc or not self.guard():return
        self.view.set('edited')
        name=simpledialog.askstring('Nueva región','Etiqueta inicial (puede ser unknown):',initialvalue='unknown',parent=self)
        if name is not None:r=self.doc.add(name.strip() or 'unknown');self.selected=[r.id];self.refresh();self.set_tool('polygon');self.canvas.focus_set();self.status.set('Dibuje el polígono · Enter o clic derecho para cerrar')
    def rename(self):
        if self.edit_ok() and self.active():
            try:self.doc.rename(self.active().id,self.name.get());self.refresh()
            except Exception as e:self.error(e)
    def verify(self):
        if self.edit_ok() and self.active():
            try:self.doc.verify(self.active().id,self.gv.get(),self.sv.get());self.refresh()
            except Exception as e:self.error(e);self.update_inspector()
        else:self.update_inspector()
    def accept_selected(self):
        if not self.edit_ok() or not self.selected:return
        self.accept_ids(self.selected)
    def accept_all(self):
        if not self.edit_ok() or not self.doc.regions:return
        if messagebox.askyesno('Aceptar regiones','Confirme que revisó individualmente la geometría y la identidad de todas las regiones. Esto NO confirma que no falten alimentos.'):self.accept_ids([r.id for r in self.doc.regions])
    def accept_ids(self,ids):
        try:
            self.doc.accept(ids,self.name.get() if self.active() and self.active().id in ids else None,self.active().id if self.active() and self.active().id in ids else None)
            self.refresh();self.status.set(f'{len(ids)} regiones aceptadas · guarde la revisión')
        except Exception as e:self.error(e)
    def complete(self):
        if not self.edit_ok():self.full.set(self.doc.complete if self.doc else False);return
        flag=self.full.get()
        if flag and not messagebox.askyesno('Revisión completa','¿Ha revisado toda la imagen, incluidos alimentos omitidos y fondo? Esta confirmación permite usar el fondo como supervisión.'):self.full.set(False);return
        try:self.doc.set_complete(flag);self.refresh()
        except Exception as e:self.error(e);self.full.set(self.doc.complete)
    def delete(self):
        if self.edit_ok() and self.selected and messagebox.askyesno('Eliminar','¿Eliminar las regiones seleccionadas de la anotación? Las predicciones originales se conservan.'):
            self.doc.delete(self.selected);self.selected=[];self.refresh()
    def merge(self):
        if self.edit_ok() and len(self.selected)>1:
            n=simpledialog.askstring('Fusionar','Etiqueta para la unión:',initialvalue=self.doc.get(self.selected[0]).name,parent=self)
            if n:
                try:r=self.doc.merge(self.selected,n);self.selected=[r.id];self.refresh()
                except Exception as e:self.error(e)
    def split_components(self):
        if self.edit_ok() and self.active():
            try:r=self.doc.split_region(self.active().id);self.selected=[x.id for x in r];self.refresh()
            except Exception as e:self.error(e)
    def undo(self):
        if self.edit_ok() and self.doc.undo():self.cancel_points();self.refresh();self.refresh_concepts(reset=True)
    def redo(self):
        if self.edit_ok() and self.doc.redo():self.cancel_points();self.refresh();self.refresh_concepts(reset=True)
    def fit(self):self.zoom=1.;self.pan=[0.,0.];self.request_render()
    def transform(self):
        w,h=self.doc.image.size;cw=max(1,self.canvas.winfo_width());ch=max(1,self.canvas.winfo_height());s=min(cw/w,ch/h)*self.zoom;return s,(cw-w*s)/2+self.pan[0],(ch-h*s)/2+self.pan[1]
    def pos(self,e,clamp=False):
        if not self.doc:return None
        s,x,y=self.transform();u=int(np.floor((e.x-x)/s));v=int(np.floor((e.y-y)/s));h,w=self.doc.shape
        if clamp:return (min(w-1,max(0,u)),min(h-1,max(0,v)))
        return (u,v) if 0<=u<w and 0<=v<h else None
    def request_render(self):
        if not self.render_pending:self.render_pending=True;self.after(25,self.render)
    def render(self):
        self.render_pending=False;self.canvas.delete('all')
        if not self.doc:
            self.canvas.create_text(self.canvas.winfo_width()/2,self.canvas.winfo_height()/2,text='ABRIR IMAGEN  /  IMPORTAR PREDICCIÓN\n\nEdición geométrica y semántica a resolución original',fill=MUTED,font=(self.fontname,13),justify='center');return
        d=self.doc;s,x,y=self.transform();cw=self.canvas.winfo_width();ch=self.canvas.winfo_height();mode=self.view.get();im=d.image if mode=='image' else overlay(d,self.opacity.get(),self.selected,mode=='original',mode=='overlap',only_selected=self.only_selected.get())
        # Only resample the visible viewport, preventing giant zoom bitmaps.
        size=(max(1,cw),max(1,ch));affine=(1/s,0,-x/s,0,1/s,-y/s);viewport=im.transform(size,Image.Transform.AFFINE,affine,resample=Image.Resampling.NEAREST if s>=1 else Image.Resampling.BILINEAR,fillcolor=(8,13,21))
        if mode!='image':
            for r in (d.original if mode=='original' else d.regions):
                if r.id not in self.selected:continue
                vm=Image.fromarray(r.mask.astype('uint8')*255).transform(size,Image.Transform.AFFINE,affine,resample=Image.Resampling.NEAREST,fillcolor=0);a=np.asarray(vm);outer=np.asarray(vm.filter(ImageFilter.MaxFilter(5)));inner=np.asarray(vm.filter(ImageFilter.MinFilter(3)));edge=(outer>0)&(inner==0);pixels=np.asarray(viewport).copy();pixels[edge]=(0,255,204);viewport=Image.fromarray(pixels)
        self.photo=ImageTk.PhotoImage(viewport);self.canvas.create_image(0,0,image=self.photo,anchor='nw')
        if mode!='image':
            for r in (d.original if mode=='original' else d.regions):
                if self.only_selected.get() and self.selected and r.id not in self.selected:continue
                bx,by,w,h=bbox(r.mask)
                if w and h:
                    xx=x+bx*s;yy=y+by*s;txt=r.name if r.id not in self.selected else '✓ '+r.name if r.geometry_verified and r.semantic_verified else r.name+' · selección'
                    if r.id in self.selected:self.canvas.create_rectangle(xx,yy,xx+w*s,yy+h*s,outline=ACCENT,dash=(5,4),width=1)
                    if -120<xx<cw and -20<yy<ch:
                        tag=self.canvas.create_text(xx+4,yy-4,text=txt,anchor='sw',fill=ACCENT if r.id in self.selected else FG,font=(self.fontname,9,'bold'));bb=self.canvas.bbox(tag);back=self.canvas.create_rectangle(bb[0]-4,bb[1]-2,bb[2]+4,bb[3]+2,fill='#101B29',outline=r.color);self.canvas.tag_lower(back,tag)
        if self.points:
            pts=[(x+u*s,y+v*s) for u,v in self.points]
            if len(pts)>1:self.canvas.create_line(*[z for p in pts for z in p],fill=ACCENT,width=2,dash=(4,3))
            for a,b in pts:self.canvas.create_oval(a-3,b-3,a+3,b+3,fill=ACCENT,outline=BG)
        self.zoomlabel.configure(text=f'{s*100:.0f}%');self.canvas_info.configure(text=f'{d.image.width} × {d.image.height} px  |  {mode}  |  {len(d.regions)} regiones  |  pincel {self.radius.get()} px')
    def wheel(self,e,direction):
        if not self.doc:return
        old,x,y=self.transform();u=(e.x-x)/old;v=(e.y-y)/old;self.zoom=min(24,max(.25,self.zoom*(1.2 if direction>0 else 1/1.2)));new,xx,yy=self.transform();self.pan[0]+=e.x-(xx+u*new);self.pan[1]+=e.y-(yy+v*new);self.request_render()
    def pan_start(self,e):self.drag=('pan',e.x,e.y)
    def pan_move(self,e):
        if self.drag and self.drag[0]=='pan':self.pan[0]+=e.x-self.drag[1];self.pan[1]+=e.y-self.drag[2];self.drag=('pan',e.x,e.y);self.request_render()
    def press(self,e):
        self.canvas.focus_set();p=self.pos(e);t=self.tool.get()
        if t=='pan':self.pan_start(e);return
        if not p or not self.doc:return
        if t=='select':
            hits=[r.id for r in self.doc.regions if r.mask[p[1],p[0]]];hits.reverse();hit=hits[(hits.index(self.selected[0])+1)%len(hits)] if hits and len(self.selected)==1 and self.selected[0] in hits else hits[0] if hits else None;
            if hit and e.state&1:self.choose([i for i in self.selected if i!=hit] if hit in self.selected else self.selected+[hit])
            else:self.choose([hit] if hit else [])
            return
        if not self.edit_ok() or not self.active():return
        if t in ('brush','erase'):self.doc.paint(self.active().id,[p],self.radius.get(),t=='erase');self.drag=('paint',p);self.request_render()
        elif t in ('polygon','subtract'):self.points.append(p);self.request_render()
        elif t=='cut':self.points=[p];self.drag=('cut',p);self.request_render()
    def motion(self,e):
        if not self.drag:return
        if self.drag[0]=='pan':self.pan_move(e);return
        p=self.pos(e,True)
        if not p:return
        if self.drag[0]=='paint' and self.active():self.doc.paint(self.active().id,[self.drag[1],p],self.radius.get(),self.tool.get()=='erase',begin=False);self.drag=('paint',p);self.request_render()
        elif self.drag[0]=='cut':self.points.append(p);self.request_render()
    def release(self,e):
        if self.drag:
            if self.drag[0]=='cut':self.finish_points()
            elif self.drag[0]=='paint':self.refresh()
        self.drag=None
    def hover(self,e):
        if self.doc and (p:=self.pos(e)):self.canvas_info.configure(text=f'{self.doc.image.width} × {self.doc.image.height} px  |  x={p[0]} y={p[1]}  |  pincel {self.radius.get()} px')
    def cancel_points(self):self.points=[];self.drag=None;self.request_render()
    def finish_points(self):
        if not self.edit_ok() or not self.active():return
        try:
            if self.tool.get() in ('polygon','subtract'):self.doc.polygon(self.active().id,self.points,self.tool.get()=='subtract')
            elif self.tool.get()=='cut':
                if len(self.points)<2:raise ValueError('Dibuje una línea que atraviese la región.')
                self.selected=[r.id for r in self.doc.split_region(self.active().id,self.points,max(1,self.radius.get()))]
            self.cancel_points();self.refresh()
        except Exception as e:self.error(e);self.cancel_points()
    def save(self):
        if not self.doc or not self.guard():return False
        if (self.tabs.index(self.tabs.select())==5 or self.concept_dirty()) and not self.commit_concepts():return False
        try:
            
            if self.active() and self.name.get()!=self.active().name:self.doc.rename(self.active().id,self.name.get())
            p=self.dataset.save(self.doc,self.split.get());self.refresh_history();self.refresh();self.status.set(f'Revisión guardada · {p.name[:12]} · {self.split.get()}');return True
        except Exception as e:self.error(e);return False
    def refresh_history(self):
        self.hist.delete(*self.hist.get_children());self.histrows={r['id']:r for r in self.dataset.history()}
        for r in self.histrows.values():self.hist.insert('','end',iid=r['id'],values=(r['created'][:19],r['image_id'][:20],r['split'],'Completa' if r['complete'] else 'Borrador',r['regions']))
    def open_revision(self):
        ids=self.hist.selection()
        if ids and self.ask_discard():
            try:self.set_doc(self.dataset.load(self.histrows[ids[0]]['path']))
            except Exception as e:self.error(e)
    def export(self):
        if not self.guard():return
        try:p=self.dataset.export();self.status.set(f'Exportado: {p}');messagebox.showinfo('Dataset exportado',str(p)+'\n\nCOCO por split y manifest de revisiones. No se ha entrenado ningún modelo.')
        except Exception as e:self.error(e)
    def settings(self):
        if not self.ask_discard():return
        w=tk.Toplevel(self);w.title('Configuración local');w.configure(bg=PANEL);w.geometry('760x265');w.transient(self);w.grab_set();pv=tk.StringVar(value=str(self.project));dv=tk.StringVar(value=str(self.dataset.root))
        for n,var in [('Proyecto M4 (contiene experiments/m4_image_fusion.py)',pv),('Dataset de anotaciones',dv)]:
            self.label(w,n,color=MUTED).pack(fill='x',padx=16,pady=(14,4));f=ttk.Frame(w,style='Panel.TFrame');f.pack(fill='x',padx=16);ttk.Entry(f,textvariable=var).pack(side='left',fill='x',expand=True);self.button(f,'Examinar',lambda v=var: v.set(p) if (p:=filedialog.askdirectory(parent=w)) else None,side='right',padx=5)
        def apply():
            try:self.project=Path(pv.get());self.dataset=Dataset(dv.get());self.dataset_label.configure(text=str(self.dataset.root));self.doc=None;self.selected=[];self.tree.delete(*self.tree.get_children());self.name.set('');self.gv.set(False);self.sv.set(False);self.full.set(False);self.crop.configure(image='');self.detail.configure(text='Seleccione una región.');[v.set('—') for v in self.metric_vars];self.refresh_history();self.request_render();w.destroy()
            except Exception as e:self.error(e)
        self.button(w,'Aplicar',apply,True,pady=20)
    def append_log(self,line):self.log.configure(state='normal');self.log.insert('end',line);self.log.see('end');self.log.configure(state='disabled')
    def infer(self):
        if not self.doc or not self.guard() or not self.commit_label():return
        if self.tabs.index(self.tabs.select())==5 and not self.force_global and not self.commit_concepts():return
        model=self.model.get();semantic=model in ('Qwen 4','SigLIP 2')
        if self.doc.image.width*self.doc.image.height>1_000_000:messagebox.showerror('Inferencia','Use una copia de hasta 1 MP para inferencia. La edición manual conserva resolución original.');return
        if not self.ask_discard():return
        if not (self.project/'experiments'/'m4_image_fusion.py').is_file():self.error('No se encontró experiments/m4_image_fusion.py. Revise Configuración.');return
        options={'model':model,'confidence':.25 if model=='SAM 3' else .05,'min_area':16};terms=active_terms(self.doc) if not self.force_global else [];review=latest_review(self.doc)
        if terms and model in ('M4','SAM 3','YOLOE','Qwen 4','SigLIP 2'):options['concepts']=terms;options['concept_mode']='human_guided'
        if terms and model not in ('M4','SAM 3','YOLOE','Qwen 4','SigLIP 2'):self.status.set(model+' no utiliza el banco de conceptos')
        if model in ('SAM 3','YOLOE') and not terms:
            concepts=simpledialog.askstring(model,'Conceptos en inglés separados por coma (ej. rice, fried egg):',initialvalue=self.last_concepts or ', '.join(suggested(self.doc)),parent=self)
            if concepts is None:return
            options['concepts']=list(dict.fromkeys(x.strip() for x in concepts.split(',') if x.strip()))
            if not options['concepts']:self.error('Introduzca al menos un concepto.');return
            self.last_concepts=concepts
        if not semantic and self.doc.regions and not messagebox.askyesno('Detectar con '+model,'Se reemplazará la propuesta de trabajo. Las revisiones guardadas se conservan. ¿Continuar?'):return
        cfg=get_config(self.project.resolve().parent)
        py=cfg.inference_python
        if not py.is_file():self.error(f'No se encontró Python de inferencia: {py}');return
        run=self.project/'outputs'/'experiments'/('exp_013_m4_full_image_fusion' if model=='M4' else 'studio_experts')/('studio_'+uuid.uuid4().hex[:16]);run.mkdir(parents=True);source=run/'studio_input.png';self.doc.image.save(source);self.doc.image.save(run/'original.png');write(run/'studio_options.json',options)
        if review:write(run/'concept_review.json',review)
        if semantic:
            rs=[] if self.force_global else [r for r in self.doc.regions if r.mask.any()]
            if not self.force_global and self.selected and len(self.selected)<len(rs):
                choice=messagebox.askyesnocancel('Alcance semántico','Sí: etiquetar sólo las regiones seleccionadas.\nNo: etiquetar todas las regiones dibujadas.\nCancelar: no ejecutar.',parent=self)
                if choice is None:
                    import shutil;shutil.rmtree(run);return
                if choice:rs=[r for r in rs if r.id in self.selected]
            if not self.force_global and self.doc.regions and not rs:self.error('Dibuje una región no vacía o seleccione otra.');return
            write(run/'semantic_input.json',{'ids':[r.id for r in rs],'image_id':self.doc.image_id});np.savez_compressed(run/'semantic_input.npz',masks=np.asarray([r.mask for r in rs],bool).reshape(-1,*self.doc.shape))
        self.job_active=True;self.progress.start(12);self.tabs.select(2);self.status.set(model+' ejecutándose · revise el registro');self.append_log('\n>>> '+model+' | '+str(run)+'\n')
        def worker():
            try:
                flags=subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
                args=[str(py),'-u','-m','experiments.m4_image_fusion','--image',str(source),'--out',str(run)] if model=='M4' and not terms else [str(py),'-u',str(Path(__file__).resolve().with_name('engine_worker.py')),str(run)]
                env=os.environ.copy();env['TOPOGRAPH_HOME']=str(cfg.root)
                self.job=subprocess.Popen(args,cwd=self.project,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',creationflags=flags,start_new_session=os.name!='nt')
                with (run/'execution.log').open('w',encoding='utf8') as f:
                    for line in self.job.stdout:f.write(line);f.flush();self.bus.put(('log',line))
                rc=self.job.wait();self.bus.put(('done',(rc,run,model)))
            except Exception:self.bus.put(('log',traceback.format_exc()));self.bus.put(('done',(-1,run,model)))
        threading.Thread(target=worker,daemon=True).start()
    def apply_semantic(self,run):
        v=read(run/'semantic_result.json');d=self.doc
        if v['image_id']!=d.image_id:raise ValueError('Resultado de otra imagen')
        rows=v['regions'];d.checkpoint();previous_complete=d.complete
        for r in rows:
            region=d.get(r['id']);region.evidence={**region.evidence,'semantic_suggestion':r,'semantic_source':v['model']};region.semantic_verified=False;region.name=r['label']
        d.event('semantic_expert',path=str(run),model=v['model'],regions=rows,global_suggestions=v['global_suggestions'],result_sha256=digest(run/'semantic_result.json'))
        if not rows:d.complete=previous_complete
        if v['global_suggestions']:self.last_concepts=', '.join(v['global_suggestions'])
        self.refresh_concepts(reset=latest_review(d) is None);self.refresh();self.tabs.select(5 if not rows else 0);self.status.set(v['model']+' · sugerencias pendientes de revisión')
    def cancel_job(self):
        p=self.job
        if not p or p.poll() is not None:return
        if not messagebox.askyesno('Cancelar M4','¿Detener el proceso M4 y sus subprocesos? Se conservan los resultados parciales. Ollama podría mantener el modelo cargado.'):return
        try:
            if os.name=='nt':subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                import signal;os.killpg(p.pid,signal.SIGTERM)
            self.status.set('Cancelación solicitada')
        except Exception as e:self.error(e)
    def poll(self):
        try:
            while True:
                kind,v=self.bus.get_nowait()
                if kind=='log':self.append_log(v)
                else:
                    rc,run,model=v;self.job_active=False;self.job=None;self.progress.stop()
                    if rc==0:
                        try:
                            if model in ('Qwen 4','SigLIP 2'):self.apply_semantic(run)
                            else:
                                old=self.doc;new=load_m4(run)
                                if old and old.image_id==new.image_id:
                                    new.events=[e for e in old.events if e.get('action') in ('concept_review','semantic_expert')]+new.events;new.revision=old.revision
                                self.set_doc(new);self.status.set(model+' terminado · acepte o corrija las regiones antes de guardar')
                        except Exception as e:self.error(e)
                    else:self.status.set(f'{model} no completado ({rc}). Registro: {run}');messagebox.showwarning(model,'No se completó la inferencia. Consulte el registro. La imagen anterior permanece intacta.')
        except queue.Empty:pass
        self.after(150,self.poll)
    def close(self):
        if self.ask_discard():self.destroy()


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,default=DEFAULT_PROJECT);p.add_argument('--dataset',type=Path,default=DEFAULT_DATA);p.add_argument('--run',type=Path);p.add_argument('--image',type=Path);a=p.parse_args();app=Studio(a.project,a.dataset)
    if a.run:app.set_doc(load_m4(a.run))
    elif a.image:app.set_doc(Document(load_image(a.image),a.image))
    app.mainloop()
