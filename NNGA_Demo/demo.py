"""Offline NNGA demonstration. Run: py -3.10 demo.py; arrows navigate, Esc exits.

--verify computes the same predictions/Grad-CAM without opening a desktop window.
Only the selected 12 images are replayed; full-test metrics are recorded evidence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import csv
from functools import lru_cache

BASE = Path(__file__).resolve().parent
DEFAULT_MODEL = 'robust'


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_profile(model_id):
    registry=load_json(BASE/'config/model_profiles.json')
    if model_id not in registry['models']:
        raise ValueError(f'Unknown model: {model_id}')
    return registry['models'][model_id]


def recorded_metrics(model_id):
    profile=model_profile(model_id)
    path=BASE/profile['metrics_file']
    if sha(path)!=profile['metrics_sha256']:
        raise ValueError(f'Recorded metrics hash mismatch: {model_id}')
    return load_json(path)


def verified_weight(model_id):
    profile=model_profile(model_id)
    path=BASE/profile['weights_file']
    if not path.is_file():
        raise FileNotFoundError(
            f'{profile["label"]} checkpoint is missing.\n'
            f'Download from Drive: {profile["drive_path"]}\n'
            f'Save as: {path}\n'
            'See NNGA_Demo/README.md. Original-only startup: py -3.10 demo.py --model original')
    if sha(path)!=profile['checkpoint_sha256']:
        raise ValueError(f'Wrong checkpoint SHA-256 for {profile["label"]}; check the selected model and filename.')
    return path


def metrics(rows, classes):
    import numpy as np
    labelled=[r for r in rows if r['true_leaf'] in classes]
    if not labelled:
        return {'support':0,'accuracy':None,'macro_precision':None,'macro_recall':None,
                'macro_f1':None,'balanced_accuracy':None,'mean_loss':None,
                'macro_scope':'No ground-truth labels supplied',
                'confusion_matrix':np.zeros((len(classes),len(classes)),dtype=int).tolist()}
    rows=labelled
    y = [r['true_leaf'] for r in rows]
    p = [r['predicted_leaf'] for r in rows]
    supported = [c for c in classes if c in y]
    precision=[];recall=[];f1=[]
    matrix=np.zeros((len(classes),len(classes)),dtype=int)
    for t, pred in zip(y,p): matrix[classes.index(t),classes.index(pred)]+=1
    for c in supported:
        tp=sum(t==c and pred==c for t,pred in zip(y,p))
        pr=tp/p.count(c) if c in p else 0.0
        re=tp/y.count(c)
        precision.append(pr);recall.append(re);f1.append(2*pr*re/(pr+re) if pr+re else 0.0)
    return {'support':len(rows),'accuracy':sum(t==pred for t,pred in zip(y,p))/len(rows),
            'macro_precision':float(np.mean(precision)),'macro_recall':float(np.mean(recall)),
            'macro_f1':float(np.mean(f1)),'balanced_accuracy':float(np.mean(recall)),
            'mean_loss':float(np.mean([r['loss'] for r in rows])),
            'macro_scope':'Only truth-supported classes in the deliberately selected demonstration set',
            'confusion_matrix':matrix.tolist()}


@lru_cache(maxsize=1)
def source_catalog():
    root=BASE.parent
    manifest=root/'research/splits/practical_leakage_reduced_split_v1.csv'
    if not manifest.is_file():return {}
    contract=load_json(BASE/'config/model_contract.json')
    if sha(manifest)!=contract['split_manifest_sha256']:
        raise ValueError('Fixed source split manifest hash mismatch')
    with manifest.open(encoding='utf-8-sig',newline='') as handle:
        return {Path(r['relative_path']).name.casefold():r for r in csv.DictReader(handle)}


def source_label(path,digest):
    entry=source_catalog().get(path.name.casefold())
    if entry is None:return None
    reference=BASE.parent/'archive/Multi Cancer/Multi Cancer'/entry['relative_path']
    if not reference.is_file() or sha(reference)!=digest:return None
    return {'sha256':digest,'true_leaf':entry['subclass'],'source_split':entry['split'],
            'label_source':'Fixed split catalog and byte match to the local original dataset file'}


def select_samples(args):
    default=load_json(BASE/'config/samples.json')
    bank=load_json(BASE/'config/bank.json')
    if args.bank_class:
        candidates=[r for r in bank['samples'] if r['true_leaf']==args.bank_class]
        if not candidates:raise ValueError('Unknown bank class; see bank/ or --list-classes')
        if not 1<=args.count<=5:raise ValueError('--count must be 1..5')
        return {'selection':f'First {args.count} predetermined bank images for {args.bank_class}; class is not model input',
                'samples':candidates[:args.count],'strict_replay':False}
    if args.all_bank:return {**bank,'strict_replay':False}
    if not args.images:return {**default,'strict_replay':True}
    known={r['sha256']:r for r in default['samples']+bank['samples']}
    if args.true_labels and len(args.true_labels)!=len(args.images):raise ValueError('One --true-labels value per image is required')
    rows=[]
    for i,value in enumerate(args.images):
        path=Path(value).expanduser()
        if not path.is_file():path=BASE/path
        if not path.is_file():raise FileNotFoundError(value)
        path=path.resolve();digest=sha(path)
        record={**known[digest]} if digest in known else source_label(path,digest) or {'sha256':digest,'true_leaf':None}
        if args.true_labels:
            supplied=args.true_labels[i]
            if record.get('true_leaf') is not None and supplied!=record['true_leaf']:raise ValueError('Supplied label conflicts with known image label')
            record['true_leaf']=supplied
        record['file']=str(path);rows.append(record)
    return {'selection':'User-supplied image paths; labels are known bank metadata or explicitly supplied, never inferred from prediction',
            'samples':rows,'strict_replay':False}


def compute(device,manifest=None,model_id=DEFAULT_MODEL):
    import numpy as np
    import torch
    from torch import nn
    from torchvision import models, transforms
    from PIL import Image
    contract=load_json(BASE/'config/model_contract.json')
    profile=model_profile(model_id)
    if manifest is None:manifest=load_json(BASE/'config/samples.json')
    weight=verified_weight(model_id)
    recorded_metrics(model_id)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    # T4 reference does not use TF32; preserve FP32 precision on newer local GPUs.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    checkpoint=torch.load(weight,map_location='cpu',weights_only=True)
    if profile.get('training_contract_sha256'):
        assert checkpoint.get('training_contract_sha256')==profile['training_contract_sha256'],'Training contract mismatch'
        assert checkpoint.get('epoch')==profile['selected_epoch'],'Selected epoch mismatch'
    classes=contract['class_names']
    assert checkpoint['class_names']==classes and len(classes)==26
    for key in ('model','target_level','image_size','normalization'):
        assert checkpoint['args'][key]==contract[key],key
    if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; use --device cpu')
    model=models.resnet18(weights=None)
    model.fc=nn.Sequential(nn.Dropout(checkpoint['args'].get('dropout') or 0.30),nn.Linear(model.fc.in_features,26))
    model.load_state_dict(checkpoint['model_state_dict'],strict=True)
    model.to(device).eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    transform=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
                                  transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    capture={}
    def hook(_module,_args,output):
        capture['activation']=output
        output.register_hook(lambda grad:capture.update(gradient=grad))
    handle=model.layer4[1].conv2.register_forward_hook(hook)
    def cam():
        value=torch.relu((capture['activation']*capture['gradient'].mean((2,3),keepdim=True)).sum(1))[0].detach()
        value=value-value.min()
        if value.max().item()>0:value=value/value.max()
        return value.cpu().numpy()
    rows=[]; panels=[]; started=time.monotonic()
    try:
        for i,entry in enumerate(manifest['samples'],1):
            image=BASE/entry['file']
            assert sha(image)==entry['sha256'],image
            with Image.open(image) as im:rgb=im.convert('RGB');raw=np.asarray(rgb).copy();tensor=transform(rgb).unsqueeze(0).to(device).requires_grad_(True)
            model.zero_grad(set_to_none=True)
            logits=model(tensor);probability=logits.softmax(1).detach()[0]
            assert torch.isfinite(probability).all()
            pred=int(probability.argmax());truth=classes.index(entry['true_leaf']) if entry.get('true_leaf') in classes else None
            logits[0,pred].backward(retain_graph=truth is not None and pred!=truth)
            predicted_cam=cam()
            true_cam=None
            if truth is not None and pred!=truth:
                logits[0,truth].backward();true_cam=cam()
            confidence=float(probability[pred].item())
            # Existing frozen expectations belong only to the original checkpoint.
            expected=entry.get('expected_predicted_leaf') if model_id=='original' else None
            reproduced=(classes[pred]==expected and abs(confidence-entry['expected_confidence'])<=contract['confidence_absolute_tolerance']) if expected else None
            if manifest.get('strict_replay',True) and reproduced is False:
                raise ValueError(f'Frozen replay failed for {image.name}: actual={classes[pred]} {confidence:.9f}, expected={expected} {entry["expected_confidence"]:.9f}')
            loss=float(torch.nn.functional.cross_entropy(logits.detach(),torch.tensor([truth],device=device)).item()) if truth is not None else None
            rows.append({'file':entry['file'],'true_leaf':entry['true_leaf'],'predicted_leaf':classes[pred],
                         'source_split':entry.get('source_split','unknown'),
                         'correct':pred==truth if truth is not None else None,'confidence':confidence,'true_class_probability':float(probability[truth].item()) if truth is not None else None,
                         'loss':loss,'probabilities':probability.cpu().tolist(),'prediction_reproduced':reproduced})
            panels.append({'raw':raw,'predicted_cam':predicted_cam,'true_cam':true_cam})
            print(f'Prediction + Grad-CAM {i}/{len(manifest["samples"])}: {classes[pred]} | true={entry["true_leaf"]} | {image}',flush=True)
    finally:handle.remove()
    scores=metrics(rows,classes)
    result={'status':'local_demo_verified','checkpoint_sha256':sha(weight),'device':device,
            'model_id':model_id,'model_label':profile['label'],'input_manifest':manifest,
            'seconds':time.monotonic()-started,'reproduced':sum(r['prediction_reproduced'] is True for r in rows),
            'sample_selection':manifest['selection'],'metrics':scores,'predictions':rows,
            'note':'Selected demonstration images; these metrics are not a new full-test or independent-source performance estimate.'}
    output=BASE/'output';output.mkdir(exist_ok=True)
    (output/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    (output/f'verification_{model_id}.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result,panels,classes


def draw_confusion_panel(ax,scores,rows,classes):
    import numpy as np
    matrix=np.asarray(scores['confusion_matrix'])
    used=np.flatnonzero(matrix.sum(0)+matrix.sum(1))
    ax.clear()
    if scores['support']<=1 or len(used)<=1:
        ax.axis('off')
        correct=sum(r['correct'] is True for r in rows)
        wrong=sum(r['correct'] is False for r in rows)
        ax.set_title('Selection summary',fontsize=11)
        text=(f'Loaded images: {len(rows)}\nLabelled images: {scores["support"]}\n'
              f'Correct: {correct}\nIncorrect: {wrong}\nUnknown label: {len(rows)-scores["support"]}\n\n'
              'Confusion matrix omitted:\nthis selection is too small\nor contains only one class.')
        ax.text(.05,.9,text,transform=ax.transAxes,va='top',fontsize=11,linespacing=1.6)
        return 'summary'
    ax.set_axis_on()
    small=matrix[np.ix_(used,used)];maximum=max(1,small.max())
    ax.imshow(small,cmap='Blues',vmin=0,vmax=maximum)
    ax.set_xticks(range(len(used)),[classes[j] for j in used],rotation=65,ha='right',fontsize=6)
    ax.set_yticks(range(len(used)),[classes[j] for j in used],fontsize=6)
    for y in range(len(used)):
        for x in range(len(used)):
            if small[y,x]:ax.text(x,y,str(small[y,x]),ha='center',va='center',fontsize=8,
                                 color='white' if small[y,x]>.5*maximum else 'black')
    ax.set_title('Selected labelled images: confusion matrix',fontsize=10)
    ax.set_ylabel('True');ax.set_xlabel('Predicted')
    return 'matrix'


def show(result,panels,classes,verify=False):
    import matplotlib
    if verify:matplotlib.use('Agg')
    else:matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button
    import numpy as np
    from PIL import Image
    rows=result['predictions'];scores=result['metrics'];full=recorded_metrics(result['model_id'])
    plt.rcParams.update({'font.size':10})
    fig=plt.figure(figsize=(15,8.5),facecolor='white')
    grid=fig.add_gridspec(2,3,height_ratios=[1.15,1],left=.04,right=.98,top=.9,bottom=.12,wspace=.18,hspace=.25)
    axes=[fig.add_subplot(grid[0,i]) for i in range(3)]
    info=fig.add_subplot(grid[1,:2]);cm_axis=fig.add_subplot(grid[1,2]);state={'index':0,'busy':False,'closed':False}
    def overlay(raw,map_):
        model_rgb=np.asarray(Image.fromarray(raw).resize((224,224),Image.Resampling.BILINEAR))/255.0
        heat=np.asarray(Image.fromarray(map_.astype('float32')).resize((224,224),Image.Resampling.BILINEAR))
        return .6*model_rgb+.4*plt.get_cmap('jet')(heat)[...,:3]
    def draw(index):
        index%=len(rows);state['index']=index;r=rows[index];panel=panels[index]
        for ax in axes:ax.clear();ax.axis('off')
        axes[0].imshow(panel['raw']);axes[0].set_title('Original image (display only)')
        axes[1].imshow(overlay(panel['raw'],panel['predicted_cam']));axes[1].set_title('Grad-CAM: predicted class\n'+r['predicted_leaf'])
        if panel['true_cam'] is not None:
            axes[2].imshow(overlay(panel['raw'],panel['true_cam']));axes[2].set_title('Grad-CAM: true class\n'+r['true_leaf'])
        else:
            axes[2].imshow(panel['predicted_cam'],cmap='jet',vmin=0,vmax=1);axes[2].set_title('Raw predicted-class heatmap\nCoarse layer4.1.conv2 localization')
        status='UNKNOWN TRUTH' if r['correct'] is None else 'CORRECT' if r['correct'] else 'INCORRECT'
        fig.suptitle(f'NNGA | {result["model_label"]} | {index+1}/{len(rows)} | '+status,
                     fontsize=17,color='#555555' if r['correct'] is None else '#177245' if r['correct'] else '#b22222')
        def percent(value):return 'N/A' if value is None else f'{value:.2%}'
        def number(value):return 'N/A' if value is None else f'{value:.6f}'
        top=sorted(zip(classes,r['probabilities']),key=lambda x:x[1],reverse=True)[:3]
        text=[f'True leaf: {r["true_leaf"]}    Predicted leaf: {r["predicted_leaf"]}    Split: {r.get("source_split","unknown")}',
              f'Confidence: {r["confidence"]:.6f}    P(true): {number(r["true_class_probability"])}    Image loss: {number(r["loss"])}',
              'Top 3: '+ ' | '.join(f'{name}: {p:.4f}' for name,p in top),'',
              f'CURRENT DEMO: {len(rows)} images / {scores["support"]} with known labels (not a general benchmark)',
              f'Accuracy {percent(scores["accuracy"])} | Macro-F1 {percent(scores["macro_f1"])} | Balanced acc. {percent(scores["balanced_accuracy"])}',
              f'Macro precision {percent(scores["macro_precision"])} | Macro recall {percent(scores["macro_recall"])} | Mean loss {number(scores["mean_loss"])}',
              'Macro averages: truth-supported classes among the currently loaded labelled images.','',
              f'RECORDED CLEAN FULL TEST (19,500 images; {result["model_label"]})',
              f'Accuracy {full["leaf_metrics"]["accuracy"]:.4%} | Macro-F1 {full["leaf_metrics"]["macro_f1"]:.4%} | Balanced acc. {full["leaf_metrics"]["balanced_accuracy"]:.4%}',
              f'Test loss {number(full.get("loss"))} | Parent accuracy {full["parent_metrics"]["accuracy"]:.4%}',
              'Full-test evidence is stored; only the loaded demonstration images are recomputed.',
              'Grad-CAM shows score influence, not a medically verified tumor boundary.']
        info.clear();info.axis('off');info.text(0,1,'\n'.join(text),va='top',fontsize=9.6,linespacing=1.5)
        draw_confusion_panel(cm_axis,scores,rows,classes)
        fig.canvas.draw_idle()
    draw(0)
    def key(event):
        if event.key=='escape':plt.close(fig)
        elif not state['busy']:
            if event.key in ('right','down',' '):draw(state['index']+1)
            elif event.key in ('left','up'):draw(state['index']-1)
            elif event.key in ('o','O') and 'picker' in state:state['picker'](None)
    fig.canvas.mpl_connect('key_press_event',key)
    if verify:
        from matplotlib.backend_bases import KeyEvent
        for pressed,expected in [('right',1%len(rows)),('left',0),('left',len(rows)-1),('right',0)]:
            fig.canvas.callbacks.process('key_press_event',KeyEvent('key_press_event',fig.canvas,key=pressed))
            assert state['index']==expected
        result['navigation_callbacks_verified_without_window']=True
        result['desktop_event_loop_tested']=False
        (BASE/'output/verification.json').write_text(json.dumps(result,indent=2)+'\n')
        fig.savefig(BASE/'output/demo_preview.png',dpi=110)
        wrong_index=next((i for i,row in enumerate(rows) if row['correct'] is False),0)
        draw(wrong_index);fig.savefig(BASE/'output/demo_error_preview.png',dpi=110)
        plt.close(fig);return
    prev=Button(fig.add_axes([.22,.025,.14,.04]),'< Previous')
    nxt=Button(fig.add_axes([.40,.025,.14,.04]),'Next >')
    choose=Button(fig.add_axes([.58,.025,.19,.04]),'Select images...')
    prev.on_clicked(lambda _:draw(state['index']-1));nxt.on_clicked(lambda _:draw(state['index']+1))
    fig.text(.45,.085,'Left / Right: navigate     O: select images     Esc: exit',ha='center',fontsize=10)
    progress=fig.text(.45,.065,'',ha='center',fontsize=9,color='#245b87')
    manager=plt.get_current_fig_manager()
    from tkinter import filedialog, messagebox, ttk
    import argparse as _argparse
    import queue
    import threading
    completed=queue.Queue()
    profiles=load_json(BASE/'config/model_profiles.json')['models']
    labels={p['label']:key for key,p in profiles.items()}
    selector=ttk.Combobox(manager.canvas.get_tk_widget(),state='readonly',values=list(labels))
    selector.set(result['model_label'])
    selector.place(relx=.79,rely=.935,relwidth=.20,relheight=.04)

    def submit(manifest,model_id,preserve_index=False):
        if state['busy']:return
        state['busy']=True
        state['target_index']=state['index'] if preserve_index else 0
        for button in (prev,nxt,choose):button.set_active(False)
        selector.configure(state='disabled')
        progress.set_text(f'Computing {profiles[model_id]["label"]}: {len(manifest["samples"])} images...')
        fig.canvas.draw_idle()
        def worker():
            try:completed.put(('ok',compute(result['device'],manifest,model_id=model_id)))
            except Exception as exc:completed.put(('error',str(exc)))
        threading.Thread(target=worker,daemon=True).start()
        timer.start()

    def pick(_event):
        if state['busy']:return
        paths=filedialog.askopenfilenames(parent=manager.window,initialdir=str(BASE/'bank'),
            title='Select images - hold Ctrl to select multiple files',
            filetypes=[('Images','*.jpg *.jpeg *.png *.tif *.tiff *.bmp'),('All files','*.*')])
        if not paths:return  # Cancel keeps the current images and metrics unchanged.
        try:
            args=_argparse.Namespace(bank_class=None,all_bank=False,images=list(paths),true_labels=None,count=3)
            submit(select_samples(args),result['model_id'])
        except Exception as exc:messagebox.showerror('Could not load images',str(exc),parent=manager.window)

    def switch_model(_event):
        requested=labels[selector.get()]
        if requested!=result['model_id']:submit(result['input_manifest'],requested,preserve_index=True)

    selector.bind('<<ComboboxSelected>>',switch_model)
    def poll():
        nonlocal result,panels,classes,rows,scores,full
        if state['closed']:return False
        try:kind,payload=completed.get_nowait()
        except queue.Empty:return True
        timer.stop();state['busy']=False
        for button in (prev,nxt,choose):button.set_active(True)
        selector.configure(state='readonly')
        if kind=='error':
            selector.set(result['model_label'])
            progress.set_text('Loading failed; previous images were preserved.')
            messagebox.showerror('Could not load images',payload,parent=manager.window)
        else:
            result,panels,classes=payload;rows=result['predictions'];scores=result['metrics']
            full=recorded_metrics(result['model_id'])
            selector.set(result['model_label'])
            draw(min(state['target_index'],len(rows)-1))
            progress.set_text(f'Loaded {len(rows)} images; labelled: {scores["support"]}.')
        fig.canvas.draw_idle()
        return True
    timer=fig.canvas.new_timer(interval=150);timer.add_callback(poll)
    choose.on_clicked(pick);state['picker']=pick
    def close(_event):
        state['closed']=True;timer.stop()
    fig.canvas.mpl_connect('close_event',close)
    if hasattr(manager,'window'):
        manager.resize(min(1500,manager.window.winfo_screenwidth()-60),
                       min(850,manager.window.winfo_screenheight()-120))
    plt.show()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true')
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--model',choices=['robust','original'],default=DEFAULT_MODEL)
    group=parser.add_mutually_exclusive_group();group.add_argument('--images',nargs='+')
    group.add_argument('--class',dest='bank_class');group.add_argument('--all-bank',action='store_true')
    parser.add_argument('--count',type=int,default=3);parser.add_argument('--list-classes',action='store_true')
    parser.add_argument('--true-labels',nargs='+',choices=load_json(BASE/'config/model_contract.json')['class_names'])
    args=parser.parse_args()
    if args.list_classes:
        print('\n'.join(load_json(BASE/'config/model_contract.json')['class_names']));return
    if args.true_labels and not args.images:parser.error('--true-labels requires --images')
    manifest=select_samples(args)
    result,panels,classes=compute(args.device,manifest,model_id=args.model)
    show(result,panels,classes,args.verify)
    print('Model:',result['model_label'],'| Original-reference matches:',result['reproduced'],'/',len(result['predictions']))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(f'DEMO ERROR: {exc}',file=sys.stderr)
        raise
