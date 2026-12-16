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

BASE = Path(__file__).resolve().parent


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(rows, classes):
    import numpy as np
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


def compute(device):
    import numpy as np
    import torch
    from torch import nn
    from torchvision import models, transforms
    from PIL import Image
    contract=load_json(BASE/'config/model_contract.json')
    manifest=load_json(BASE/'config/samples.json')
    weight=BASE/'model/best_model.pth'
    if not weight.is_file():
        raise FileNotFoundError('Put the original best_model.pth in NNGA_Demo/model/. See README_TR.md.')
    if sha(weight)!=contract['checkpoint_sha256']:raise ValueError('Wrong checkpoint SHA-256; original last-block weights required.')
    torch.set_num_threads(min(4,torch.get_num_threads()))
    # T4 reference does not use TF32; preserve FP32 precision on newer local GPUs.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    checkpoint=torch.load(weight,map_location='cpu',weights_only=True)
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
            pred=int(probability.argmax());truth=classes.index(entry['true_leaf'])
            logits[0,pred].backward(retain_graph=pred!=truth)
            predicted_cam=cam()
            true_cam=None
            if pred!=truth:
                logits[0,truth].backward();true_cam=cam()
            confidence=float(probability[pred].item())
            expected=entry['expected_predicted_leaf']
            if classes[pred]!=expected or abs(confidence-entry['expected_confidence'])>contract['confidence_absolute_tolerance']:
                raise ValueError(f'Frozen replay failed for {image.name}: actual={classes[pred]} {confidence:.9f}, expected={expected} {entry["expected_confidence"]:.9f}')
            loss=float(torch.nn.functional.cross_entropy(logits.detach(),torch.tensor([truth],device=device)).item())
            rows.append({'file':entry['file'],'true_leaf':entry['true_leaf'],'predicted_leaf':classes[pred],
                         'correct':pred==truth,'confidence':confidence,'true_class_probability':float(probability[truth].item()),
                         'loss':loss,'probabilities':probability.cpu().tolist(),'prediction_reproduced':True})
            panels.append({'raw':raw,'predicted_cam':predicted_cam,'true_cam':true_cam})
            print(f'Prediction + Grad-CAM {i}/{len(manifest["samples"])}: {classes[pred]} | true={entry["true_leaf"]}',flush=True)
    finally:handle.remove()
    scores=metrics(rows,classes)
    result={'status':'local_demo_verified','checkpoint_sha256':sha(weight),'device':device,
            'seconds':time.monotonic()-started,'reproduced':sum(r['prediction_reproduced'] for r in rows),
            'sample_selection':manifest['selection'],'metrics':scores,'predictions':rows,
            'note':'Ten historically correct and two historically incorrect selected examples; not a new general performance estimate.'}
    output=BASE/'output';output.mkdir(exist_ok=True)
    (output/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result,panels,classes


def show(result,panels,classes,verify=False):
    import matplotlib
    if verify:matplotlib.use('Agg')
    else:matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button
    import numpy as np
    from PIL import Image
    rows=result['predictions'];scores=result['metrics'];full=load_json(BASE/'config/full_test_metrics.json')
    plt.rcParams.update({'font.size':10})
    fig=plt.figure(figsize=(15,8.5),facecolor='white')
    grid=fig.add_gridspec(2,3,height_ratios=[1.15,1],left=.04,right=.98,top=.9,bottom=.12,wspace=.18,hspace=.25)
    axes=[fig.add_subplot(grid[0,i]) for i in range(3)]
    info=fig.add_subplot(grid[1,:2]);cm_axis=fig.add_subplot(grid[1,2]);state={'index':0}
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
        fig.suptitle(f'NNGA | Mehmet Yusuf Ocak - Erasmus | {index+1}/{len(rows)} | '+('CORRECT' if r['correct'] else 'INCORRECT'),
                     fontsize=17,color='#177245' if r['correct'] else '#b22222')
        top=sorted(zip(classes,r['probabilities']),key=lambda x:x[1],reverse=True)[:3]
        text=[f'True leaf: {r["true_leaf"]}    Predicted leaf: {r["predicted_leaf"]}',
              f'Confidence: {r["confidence"]:.6f}    P(true): {r["true_class_probability"]:.6f}    Image loss: {r["loss"]:.6f}',
              'Top 3: '+ ' | '.join(f'{name}: {p:.4f}' for name,p in top),'',
              'SELECTED 12-IMAGE DEMO (10 correct + 2 incorrect by design)',
              f'Accuracy {scores["accuracy"]:.2%} | Macro-F1 {scores["macro_f1"]:.2%} | Balanced acc. {scores["balanced_accuracy"]:.2%}',
              f'Macro precision {scores["macro_precision"]:.2%} | Macro recall {scores["macro_recall"]:.2%} | Mean loss {scores["mean_loss"]:.6f}',
              'Macro averages: classes with true support in these 12 selected images.','',
              'RECORDED FULL TEST (19,500 images; original last-block model)',
              f'Accuracy {full["leaf_metrics"]["accuracy"]:.4%} | Macro-F1 {full["leaf_metrics"]["macro_f1"]:.4%} | Balanced acc. {full["leaf_metrics"]["balanced_accuracy"]:.4%}',
              f'Test loss {full["loss"]:.6f} | Parent accuracy {full["parent_metrics"]["accuracy"]:.4%}',
              'Full-test evidence is stored; only the 12-image demo is recomputed here.',
              'Grad-CAM shows score influence, not a medically verified tumor boundary.']
        info.clear();info.axis('off');info.text(0,1,'\n'.join(text),va='top',fontsize=9.6,linespacing=1.5)
        matrix=np.asarray(scores['confusion_matrix']);used=np.flatnonzero(matrix.sum(0)+matrix.sum(1))
        cm_axis.clear();small=matrix[np.ix_(used,used)];cm_axis.imshow(small,cmap='Blues',vmin=0,vmax=max(1,small.max()))
        cm_axis.set_xticks(range(len(used)),[classes[j] for j in used],rotation=65,ha='right',fontsize=6)
        cm_axis.set_yticks(range(len(used)),[classes[j] for j in used],fontsize=6)
        for y in range(len(used)):
            for x in range(len(used)):
                if small[y,x]:cm_axis.text(x,y,str(small[y,x]),ha='center',va='center',fontsize=8)
        cm_axis.set_title('Selected-demo confusion matrix',fontsize=10);cm_axis.set_ylabel('True');cm_axis.set_xlabel('Predicted')
        fig.canvas.draw_idle()
    draw(0)
    def key(event):
        if event.key in ('right','down',' '):draw(state['index']+1)
        elif event.key in ('left','up'):draw(state['index']-1)
        elif event.key=='escape':plt.close(fig)
    fig.canvas.mpl_connect('key_press_event',key)
    if verify:
        from matplotlib.backend_bases import KeyEvent
        for pressed,expected in [('right',1),('left',0),('left',len(rows)-1),('right',0)]:
            fig.canvas.callbacks.process('key_press_event',KeyEvent('key_press_event',fig.canvas,key=pressed))
            assert state['index']==expected
        result['navigation_callbacks_verified_without_window']=True
        result['desktop_event_loop_tested']=False
        (BASE/'output/verification.json').write_text(json.dumps(result,indent=2)+'\n')
        fig.savefig(BASE/'output/demo_preview.png',dpi=110)
        wrong_index=next(i for i,row in enumerate(rows) if not row['correct'])
        draw(wrong_index);fig.savefig(BASE/'output/demo_error_preview.png',dpi=110)
        plt.close(fig);return
    prev=Button(fig.add_axes([.32,.025,.13,.04]),'< Previous')
    nxt=Button(fig.add_axes([.55,.025,.13,.04]),'Next >')
    prev.on_clicked(lambda _:draw(state['index']-1));nxt.on_clicked(lambda _:draw(state['index']+1))
    fig.text(.5,.085,'Left / Right arrows: navigate     Esc: exit     Inference and heatmaps computed at startup',ha='center',fontsize=10)
    manager=plt.get_current_fig_manager()
    if hasattr(manager,'window'):
        manager.resize(min(1500,manager.window.winfo_screenwidth()-60),
                       min(850,manager.window.winfo_screenheight()-120))
    plt.show()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true')
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');args=parser.parse_args()
    result,panels,classes=compute(args.device)
    show(result,panels,classes,args.verify)
    print('Verified replay:',result['reproduced'],'/',len(result['predictions']))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(f'DEMO ERROR: {exc}',file=sys.stderr)
        raise
