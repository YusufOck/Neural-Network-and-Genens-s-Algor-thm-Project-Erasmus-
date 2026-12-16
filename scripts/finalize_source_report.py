"""Approved source-only report scope, figures and Turkish reading guide. No model run."""
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
from copy import deepcopy

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from docx import Document
from docx.text.paragraph import Paragraph
from docx.shared import Cm, Pt
from docx.oxml.ns import qn

import build_final_report_docx as fmt
from integrate_final_report import insert, replace
from add_report_interpretation import CATALOG

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'artifacts/report_scope_20261216'
OUT=ROOT/'deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx'
FIG=ROOT/'research/final_report/source_scope_figures'
RESULT=ROOT/'research/model_results'


def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def pct(x):return f'{100*x:.4f}%'


def metric(arm,variant):
    base=RESULT/'resnet18_controlled_robustness_internal_v1'
    path=(RESULT/'resnet18_internal_robustness_v1/variants'/variant/'metrics.json') if arm=='historical' else base/arm/'variants'/variant/'metrics.json'
    return load(path)


def figures():
    FIG.mkdir(parents=True,exist_ok=True)
    summary=load(RESULT/'resnet18_controlled_robustness_internal_v1/summary.json')
    ids=[r['variant_id'] for r in summary['results']['historical']]
    colors={'historical':'#555555','control':'#bb7733','robust':'#1267a0'}
    fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True)
    for ax,key,label in zip(axes,['accuracy','macro_f1'],['Leaf accuracy (%)','Leaf macro-F1 (%)']):
        for arm in colors:
            ax.plot(range(16),[100*r['leaf'][key] for r in summary['results'][arm]],'o-',label=arm,color=colors[arm],ms=4)
        ax.set_ylim(0,103);ax.set_ylabel(label);ax.grid(alpha=.2);ax.legend(ncol=3,fontsize=9)
    axes[-1].set_xticks(range(16),ids,rotation=55,ha='right',fontsize=8)
    fig.suptitle('Clean-to-corrupted performance and matched robustness recovery\n19,500 identical test images per condition; no smoothed values',fontsize=13)
    fig.tight_layout();fig.savefig(FIG/'23_degradation_and_recovery.png',dpi=180);plt.close(fig)
    def cm_plot(name,variant,arms):
        fig,axes=plt.subplots(1,len(arms),figsize=(6*len(arms),6),squeeze=False)
        for ax,arm in zip(axes[0],arms):
            data=metric(arm,variant);cm=np.asarray(data['leaf_confusion_matrix']);assert cm.shape==(26,26) and cm.sum()==19500
            rates=cm/750
            ax.imshow(rates,cmap='Blues',vmin=0,vmax=1)
            ax.set_xticks(range(26),range(1,27),fontsize=6);ax.set_yticks(range(26),range(1,27),fontsize=6)
            ax.set_xlabel('Predicted class index');ax.set_ylabel('True class index')
            ax.set_title(f'{arm}: {variant}\nAccuracy {pct(data["leaf"]["accuracy"])}',fontsize=11)
            for y,x in zip(*np.where(cm>0)):
                ax.text(x,y,str(cm[y,x]),ha='center',va='center',fontsize=4.5,color='white' if rates[y,x]>.5 else 'black')
        fig.suptitle('Counts in cells; colour = fraction of each 750-image true-class row\nClass indices 1–26 follow the taxonomy order in Appendix A',fontsize=11)
        fig.tight_layout();fig.savefig(FIG/name,dpi=220);plt.close(fig)
    cm_plot('24_clean_confusion.png','clean',['historical'])
    cm_plot('25_resolution64_confusion.png','resolution_64',['historical','robust'])
    cm_plot('26_grayscale_confusion.png','saturation_0_0',['historical','robust'])
    names=list(metric('historical','clean')['leaf']['per_class'])
    # Explicit model class order, rather than JSON alphabetical order.
    names=load(ROOT/'config/live_demo_resnet18_lastblock_v1.json')['class_names']
    entries=[('Original clean','historical','clean'),('Original grayscale','historical','saturation_0_0'),('Matched control grayscale','control','saturation_0_0'),('Robust grayscale','robust','saturation_0_0')]
    matrix=np.asarray([[100*metric(arm,var)['leaf']['per_class'][leaf]['recall'] for _,arm,var in entries] for leaf in names])
    fig,ax=plt.subplots(figsize=(8,10));im=ax.imshow(matrix,cmap='YlGnBu',vmin=0,vmax=100,aspect='auto')
    ax.set_yticks(range(26),names,fontsize=8);ax.set_xticks(range(4),[x[0] for x in entries],rotation=20,ha='right',fontsize=9)
    for y in range(26):
        for x in range(4):ax.text(x,y,f'{matrix[y,x]:.1f}',ha='center',va='center',fontsize=8,color='white' if matrix[y,x]>65 else 'black')
    ax.set_title('Per-class recall (%): effects hidden by overall accuracy');fig.colorbar(im,ax=ax,label='Recall (%)',shrink=.6)
    fig.tight_layout();fig.savefig(FIG/'27_perclass_recall.png',dpi=180);plt.close(fig)
    # Existing panels contain original, corrupted and matched-model predictions.
    panels=RESULT/'resnet18_controlled_robustness_internal_v1/before_after_panels'
    chosen=[panels/name for name in ['kidney_normal__resolution.png','lymph_mcl__jpeg.png',
                                     'lung_aca__saturation.png','oral_scc__saturation.png']]
    fig,axes=plt.subplots(4,1,figsize=(12,13))
    for ax,path in zip(axes,chosen):
        ax.imshow(Image.open(path));ax.axis('off')
    fig.suptitle('Illustrative frozen review examples; numerical results use all test images',fontsize=12)
    fig.tight_layout();fig.savefig(FIG/'28_corruption_examples.png',dpi=180);plt.close(fig)
    return summary,ids


NEW_CATALOG=[
(23,'Degradation and recovery','Raw accuracy and macro-F1 for all 16 conditions compare the original model and the matched control/robust pair. The clean point is the reference; category spacing is not a continuous physical severity axis.','Which comparison supports the augmentation effect?','The matched control versus robust pair shares initialization, budget and selection. The original model is useful historical context but follows a different selection rule.'),
(24,'Clean source confusion','The original clean matrix has 19,431 correct and 69 incorrect outputs. Each row has 750 images; the colour is row-normalized and numbers are raw counts.','Does the diagonal prove zero leakage?','No. It summarizes recorded prediction correctness on the known-family-grouped split, not unknown biological relationships.'),
(25,'Resolution loss and recovery','At 64-pixel resolution, original accuracy falls to 67.5538%; robust accuracy is 94.6974%. Matched control accuracy is 74.7949%. Off-diagonal cells show which classes fail.','Why does resolution reduction hurt?','Downsampling discards fine spatial detail. That mechanism is consistent with the observed drop, but no expert analysis isolated the decisive structures.'),
(26,'Desaturation loss and recovery','Removing colour reduces original accuracy to 55.0051%; robust accuracy reaches 84.5487%, against 65.5282% for matched control. Residual errors remain visible.','Does this prove the original only used colour?','No. Colour removal changes available information, and the intervention affects model responses. It does not show that spatial features were unused.'),
(27,'Per-class recall','Rows show the fraction of each true class recognized under clean/grayscale conditions and different models. Overall accuracy can hide strongly unequal class sensitivity.','Why show recall in addition to accuracy?','Equal class support makes accuracy equal mean recall here, but the mean still hides individual class failures.'),
(28,'Corrupted image examples','Four stored review panels illustrate two successful recoveries and two residual failures. This illustrative selection was made after inspecting outcomes; it is not an accuracy sample.','Were only successful recoveries selected?','No. Recovery and residual-error examples are both included. All 16 full-cohort outcomes establish numerical performance.'),
(29,'Raw validation fluctuations','The original 12-epoch history contains loss increases at epochs 6, 10 and 12; full-scale and zoomed plots use the same raw data.','Why is the curve not very jagged?','Twelve epoch averages and plot scale can make fluctuations hard to see. Jaggedness is not a correctness requirement and no smoothing/noise was added.')]


def update_report(summary,ids):
    WORK.mkdir(parents=True,exist_ok=True)
    backup=WORK/'report_before_scope_change.docx'
    if not backup.exists():shutil.copy2(OUT,backup)
    doc=Document(backup);elements=list(doc.element.body)
    if len(elements)!=462 or ''.join(elements[261].xpath('.//w:t/text()'))!='10. Robustness and Independent-Source Evaluation':
        raise ValueError('The immutable pre-scope backup is required; refusing positional edits on another document version.')
    def par(i):return Paragraph(elements[i],doc._body)
    def settext(i,text):replace(par(i),text)
    # Remove completed outside-cohort results and the separate stain intervention.
    for a,b in [(275,301),(353,357),(378,382),(449,458)]:
        for element in elements[a:b]:
            if element.getparent() is not None:element.getparent().remove(element)
    settext(11,par(11).text.split(' Matched follow-up')[0]+' A matched follow-up evaluated 16 declared clean/corrupted conditions on the same source test split. Corruption-aware training improved accuracy and macro-F1 over an equal-budget control under every condition, including resolution-64 accuracy from 74.7949% to 94.6974%. This report focuses on source-benchmark classification and controlled-corruption robustness; it does not establish clinical validity or acquisition-invariant recognition.')
    settext(14,'The system predicts one of 26 dataset-defined leaf categories and derives its parent group. Every baseline uses the same fixed split. GA/random search uses training and validation only for selection. The follow-up evaluates how controlled source-image corruptions reduce recognition and whether matched corruption-aware training improves robustness. Section 10 presents all 16 conditions, numerical class-level effects and clean/corrupted confusion matrices; Appendix D explains the figures and learning curves.')
    settext(261,'10. Controlled Source-Image Robustness')
    settext(262,'This experiment tests sensitivity to declared pixel transformations of the original source images. It does not introduce new patients or alter their labels. The historical last-block baseline is descriptive context. A newly trained control/robust pair shares the head-only epoch-9 initialization, data split, 12-epoch budget, optimizer and source-validation checkpoint rule; the robust arm additionally receives sampled corruptions during training. This follow-up was designed after observing the initial source stress audit and is therefore exploratory.')
    # Remove the stain row from the retained experiment-identity table.
    table=next(t for t in doc.tables if t._tbl is elements[263])
    table._tbl.remove(table.rows[-1]._tr)
    settext(304,'11.2 Why source accuracy is high and corruptions reduce it')
    settext(305,'The source test shares collection provenance and appearance conventions with the training partition. ImageNet initialization and last-block adaptation provide an effective representation for this benchmark. Parent categories additionally differ by imaging modality, which can simplify broad-group recognition. These are plausible contributors to high scores, not separately quantified causal explanations. The clean leaf result measures the 26-way task; parent accuracy does not replace it.')
    settext(307,'The corruption audit changes spatial detail, compression, brightness or colour while retaining the source labels and test membership. Low resolution and blur can suppress local structure; desaturation removes colour information. Performance drops are consistent with sensitivity to these changes, but their biological significance was not isolated by expert annotation. Corruption-aware training substantially improves the matched stress comparison; clean accuracy remains slightly below the historical baseline. The measured result is robustness to the declared synthetic conditions.')
    settext(318,'The corruption follow-up reuses the already observed source test set, making it a descriptive exploratory study. Model training and checkpoint selection still use only train/validation images. Synthetic transformations are not validated simulations of every real acquisition process. Severe transformations can remove information needed to distinguish labels; robustness does not mean recovery of information that is no longer present.')
    settext(327,'2. Extend the declared stress suite prospectively, vary severity and repeat matched training with multiple seeds; keep a new validation/testing plan separate from the already inspected exploratory results.')
    settext(333,'This project established a traceable 26-leaf classifier with derived-parent evaluation, semantic and duplicate audits, a fixed known-family-grouped split, three baselines, error/calibration analysis, Grad-CAM and equal-budget GA/random search. The original last-block baseline reached 99.6462% source-test accuracy. The GA/random shared-test difference was one net image (exact McNemar p = 1.0), providing no general superiority claim. Controlled source-image degradation exposed substantial sensitivity: original accuracy fell to 67.5538% at resolution 64 and 55.0051% under grayscale. Matched corruption-aware training improved accuracy and macro-F1 in every declared condition, reaching 94.6974% and 84.5487% in those two conditions. These results establish a reproducible source benchmark and measured synthetic-corruption robustness gains within the stated data and evaluation limits.')
    # Keep only source-relevant evidence map rows, then append robustness records.
    for t in doc.tables:
        for row in list(t.rows)[1:]:
            text=' '.join(c.text for c in row.cells)
            if any(word in text.lower() for word in ('lunghist','crc','stain','external','source-only')):t._tbl.remove(row._tr)
    evidence=next(t for t in doc.tables if t._tbl is elements[365])
    for label,path,purpose in [('Corruption audit','research/model_results/resnet18_internal_robustness_v1','All 16 original-model conditions and confusion counts.'),('Matched training','research/model_results/resnet18_controlled_robustness_training_v1','Equal budgets, validation scores and frozen checkpoints.'),('Matched internal comparison','research/model_results/resnet18_controlled_robustness_internal_v1','Full-cohort original/control/robust metrics and matrices.')]:
        row=evidence.add_row()
        for cell,value in zip(row.cells,(label,path,purpose)):fmt.set_cell_text(cell,value,size=7.5)
    fragment=Document();fmt.configure_styles(fragment)
    fragment.add_heading('10.2 Transformation parameters and matched selection',level=2)
    fragment.add_paragraph('Corruptions are applied after the original RGB 224×224 resize and before tensor normalization. Exactly one corruption is used per transformed image; labels are unchanged. Lower-resolution inputs are resized back to 224×224 after downsampling, so the discarded detail is not recovered. Both training arms retain common random horizontal flips and ±5° rotations. Only the robust arm adds one sampled corruption with probability 0.5.')
    fmt.add_table(fragment,['Operation','Robust training range','Declared test conditions'],[
        ['Gaussian blur sigma','0.3–1.2','0.5 / 1.0 / 2.0'],
        ['Resolution (pixels)','96–192','160 / 112 / 64; then back to 224'],
        ['JPEG quality','35–90','70 / 40 / 15'],
        ['Brightness multiplier','0.6–1.2','0.85 / 0.65 / 0.45'],
        ['Saturation multiplier','0.35–1.0','0.7 / 0.4 / 0.0 (grayscale)']],font_size=8.5)
    fragment.add_paragraph('Both arms use AdamW, learning rate 1e-4, weight decay 1e-4, dropout 0.30, batch size 32 and 12 epochs, adapting layer4 and fc only. Selection averages the full clean-validation macro-F1 and the mean of five fixed stress-proxy macro-F1 values, with a clean-validation macro-F1 floor of 98.5%. The stress proxy has 150 images per leaf (3,900 source-validation images). Control epoch 7 and robust epoch 12 were selected before this comparison. The floor is a checkpoint eligibility condition, not a guarantee of test accuracy.')
    fragment.add_heading('10.3 Detailed degradation, confusion and recovery',level=2)
    fragment.add_paragraph('Figures 23–28 expose both the degradation and the recovery. All model-condition scores use the same 19,500 test images and all 26 outputs. Colours in confusion matrices are normalized per 750-image true-class row; cell annotations are counts. Appendix A lists the class order. The selected severe conditions are illustrative; Figure 23 and the complete table retain every declared condition.')
    descriptions={23:'Accuracy and macro-F1 across all clean/corrupted conditions. A lower point is a measured degradation; lines connect named conditions, not equal physical severity increments.',24:'Original-model clean confusion matrix; 19,431/19,500 correct. Class indices follow Appendix A.',25:'Resolution-64 confusion: original model versus robust model on the identical test images. Matched control accuracy is 74.7949%; the historical comparison is descriptive.',26:'Grayscale confusion: original model versus robust model. Colour removal produces large class-specific failures; robust training reduces but does not eliminate them.',27:'Per-class recall shows which true classes retain recognition and which collapse under grayscale. Each cell has the same 750-image support.',28:'Four deterministically selected stored review panels illustrate original/corrupted appearance and recorded predictions. Full-cohort metrics, not these examples, establish robustness.'}
    descriptions[28]='Four stored review panels selected to illustrate two recoveries and two residual failures. This is an explanatory post-outcome selection; full-cohort metrics establish robustness.'
    paths={int(p.name[:2]):p for p in FIG.glob('*.png')}
    for number in range(23,29):
        fragment.add_page_break()
        fragment.add_paragraph().add_run().add_picture(str(paths[number]),width=Cm(16))
        p=fragment.add_paragraph(f'Figure {number}. '+descriptions[number],style='Caption')
        if number in (25,26):
            var='resolution_64' if number==25 else 'saturation_0_0'
            rows=[[arm,pct(metric(arm,var)['leaf']['accuracy']),pct(metric(arm,var)['leaf']['macro_f1'])] for arm in ('historical','control','robust')]
            fmt.add_table(fragment,['Model','Accuracy','Macro-F1'],rows,font_size=9)
        fragment.add_paragraph('Interpretation: '+NEW_CATALOG[number-23][2])
    insert(doc,par(301),fragment)
    # Replace the stale cached TOC with a navigation list without invented page numbers.
    for e in elements[20:84]:
        if e.getparent() is not None:e.getparent().remove(e)
    contents=Document();fmt.configure_styles(contents)
    contents.add_paragraph('Section navigation. Headings are also available in Word’s Navigation Pane; page positions depend on the local Word layout.')
    headings=[p.text for p in doc.paragraphs if p.style.name.lower().startswith('heading') and p.text not in ('Abstract','Executive Summary','Table of Contents')]
    for text in headings:
        if not text.startswith(('Figure ', 'D.')):contents.add_paragraph(text)
    contents.add_page_break();insert(doc,par(19),contents,before=False)
    # Update raw-loss figure number; remove obsolete external figure interpretations.
    for element in elements:
        if element.tag==qn('w:p') and element.getparent() is not None:
            p=Paragraph(element,doc._body)
            if 'Figure 26' in p.text:replace(p,p.text.replace('Figure 26','Figure 29'))
    extra=Document();fmt.configure_styles(extra)
    for number,title,interpretation,question,answer in NEW_CATALOG[:-1]:
        extra.add_heading(f'Figure {number}: {title}',level=3)
        extra.add_paragraph(interpretation)
        extra.add_paragraph(question+' '+answer)
    insert(doc,par(458),extra)
    # Fix inherited replacement glyphs in plain prose, retaining run/paragraph styles.
    for p in doc.paragraphs:
        if '\ufffd' in p.text:
            text=p.text
            if text.strip()=='\ufffd':text=''
            else:
                text=re.sub(r'(?<=\d)\ufffd(?=\d)','–',text)
                text=text.replace('\ufffd','"')
            replace(p,text)
    doc.core_properties.subject='Source-benchmark classification and controlled-corruption robustness'
    doc.core_properties.comments='Scope updated on 16 December 2026 per course presentation requirements. Historical research records retained separately.'
    doc.save(OUT)
    # Content checks; no claims about native Word pagination without a renderer.
    text='\n'.join(p.text for p in doc.paragraphs)+'\n'+'\n'.join(c.text for t in doc.tables for row in t.rows for c in row.cells)
    assert not any(word in text.lower() for word in ('lunghist','crc-val','bach','stain arm','37.6266','independent-source evaluation'))
    captions=[p.text for p in doc.paragraphs if p.text.startswith('Figure ') and p.style.name=='Caption']
    assert len(captions)==29,(len(captions),captions)
    assert [int(re.match(r'Figure (\d+)',x)[1]) for x in captions]==list(range(1,30))
    return doc


def main():
    summary,ids=figures();doc=update_report(summary,ids)
    state={'status':'source_scope_docx_created','path':str(OUT),'sha256':hashlib.sha256(OUT.read_bytes()).hexdigest(),
           'figure_count':len(doc.inline_shapes),'external_experiments_in_main_report':False,
           'historical_records_deleted':False,'model_training_started':False,'native_pagination_verified':False}
    (WORK/'checkpoint.json').write_text(json.dumps(state,indent=2)+'\n')
    print(json.dumps(state,indent=2))


if __name__=='__main__':main()
