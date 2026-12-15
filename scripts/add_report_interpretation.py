"""File-only report update: empirical curve checks and a figure interpretation appendix.

No UI, model inference, training, or network access. The earlier native Word export
provides the unchanged main body; the shared appendix content is written to DOCX/PDF.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from copy import deepcopy
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.section import WD_SECTION, WD_ORIENT
from docx.shared import Cm, Inches, Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pypdf import PdfReader, PdfWriter
from pypdf.annotations import Link
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle

import build_final_report_docx as fmt

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'artifacts/final_report_integration_20261215'
BASE_DOCX=WORK/'native_report.docx'
BASE_PDF=WORK/'p.pdf'
OUTPUT=ROOT/'deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus.docx'
FIG=ROOT/'research/final_report/figures/26_raw_validation_fluctuations.png'

# Figure numbers are those printed in the report, not legacy asset filenames.
CATALOG=[
(1,'Experimental workflow','The diagram records the order of dataset audit, split, training, explanation and search. Duplicate checks precede splitting to reduce known-family overlap.', 'Why audit first?','Related images crossing partitions can inflate evaluation. The workflow describes safeguards; it does not measure exhaustive leakage removal.'),
(2,'Modalities and representative inputs','The montage spans MRI, CT and several microscopy sources. Visible acquisition differences can make source/parent recognition easier.', 'Does visual diversity prove disease recognition?','No. Modality/source cues can support classification without transfer across laboratories. The primary task therefore retains the 26 leaf labels.'),
(3,'Image counts by parent','Each leaf contains 5,000 images, while parents contain different numbers of leaves. Parent totals therefore differ.', 'Is the dataset balanced?','At the leaf level, yes; at the parent level, no. State the level when describing balance and interpret raw matrix counts with their support.'),
(4,'Perceptual-hash construction','pHash compresses low-frequency appearance into bits; Hamming distance compares those bits. The diagram explains candidate retrieval.', 'Does a small distance prove a duplicate?','No. Similar anatomy can yield close hashes. Exact identity and same-source evidence require the separate byte/geometric audit.'),
(5,'Duplicate image examples','The panels distinguish byte-identical copies from visually related, non-identical images. Shared rare local structure and coherent geometry support a relation.', 'Are these confirmed same-patient images?','Image-family evidence is not patient identification. Natural-pair review was AI-assisted and is not an expert patient-identity gold standard.'),
(6,'Candidate workload','The bars compare candidate-pair counts under alternative retrieval rules. MRI/CT pHash generated especially large workloads.', 'Does fewer candidates mean higher accuracy?','No. Lower workload can also omit relevant pairs; recall references and operational capacity were checked separately. This is not a classifier-accuracy chart.'),
(7,'Split and connected components','Known related images were grouped transitively and assigned together. Each leaf has 3,500 train, 750 validation and 750 test images.', 'Why is patient independence not guaranteed?','The graph contains discoverable file relations, while complete patient/slide IDs are absent. A frozen manifest verifies assignment, not missing biological identity.'),
(8,'SmallCNN architecture','The diagram shows a small randomly initialized convolutional baseline. Its 97,050 parameters provide a from-scratch comparison.', 'Why include a small network?','It tests how much the source task can be learned without ImageNet features. Its 95.5846% accuracy describes this benchmark, not external adequacy.'),
(9,'Three-model benchmark','All three baselines use the same test split. Last-block fine-tuning has the highest original baseline score; the displayed axis is truncated.', 'Is the visual difference exaggerated?','Read the stated percentages and axis range. The strategies also differ in initialization/training budgets, so this is not a single-factor causal ablation.'),
(10,'Learning curves','The 12 raw epoch records show falling training loss and validation-loss increases at epochs 6, 10 and 12. Training/evaluation conditions differ.', 'Why no large validation zigzags?','Jaggedness is not a correctness requirement. Twelve points, full-cohort averaging and axis scale affect appearance; Figure 26 exposes the recorded fluctuations without smoothing.'),
(11,'Leaf confusion matrix','The strong diagonal represents 19,431 correct predictions; 69 off-diagonal errors remain. Each row has 750 test images.', 'Why are errors hard to see?','Large diagonal counts dominate the colour scale. The error-pair chart makes small off-diagonal counts readable; a dark diagonal is not zero error.'),
(12,'Parent confusion matrix','Mapping leaf predictions to parents absorbs 67 within-parent leaf errors. Only two original errors cross parent groups.', 'Why is parent accuracy higher?','It is a coarser target with unequal row support. Correct parent recognition does not correct a wrong leaf or establish cancer presence.'),
(13,'Directed error pairs','Bars count true-to-predicted error directions. Oral normal to SCC contributes 18 errors and the reverse direction 16.', 'Why are oral errors dominant?','That is the observed error concentration. Morphological similarity is plausible, but its causal role was not established by expert review.'),
(14,'Frozen error examples','Six selected error-audit images illustrate confidence and cross-parent failures. Confidence can remain high for an incorrect output.', 'Can these panels estimate overall error?','No. They illustrate mechanisms; full test predictions determine error rates. Softmax confidence is not a correctness guarantee.'),
(15,'Correct and incorrect image predictions','Panels combine the image, true label, predicted label and confidence, making the classification output inspectable.', 'Were successful examples cherry-picked?','The panels are illustrative, not the metric denominator. Cohort-wide CSVs and confusion matrices retain every test prediction, including failures.'),
(16,'Reliability diagram','Binned mean confidence is compared with empirical accuracy; bubble size represents support. Low source-cohort ECE summarizes that cohort.', 'Why can externally wrong outputs still be confident?','Calibration is distribution-dependent. Small bins and subgroup errors can be concealed by an aggregate score; external calibration was not established by source ECE.'),
(17,'Grad-CAM','The panels visualize coarse, image-normalized influence for a selected score at layer4.1.conv2. The 37-image sample was frozen before heatmaps.', 'Does a red region identify a tumour?','No. It is not a medical mask or causal proof. Border/background influence motivates further shortcut analysis rather than a medical localization claim.'),
(18,'GA and random-search design','Three hyperparameters are searched: learning rate, weight decay and dropout. Each candidate is still trained by the neural-network optimizer.', 'Did GA evolve all network weights?','No. It proposed hyperparameters. Equal trial and epoch budgets make the random-search control relevant to the specific search comparison.'),
(19,'Proxy validation search','Twelve GA and twelve random candidates received four proxy epochs each. The GA winner was already found in generation one.', 'Should every generation improve?','There is no such guarantee under this finite budget. Proxy fitness is validation macro-F1, not final test accuracy or a measure of population-wide superiority.'),
(20,'Shared-test search comparison','GA made 82 errors and random 83. Discordant outcomes favoured GA in 52 images and random in 51.', 'Does one image establish GA superiority?','No. The difference is 0.0051 percentage points and exact McNemar p=1.0. This run establishes neither broad superiority nor universal equivalence.'),
(21,'Matched corruption-training curves','The robust arm learns from harder, corrupted inputs; its online training score and clean/stress validation scores answer different questions.', 'Why can lower training fitness coexist with robustness?','Training difficulty differs by intervention. Checkpoint selection uses the same clean/stress validation rule and floor; test results do not supply the fitness.'),
(22,'All 16 corruption conditions','Robust exceeds its matched control in accuracy and macro-F1 under all conditions. Original clean accuracy remains slightly higher than robust clean accuracy.', 'Why not claim improvement everywhere?','The matched control is the intervention comparator; the historical model has a different selection rule. Internal-corruption improvement did not solve lung transfer.'),
(23,'Stain-training curves','The source-validation stain proxy improves, but clean validation does not improve on every endpoint. Control epoch 2 and stain epoch 5 were selected.', 'Why did proxy gains not solve external transfer?','The proxy covers four approximate colour changes, not all external tissue/context/acquisition changes. It is a selection aid whose transfer must be measured.'),
(24,'External lung protocols','Four inference protocols use all 691 images. The generic robust arm underperforms its control; stain training improves all four lung protocols but stays limited.', 'Can the best crop score replace all outcomes?','No. All protocols remain reported, and the two panels have different controls. Selecting an observed maximum is not a new independent confirmation.'),
(25,'Internal stain comparison','Clean stain accuracy exceeds its control by one image, while stress accuracy improves in seven conditions and worsens in nine.', 'Why not call the highest clean score the best model?','Clean accuracy alone does not establish broader robustness. The stain and generic-corruption checkpoints are distinct interventions with different strengths and failures.'),
(26,'Raw validation fluctuations','Full and zoomed plots reuse the same 12 CSV rows; markers identify loss increases at 6, 10 and 12.', 'Was noise added to resemble an expected curve?','No. There is no smoothing, interpolation-based new measurement or artificial noise. The zoomed y-range is explicitly labelled.'),
]


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    stage=WORK/'file_only_interpretation'
    stage.mkdir(exist_ok=True)
    statepath=stage/'checkpoint.json'
    if not (stage/'before_docx.docx').exists():
        shutil.copy2(OUTPUT,stage/'before_docx.docx')
    rows=list(csv.DictReader((ROOT/'research/model_results/resnet18_lastblock_finetune_v1/history.csv').open(encoding='utf-8-sig')))
    rises=[int(b['epoch']) for a,b in zip(rows,rows[1:]) if float(b['val_loss'])>float(a['val_loss'])]
    assert rises==[6,10,12] and len(rows)==12
    assert len(CATALOG)==26 and [r[0] for r in CATALOG]==list(range(1,27))
    plt.rcParams.update({'font.size':10,'font.family':'sans-serif'})
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    epochs=[int(r['epoch']) for r in rows]
    for axis in axes:
        for key,label,colour in [('train_loss','Training, online','#2878B5'),('val_loss','Validation, epoch end','#E07A24')]:
            axis.plot(epochs,[float(r[key]) for r in rows],'-o',label=label,color=colour,markersize=4)
        axis.set(xlabel='Epoch',ylabel='Mean cross-entropy loss',xticks=epochs)
        axis.grid(alpha=.2)
    axes[0].set(title='All 12 recorded epochs',ylim=(0,.25))
    axes[0].legend(frameon=False,fontsize=8)
    axes[1].set(title='Zoom: epochs 4-12 (restricted y-range)',xlim=(3.7,12.3),ylim=(.009,.05))
    for epoch in rises:
        value=float(rows[epoch-1]['val_loss'])
        axes[1].annotate(str(epoch),(epoch,value),xytext=(0,12),textcoords='offset points',ha='center',color='#94480E',arrowprops={'arrowstyle':'-','color':'#94480E'})
    fig.tight_layout();fig.savefig(FIG,dpi=180);plt.close(fig)
    doc=Document(BASE_DOCX)
    assert not any(p.text.startswith('Appendix D.') for p in doc.paragraphs)
    doc.add_section(WD_SECTION.NEW_PAGE)
    sec=doc.sections[-1];sec.orientation=WD_ORIENT.PORTRAIT
    sec.page_width,sec.page_height=Cm(21),Cm(29.7)
    sec.left_margin=sec.right_margin=Cm(1.9);sec.top_margin=sec.bottom_margin=Cm(1.7)
    # Detach header/footer so landscape appendix geometry cannot leak into this section.
    sec.header.is_linked_to_previous=False;sec.footer.is_linked_to_previous=False
    sec.header.paragraphs[0].text='NNGA Multi Cancer Image Classification | Final Project Report'
    fmt.add_page_number(sec.footer.paragraphs[0])
    pdfmetrics.registerFont(TTFont('ReportArial',r'C:\Windows\Fonts\arial.ttf'))
    pdfmetrics.registerFont(TTFont('ReportArialBold',r'C:\Windows\Fonts\arialbd.ttf'))
    styles={
        'body':ParagraphStyle('body',fontName='ReportArial',fontSize=9.7,leading=13.2,spaceAfter=6),
        'h1':ParagraphStyle('h1',fontName='ReportArialBold',fontSize=16,leading=19,spaceAfter=10,keepWithNext=True,textColor=colors.HexColor('#17324D')),
        'h2':ParagraphStyle('h2',fontName='ReportArialBold',fontSize=12,leading=15,spaceBefore=10,spaceAfter=6,keepWithNext=True,textColor=colors.HexColor('#2F6B95')),
        'h3':ParagraphStyle('h3',fontName='ReportArialBold',fontSize=10.2,leading=13,spaceBefore=7,spaceAfter=4,keepWithNext=True,textColor=colors.HexColor('#17324D')),
        'caption':ParagraphStyle('caption',fontName='ReportArial',fontSize=8.5,leading=11,spaceAfter=7),
    }
    story=[]
    def heading(text,level):
        p=doc.add_heading(text,level)
        if level==1:p.paragraph_format.page_break_before=False
        story.append(Paragraph(escape(text),styles['h'+str(level)]))
        return p
    def body(text):
        p=doc.add_paragraph(text);p.paragraph_format.space_after=Pt(5)
        story.append(Paragraph(escape(text),styles['body']))
    heading('Appendix D. Interpreting Learning Curves and Report Figures',1)
    heading('D.1 Validation shape: empirical checks and measurement conditions',2)
    body('A noisy validation curve is possible, not a required pattern. The illustrative 250-epoch plot discussed during feedback and the present 12-epoch fine-tuning history have different sampling densities. The stored validation loss increases at epochs 6, 10 and 12. Figure 26 displays those same values at full and restricted scales. The plotting function reads each raw train_* and val_* history column directly; it does not smooth the series or add noise.')
    doc.add_picture(str(FIG),width=Inches(6.6))
    caption='Figure 26. Recorded loss values and a labelled zoom of the same history. Epochs 6, 10 and 12 show validation-loss increases. The right panel restricts both axis ranges; it does not represent a new experiment.'
    doc.add_paragraph(caption,style='Caption')
    story.extend([Image(str(FIG),width=474,height=180),Paragraph(escape(caption),styles['caption'])])
    vals=[]
    for epoch in rises:
        a,b=rows[epoch-2:epoch]
        vals.append([str(epoch),f"{float(a['val_loss']):.6f} -> {float(b['val_loss']):.6f}",f"{100*float(a['val_accuracy']):.4f}% -> {100*float(b['val_accuracy']):.4f}%"])
    fmt.add_table(doc,['Epoch','Validation loss transition','Validation accuracy transition'],vals,font_size=8.5)
    table=Table([['Epoch','Validation loss transition','Validation accuracy transition']]+vals,colWidths=[40,205,229],repeatRows=1)
    table.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'ReportArial'),('FONTNAME',(0,0),(-1,0),'ReportArialBold'),('FONTSIZE',(0,0),(-1,-1),8.2),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E7F0F7')),('GRID',(0,0),(-1,-1),.3,colors.lightgrey),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
    story.extend([table,Spacer(1,7)])
    body('Each validation statistic averages the same 19,500 images using deterministic evaluation transforms. Epoch-to-epoch changes still arise because the weights, and relevant running normalization statistics, change during training. Fixed validation membership is not a fresh random draw each epoch. Cohort averaging and the small number of epochs are consistent with a smoother-looking trace; their individual contributions were not isolated experimentally.')
    body('Training uses random flip/rotation, active classifier dropout and predictions accumulated while weights change within the epoch. Validation uses the end-of-epoch weights with dropout disabled [16-18]. Fully frozen BatchNorm modules remain in evaluation mode even during training. These verified differences make lower validation loss plausible; no matched-mode clean training reevaluation was recorded to quantify each mechanism. Curve ordering does not prove or disprove leakage.')
    body('The reference plot has higher validation than training loss, while validation still decreases overall. A generalization gap can occur without a sustained validation deterioration. Neither that plot nor a smoother alternative alone diagnoses overfitting. A persistent training improvement accompanied by sustained validation deterioration is more concerning; the present 12-epoch history does not show a sustained late upward trend, but cannot rule out source-specific shortcuts or unseen-family overlap.')
    heading('D.2 Interpreting the internal-to-external performance gap',2)
    body('The source test and independent-source cohorts estimate different distributional performance. Source train/test partitions share collection provenance, augmented-image history and acquisition conventions. Parent categories additionally differ by modality; leaf classes can also retain collection cues. Fine-tuning made the model highly effective within the source benchmark, while the independent studies reveal limited transfer. High source accuracy is not evidence that every external source must have similar accuracy.')
    body('External eligibility was defined from compatible ground-truth labels before inference: three lung leaves for all 691 lung images, and two colon leaves for all 1,974 eligible CRC images. The primary classifier retained all 26 outputs. Thus unknown true classes do not explain the evaluated transfer failures. In original CRC evaluation, 1,566 predictions went outside the colon leaves. Acquisition, stain and field-of-view differences are plausible contributors, not separately proven causes. Missing source patient/slide identifiers leave residual independence uncertainty without establishing that leakage alone caused the gap.')
    body('Matched evidence identifies the achieved improvements: generic-corruption training improves all 16 internal conditions over its control, but does not improve lung transfer over that control. The separate stain experiment improves all four lung protocols over its control and historical model, but reaches only 37.6266% at its highest observed protocol and does not recover the original CRC accuracy. The report therefore preserves source-classification and synthetic-robustness gains alongside unresolved independent-source transfer. The two interventions are not one combined model.')
    heading('D.3 Figure-by-figure interpretation and examiner questions',2)
    for number,title,interpretation,question,answer in CATALOG:
        heading(f'Figure {number}: {title}',3)
        body(interpretation)
        body(f'Examiner question: {question} Answer: {answer}')
    pending=stage/'updated_report.docx';doc.save(pending)
    # Add an entry to the cached TOC. Word will regenerate the field on its next update.
    toc=[p for p in doc.paragraphs if p.style.name.lower().startswith('toc ')]
    if toc:
        entry=deepcopy(toc[-1]._p)
        for child in list(entry):
            if child.tag!=qn('w:pPr'):entry.remove(child)
        run=OxmlElement('w:r');txt=OxmlElement('w:t');txt.text='Appendix D. Interpreting Learning Curves and Report Figures';run.append(txt);entry.append(run)
        r=OxmlElement('w:r');r.append(OxmlElement('w:tab'));t=OxmlElement('w:t');t.text='39';r.append(t);entry.append(r)
        toc[-1]._p.addnext(entry)
    for idx,node in enumerate(doc.element.xpath('.//wp:docPr'),1):node.set('id',str(idx))
    doc.save(pending)
    for_font=styles['body']
    def footer(canvas,document):
        canvas.setFont('ReportArial',8)
        canvas.setFillColor(colors.HexColor('#667085'))
        canvas.drawString(55,28,'NNGA Final Project Report — Mehmet Yusuf Ocak, Erasmus')
        canvas.drawRightString(A4[0]-55,28,str(38+document.page))
    appendix_pdf=stage/'appendix_d.pdf'
    SimpleDocTemplate(str(appendix_pdf),pagesize=A4,leftMargin=55,rightMargin=55,topMargin=49,bottomMargin=48,
                      title='NNGA final report: interpretation appendix',author='Mehmet Yusuf Ocak').build(story,onFirstPage=footer,onLaterPages=footer)
    base=PdfReader(BASE_PDF)
    assert len(base.pages)==38
    # Rebuild the same two TOC pages from the native cached headings; body page numbers stay fixed.
    entries=[]
    for p in toc:
        parts=p.text.rsplit('\t',1)
        if len(parts)==2 and parts[1].isdigit():entries.append((parts[0],int(parts[1]),p.style.name.endswith('2')))
    entries.append(('Appendix D. Interpreting Learning Curves and Report Figures',39,False))
    from reportlab.pdfgen import canvas
    toc_pdf=stage/'contents.pdf';can=canvas.Canvas(str(toc_pdf),pagesize=A4)
    link_positions=[]
    split=38
    for index,group in enumerate((entries[:split],entries[split:])):
        can.setFont('ReportArialBold',16);can.setFillColor(colors.HexColor('#17324D'));can.drawString(55,A4[1]-65,'Table of Contents' if index==0 else 'Table of Contents (continued)')
        y=A4[1]-95
        for label,page,sub in group:
            x=65 if sub else 55;size=8.4 if sub else 8.8
            can.setFont('ReportArial',size);can.setFillColor(colors.HexColor('#202833'))
            can.drawString(x,y,label);can.drawRightString(A4[0]-55,y,str(page))
            link_positions.append((index,(x,y-3,A4[0]-55,y+10),page-1));y-=17.5
        can.setFont('ReportArial',8);can.drawRightString(A4[0]-55,28,str(index+4));can.showPage()
    can.save()
    contents=PdfReader(toc_pdf);writer=PdfWriter()
    for i,page in enumerate(base.pages):writer.add_page(contents.pages[i-3] if i in (3,4) else page)
    appendix=PdfReader(appendix_pdf)
    for page in appendix.pages:writer.add_page(page)
    for label,page,sub in entries:
        writer.add_outline_item(label,page-1)
    for index,rect,dest in link_positions:writer.add_annotation(index+3,Link(rect=rect,target_page_index=dest))
    writer.add_metadata({'/Title':'Hierarchical Multi-Cancer Image Classification','/Author':'MEHMET YUSUF OCAK','/Subject':'Integrated NNGA final report with empirical curve checks and figure interpretation'})
    pdf_output=stage/'updated_report.pdf'
    writer.write(pdf_output)
    actual_output=OUTPUT
    primary_locked=False
    try:
        pending.replace(actual_output)
    except PermissionError:
        # Preserve an open user document and its potential unsaved edits.
        primary_locked=True
        actual_output=OUTPUT.with_name(OUTPUT.stem+'_Updated.docx')
        pending.replace(actual_output)
    final_pdf=actual_output.with_suffix('.pdf')
    if final_pdf.exists() and not (stage/'before_pdf.pdf').exists():shutil.copy2(final_pdf,stage/'before_pdf.pdf')
    shutil.copy2(pdf_output,final_pdf)
    catalog_path=ROOT/'research/final_report/figure_interpretation_catalog.json'
    catalog_path.write_text(json.dumps([dict(zip(('figure','title','interpretation','question','answer'),r)) for r in CATALOG],indent=2)+'\n',encoding='utf-8')
    state={'status':'file_only_update_created_changed_pages_visual_review_pending','no_ui_used':True,'new_training_started':False,
           'validation_loss_rise_epochs':rises,'recorded_epochs':12,'smoothing_applied':False,'figures_explained':26,
           'pdf_pages':len(writer.pages),'native_body_pages':38,'appendix_pdf_pages':len(appendix.pages),
           'pdf_layout':'existing native Word body; rebuilt contents and independently typeset shared-content appendix',
           'latest_docx_native_pagination_verified':False,
           'primary_docx_locked':primary_locked,'docx_output':actual_output.as_posix(),'pdf_output':final_pdf.as_posix(),
           'output_sha256':{p.name:sha(p) for p in (actual_output,final_pdf)},
           'source_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in (BASE_DOCX,BASE_PDF,ROOT/'research/model_results/resnet18_lastblock_finetune_v1/history.csv')}}
    statepath.write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(state,indent=2))


if __name__=='__main__':main()
