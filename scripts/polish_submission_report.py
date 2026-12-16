"""Final, resumable DOCX polish from an immutable backup; no training or GUI."""
from pathlib import Path
import hashlib
import json
import re

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'artifacts/report_final_delivery_20261216'
OUT = ROOT / 'deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx'
SOURCE = WORK / 'before_final_polish.docx'
REPO = 'https://github.com/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-'


def replace(p, text):
    # Preserve the paragraph and first text run's formatting, retaining non-text parts.
    runs = p.runs
    if runs:
        runs[0].text = text
        for r in runs[1:]:
            r.text = ''
    else:
        p.add_run(text)


def link(p, text, anchor=None, url=None):
    h = OxmlElement('w:hyperlink')
    if anchor:
        h.set(qn('w:anchor'), anchor)
    if url:
        from docx.opc.constants import RELATIONSHIP_TYPE as RT
        h.set(qn('r:id'), p.part.relate_to(url, RT.HYPERLINK, is_external=True))
    r = OxmlElement('w:r')
    pr = OxmlElement('w:rPr')
    color = OxmlElement('w:color'); color.set(qn('w:val'), '2F6B95'); pr.append(color)
    r.append(pr)
    t = OxmlElement('w:t'); t.text = text; r.append(t); h.append(r); p._p.append(h)


def main():
    assert SOURCE.is_file(), 'Immutable backup required; see checkpoint.json.'
    d = Document(SOURCE)
    changes = []
    for p in d.paragraphs:
        t = p.text
        if t.startswith('All reportable baselines used'):
            replace(p, t.replace('Images were resized/cropped', 'Images were resized'))
            changes.append('Specified deterministic resizing without implying cropping.')
        elif t.startswith('Frozen ImageNet features were already useful'):
            replace(p, t.replace('The near equality of accuracy, macro-F1 and balanced accuracy is expected because every leaf has exactly 750 test images.',
                'Equal support of 750 test images per leaf makes accuracy equal balanced accuracy. Macro-F1 is computed separately from class-wise precision and recall; its proximity to accuracy reflects balanced support and the observed error pattern, not a mathematical identity.'))
            changes.append('Distinguished macro-F1 proximity from balanced-accuracy identity.')
        elif t.startswith('Validation outperforming online training'):
            replace(p, t.replace('The external experiments in Section 10 directly test a different source distribution.',
                'Section 10 instead evaluates controlled corruptions of the source test images and the effect of matched robustness training.'))
            changes.append('Removed stale reference to the superseded external-evaluation section.')
        elif t.startswith('The principal prediction task'):
            pass
        elif t.startswith('This project developed and audited'):
            replace(p, t.replace('clinically more informative leaf task', 'more detailed leaf task'))
        elif t.startswith('The final practical graph contained'):
            replace(p, t.replace('85 reviewed same-source edges', '85 unique reviewed links, including conservatively grouped unresolved relations'))
        elif 'Why can externally wrong outputs still be confident?' in t:
            replace(p, 'Examiner question: Why can incorrect predictions still be highly confident? Answer: Confidence is the largest model probability, not a correctness check. Aggregate calibration can hide individual high-confidence errors; the error audit retains such examples for inspection.')
        elif t.endswith('not external adequacy.'):
            replace(p, t.replace('not external adequacy.', 'not performance under every imaging condition.'))
        elif t.startswith('[14] C. L. McNemar'):
            replace(p, t.replace('C. L. McNemar', 'Q. McNemar'))

    # Turn bibliography URLs into actual hyperlinks without changing citation numbering.
    for p in d.paragraphs:
        if re.match(r'^\[\d+\] ', p.text):
            match = re.search(r'https?://\S+$',p.text)
            if match:
                url=match.group(0)
                replace(p,p.text[:match.start()])
                link(p,url,url=url)

    # Add a concise oral-class example to the main confusion discussion.
    target = next(p for p in d.paragraphs if p.text.startswith('For Figures 11 and 12'))
    example = target.insert_paragraph_before(
        'The dominant confusion pair was oral_normal versus oral_scc: 18 normal images were predicted as SCC and 16 SCC images as normal, accounting for 34 of the 69 leaf errors (49.3%). Of 750 true SCC images, 734 were correctly recognized. SCC precision was 734/752 = 97.61%, recall was 734/750 = 97.87%, and F1 was 1468/1502 = 97.74%. These class-wise values differ from the 26-class macro averages.')

    # Complete the missing appendix subsection using the verified measurement interpretation.
    target = next(p for p in d.paragraphs if p.text.startswith('D.3 Figure-by-figure'))
    target.insert_paragraph_before('D.2 Confusion matrices and metric interpretation', style='Heading 2')
    target.insert_paragraph_before('Rows in a confusion matrix represent true labels; columns represent predictions. A row answers how many members of a true class were recovered (recall), while a column answers how reliable predictions of that class were (precision). Diagonal cells are correct classifications; off-diagonal cells preserve error direction. Parent matrices merge leaf cells, so an incorrect leaf can still contribute to the correct parent diagonal.')
    target.insert_paragraph_before('For oral_scc, TP = 734, FP = 18 and FN = 16. Precision = TP/(TP+FP), recall = TP/(TP+FN), and F1 = 2TP/(2TP+FP+FN). Macro-F1 averages the 26 class-wise F1 values equally. Balanced accuracy averages class-wise recall and equals accuracy in this exactly balanced test set; macro-F1 need not equal either metric.')
    target.insert_paragraph_before('A clean train-versus-validation comparison would reevaluate both partitions using the same fixed checkpoint, deterministic preprocessing and evaluation mode. The stored training curves instead contain online predictions under augmentation and dropout. Their ordering therefore cannot by itself establish overfitting or leakage. No matched-mode training reevaluation was recorded.')

    # Preserve the existing cover design and add a real repository hyperlink.
    cover_end = next(p for p in d.paragraphs if p.text == 'FINAL PROJECT REPORT')
    cover = cover_end.insert_paragraph_before()
    cover.paragraph_format.space_after = Pt(4)
    cover.add_run('Project repository\n').bold = True
    link(cover, REPO, url=REPO)
    for r in cover.runs:
        r.font.size = Pt(8)

    # Label actual data tables; exclude the cover identity and two prose callout boxes.
    titles = {
        2: 'Executive summary of verified project results',
        4: 'Dataset parent groups and leaf-label semantics',
        5: 'Evidence labels used in the report',
        6: 'Geometric registration and aligned-similarity methods',
        7: 'Fixed-split integrity checks',
        9: 'Shared-test baseline comparison',
        10: 'Recorded training and validation measurements',
        11: 'Confidence and calibration metrics',
        12: 'Genetic algorithm and equal-budget random-search configuration',
        13: 'Shared-test results for the selected GA and random candidates',
        14: 'Original baseline and matched robustness experiment identities',
        15: 'Complete clean and corruption-condition results',
        16: 'Training augmentation ranges and declared test severities',
        17: 'Resolution-64 accuracy and macro-F1',
        18: 'Grayscale accuracy and macro-F1',
        19: 'Complete 26-leaf taxonomy and label interpretation',
        20: 'Upstream dataset provenance',
        21: 'Reproducibility evidence and file locations',
        22: 'Observed validation-loss increases in the raw history',
    }
    from docx.text.paragraph import Paragraph
    tables = list(d.tables)
    for number, (table_index, title) in enumerate(titles.items(), 1):
        e = OxmlElement('w:p'); tables[table_index-1]._tbl.addprevious(e)
        p = Paragraph(e, d._body); p.style = d.styles['Caption']
        p.add_run(f'Table {number}. {title}.')
        p.paragraph_format.keep_with_next = True
    changes.append('Added 19 explicit data-table captions; preserved three layout/callout tables.')

    # Deterministic internal navigation: no fabricated or stale page-number cache.
    toc = next(p for p in d.paragraphs if p.text == 'Table of Contents')
    first = next(p for p in d.paragraphs if p.style.name == 'Heading 1' and p.text == '1. Introduction')
    e = toc._p.getnext()
    while e is not first._p:
        nxt = e.getnext(); e.getparent().remove(e); e = nxt
    bookmark_id = 5000
    targets = []
    for p in d.paragraphs:
        if p.style.name in ('Heading 1', 'Heading 2') and p.text not in ('Abstract', 'Executive Summary', 'Table of Contents'):
            targets.append(('section', p, p.text))
        elif p.style.name == 'Caption' and re.match(r'(Figure|Table) \d+\.', p.text):
            # Short entries keep lists readable; full captions remain beside exhibits.
            title = p.text if p.text.startswith('Table ') else p.text.split('. ', 1)[0] + '. ' + {
                1:'Experimental workflow',2:'Modalities and representative inputs',3:'Dataset composition',
                4:'Perceptual-hash construction',5:'Duplicate-image examples',6:'Candidate-pair workload',
                7:'Fixed split and component containment',8:'SmallCNN architecture',9:'Baseline comparison',
                10:'Last-block learning curves',11:'Leaf confusion matrix',12:'Parent confusion matrix',
                13:'Frequent error directions',14:'Error examples',15:'Correct and incorrect predictions',
                16:'Reliability diagram',17:'Grad-CAM audit',18:'GA and random-search design',
                19:'Proxy search results',20:'GA/random shared-test comparison',21:'Matched training curves',
                22:'All 16 corruption conditions',23:'Degradation and recovery',24:'Clean confusion matrix',
                25:'Resolution-64 confusion',26:'Grayscale confusion',27:'Per-class recall',
                28:'Corrupted-image examples',29:'Raw loss curves and enlarged view',
            }[int(re.match(r'Figure (\d+)',p.text)[1])]
            targets.append(('figure' if p.text.startswith('Figure ') else 'table', p, title))
    for _, p, _ in targets:
        bookmark_id += 1
        name = f'FinalReport_{bookmark_id}'
        start = OxmlElement('w:bookmarkStart'); start.set(qn('w:id'), str(bookmark_id)); start.set(qn('w:name'),name)
        end = OxmlElement('w:bookmarkEnd'); end.set(qn('w:id'),str(bookmark_id))
        p._p.insert(1 if p._p.pPr is not None else 0,start); p._p.append(end)
    def insert_nav(text=None, anchor=None, level=0, heading=False):
        p = first.insert_paragraph_before()
        if heading:
            p.style = d.styles['Heading 2']
        else:
            p.paragraph_format.left_indent = Cm(0.45 * level)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.0
        if anchor: link(p,text,anchor=anchor)
        elif text: p.add_run(text)
        return p
    insert_nav('Click an entry to navigate to its section, figure or table.')
    for kind, p, title in targets:
        if kind == 'section':
            name=p._p.xpath('./w:bookmarkStart')[-1].get(qn('w:name'))
            insert_nav(title,name,level=1 if p.style.name=='Heading 2' else 0)
    for kind, label in [('figure','List of Figures'),('table','List of Tables')]:
        insert_nav().add_run().add_break(__import__('docx.enum.text',fromlist=['WD_BREAK']).WD_BREAK.PAGE)
        insert_nav(label,heading=True)
        for k,p,title in targets:
            if k==kind:
                name=p._p.xpath('./w:bookmarkStart')[-1].get(qn('w:name'))
                insert_nav(title,name)
    insert_nav().add_run().add_break(__import__('docx.enum.text',fromlist=['WD_BREAK']).WD_BREAK.PAGE)
    changes.append('Built bookmarked contents, figure list and table list with working internal links.')

    # Pagination safeguards that preserve all existing section sizes and styles.
    for p in d.paragraphs:
        if p.style.name.startswith('Heading'):
            p.paragraph_format.keep_with_next = True
        if p._p.xpath('.//w:drawing'):
            p.paragraph_format.keep_with_next = True
    for i,t in enumerate(d.tables,1):
        if i not in (1,3,8):
            pr=t.rows[0]._tr.get_or_add_trPr()
            if pr.find(qn('w:tblHeader')) is None: pr.append(OxmlElement('w:tblHeader'))
        for row in t.rows:
            pr=row._tr.get_or_add_trPr()
            if pr.find(qn('w:cantSplit')) is None: pr.append(OxmlElement('w:cantSplit'))
    settings=d.settings.element
    update=settings.find(qn('w:updateFields'))
    if update is None: update=OxmlElement('w:updateFields');settings.append(update)
    update.set(qn('w:val'),'true')
    d.core_properties.author='Mehmet Yusuf Ocak'
    d.core_properties.title='Hierarchical Multi-Cancer Image Classification'
    d.core_properties.subject='NNGA Erasmus final report: source classification and controlled-corruption robustness'
    d.core_properties.comments=''
    d.save(OUT)

    # Independent saved-package and navigation checks, with explicit render limitation.
    saved=Document(OUT)
    texts=saved.element.body.xpath('.//w:t/text()')
    full='\n'.join(texts)
    figs=[p.text for p in saved.paragraphs if p.style.name=='Caption' and p.text.startswith('Figure ')]
    tabs=[p.text for p in saved.paragraphs if p.style.name=='Caption' and p.text.startswith('Table ')]
    assert [int(re.match(r'Figure (\d+)',x)[1]) for x in figs]==list(range(1,30))
    assert [int(re.match(r'Table (\d+)',x)[1]) for x in tabs]==list(range(1,20))
    names={x.get(qn('w:name')) for x in saved.element.xpath('//w:bookmarkStart')}
    anchors=[x.get(qn('w:anchor')) for x in saved.element.xpath('//w:hyperlink') if x.get(qn('w:anchor'))]
    assert anchors and all(a in names for a in anchors)
    assert 'D.2 Confusion matrices' in full
    assert 'external experiments in Section 10' not in full
    assert not any(s in full for s in ('\ufffd','TODO','[[TOC]]','LungHist700','CRC-VAL','BACH'))
    for s in ('99.6462','94.6974','84.5487','74.7949','65.5282','MEHMET YUSUF OCAK','ERASMUS'):
        assert s in full,s
    state={'status':'docx_polished_and_structurally_verified','report':str(OUT),
        'sha256':hashlib.sha256(OUT.read_bytes()).hexdigest(),'figures':29,'data_table_captions':19,
        'all_tables_including_cover_and_callouts':len(saved.tables),'internal_links_verified':len(anchors),
        'native_pagination_verified':False,'render_limitation':'No bundled LibreOffice renderer is available in this Windows runtime; final Word layout must be checked locally.',
        'changes':changes,'next':'Verify evidence paths, write Turkish meeting file map, update checkpoint; no training, GUI or ZIP.'}
    (WORK/'checkpoint.json').write_text(json.dumps(state,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(state,indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
