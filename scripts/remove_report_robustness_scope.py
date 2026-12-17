"""Remove professor-excluded experiments from the latest designed DOCX only."""
from pathlib import Path
import hashlib
import json
import re

from docx import Document
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'artifacts/report_professor_scope_20261217'
BACKUP=WORK/'before_scope_removal.docx'
OUTPUT=ROOT/'deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx'


def text(e):
    return ''.join(e.xpath('.//w:t/text()'))


def replace(e,old,new):
    """Change a text span without replacing runs, bookmarks, fields or properties."""
    whole=text(e)
    at=whole.find(old)
    if at<0:return False
    end=at+len(old);offset=0;started=False
    for node in e.xpath('.//w:t'):
        value=node.text or '';left=offset;right=left+len(value);offset=right
        if right<=at or left>=end:continue
        a=max(0,at-left);b=min(len(value),end-left)
        node.text=value[:a]+(new if not started else '')+value[b:]
        node.set(qn('xml:space'),'preserve')
        started=True
    return True


def rewrite(e,new):
    old=text(e)
    assert old
    assert replace(e,old,new)


def main():
    assert BACKUP.is_file(),'Latest designed-document backup is required.'
    d=Document(BACKUP)
    original=list(d.element.body)
    assert len(original)==545,'Unexpected backup version: inspect before editing.'
    original_styles=d.styles.element.xml
    cover=[e.xml for e in original[:10]]
    sections=[e.xml for e in d.element.xpath('//w:sectPr')]
    removed=[]

    def remove(e,reason):
        if e.getparent() is not None:
            removed.append({'reason':reason,'text':text(e)[:150]})
            e.getparent().remove(e)

    start=next(i for i,e in enumerate(original) if text(e)=='10. Controlled Source-Image Robustness' and e.xpath('./w:pPr/w:pStyle'))
    stop=next(i for i,e in enumerate(original) if i>start and text(e)=='11. Discussion' and e.xpath('./w:pPr/w:pStyle'))
    assert not any(e.xpath('.//w:sectPr') for e in original[start:stop])
    for e in original[start:stop]:remove(e,'Excluded robustness chapter')

    # Remove figure-by-figure interpretation blocks for the excluded experiment.
    nodes=list(d.element.body)
    for number in range(21,29):
        first=next(e for e in nodes if re.match(rf'^Figure {number}:',text(e)))
        at=nodes.index(first)
        for e in nodes[at:]:
            if e is not first and re.match(r'^Figure \d+:',text(e)):break
            remove(e,'Excluded robustness figure interpretation')

    for e in list(d.element.body):
        t=text(e)
        # Contents and exhibit-list entries; actual chapter is already removed.
        if t.startswith(('10. Controlled Source-Image Robustness','10.1 Source-image corruption',
                         '10.2 Transformation parameters','10.3 Detailed degradation')):
            remove(e,'Excluded chapter navigation')
        elif re.match(r'^Figure (2[1-8])\.',t):
            remove(e,'Excluded figure navigation')
        elif re.match(r'^Table (11|12|13|14|15)\.',t):
            remove(e,'Excluded table navigation')
        elif t.startswith('The corruption audit changes spatial detail'):
            remove(e,'Excluded corruption discussion')
        elif t.startswith('The corruption follow-up reuses the already observed'):
            remove(e,'Excluded corruption-specific limitation')
        elif t.startswith('This project developed and audited'):
            rewrite(e,t.split(' A matched follow-up evaluated')[0]+
                ' The report presents a reproducible source-benchmark classification pipeline, with traceable data preparation, model comparison, visual explanation and hyperparameter-search evaluation.')
        elif t.startswith('The system predicts one of 26 dataset-defined'):
            rewrite(e,'The system predicts one of 26 dataset-defined leaf categories and derives its parent group. Every baseline uses the same fixed split. GA/random search uses training and validation only for selection. Sections 7–9 present the baseline results, image-level analysis and equal-budget hyperparameter search. Appendix D explains the figures, learning curves and class-wise metrics.')
        elif t.startswith('Validation outperforming online training'):
            replace(e,' Section 10 instead evaluates controlled corruptions of the source test images and the effect of matched robustness training.','')
        elif t.startswith('In the reliability plot, mean confidence'):
            replace(e,'Calibration measured on this source test does not establish calibration on either external cohort.',
                    'These calibration measurements summarize the evaluated source test cohort.')
        elif t.startswith('2. Extend the declared stress suite'):
            rewrite(e,'2. Repeat the baseline training with multiple seeds to quantify variation in accuracy, macro-F1 and class-wise errors under the same fixed evaluation protocol.')
        elif t.startswith('This project established a traceable 26-leaf classifier'):
            rewrite(e,t.split(' Controlled source-image degradation')[0]+
                ' Together, the dataset audit, fixed split, controlled model comparison and visual analyses establish a reproducible classification benchmark with recorded metrics, predictions and implementation evidence.')

    # Remove out-of-scope experiment rows, retaining each table's existing design.
    for table in d.tables:
        for row in list(table.rows)[1:]:
            label=row.cells[0].text
            if label in ('Corruption robustness','Corruption audit','Matched training','Matched internal comparison'):
                remove(row._tr,'Excluded experiment evidence row')

    # Keep baseline augmentation in the training protocol; its existing reference remains relevant.
    for e in d.element.body:
        if text(e).startswith('All reportable baselines used'):
            replace(e,'Training augmentation was intentionally modest:',
                    'Training augmentation was intentionally modest [13]:')

    # Renumber only affected labels; preserve anchors and their original styling.
    for p in d.paragraphs:
        t=p.text
        for old,new in [('Figure 29','Figure 21'),('Table 19','Table 14'),('Table 18','Table 13'),
                        ('Table 17','Table 12'),('Table 16','Table 11')]:
            if old in t:replace(p._p,old,new)
        t=text(p._p)
        if t=='11. Discussion':rewrite(p._p,'10. Discussion')
        elif re.match(r'^11\.\d ',t):
            replace(p._p,'11.','10.')
            replace(p._p,'Why source accuracy is high and corruptions reduce it','Why source accuracy is high')
        elif t=='12. Conclusion':rewrite(p._p,'11. Conclusion')

    # Drop relationships only for removed images, leaving all retained payloads unchanged.
    active={e.get(qn('r:embed')) for e in d.element.xpath('//a:blip')}
    for rid,rel in list(d.part.rels.items()):
        if rel.reltype==RT.IMAGE and rid not in active:d.part.drop_rel(rid)

    assert [e.xml for e in list(d.element.body)[:10]]==cover,'Cover changed'
    assert d.styles.element.xml==original_styles,'Style definitions changed'
    assert [e.xml for e in d.element.xpath('//w:sectPr')]==sections,'Section layout changed'
    d.core_properties.subject='26-leaf source-benchmark classification, explainability and genetic-algorithm evaluation'
    d.core_properties.comments=''
    d.save(OUTPUT)

    saved=Document(OUTPUT)
    all_text='\n'.join(saved.element.body.xpath('.//w:t/text()'))
    captions=[p.text for p in saved.paragraphs if p.style.name=='Caption']
    figures=[int(re.match(r'Figure (\d+)',x)[1]) for x in captions if x.startswith('Figure ')]
    tables=[int(re.match(r'Table (\d+)',x)[1]) for x in captions if x.startswith('Table ')]
    assert figures==list(range(1,22)),figures
    assert tables==list(range(1,15)),tables
    bookmark_names={e.get(qn('w:name')) for e in saved.element.xpath('//w:bookmarkStart')}
    anchors=[e.get(qn('w:anchor')) for e in saved.element.xpath('//w:hyperlink') if e.get(qn('w:anchor'))]
    assert all(x in bookmark_names for x in anchors),'Broken internal navigation'
    for forbidden in ('Controlled Source-Image Robustness','corruption-aware','corrupted','under grayscale',
                      '94.6974','84.5487','LungHist','CRC-VAL','BACH','either external cohort',
                      'Figure 29','Table 19','stress-validation'):
        assert forbidden.lower() not in all_text.lower(),forbidden
    for retained in ('99.6462','99.5795','95.5846','Grad-CAM','11. Conclusion','10. Discussion'):
        assert retained in all_text,retained
    # Retained drawings/paragraph formatting and section properties survive save/load.
    assert saved.styles.element.xml==original_styles
    assert [e.xml for e in list(saved.element.body)[:10]]==cover
    assert [e.xml for e in saved.element.xpath('//w:sectPr')]==sections
    state={'status':'requested_scope_removed_and_structurally_verified','report':str(OUTPUT),
        'sha256':hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),'figures':21,'numbered_data_tables':14,
        'cover_unchanged':True,'styles_unchanged':True,'section_layout_unchanged':True,
        'internal_links_verified':len(anchors),'removed_elements':removed,
        'experiments_deleted':False,'native_pagination_verified':False,
        'next':'Attempt bundled rendering; verify retained image hashes and reference numbering. Existing PDF still represents the previous scope until re-exported.'}
    (WORK/'checkpoint.json').write_text(json.dumps(state,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    (WORK/'body_after.txt').write_text(all_text,encoding='utf-8')
    print(json.dumps({k:v for k,v in state.items() if k!='removed_elements'},indent=2))


if __name__=='__main__':main()
