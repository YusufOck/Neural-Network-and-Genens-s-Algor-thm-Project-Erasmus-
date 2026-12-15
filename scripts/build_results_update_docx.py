"""Create a concise, evidence-based companion to the existing report; no model execution.

Run with the document-authoring runtime. Original report/cover files are never modified.
"""
from __future__ import annotations

import hashlib
import html
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research/model_results"
WORK = ROOT / "artifacts/results_update_20261215"
OUTPUT = ROOT / "deliverables/NNGA_Results_Update_Mehmet_Yusuf_Ocak_Erasmus.docx"
REPO = "https://github.com/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-"


def load(relative):
    return json.loads((RESULTS / relative).read_bytes())


def link(paragraph, text, url):
    rel = paragraph.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    node = OxmlElement("w:hyperlink")
    node.set(qn("r:id"), rel)
    run = OxmlElement("w:r")
    prop = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    fonts = OxmlElement("w:rFonts")
    for key in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn("w:"+key), "Times New Roman")
    prop.extend([color, fonts])
    run.append(prop)
    content = OxmlElement("w:t")
    content.text = text
    run.append(content)
    node.append(run)
    paragraph._p.append(node)


def body(doc, text):
    return doc.add_paragraph(text)


def table(doc, headers, rows, widths):
    result = doc.add_table(rows=1, cols=len(headers))
    result.autofit = False
    result.style = "Table Grid"
    for column, width in zip(result.columns, widths):
        column.width = Inches(width)
    for i, header in enumerate(headers):
        result.rows[0].cells[i].text = header
        shading = OxmlElement("w:shd")
        shading.set(qn("w:fill"), "E9EDF1")
        result.rows[0].cells[i]._tc.get_or_add_tcPr().append(shading)
    repeat = OxmlElement("w:tblHeader")
    result.rows[0]._tr.get_or_add_trPr().append(repeat)
    for values in rows:
        row = result.add_row()
        for i, value in enumerate(values):
            row.cells[i].text = str(value)
    for row_index, row in enumerate(result.rows):
        for i, cell in enumerate(row.cells):
            cell.width = Inches(widths[i])
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.space_before = Pt(3)
                p.paragraph_format.line_spacing = 1.0
                if i and row_index and str(cell.text).endswith("%"):
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                for run in p.runs:
                    run.font.size = Pt(10.5)
                    run.font.name = "Times New Roman"
                    run.bold = row_index == 0
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return result


def heading(doc, text):
    return doc.add_heading(text, level=1)


def caption(doc, text):
    p = doc.add_paragraph(text, style="Caption")
    p.paragraph_format.keep_with_next = False
    return p


def pct(value):
    return f"{100*value:.4f}%"


def export_companion_pdf(doc):
    """Independent PDF from the same structured content, not a native Word pagination render."""
    from docx.table import Table as WordTable
    from docx.text.paragraph import Paragraph as WordParagraph
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image, PageBreak, Spacer
    styles = {
        "Normal": ParagraphStyle("body", fontName="Times-Roman", fontSize=12, leading=13.2, spaceAfter=6),
        "Title": ParagraphStyle("title", fontName="Times-Bold", fontSize=18, leading=21, spaceAfter=10, keepWithNext=True),
        "Heading 1": ParagraphStyle("heading", fontName="Times-Bold", fontSize=15, leading=18, spaceBefore=10, spaceAfter=6, keepWithNext=True),
        "Caption": ParagraphStyle("caption", fontName="Times-Italic", fontSize=10, leading=11.5, spaceAfter=6),
    }
    cell_style = ParagraphStyle("cell", fontName="Times-Roman", fontSize=10.5, leading=11.8)
    cell_header = ParagraphStyle("cell_header", parent=cell_style, fontName="Times-Bold")
    cell_number = ParagraphStyle("cell_number", parent=cell_style, alignment=2)
    story = []
    for element in doc.element.body:
        if element.tag == qn("w:p"):
            if element.xpath('.//w:br[@w:type="page"]'):
                story.append(PageBreak())
                continue
            picture = element.xpath(".//a:blip")
            if picture:
                rid = picture[0].get(qn("r:embed"))
                content = doc.part.related_parts[rid].blob
                from PIL import Image as PILImage
                with PILImage.open(io.BytesIO(content)) as opened:
                    width, height = opened.size
                image = Image(io.BytesIO(content), width=468, height=468*height/width)
                image.keepWithNext = True
                story.append(image)
                continue
            paragraph = WordParagraph(element, doc._body)
            parts = []
            for child in element:
                text = "".join(node.text or "" for node in child.iter(qn("w:t")))
                if child.tag == qn("w:hyperlink"):
                    url = doc.part.rels[child.get(qn("r:id"))].target_ref
                    parts.append(f'<link href="{html.escape(url, quote=True)}" color="#0563C1">{html.escape(text)}</link>')
                elif child.tag == qn("w:r"):
                    value = "".join(html.escape(node.text or "") if node.tag == qn("w:t") else
                                    "<br/>" if node.tag == qn("w:br") else "" for node in child)
                    parts.append(value)
            markup = "".join(parts)
            if markup:
                story.append(Paragraph(markup, styles.get(paragraph.style.name, styles["Normal"])))
            else:
                story.append(Spacer(1, 4))
        elif element.tag == qn("w:tbl"):
            source = WordTable(element, doc._body)
            data = [[Paragraph(html.escape(cell.text).replace("\n", "<br/>"),
                               cell_header if row_index == 0 else cell_number if cell.text.endswith("%") else cell_style)
                     for cell in row.cells] for row_index, row in enumerate(source.rows)]
            widths = [column.width.pt for column in source.columns]
            output = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
            output.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9EDF1")),
                ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#BFC5CB")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            story.append(output)
    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Times-Roman", 10)
        canvas.drawString(72, 36, "Mehmet Yusuf Ocak, Erasmus")
        canvas.drawRightString(540, 36, str(document.page))
        canvas.restoreState()
    pdf = OUTPUT.with_suffix(".pdf")
    SimpleDocTemplate(str(pdf), pagesize=(612, 792), leftMargin=72, rightMargin=72,
                      topMargin=72, bottomMargin=72, title="NNGA: Verified Results Update",
                      author="Mehmet Yusuf Ocak").build(story, onFirstPage=footer, onLaterPages=footer)
    return pdf


def make_plots(robust, lung):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10})
    chosen = ["blur_2_0", "resolution_64", "jpeg_15", "saturation_0_0"]
    labels = ["Blur 2", "64 pixels", "JPEG 15", "Grayscale"]
    fig, axis = plt.subplots(figsize=(8, 2.6))
    for arm, offset, color in (("control", -.18, "#496174"), ("robust", .18, "#44857A")):
        data = {r["variant_id"]: r for r in robust["results"][arm]}
        values = [100*data[key]["leaf"]["accuracy"] for key in chosen]
        axis.bar(np.arange(4)+offset, values, width=.36, color=color, label=arm)
    axis.set(xticks=np.arange(4), xticklabels=labels, ylim=(0, 100), ylabel="Leaf accuracy (%)")
    axis.legend(frameon=False, loc="lower right")
    axis.grid(axis="y", alpha=.15)
    fig.tight_layout()
    fig.savefig(WORK / "matched_robustness.png", dpi=180)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(8, 2.55))
    for arm, color in (("historical", "#84929D"), ("control", "#496174"), ("stain", "#44857A")):
        axis.plot(np.arange(4), [100*r["metrics"]["native_26_way"]["accuracy"] for r in lung["results"][arm]],
                  "o-", color=color, label=arm)
    axis.set(xticks=np.arange(4), xticklabels=["Full resize", "Centre square", "Five crops", "Full + five crops"],
             ylim=(0, 100), ylabel="Native26 accuracy (%)")
    axis.legend(frameon=False, loc="upper left", ncol=3)
    axis.grid(axis="y", alpha=.15)
    fig.tight_layout()
    fig.savefig(WORK / "external_lung.png", dpi=180)
    plt.close(fig)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    robust = load("resnet18_controlled_robustness_internal_v1/summary.json")
    crc = load("resnet18_source_only_stain_crc_v1/summary.json")
    lung = load("resnet18_source_only_stain_lunghist_v1/summary.json")
    internal = load("resnet18_source_only_stain_internal_v1/summary.json")
    ga = load("ga_random_shared_test_v1/shared_test_summary.json")
    for name in ("crc", "lunghist", "internal"):
        checked = load(f"resnet18_source_only_stain_{name}_v1/verification_summary.json")
        assert checked["status"].startswith("full_scope_numeric_verification_complete")
    make_plots(robust, lung)
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = section.left_margin = section.right_margin = Inches(1)
    for name in ("Normal", "Title", "Heading 1", "Heading 2", "Caption", "Header", "Footer"):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.color.rgb = RGBColor(0, 0, 0)
    normal = doc.styles["Normal"]
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.1
    normal.paragraph_format.space_after = Pt(6)
    doc.styles["Title"].font.size = Pt(18)
    doc.styles["Heading 1"].font.size = Pt(15)
    doc.styles["Heading 1"].paragraph_format.space_before = Pt(10)
    doc.styles["Heading 1"].paragraph_format.space_after = Pt(6)
    doc.styles["Caption"].font.size = Pt(10)
    footer = section.footer.paragraphs[0]
    footer.add_run("Mehmet Yusuf Ocak, Erasmus")
    tab = OxmlElement("w:ptab")
    for key, value in (("alignment", "right"), ("relativeTo", "margin"), ("leader", "none")):
        tab.set(qn("w:"+key), value)
    footer.add_run()._r.append(tab)
    page = OxmlElement("w:fldSimple")
    page.set(qn("w:instr"), "PAGE")
    footer._p.append(page)

    doc.add_paragraph("NNGA: Verified Results Update", style="Title")
    body(doc, "MEHMET YUSUF OCAK — ERASMUS\nNeural Networks and Genetic Algorithms\nPOLITEHNICA Bucharest\n15 December 2026")
    body(doc, "This companion updates the discussion, limitations and conclusion of the existing final report with the completed robustness and external-transfer experiments. The original baseline and GA results remain unchanged. Controlled corruption robustness improved, while independent-source accuracy remained limited and cohort dependent. The work does not establish a general clinical diagnostic system.")
    heading(doc, "1. Scope and established benchmark results")
    body(doc, "The Multi Cancer collection contains 130,000 images in 26 leaf classes and eight parent groups. A fixed known-family-grouped split assigns 91,000 images to training, 19,500 to validation and 19,500 to test. Models predict the leaf label directly; parent labels are derived from that prediction. The duplicate audit groups known relationships, but missing patient/slide IDs prevent a claim of complete patient independence.")
    baseline = [
        ("Frozen-head ResNet18", load("resnet18_26leaf_baseline_v1/test_metrics.json")["leaf_metrics"]),
        ("SmallCNN from scratch", load("smallcnn_26leaf_baseline_v1/test_metrics.json")["leaf_metrics"]),
        ("Original last-block ResNet18", internal["results"]["historical"][0]["leaf"]),
    ]
    table(doc, ["Original experiment", "Test accuracy", "Macro-F1"],
          [[name, pct(m["accuracy"]), pct(m["macro_f1"])] for name, m in baseline], [3.4, 1.55, 1.55])
    body(doc, "The genetic algorithm and random search used equal proxy budgets: 12 candidates per method, four proxy epochs each, with no test images in search or checkpoint selection. Their selected candidates were then confirmed on the full training/validation partitions.")
    g, r = ga["candidate_results"]["ga"], ga["candidate_results"]["random"]
    body(doc, f"Shared-test accuracy was {pct(g['leaf_metrics']['accuracy'])} for GA and {pct(r['leaf_metrics']['accuracy'])} for random search. GA produced one additional correct prediction; exact McNemar p = 1.0. This run does not demonstrate a statistically distinguishable GA advantage.")
    p = doc.add_paragraph()
    link(p, "Baseline, split and equal-budget GA evidence", REPO+"/blob/main/README.md")

    doc.add_page_break()
    heading(doc, "2. Controlled image-corruption robustness")
    body(doc, "Two matched ResNet18 arms shared initialization, train/validation membership, trainable layers, optimizer budget and validation-only checkpoint selection. The control used common geometric augmentation. The robustness arm additionally exposed training images to sampled blur, resolution, JPEG, brightness and saturation changes. Both arms trained for 12 epochs.")
    body(doc, "On the same 19,500 held-out source images, the robustness arm exceeded its matched control in accuracy and macro-F1 under all 16 declared conditions. Severe-condition examples are shown below; these are synthetic alterations of existing test images, not independent hospital data.")
    mapping = {arm: {x["variant_id"]: x for x in robust["results"][arm]} for arm in ("control", "robust")}
    severe = [("Blur 2", "blur_2_0"), ("Resolution 64", "resolution_64"), ("JPEG 15", "jpeg_15"), ("Grayscale", "saturation_0_0")]
    table(doc, ["Condition", "Control acc.", "Robust acc.", "Control F1", "Robust F1"],
          [[name, pct(mapping['control'][key]['leaf']['accuracy']), pct(mapping['robust'][key]['leaf']['accuracy']),
            pct(mapping['control'][key]['leaf']['macro_f1']), pct(mapping['robust'][key]['leaf']['macro_f1'])] for name, key in severe],
          [1.7, 1.2, 1.2, 1.2, 1.2])
    doc.add_picture(str(WORK / "matched_robustness.png"), width=Inches(6.5))
    caption(doc, "Figure 1. Matched-control comparison on four declared severe internal conditions; all 16 conditions are retained in the linked evidence.")
    body(doc, "At JPEG quality 70, MCL recall increased from 1.87% in the matched control to 93.47% in the robustness arm. The gain is class-wide, not a selected successful image. Clean accuracy was 99.5282%, below the historical model's 99.6462%, illustrating a clean-performance/robustness tradeoff. This experiment did not establish improved independent-source transfer.")
    p = doc.add_paragraph()
    link(p, "Complete 16-condition metrics, class recalls and image panels", REPO+"/tree/main/research/model_results/resnet18_controlled_robustness_internal_v1")

    doc.add_page_break()
    heading(doc, "3. Source-only stain training and external transfer")
    body(doc, "A separate six-epoch matched experiment started both arms from the original last-block checkpoint. Only the existing training data were used. Fixed H/E colour perturbations applied to 12 histology classes; all 26 prediction choices remained active. Original validation selected control epoch 2 and stain epoch 5 before comparison. Stain augmentation is motivated by prior computational-pathology work [1]; its benefit must be measured for each cohort.")
    headers = ["External protocol", "Original acc.", "Control acc.", "Stain acc."]
    rows = [["CRC, 1,974 images", *[pct(crc['results'][a]['native_26_way']['accuracy']) for a in ('historical', 'control', 'stain')]]]
    for i, name in enumerate(("Lung: full resize", "Lung: centre square", "Lung: five crops", "Lung: full + five crops")):
        rows.append([name, *[pct(lung['results'][a][i]['metrics']['native_26_way']['accuracy']) for a in ('historical', 'control', 'stain')]])
    table(doc, headers, rows, [2.6, 1.3, 1.3, 1.3])
    doc.add_picture(str(WORK / "external_lung.png"), width=Inches(6.5))
    caption(doc, "Figure 2. All four LungHist700 protocols retain all 691 images from 45 patients. Cropped views are combined by averaging logits; all 26 output classes remain available.")
    body(doc, "Stain augmentation improved native accuracy and macro-F1 over the matched control and historical model under all four lung protocols. However, the five-crop accuracy of 37.6266% remains limited. On CRC, stain improved the control but remained below the original model: 333 versus 406 correct predictions out of 1,974. Independent-source generalization was not resolved.")
    body(doc, "All eligible external truth labels are known training labels. Predictions into other classes count as errors. Class-restricted diagnostics answer a different question and are not substituted for the unrestricted26 results above.")

    doc.add_page_break()
    heading(doc, "4. Interpretation and limits of the evidence")
    body(doc, "High internal accuracy measures performance within this supplied collection. The source combines already-augmented images, heterogeneous modalities and organ-specific image collections. Known-family grouping reduces identified duplication, but does not recover missing patient or slide identifiers. The source benchmark cannot establish performance under every acquisition protocol or laboratory distribution.")
    body(doc, "The external failures persist despite compatible true labels. Source, stain, field-of-view and acquisition differences are plausible contributors. The experiments demonstrate sensitivity to data source and input protocol; they do not isolate every causal factor. In CRC, the stain model still assigned 1,633 images outside the two colon labels. Calling this result a successful unrestricted classifier would exceed the evidence.")
    body(doc, "The two new stain-experiment models retained high clean internal accuracy: 99.8000% for control and 99.8051% for stain, corresponding to 39 and 38 errors. The one-image difference does not establish broad superiority. Across the 16 internal conditions, stain accuracy increased in seven and decreased in nine relative to its matched control. The earlier generic-corruption model and the later stain model are distinct interventions and must not be conflated.")
    body(doc, "The follow-up experiments were designed after earlier benchmark results were observed. Checkpoints were selected using source validation, but repeated evaluation on these already-inspected datasets is exploratory. Domain-generalization research emphasizes that the model-selection strategy is part of the method and must be specified explicitly [2].")
    heading(doc, "5. Further work under the fixed training-data constraint")
    body(doc, "Candidate future experiments include label-preserving training-time scale/context variation, broader source-only appearance perturbations, and a bounded ablation of deeper backbone fine-tuning. These are unexecuted hypotheses, not demonstrated fixes. Transformations should be checked on training images and evaluated through a prespecified validation stress protocol. Patient/source holdouts should be used only where reliable identifiers and class coverage exist; they cannot be fabricated from missing metadata.")
    body(doc, "No new training is required to complete the current experimental record. The submitted conclusions should preserve the measured robustness gains and the mixed external-transfer outcomes. Any later improvement study needs an explicit budget and an evaluation strategy that does not choose weights or preprocessing from the already-observed external scores. No 70% external threshold is guaranteed.")

    doc.add_page_break()
    heading(doc, "6. Reproducibility and evidence guide")
    body(doc, "The three source-only comparison packages were verified against their recorded checkpoint, code, configuration and input identities. The audit checked 779 source-artifact hashes, 633,476 new prediction/probability records and 312,000 historical internal vectors. Reported metrics were recomputed from stored predictions; local auditing did not re-execute the trained model weights.")
    locations = [
        ("Fixed split and label taxonomy", "research/splits/practical_leakage_reduced_split_v1.csv; config/label_taxonomy.json"),
        ("Original training implementation", "src/train.py"),
        ("GA/random search and shared test", "src/run_ga_random_search.py; research/GA_RANDOM_SHARED_TEST_V1_RESULT_TR.md"),
        ("Controlled robustness evidence", "research/model_results/resnet18_controlled_robustness_internal_v1/"),
        ("Source-only training evidence", "research/model_results/resnet18_source_only_stain_training_v1/"),
        ("External/internal comparison records", "research/model_results/resnet18_source_only_stain_{crc,lunghist,internal}_v1/"),
    ]
    table(doc, ["Evidence", "Repository location"], locations, [2.3, 4.2])
    body(doc, "The complete internal probability shards and per-image CSVs remain in the original review ZIP and Drive output. Git retains their source manifest, verified summaries, metric JSON and image panels rather than duplicating the large caches. The same source-only control/stain checkpoint identities are recorded in every comparison package.")
    for label, path in (("CRC: full compatible cohort, native26 scores and frozen image cards", "research/model_results/resnet18_source_only_stain_crc_v1/README.md"),
                        ("LungHist700: all four variants and patient-bootstrap evidence", "research/model_results/resnet18_source_only_stain_lunghist_v1/README.md"),
                        ("Internal: all 16 conditions, metrics and review panels", "research/model_results/resnet18_source_only_stain_internal_v1/README.md")):
        p = doc.add_paragraph()
        link(p, label, REPO+"/blob/main/"+path)
    heading(doc, "References")
    p = body(doc, "[1] Tellez, D., et al. Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology. Medical Image Analysis 58 (2019), 101544. ")
    link(p, "doi:10.1016/j.media.2019.101544", "https://doi.org/10.1016/j.media.2019.101544")
    p = body(doc, "[2] Gulrajani, I., and D. Lopez-Paz. In Search of Lost Domain Generalization. arXiv:2007.01434 (2020). ")
    link(p, "Paper and model-selection discussion", "https://arxiv.org/abs/2007.01434")
    p = doc.add_paragraph()
    link(p, "Project repository: verified code and experimental records", REPO)
    doc.core_properties.author = "Mehmet Yusuf Ocak"
    doc.core_properties.title = "NNGA: Verified Results Update"
    doc.core_properties.subject = "Erasmus course project; controlled robustness and source-only transfer outcomes"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    pdf = export_companion_pdf(doc)
    source_paths = [RESULTS / f"resnet18_source_only_stain_{name}_v1/summary.json" for name in ("crc", "lunghist", "internal")]
    source_paths.extend([RESULTS / "resnet18_controlled_robustness_internal_v1/summary.json", RESULTS / "ga_random_shared_test_v1/shared_test_summary.json"])
    progress = {"status": "results_update_docx_and_pdf_created_pdf_visual_review_pending", "output": OUTPUT.as_posix(),
                "pdf": pdf.as_posix(), "pdf_renderer": "ReportLab, from the same OOXML body content",
                "native_word_layout_verified": False, "native_word_automation": "unresponsive; isolated processes stopped",
                "new_training_started": False, "existing_report_modified": False, "external_results_retained": True,
                "source_sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}}
    (WORK / "checkpoint.json").write_text(json.dumps(progress, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(OUTPUT)
    print(pdf)


if __name__ == "__main__":
    main()
