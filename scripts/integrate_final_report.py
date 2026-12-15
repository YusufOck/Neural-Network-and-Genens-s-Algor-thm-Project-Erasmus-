"""Update the existing report in place; preserve its cover and original evidence.

Document authoring only. No model execution. An immutable local backup supports restart.
Run with the bundled document-authoring Python runtime.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shutil
from copy import deepcopy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm

import build_final_report_docx as fmt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus.docx"
WORK = ROOT / "artifacts/final_report_integration_20261215"
FIG = ROOT / "research/final_report/figures"
RESULT = ROOT / "research/model_results"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name, file="summary.json"):
    return json.loads((RESULT / name / file).read_text(encoding="utf-8-sig"))


def history(name):
    with (RESULT / name / "history.csv").open(encoding="utf-8-sig", newline="") as handle:
        return [{k: float(v) if k != "eligible" else v for k, v in row.items()} for row in csv.DictReader(handle)]


def pct(value):
    return f"{value * 100:.4f}%"


def replace(paragraph, text):
    """Retain paragraph properties and first run's character formatting."""
    runs = paragraph.runs
    if runs:
        runs[0].text = text
        for run in runs[1:]:
            run.text = ""
    else:
        paragraph.add_run(text)


def find(doc, text):
    return next(p for p in doc.paragraphs if p.text == text)


def fragment():
    doc = Document()
    fmt.configure_styles(doc)
    return doc


def insert(doc, target, added, before=True):
    elements = [deepcopy(e) for e in added.element.body if e.tag != qn("w:sectPr")]
    # Word localizes built-in IDs (e.g. Heading1 -> Balk1 in this base).
    # Map by style name; copying the source ID leaves headings invisible to the TOC.
    style_map={}
    for source_style in added.styles:
        try:
            style_map[source_style.style_id]=doc.styles[source_style.name].style_id
        except KeyError:
            pass
    # Remap all image and hyperlink relationships into the retained document.
    for element in elements:
        for node in element.iter():
            if node.tag in (qn('w:pStyle'),qn('w:rStyle'),qn('w:tblStyle')):
                value=node.get(qn('w:val'))
                if value in style_map: node.set(qn('w:val'),style_map[value])
            for attr in (qn("r:embed"), qn("r:link"), qn("r:id")):
                rid = node.get(attr)
                if rid and rid in added.part.rels:
                    rel = added.part.rels[rid]
                    if rel.is_external:
                        mapped = doc.part.relate_to(rel.target_ref, rel.reltype, is_external=True)
                    elif rel.reltype.endswith('/image'):
                        mapped, _ = doc.part.get_or_add_image(io.BytesIO(rel.target_part.blob))
                    else:
                        mapped = doc.part.relate_to(rel.target_part, rel.reltype)
                    node.set(attr, mapped)
    anchor = target._p
    for element in elements:
        if before:
            anchor.addprevious(element)
        else:
            anchor.addnext(element)
            anchor = element


def plot_all_conditions(data, arms, filename, title):
    ids = [r["variant_id"] for r in data["results"][arms[0]]]
    fig, axis = plt.subplots(figsize=(11, 5.2))
    colours = ["#84929D", "#496174", "#44857A"]
    for arm, colour in zip(arms, colours):
        axis.plot(np.arange(len(ids)), [100*r["leaf"]["accuracy"] for r in data["results"][arm]],
                  "o-", label=arm, color=colour, markersize=4)
    axis.set(xticks=np.arange(len(ids)), xticklabels=[s.replace("saturation", "sat").replace("brightness", "bright") for s in ids],
             ylabel="26-leaf accuracy (%)", ylim=(0, 101), title=title)
    axis.tick_params(axis="x", labelrotation=55)
    axis.grid(alpha=.2)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=180)
    plt.close(fig)


def plot_training(prefix, filename, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    names = ("control", "robust") if "controlled" in prefix else ("control", "stain")
    for axis, arm in zip(axes, names):
        rows = history(prefix + "/" + arm)
        for key, label in (("train_macro_f1", "train, online"), ("clean_validation_macro_f1", "clean validation"),
                           ("corrupted_validation_macro_f1", "stress validation"), ("selection_score", "selection score")):
            axis.plot([r["epoch"] for r in rows], [r[key]*100 for r in rows], marker=".", label=label)
        axis.set(xlabel="Epoch", ylabel="Macro-F1 or selection score (%)", title=arm)
        axis.grid(alpha=.2)
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=180)
    plt.close(fig)


def plot_external(generic, stain):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True)
    for axis, data, names, title in ((axes[0], generic, ("historical", "control", "robust"), "Generic-corruption experiment"),
                                     (axes[1], stain, ("historical", "control", "stain"), "Stain experiment")):
        for arm, colour in zip(names, ("#84929D", "#496174", "#44857A")):
            axis.plot(range(4), [100*r["metrics"]["native_26_way"]["accuracy"] for r in data["results"][arm]], "o-", label=arm, color=colour)
        axis.set(xticks=range(4), xticklabels=["Full", "Centre", "5-crop", "Full+5"], xlabel="Input protocol", title=title, ylim=(0, 100))
        axis.grid(alpha=.2)
        axis.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Unrestricted 26-class accuracy (%)")
    fig.tight_layout()
    fig.savefig(FIG / "24_external_lung_all_experiments.png", dpi=180)
    plt.close(fig)


def add_learning_explanation(doc):
    target = next(p for p in doc.paragraphs if p.text.startswith("Validation performance rose quickly"))
    replace(target, "The curves in Figure 10 are correctly labelled: the plotting code reads train_* and val_* columns from the stored history [16]. Validation loss is below training loss in all 12 epochs, and validation accuracy is above training accuracy in all 12 epochs. These measurements were collected under different operating conditions; their ordering is not a reversed learning process.")
    d = fragment()
    fmt.add_body(d, "During training, inputs receive random horizontal flips (p = 0.5) and rotations within 5 degrees, and classifier dropout (p = 0.30) is active. Validation uses deterministic RGB resizing to 224 by 224 and the same ImageNet normalization, with dropout disabled [17]. Training scores therefore include perturbed inputs and stochastic regularization, while validation scores use a less stochastic prediction path. These are verified implementation differences, not an experimental decomposition of their individual effects.")
    fmt.add_body(d, "A second difference is timing. Training predictions are accumulated batch by batch while the optimizer changes the weights; validation is evaluated only after the epoch using one fixed weight state. At epoch 1, the training statistic includes earlier, weaker states. At epoch 11, train accuracy was 99.4989% and validation accuracy 99.5949%; losses were 0.015504 and 0.012379. The early gap narrowed as learning stabilized.")
    rows = history("resnet18_lastblock_finetune_v1")
    fmt.add_table(d, ["Epoch", "Train loss", "Val. loss", "Train acc.", "Val. acc.", "Val. macro-F1"],
                  [[int(r['epoch']), f"{r['train_loss']:.6f}", f"{r['val_loss']:.6f}", pct(r['train_accuracy']), pct(r['val_accuracy']), pct(r['val_macro_f1'])] for r in rows if int(r['epoch']) in (1, 5, 11, 12)], font_size=8)
    fmt.add_body(d, "Batch normalization also has mode-dependent behavior [18]. The local helper keeps fully frozen BatchNorm modules in evaluation mode even during training; the trainable layer4 BatchNorm modules use training behavior, and all modules use evaluation behavior for validation. It would be inaccurate to say that every BatchNorm layer updates during fine-tuning.")
    fmt.add_body(d, "Loss and accuracy answer different questions. Cross-entropy depends on the probability assigned to the true class; accuracy depends only on the largest output. An increasingly confident wrong prediction can raise loss without changing the number of errors. Macro-F1 averages the 26 class-wise F1 values. Epoch 11 was selected using validation macro-F1 (99.5948%), not by choosing the smallest displayed test loss. Epoch 12 was retained in the history but did not replace that checkpoint.")
    fmt.add_body(d, "Validation outperforming online training is therefore plausible here. However, curve proximity neither proves the absence of leakage nor establishes generalization to another laboratory. No clean, end-of-epoch reevaluation of the training partition with identical evaluation transforms was recorded; such a matched-mode curve cannot be reconstructed from these online aggregates. Leakage control relies on the separate split audit, whose patient-identity limitations remain. The external experiments in Section 10 directly test a different source distribution.")
    insert(doc, target, d, before=False)


def new_results(robust, external, stain, crc, internal):
    d = fragment()
    heading=d.add_heading("10. Robustness and Independent-Source Evaluation", 1)
    heading.paragraph_format.page_break_before=True
    fmt.add_body(d, "Follow-up experiments separate three questions: recognition of the source collection, resistance to controlled changes of those same source images, and transfer to an independently collected dataset. The original model and every matched training arm have distinct frozen checkpoint identities. Training uses only the existing 91,000 source training images; checkpoint selection uses source validation. All primary external predictions retain the full set of 26 output classes, without a supplied organ. Follow-ups designed after earlier results are exploratory rather than a new blinded external validation [22].")
    fmt.add_table(d, ["Model / experiment", "Initialization and training", "Checkpoint selection"], [
        ["Original last-block", "Head-only epoch 9; layer4 + fc; up to 12 epochs", "Original clean validation macro-F1; epoch 11"],
        ["Generic control / robust", "Both from head-only epoch 9; 12 epochs each; robust adds sampled corruptions to 50% of training inputs", "Same mean clean/stress validation F1; clean F1 floor 98.5%; epochs 7 / 12"],
        ["Stain control / stain", "Both from original last-block; 6 epochs each; stain modifies 12 histology leaves", "Same clean/stain-proxy selection rule; clean F1 floor 98.5%; epochs 2 / 5"],
    ], font_size=8)
    d.add_heading("10.1 Source-image corruption audit and matched robustness training", 2)
    fmt.add_body(d, "The initial stress audit applied 16 fixed conditions, including clean inputs, Gaussian blur, lower resolution, JPEG compression, brightness reduction and desaturation, to every one of the 19,500 test images (312,000 image-condition predictions per model). Labels and split membership did not change. These synthetic conditions test sensitivity to specified pixel changes; they are not independent patients or a new hospital dataset.")
    fmt.add_body(d, "The original model was sensitive despite its strong clean result: resolution-64 accuracy was 67.5538%, grayscale 55.0051%, blur-2 72.3897% and JPEG-15 77.1538%. Two matched arms then started from the same head-only initialization. The control retained flip/rotation augmentation; the robust arm additionally received one sampled corruption on 50% of training images. Both trained layer4 and fc (8,407,066 parameters), used equal 12-epoch budgets, and selected a checkpoint by the mean clean and corrupted source-validation macro-F1 subject to a 98.5% clean macro-F1 floor.")
    fmt.add_figure(d, "22_matched_robustness_training.png", "Figure 21. Generic-corruption training: online train macro-F1, clean validation macro-F1, stress-validation macro-F1 and their selection score. The two arms have equal budgets but different training difficulty. Only source-validation curves select checkpoints.", width=6.3)
    fmt.add_body(d, "The robustness arm exceeded its matched control in both accuracy and macro-F1 under all 16 internal conditions. At resolution 64, accuracy increased from 74.7949% to 94.6974% (+19.9026 percentage points); grayscale improved from 65.5282% to 84.5487%. At JPEG quality 70, MCL recall increased from 1.87% to 93.47%. These gains apply to full class/test cohorts, rather than selected image examples. Clean accuracy was 99.5282%, below the original model's 99.6462%, so robustness came with a small clean-performance tradeoff.")
    fmt.add_figure(d, "21_internal_robustness_all16.png", "Figure 22. All 16 internal conditions: original, matched control and generic-corruption model. Higher accuracy is better; clean is the reference condition. Adjacent x-axis conditions are named transformations, not an equally spaced physical severity scale.", width=6.3)
    fmt.add_table(d, ["Condition", "Original acc.", "Control acc.", "Robust acc.", "Control F1", "Robust F1"],
        [[r['variant_id'], pct(robust['results']['historical'][i]['leaf']['accuracy']), pct(robust['results']['control'][i]['leaf']['accuracy']), pct(r['leaf']['accuracy']), pct(robust['results']['control'][i]['leaf']['macro_f1']), pct(r['leaf']['macro_f1'])] for i,r in enumerate(robust['results']['robust'])], font_size=7.6)
    d.add_heading("10.2 External cohorts and compatibility of labels", 2)
    fmt.add_body(d, "LungHist700 contains 691 lung histology images from 45 patients at 20x and 40x magnifications [19]. All images were retained. Source labels aca, nor and scc map to lung_aca, lung_bnt and lung_scc. CRC-VAL-HE-7K contains 7,180 tissue patches [20]; only the 1,974 patches with compatible labels were eligible: TUM to colon_aca (1,233) and NORM to colon_bnt (741). The remaining 5,206 patches describe tissue categories outside this project's training taxonomy and were excluded before inference, without consulting predictions. Normal mucosa is a specific nonmalignant tissue subset, not every benign lesion or a healthy-patient diagnosis.")
    fmt.add_body(d, "Eligibility restricts the true labels of the input cohort, not the model's output choices. The model still compares all 26 logits. A colon image predicted as breast_malignant is an error. For the original CRC model, 406/1,974 images were correct (20.5674%) and 1,566 predictions were outside the two colon labels. A secondary diagnostic that compares only colon_aca and colon_bnt scores reaches 81.9149%; it answers the conditional known-colon question and is not the unrestricted classifier's accuracy. External macro-F1 and balanced accuracy average only the two CRC or three lung ground-truth-supported leaves, as specified by the evaluator; they are not 26-class macro averages.")
    d.add_heading("10.3 Lung input-scale sensitivity and generic robustness transfer", 2)
    fmt.add_body(d, "Four fixed input protocols were evaluated on the same 691 lung images: direct full-image resize, centre-square resize, five 768-pixel crops, and the full view plus those crops. Multiple views were combined by averaging logits before a single 26-class prediction. This changes inference, not model weights or the number of retained images. The original model reached 10.2750%, 16.0637%, 27.7858% and 25.6151% accuracy, respectively. All four protocols are reported; the largest observed score is not treated as an independently validated winning pipeline.")
    fmt.add_table(d, ["Lung protocol", "Original acc.", "Generic control", "Generic robust"],
        [[name, *[pct(external['results'][a][i]['metrics']['native_26_way']['accuracy']) for a in ('historical','control','robust')]] for i,name in enumerate(("Full resize", "Centre square", "Five crops", "Full + five crops"))], font_size=8)
    fmt.add_body(d, "The generic-corruption model did not transfer its internal robustness gains into improved LungHist700 accuracy over its matched control under any of the four protocols. Thus synthetic-corruption robustness and cross-source generalization are distinct outcomes. Scale sensitivity is observed, but it does not establish that resolution is the sole cause of the transfer gap.")
    d.add_heading("10.4 Source-only histology stain experiment", 2)
    fmt.add_body(d, "A separate matched experiment investigated H/E appearance variation, motivated by prior computational-pathology work [21]. Both arms started from the original last-block checkpoint, used learning rate 3e-5, AdamW weight decay 1e-4, dropout 0.30 and six epochs of layer4 + fc training. The stain arm applied fixed approximate hematoxylin/eosin optical-density perturbations to 75% of eligible histology training inputs: gains 0.8-1.2 and biases -0.02 to 0.02. Twelve histology leaves (42,000 training images) were eligible; no external template, external training image or target-dataset statistics was used.")
    fmt.add_body(d, "Selection averaged full clean 26-class validation macro-F1 and the mean of four deterministic stain-proxy macro-F1 values on 1,200 validation images (100 per histology leaf), subject to the same 98.5% clean floor. All 26 logits remained available even on the supported-12 proxy. Control epoch 2 and stain epoch 5 were frozen before the comparison. Proxy macro-F1 improved from 98.8336% to 99.1457%, while clean validation accuracy changed from 99.7641% to 99.7385%. Improved proxy fitness therefore did not imply improvement on every endpoint.")
    fmt.add_figure(d, "23_stain_training_selection.png", "Figure 23. Six-epoch stain experiment: clean and stain-stress validation scores, online training score and selection score. The stress proxy uses source-validation images, not either external cohort. The selected epoch can precede the final epoch.", width=6.3)
    d.add_heading("10.5 Stain experiment: complete external outcomes", 2)
    fmt.add_table(d, ["External protocol", "Original acc.", "Stain control acc.", "Stain arm acc.", "Stain macro-F1", "Stain bal. acc."],
        [["CRC, 1,974", *[pct(crc['results'][a]['native_26_way']['accuracy']) for a in ('historical','control','stain')], pct(crc['results']['stain']['native_26_way']['macro_f1']), pct(crc['results']['stain']['native_26_way']['balanced_accuracy'])]] +
        [["Lung: " + name, *[pct(stain['results'][a][i]['metrics']['native_26_way']['accuracy']) for a in ('historical','control','stain')], pct(stain['results']['stain'][i]['metrics']['native_26_way']['macro_f1']), pct(stain['results']['stain'][i]['metrics']['native_26_way']['balanced_accuracy'])] for i,name in enumerate(("full", "centre", "five crops", "full + five"))], font_size=7.8)
    fmt.add_figure(d, "24_external_lung_all_experiments.png", "Figure 24. LungHist700 unrestricted accuracy for both matched experiments. Each panel has its own control and initialization; 'control' is not one shared model. Every protocol uses all 691 images. Curves connect categorical protocols for comparison, not increasing severity.", width=6.3)
    fmt.add_body(d, "The stain arm improved lung native accuracy and macro-F1 over both its matched control and the historical model under all four protocols. Five-crop accuracy increased from 24.4573% to 37.6266% relative to its matched control (+13.1693 percentage points), but remained limited. CRC accuracy improved from 10.1317% control to 16.8693% stain (200 to 333 correct), while remaining below the original model's 20.5674% (406 correct). The stain model assigned 1,633 CRC images outside the two colon labels, including 1,468 as breast_malignant. The observed dominant error is cross-class/source confusion, not simply confusion between the two colon subtypes.")
    d.add_heading("10.6 Stain experiment: internal outcomes and reproducibility", 2)
    fmt.add_body(d, "On the original clean test split, stain control and stain accuracy were 99.8000% and 99.8051% (39 and 38 errors). This one-image difference does not establish broad superiority. Across all 16 internal conditions, stain accuracy increased in seven and decreased in nine relative to its matched control. The earlier generic-corruption model was substantially stronger on several synthetic stress conditions; these distinct checkpoints cannot be combined into an imaginary best-of-every-test model.")
    fmt.add_figure(d, "25_stain_internal_all16.png", "Figure 25. Complete internal accuracy comparison for the source-only stain experiment. The clean result alone hides mixed robustness effects; all conditions are retained.", width=6.3)
    fmt.add_table(d, ["Condition", "Stain control acc.", "Stain arm acc.", "Control F1", "Stain F1"],
        [[r['variant_id'], pct(internal['results']['control'][i]['leaf']['accuracy']), pct(r['leaf']['accuracy']), pct(internal['results']['control'][i]['leaf']['macro_f1']), pct(r['leaf']['macro_f1'])] for i,r in enumerate(internal['results']['stain'])], font_size=7.8)
    fmt.add_body(d, "Package verification checked 779 source-artifact hashes, 633,476 new prediction/probability records and 312,000 historical internal vectors. Metrics and all 48 LungHist patient-bootstrap intervals were recomputed from stored outputs; local verification did not rerun model inference. CRC patient-wise intervals are not claimed. Complete evidence is retained in the three source-only comparison directories listed in Appendix C.")
    return d


def update_discussion(doc):
    for p in doc.paragraphs:
        if p.style.name.startswith("Heading"):
            if p.text.startswith("10."):
                replace(p, "11." + p.text[3:])
            elif p.text == "11. Conclusion":
                replace(p, "12. Conclusion")
    target = find(doc, "11.2 Interpretation of very high parent performance")
    d = fragment()
    d.add_heading("11.2 Why internal accuracy and external accuracy differ", 2)
    fmt.add_body(d, "The internal test split samples the same compiled source collection as training. Its images share acquisition pipelines, augmentation histories and appearance conventions. The eight parents additionally separate visibly different modalities and sources, and the 26 leaf labels can still carry collection-specific cues. Fine-tuning therefore learns a highly effective classifier for this source distribution without demonstrating acquisition-invariant disease recognition. Very high internal accuracy and low independent-source accuracy are compatible observations, not contradictory arithmetic.")
    fmt.add_body(d, "Known exact and reviewed near-duplicate relations were grouped before splitting, but absent patient/slide IDs prevent a verified patient-independent split and exhaustive discovery of augmented families. This is a residual risk, not proof that a particular error or high score was caused by leakage. Neither close learning curves nor hash integrity can resolve missing biological identities: hashes verify file identity and provenance, not medical independence.")
    fmt.add_body(d, "External true labels were mapped to known training labels before inference. Differences in stain, tissue field-of-view, magnification and acquisition are plausible contributors to the gap. The observed scale sensitivity and partial benefit of stain training support investigating appearance/context, but do not isolate their causal shares. The experiments did not establish that external images were unsuitable, that only resolution caused failure, or that more source epochs would solve the problem. The CRC control actually deteriorated relative to the historical model.")
    insert(doc, target, d)
    # Renumber the following original subsections consistently.
    for old, new in (("11.2 Interpretation of very high parent performance", "11.3 Interpretation of very high parent performance"),
                     ("11.3 Strengths", "11.4 Strengths"), ("11.4 Limitations", "11.5 Limitations"),
                     ("11.5 Recommended future work", "11.6 Recommended future work")):
        # Match only original headings; the new 11.2 has a different title.
        for p in doc.paragraphs:
            if p.text == old:
                replace(p, new)
                break
    # Previous sequential renumbering can collide; assign by title instead.
    titles = {"Interpretation of very high parent performance":"11.3", "Strengths":"11.4", "Limitations":"11.5", "Recommended future work":"11.6"}
    for p in doc.paragraphs:
        if p.style.name.startswith("Heading"):
            for title, number in titles.items():
                if re.fullmatch(r"11\.\d+ " + re.escape(title), p.text): replace(p, number + " " + title)
    future = next(p for p in doc.paragraphs if "2. Evaluate the frozen model on an independently collected external dataset" in p.text)
    replace(future, "2. Extend evaluation to further label-compatible sources using a frozen model-selection plan; retain the completed LungHist700 and CRC transfer findings. Investigate label-preserving source-only scale/context augmentation and bounded deeper fine-tuning using explicitly defined source-validation stress selection.")
    target = find(doc, "11.5 Limitations")
    d = fragment()
    fmt.add_body(d, "The completed external studies show unresolved independent-source generalization. Generic image-corruption training improved internal stress performance but did not improve lung transfer over its matched control; stain training helped lung transfer but did not recover the original CRC result. Follow-up designs were motivated by earlier inspected outcomes, so they are exploratory. Additional tuning cannot turn these already-inspected datasets into untouched external confirmation [22].")
    insert(doc, target, d, before=False)
    conclusion = find(doc, "12. Conclusion")
    index = next(i for i,p in enumerate(doc.paragraphs) if p.text == "12. Conclusion")
    replace(doc.paragraphs[index+1], "This project established a traceable 26-leaf classification and derived-parent evaluation pipeline: dataset semantics, duplicate auditing, a fixed known-family-grouped split, baseline comparison, confidence/error analysis, Grad-CAM and equal-budget GA/random search. The original last-block model reached 99.6462% source-test accuracy; GA and random search differed by one net test image (exact McNemar p = 1.0), which does not establish GA superiority. A matched generic-corruption experiment improved internal accuracy and macro-F1 under all 16 declared conditions, including resolution-64 accuracy from 74.7949% to 94.6974%. A separate source-only stain experiment improved lung external transfer under all four protocols, but the highest observed lung accuracy remained 37.6266%, and CRC accuracy remained below the original model. The resulting evidence supports strong source-benchmark classification and improved controlled-corruption robustness, with unresolved cross-source transfer. These measured strengths and limits jointly define the project's contribution.")


def add_graph_explanations(doc):
    items = [
        ("The best model made 69 leaf errors", "For Figures 11 and 12, rows are true labels and columns are predicted labels. Diagonal counts are correct predictions, while off-diagonal cells show error directions. Every leaf row contains 750 images, but parent rows combine unequal numbers of leaves; parent raw counts are therefore not equally supported. A strong parent diagonal can coexist with leaf errors and does not replace the 26-leaf result."),
        ("Figure 16.", "In the reliability plot, mean confidence is compared with empirical accuracy within probability bins; the diagonal represents ideal calibration for that cohort. Empty/small bins can be unstable and a low aggregate ECE can conceal subgroup failures. NLL penalizes low true-class probability, especially confident mistakes; Brier score measures squared probability error. Calibration measured on this source test does not establish calibration on either external cohort."),
        ("Figure 17.", "The Grad-CAM colour scale shows relative influence for a selected class and image at layer4.1.conv2; it is not a probability that tissue is malignant. Heatmaps are coarse, individually normalized and unsuitable for comparing absolute evidence across images. Attention to a border or background is a reason to investigate shortcut sensitivity, not a medical segmentation result."),
        ("Figure 19.", "The search plot shows proxy-validation macro-F1 for a finite set of candidate hyperparameters, not test accuracy. GA's best candidate was already present in generation one; later generations did not improve it. Equal trial and epoch budgets control one important comparison factor, but a single seeded search does not estimate variability across repeated searches."),
        ("Figure 20.", "The GA/random chart uses the same 19,500 test images after validation-based checkpoint selection. GA made 82 errors and random made 83; 52 images favoured GA and 51 favoured random. The displayed accuracy difference is only 0.0051 percentage points. McNemar p = 1.0 means this paired experiment provides no statistically detectable difference; it does not prove that the two algorithms are universally equivalent."),
    ]
    for prefix, text in items:
        matches = [p for p in doc.paragraphs if p.text.startswith(prefix)]
        if matches:
            d=fragment(); fmt.add_body(d,text); insert(doc,matches[0],d,before=False)


def toc_refresh(doc):
    """Rebuild a real TOC field; Word will generate current page numbers on update."""
    old=[p for p in doc.paragraphs if p.style.name.lower().startswith("toc ")]
    for p in old: p._p.getparent().remove(p._p)
    # Remove the old field holder if a cached table was removed around it.
    for p in list(doc.paragraphs):
        if p._p.xpath('.//w:instrText[contains(text(), "TOC ")]'):
            p._p.getparent().remove(p._p)
    heading=find(doc,"Table of Contents")
    d=fragment(); p=d.add_paragraph(); fmt.add_toc_field(p);insert(doc,heading,d,before=False)
    settings=doc.settings.element
    update=settings.find(qn("w:updateFields"))
    if update is None: update=OxmlElement("w:updateFields");settings.append(update)
    update.set(qn("w:val"),"true")


def main():
    WORK.mkdir(parents=True,exist_ok=True)
    backup=WORK/'base_report.docx'
    statepath=WORK/'checkpoint.json'
    if not backup.exists():
        shutil.copy2(OUT,backup)
        statepath.write_text(json.dumps({'status':'base_backed_up','base_sha256':sha(backup),'base_size':backup.stat().st_size},indent=2),encoding='utf-8')
    state=json.loads(statepath.read_text())
    assert sha(backup)==state['base_sha256']
    if state.get('output_sha256') and sha(OUT)!=state['output_sha256']:
        raise RuntimeError('Report changed after the last build; preserve/review user edits before rebuilding.')
    doc=Document(backup)
    plt.rcParams.update({'font.family':'sans-serif','font.size':9})
    robust=load('resnet18_controlled_robustness_internal_v1')
    external=load('resnet18_controlled_robustness_external_v1')
    stain=load('resnet18_source_only_stain_lunghist_v1')
    crc=load('resnet18_source_only_stain_crc_v1')
    internal=load('resnet18_source_only_stain_internal_v1')
    plot_all_conditions(robust,('historical','control','robust'),'21_internal_robustness_all16.png','Generic-corruption experiment: complete internal audit')
    plot_training('resnet18_controlled_robustness_training_v1','22_matched_robustness_training.png','Matched generic-corruption training and validation')
    plot_training('resnet18_source_only_stain_training_v1','23_stain_training_selection.png','Source-only stain training and validation')
    plot_external(external,stain)
    plot_all_conditions(internal,('historical','control','stain'),'25_stain_internal_all16.png','Stain experiment: complete internal audit')
    add_learning_explanation(doc)
    add_graph_explanations(doc)
    update_discussion(doc)
    insert(doc,find(doc,'11. Discussion'),new_results(robust,external,stain,crc,internal))
    # Preserve the existing abstract while extending its findings and qualification.
    p=next(p for p in doc.paragraphs if p.text.startswith('This project developed and audited'))
    replace(p,p.text.replace('The resulting work is a reproducible experimental pipeline rather than a clinical diagnostic system.',
        'Matched follow-up training improved controlled-corruption robustness under all 16 internal conditions. Source-only stain training partially improved lung transfer, but external accuracy remained limited (up to 37.6266% under four reported protocols), and CRC accuracy did not recover the original model. High source-test performance therefore did not establish independent-source generalization. The resulting work is a reproducible experimental pipeline rather than a clinical diagnostic system.'))
    p=next(p for p in doc.paragraphs if p.style.name=='Executive Summary')
    replace(p,p.text+' Completed follow-ups distinguish substantial synthetic-corruption robustness gains from still-limited independent-source transfer. Section 10 reports every external protocol, both matched controls and the remaining failures; Section 11 explains why high internal scores and weak source transfer can coexist.')
    # Add new references using the report's existing numbered convention.
    refs=fragment()
    for number,text,url in [
        (16,'M. Y. Ocak, NNGA project implementation and recorded training histories, src/train.py and src/training_support.py, 2026.','https://github.com/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-'),
        (17,'PyTorch contributors, "Dropout," PyTorch 2.14 documentation. Accessed 15 December 2026.','https://docs.pytorch.org/docs/2.14/generated/torch.nn.Dropout.html'),
        (18,'PyTorch contributors, "BatchNorm2d," PyTorch 2.14 documentation. Accessed 15 December 2026.','https://docs.pytorch.org/docs/2.14/generated/torch.nn.BatchNorm2d.html'),
        (19,'J. Diosdado, P. Gilabert, S. Segui and H. Borrego, "LungHist700: A dataset of histological images for deep learning in pulmonary pathology," Scientific Data, vol. 11, art. 1088, 2024, doi:10.1038/s41597-024-03944-3.','https://doi.org/10.1038/s41597-024-03944-3'),
        (20,'J. N. Kather, N. Halama and A. Marx, "100,000 histological images of human colorectal cancer and healthy tissue," Zenodo, 2018, doi:10.5281/zenodo.1214456. CRC-VAL-HE-7K subset.','https://zenodo.org/records/1214456'),
        (21,'D. Tellez et al., "Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology," Medical Image Analysis, vol. 58, 101544, 2019, doi:10.1016/j.media.2019.101544.','https://doi.org/10.1016/j.media.2019.101544'),
        (22,'I. Gulrajani and D. Lopez-Paz, "In Search of Lost Domain Generalization," arXiv:2007.01434, 2020.','https://arxiv.org/abs/2007.01434'),
    ]: fmt.add_reference(refs,number,text,url)
    last=next(p for p in reversed(doc.paragraphs) if p.text.startswith('[15]'))
    insert(doc,last,refs,before=False)
    # Preserve the section break separating references from landscape appendices.
    # The new references are before that existing break.
    toc_refresh(doc)
    for number, node in enumerate(doc.element.xpath('.//wp:docPr'), 1):
        node.set('id', str(number))
    for label, path, purpose in [
        ('Corruption robustness','research/model_results/resnet18_controlled_robustness_internal_v1/','All 16 conditions and both matched training arms.'),
        ('Stain comparison: CRC','research/model_results/resnet18_source_only_stain_crc_v1/','All 1,974 eligible external inputs and unrestricted predictions.'),
        ('Stain comparison: lung','research/model_results/resnet18_source_only_stain_lunghist_v1/','All four protocols, 691 inputs, patient-bootstrap records.'),
        ('Stain comparison: internal','research/model_results/resnet18_source_only_stain_internal_v1/','All 16 conditions, original/control/stain models.'),
    ]:
        row=doc.tables[-1].add_row()
        for cell, value in zip(row.cells,(label,path,purpose)):
            fmt.set_cell_text(cell,value,size=7.5)
    doc.core_properties.subject='NNGA final report, including controlled robustness and independent-source transfer'
    doc.core_properties.comments='Integrated verified follow-up results on 15 December 2026; no new model training.'
    for cell in doc.tables[0].rows[-1].cells:
        if cell.text.strip()=='November 2026':
            for p in cell.paragraphs:
                if p.text.strip()=='November 2026': replace(p,'16 December 2026')
    pending=WORK/'integrated_pending.docx'
    doc.save(pending)
    pending.replace(OUT)
    state.update(status='integrated_docx_created_native_render_pending',output_sha256=sha(OUT),new_training_started=False,
                 original_cover_preserved=True,external_results_retained=True,figure_count=len(doc.inline_shapes),
                 sources={p.relative_to(ROOT).as_posix():sha(p) for p in (RESULT/'resnet18_lastblock_finetune_v1/history.csv',ROOT/'src/train.py',ROOT/'src/training_support.py')})
    statepath.write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(state,indent=2))


if __name__=='__main__':
    main()
