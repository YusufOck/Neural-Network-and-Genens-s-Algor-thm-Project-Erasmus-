"""Render two stored observations as a scientific comparison; no inference or edits.

Uses the first pre-inference seed-42 comparison pair, not a score-selected pair.
Only display scaling is applied by matplotlib. Source image pixels remain unchanged.
"""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'research/dataset_audits/external_search_20261216'


def main():
    OUT.mkdir(exist_ok=True)
    source_manifest=ROOT/'research/dataset_audits/crc_val_he_7k_v1/visual_sample_manifest.csv'
    with source_manifest.open(encoding='utf-8-sig',newline='') as handle:
        pair=next(csv.DictReader(handle))
    local=ROOT/'archive/Multi Cancer/Multi Cancer'/pair['local_path']
    external=ROOT/'artifacts/external_crc7k/eligible_images'/pair['external_path']
    images=[Image.open(path).convert('RGB') for path in (local,external)]
    predictions={}
    for arm,rel in [('original','resnet18_external_crc7k_v1/predictions.csv'),('stain_control','resnet18_source_only_stain_crc_v1/control/predictions.csv'),('stain','resnet18_source_only_stain_crc_v1/stain/predictions.csv')]:
        with (ROOT/'research/model_results'/rel).open(encoding='utf-8-sig',newline='') as handle:
            row=next(r for r in csv.DictReader(handle) if r['relative_path']==pair['external_path'])
        predictions[arm]={k:row[k] for k in ('true_leaf','native_predicted_leaf','native_correct','native_confidence')}
    plt.rcParams.update({'font.family':'sans-serif','font.size':11})
    fig,axes=plt.subplots(1,2,figsize=(10,5.6))
    titles=['OUR SOURCE: Multi Cancer / colon_aca','EXTERNAL: CRC-VAL-HE-7K / TUM -> colon_aca']
    for axis,im,title,path in zip(axes,images,titles,(local,external)):
        axis.imshow(im,interpolation='nearest')
        axis.set_title(title+'\n'+str(im.width)+' x '+str(im.height)+' original pixels',fontsize=11)
        axis.set_xticks([]);axis.set_yticks([])
        axis.set_xlabel(path.name,fontsize=9)
    fig.suptitle('Same dataset-defined class, two different source images',fontsize=14)
    fig.text(.5,.045,'First seed-42 pair frozen before CRC inference. Display scaling only; no recolouring/cropping.\nOne pair illustrates appearance, not the cause of the cohort-wide performance gap.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.025,right=.975,bottom=.15,top=.82,wspace=.10)
    target=OUT/'source_vs_crc_colon_aca.png';fig.savefig(target,dpi=150);plt.close(fig)
    # Lossless display copy of the external TIFF, not a changed image.
    png=OUT/'external_crc_TUM_IFFKSDVE.png';images[1].save(png)
    with Image.open(png) as decoded:assert decoded.convert('RGB').tobytes()==images[1].tobytes()
    payload={'selection':'First row of the previously frozen seed42 visual comparison manifest; not selected by prediction',
             'true_leaf':'colon_aca','raw_paths':pair,'dimensions':[list(im.size) for im in images],
             'raw_sha256':{path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in (local,external)},
             'external_previous_predictions':predictions,'new_inference_started':False,
             'no_recolouring_cropping_or_stain_normalization':True,'not_a_causal_explanation':True}
    (OUT/'example_provenance.json').write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    print(target)
    print(json.dumps(predictions,indent=2))


if __name__=='__main__':main()
