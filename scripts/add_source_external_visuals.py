"""Illustrative same-label source/external gallery; no model inference.

External examples are fixed review thumbnails, not newly downloaded raw images.
Source contrast selection is explicitly disclosed and accompanied by a seeded reference.
"""
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import random
import shutil
import zipfile

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'External_Test_Evidence/source_vs_external'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def color_signature(image):
    a=np.asarray(image.convert('RGB').resize((32,32)),dtype=float)/255
    return np.concatenate([a.mean((0,1)),a.std((0,1))])


def main():
    result=ROOT/'research/model_results/resnet18_external_lunghist700_v1'
    summary=json.loads((result/'summary.json').read_text())
    paths=summary['seeded_review_relative_paths'];assert len(paths)==12
    predictions={r['relative_path']:r for r in csv.DictReader((result/'predictions.csv').open(encoding='utf-8-sig',newline=''))}
    sheet=result/'seeded_review_contact_sheet.jpg'
    with Image.open(sheet) as im:canvas=im.convert('RGB');assert canvas.size==(1080,1500)
    with zipfile.ZipFile(Path.home()/'Downloads/resnet18_lastblock_finetune_v1_review_package.zip') as archive:
        source_rows=list(csv.DictReader(io.StringIO(archive.read('test_predictions.csv').decode('utf-8-sig'))))
    OUT.mkdir(parents=True,exist_ok=True)
    rng=random.Random(42);records=[];sections=[]
    names={'lung_aca':'Akciğer adenokarsinomu','lung_bnt':'Benign / normal akciğer referansı','lung_scc':'Akciğer skuamöz hücreli karsinomu'}
    for leaf,title in names.items():
        folder=OUT/leaf;folder.mkdir(exist_ok=True)
        positions=[i for i,path in enumerate(paths) if predictions[path]['true_leaf']==leaf][:2]
        assert len(positions)==2
        external=[]
        for j,index in enumerate(positions,1):
            x=(index%3)*360;y=(index//3)*375
            # Only the existing photo region is extracted; no recolouring/contrast edits.
            box=(x+6,y+6,x+354,y+264)
            thumb=canvas.crop(box);target=folder/f'external_{j:02d}_ARCHIVED_THUMBNAIL.png';thumb.save(target)
            external.append((target,thumb))
            records.append({'class':leaf,'role':'external_archived_thumbnail','file':target.relative_to(OUT).as_posix(),
                            'original_relative_path':paths[index],'source_sheet':str(sheet.relative_to(ROOT)),
                            'source_sheet_sha256':sha(sheet),'crop_box_in_saved_review_sheet':box,
                            'not_raw_full_resolution':True,'sha256':sha(target)})
        candidates=rng.sample(sorted([r['relative_path'] for r in source_rows if r['true_leaf']==leaf]),24)
        target_signature=np.mean([color_signature(im) for _,im in external],axis=0)
        scored=[]
        for relative in candidates:
            path=ROOT/'archive/Multi Cancer/Multi Cancer'/relative
            with Image.open(path) as im:score=float(np.linalg.norm(color_signature(im)-target_signature))
            scored.append((score,relative,path))
        reference=candidates[0]
        contrasting=max((r for r in scored if r[1]!=reference),key=lambda r:r[0])
        source_items=[]
        for role,relative in [('seeded_reference',reference),('selected_color_contrast',contrasting[1])]:
            original=ROOT/'archive/Multi Cancer/Multi Cancer'/relative
            target=folder/f'source_{role}_{original.name}';shutil.copy2(original,target)
            records.append({'class':leaf,'role':role,'file':target.relative_to(OUT).as_posix(),
                            'original_relative_path':relative,'sha256':sha(target),
                            'selection':'Random(42), 24 test images/class; reference is first sampled; contrast maximizes RGB mean/std distance to two fixed external thumbnails',
                            'candidate_count':24,'not_representative_sample':True})
            source_items.append(target)
        labels=['Bizim veri: sabit rastgele referans','Bizim veri: renk farkı belirgin seçilmiş örnek',
                'Dış veri: sabit örnek 1 (arşiv küçük görüntüsü)','Dış veri: sabit örnek 2 (arşiv küçük görüntüsü)']
        images=source_items+[x[0] for x in external]
        cards=[]
        for label,path in zip(labels,images):
            rel=path.relative_to(OUT).as_posix()
            cards.append(f'<figure><figcaption>{html.escape(label)}</figcaption><a href="{html.escape(rel)}"><img src="{html.escape(rel)}"></a><p>{html.escape(path.name)}</p></figure>')
        sections.append(f'<section><h2>{leaf} — {title}</h2><div class="grid">'+''.join(cards)+'</div></section>')
    (OUT/'OPEN_COMPARISON.html').write_text('''<!doctype html><html lang="tr"><meta charset="utf-8"><title>Kaynak / dış veri görüntü karşılaştırması</title>
<style>body{font-family:Arial,sans-serif;max-width:1550px;margin:25px auto;padding:0 20px;color:#182a3a;background:#fafafa}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px}figure{margin:0;background:white;padding:10px;border:1px solid #ddd}img{width:100%;height:258px;object-fit:contain}figcaption{font-weight:bold;min-height:44px}p{overflow-wrap:anywhere;font-size:13px}section{margin:35px 0}.note{padding:16px;background:#fff2d6;line-height:1.55}@media(max-width:900px){.grid{grid-template-columns:repeat(2,1fr)}}</style>
<h1>Aynı sınıflar: bizim veri ve LungHist700</h1><div class="note"><b>Seçim açıklaması:</b> Her sınıfta bir sabit rastgele kaynak referansı ve 24 kaynak test örneği arasından renk/aydınlık farkı büyük olan bir örnek gösterilir. Dış örnekler eski seed-42 incelemesindeki ilk iki görüntüdür. Bu, görünüm farkını göstermek için hazırlanmış açıklayıcı seçkidir; tipik dağılım veya düşük başarının nedeni için kanıt değildir. Benzer görünümlü örnekler de bulunabilir.<br><b>Çözünürlük:</b> Dış görüntüler arşivlenmiş inceleme sayfasından alınmış yaklaşık 348×258 küçük görüntülerdir; ham yüksek çözünürlüklü fotoğraflar değildir. Bu sayfadan orijinal çekim çözünürlüğü/kalitesi karşılaştırılamaz. Kaynak fotoğrafların renkleri değiştirilmedi. Fotoğrafa tıklayınca dosya açılır. Yeni tahmin çalıştırılmadı.</div>
'''+''.join(sections)+'<footer>Source: Multi Cancer / LC25000 branch; external: LungHist700, DOI 10.1038/s41597-024-03944-3. Selection provenance: provenance.json.</footer></html>',encoding='utf-8')
    (OUT/'provenance.json').write_text(json.dumps({'new_inference':False,'illustrative_contrast_selection':True,'does_not_establish_causation':True,'images':records},indent=2)+'\n')
    print('Gallery ready:',OUT/'OPEN_COMPARISON.html','|',len(records),'images; same three lung labels.')


if __name__=='__main__':main()
