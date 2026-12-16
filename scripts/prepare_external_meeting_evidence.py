"""Collect existing external results/photos for optional examiner questions. No inference."""
import csv
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'research/model_results'
OUT=ROOT/'External_Test_Evidence'


def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
    results=OUT/'results';images=OUT/'example_images'
    results.mkdir(parents=True,exist_ok=True);images.mkdir(exist_ok=True)
    rows=[]
    for folder,arms in [('resnet18_controlled_robustness_external_v1',{'historical':'original','control':'generic_control','robust':'generic_robust'}),
                        ('resnet18_source_only_stain_lunghist_v1',{'control':'stain_control','stain':'stain'})]:
        summary=load(R/folder/'summary.json')
        for arm,name in arms.items():
            for entry in summary['results'][arm]:
                m=entry['metrics']['native_26_way']
                rows.append({'dataset':'LungHist700','model':name,'protocol':entry['variant_id'],
                             'support':m['support'],'accuracy':m['accuracy'],'macro_f1':m['macro_f1'],
                             'balanced_accuracy':m['balanced_accuracy'],'source':folder+'/summary.json'})
    # CRC original and matched stain outcomes are kept rather than only the winning lung protocol.
    crc=load(R/'resnet18_source_only_stain_crc_v1/summary.json')
    (results/'crc_complete_summary.json').write_text(json.dumps(crc,indent=2)+'\n')
    for name in ['resnet18_external_crc7k_v1','resnet18_source_only_stain_lunghist_v1','resnet18_controlled_robustness_external_v1']:
        p=R/name/'summary.json'
        if p.exists():shutil.copy2(p,results/(name+'.json'))
    best=max(rows,key=lambda r:r['accuracy'])
    assert best['model']=='stain' and best['protocol']=='five_crop_768_mean_logits'
    (results/'best_observed_native26.json').write_text(json.dumps({**best,
        'not_a_newly_validated_selected_protocol':True,
        'checkpoint_sha256':load(R/'resnet18_source_only_stain_lunghist_v1/summary.json')['checkpoints']['stain'],
        'interpretation':'Best observed unrestricted lung protocol among recorded variants, not general external accuracy or a replacement for the original demo model.'},indent=2)+'\n')
    with (results/'lung_all_models_and_protocols.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    shutil.copy2(R/'resnet18_source_only_stain_lunghist_v1/stain/five_crop_768_mean_logits/predictions.csv',results/'best_lung_predictions_all691.csv')
    shutil.copy2(R/'resnet18_source_only_stain_lunghist_v1/stain/five_crop_768_mean_logits/native_26way_confusion_matrix.png',results/'best_lung_native26_confusion.png')
    shutil.copy2(R/'resnet18_source_only_stain_lunghist_v1/external_before_after_comparison.png',results/'lung_comparison_all_protocols.png')
    shutil.copy2(R/'resnet18_external_lunghist700_v1/seeded_review_contact_sheet.jpg',images/'LungHist700_original_model_frozen_examples.jpg')
    shutil.copy2(R/'resnet18_external_lunghist700_scale_sensitivity_v2/seeded_variant_review_contact_sheet.jpg',images/'LungHist700_original_model_four_protocols.jpg')
    # These are genuine source-photo review sheets, not newly inferred stain-model panels.
    bach=Path.home()/'Downloads/summary.json'
    if bach.exists() and load(bach).get('status')=='resnet18_external_bach_v1_complete':
        shutil.copy2(bach,results/'bach_native26_summary.json')
    (OUT/'OPEN_FIRST_TR.md').write_text('''# Hoca dış veri sorarsa açılacak kanıtlar

Bu klasör ana rapordan ayrıdır. Yeni deney veya eğitim yapılmadı; önceki kayıtlar toplandı.

## İlk açılacak dosyalar

Yan yana kaynak/dış fotoğraflar: `source_vs_external/OPEN_COMPARISON.html`.
Bu galeri varsa, seçim ve küçük-görüntü açıklamalarını okuyarak aç. Renk karşıtlığı
için seçilen kaynak örneği tipik dağılım veya başarısızlık nedeni kanıtı değildir.

1. `results/best_observed_native26.json`: en yüksek gözlenen serbest 26-sınıf akciğer sonucu.
2. `results/lung_comparison_all_protocols.png`: orijinal, eşit bütçeli kontroller ve modeller.
3. `example_images/LungHist700_original_model_frozen_examples.jpg`: aynı dış veri setinden birkaç gerçek görüntüyü içeren kayıtlı inceleme sayfası.
4. `results/best_lung_native26_confusion.png`: en yüksek gözlenen protokolün bütün 691 girdideki hataları.

## Söylenecek kısa açıklama

“Kaynak testine ek olarak farklı kaynaktan akciğer histolojisinde de denedim. Kaynak eğitim
verisiyle yapılan ayrı boya augmentasyonu modelinin beş 768-piksel kadraj protokolünde
gözlenen accuracy %37,6266, macro-F1 %41,6980 idi. Aynı protokolde eşleştirilmiş kontrol
accuracy'si %24,4573 idi. Bu, güçlü genel dış başarı değildir; gözlenen protokoller içindeki
en yüksek sonuçtur. Ana rapor, dersin istenen kaynak-veri ve kontrollü bozulma kapsamına odaklanıyor.”

Önemli: bu model orijinal yerel demodaki checkpoint değildir. Ayrı stain deneyi, ayrı
ağırlıktır; beş kadrajın logit ortalaması kullanılır. Gerçek organ modele verilmez, 26
çıktının tamamı açıktır. Kısıtlı organ skorları bu başarı yerine kullanılmaz.

## Fotoğrafları nasıl açıklayacağım?

Örnek klasöründeki JPG'ler arşivlenmiş inceleme sayfalarıdır; gerçek dış görüntüleri ve
orijinal modelin o zamanki tahminlerini gösterir. Bunlar en iyi stain modelinin yeni
tahminleri değildir. Stain modelinin bütün görüntülerdeki gerçek tahminleri
`results/best_lung_predictions_all691.csv` içindedir. Yalnız doğru örnekler seçilmedi;
inceleme görüntüleri önceden sabitlenmiş örneklerdir. JPG sayfaları ham tam çözünürlüklü
veri setinin yerine geçmez; burada yeni indirme yapılmadı.

## Diğer sonuçlar

Orijinal CRC serbest-26 accuracy %20,5674; BACH %19,5. CRC'nin yalnız iki kolon çıktısına
kısıtlanmış %81,9149 değeri farklı bir sorudur, asıl model accuracy'si diye sunulmaz.
Kaynak testindeki %99,6462 de dış veri başarısı değildir. Sonuçları saklamak veya kaynak
bozulmalarını bağımsız veri gibi tanıtmak yerine her deneyin kapsamını söyle.

Veri kaynağı: LungHist700, DOI 10.1038/s41597-024-03944-3.
''',encoding='utf-8')
    manifest={str(p.relative_to(OUT)):{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'size':p.stat().st_size} for p in OUT.rglob('*') if p.is_file() and p.name!='evidence_hashes.json'}
    (OUT/'evidence_hashes.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Optional evidence ready; best native26 accuracy:',best['accuracy'])


if __name__=='__main__':main()
