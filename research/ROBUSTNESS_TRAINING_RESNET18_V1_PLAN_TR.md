# Kontrollü dayanıklılık eğitimi — dondurulmuş plan

Tarih: 2026-12-13. Mehmet uygulama ve Colab hazırlığını onayladı.
Durum: İki kolun gerçek eğitimi tamamlandı; 15 artifact ve validation seçimleri doğrulandı.
Sonuç: `research/CONTROLLED_ROBUSTNESS_TRAINING_V1_RESULT_TR.md`.
Internal karşılaştırma da tamamlandı ve doğrulandı:
`research/CONTROLLED_ROBUSTNESS_INTERNAL_V1_RESULT_TR.md`. External karşılaştırma 14 Aralık'ta
tamamlandı ve doğrulandı: `research/CONTROLLED_ROBUSTNESS_EXTERNAL_V1_RESULT_TR.md`.
Onaylı deney zinciri tamamlandı; sonraki iş bütün bulguların İngilizce rapora eklenmesi.

## Soru ve adil karşılaştırma

Aynı ResNet18'in eğitimine kontrollü görüntü bozulmaları eklemek, temiz görüntü başarısını
korurken dayanıklılığı artırıyor mu? Önceden görülmüş test sonuçları bu soruyu motive ettiğinden
bu çalışma geliştirme amaçlı, post-hoc bir ablation'dır. Yeni dokunulmamış test iddiası yoktur.

İki yeni kol karşılaştırılır: `control` yalnız flip/döndürme; `robust` aynı artırma ve ek bozulma.
İkisi aynı epoch-9 head-only başlangıcını, seed 42'yi, 91.000 train / 19.500 validation bölümünü,
aynı görüntü sırasını ve aynı seçim kuralını kullanır. Eski %99,65 model ayrıca tarihsel referanstır;
eski modelin checkpoint seçimi farklı olduğu için asıl augmentation karşılaştırması yeni iki koldur.

## Eğitim sözleşmesi

- ResNet18, 26 sınıf, yalnız layer4 + fc; 8.407.066 eğitilebilir parametre.
- Başlangıç hash'i `20613069...285177`; optimizer ve scheduler yeniden kurulur.
- Sabit split `999bf7a9...cf171`; train/validation/test atamaları değiştirilmez.
- 224px, ImageNet normalization; AdamW LR=0,0001, weight decay=0,0001, dropout=0,3, batch=32.
- İki kolun her biri tam 12 epoch; toplam 24 epoch bütçesi, erken durdurma yok.
- İki kolda aynı ReduceLROnPlateau kuralı: seçim skoru, patience=2, factor=0,5.
- Başlangıç, veri, kod ve ortam sözleşmesi hash ile korunur; her 250 train batch'inde ve epoch
  sonunda last checkpoint atomik yazılır. Kesintide aktif checkpoint sonrası batch'ler tekrarlanır.
- Eğitimde test görüntüsü veya LungHist700 açılmaz. Train ve validation içerik hash'leri alınır.

## Train artırması

İki kolda aynı deterministik flip ve ±5° döndürme kullanılır. Robust kolunda görüntülerin %50'si
ek bozulma almadan kalır; kalan %50'de eşit olasılıkla aşağıdaki eksenlerden yalnız biri seçilir.
Seviyeler görüntü/epoch/seed ile deterministiktir; kontrolün sırası ve yön dönüşümleri aynıdır.

| Eksen | Eğitim aralığı |
|---|---|
| Gaussian blur | 0,3–1,2 |
| Resolution | 96–192 piksel, ardından tekrar 224 |
| JPEG kalite | 35–90 |
| Brightness | 0,6–1,2 |
| Saturation | 0,35–1 |

## Validation ile seçim

Her epoch'ta temiz 19.500 validation görüntüsü değerlendirilir. Yalnız validation satırlarından,
sonuçlardan bağımsız path-hash seçimiyle her leaf'ten 150 görüntü alınır (3.900 toplam).
Bu aynı proxy beş sabit bozulmada değerlendirilir: blur1, resolution112, JPEG40, brightness0,65,
saturation0,4. Proxy, train veya test satırı içeremez.

Önceden belirlenmiş skor = 0,5 × full-clean validation macro-F1 + 0,5 × beş proxy macro-F1 ortalaması.
Yalnız clean validation macro-F1 >=0,985 olan epoch'lar uygun kabul edilir. İki kolda da bu eşik
ve skor aynıdır. Eşitlikte erken epoch korunur. Uygun checkpoint yoksa başarısızlık kaydedilir;
test sonucuna bakarak eşik düşürülmez ve o kol otomatik final değerlendirmeye geçirilmez.

## Eğitim sonrası değerlendirme

Seçilen checkpoint'ler hash ile dondurulur. Daha sonra iki yeni kol aynı 19.500 test görüntüsünde
16 eski koşulun tamamında ölçülür; her biri için 312.000 tahmin. Tarihsel modelin doğrulanmış
çıktıları tekrar hesaplanmadan karşılaştırmaya katılır. Accuracy, macro-F1, balanced accuracy,
parent sonuçları, per-class recall, confusion matrix ve eşleştirilmiş doğru/yanlış sayıları sunulur.
Kaydedilmiş probability parçalarıyla değerlendirme kesilince devam eder.

Ayrı son aşamada LungHist700'ün dört giriş varyantı, iki yeni dondurulmuş modelle değerlendirilir.
Tarihsel dış veri sonuçları korunur. Test veya dış veri ile tekrar model/epoch/dönüşüm seçilmez;
bütün sonuçlar, iyileşme olmasa da, raporlanır.

## Beklenen çıktı ve maliyet

Drive çıktısı `NNGA_OUTPUTS/resnet18_controlled_robustness_training_v1/` olur.
Training, internal comparison ve external comparison ayrı hücrelerdir; her aşamanın review ZIP'i
vardır. İki eğitim kolu ve iki tam robustness değerlendirmesi birkaç saat sürebilir; epoch/chunk
süreleri gerçek zaman tahmini sağlar. Eski model ve eski audit klasörleri değiştirilmez.

## İş checkpoint'i

1. Plan/config kaydı — tamamlandı.
2. Ayrı trainer, iki kol, validation seçimi, batch resume — hazır ve test edildi.
3. Internal/external karşılaştırıcı ve dokuz kod hücreli Colab notebook — hazır ve test edildi.
4. Yedi odaklı test ve toplam **294/294** proje testi geçti; GitHub'a kaydediliyor.
5. Mehmet'in Colab preflight ve gerçek eğitim çıktıları — henüz yok.

## Yerel doğrulama checkpoint'i

Python 3.10.11 üzerinde gerçek ResNet18 kapsamı (layer4/fc, 8.407.066 parametre, frozen BN),
validation-only proxy, deterministik augmentasyon ve temiz validation eşiği test edildi.
Sentetik iki-sınıflı koşuda bir batch kaydından sonra kesinti verildi; resume ve kesintisiz
koşunun iki kolunda ağırlıklar/history birebir eşleşti. Test dosyaları mevcut değilken eğitim
tamamlandı. Sentetik dört test görüntüsüyle 128 yeni internal tahmin ve bütün karşılaştırma
çıktıları üretildi. Dış aşamada inference mock edilerek dört varyant, iki model, bootstrap,
matrisler ve cache tekrar kullanımı test edildi. Dokuz notebook kod hücresi derlendi.
Bu kontroller gerçek model başarısı veya yeni tam eğitim sonucu değildir.

Trainer SHA-256: `a519d64144b45826fd5c29e6c3d8c57acbae010f1fb239c96925146d054cd150`.
Comparison SHA-256: `4e187750537db2f181408ca8a4440a50f6c8bebb0f5b9c38f39023ba3e0f2a1c`.
Config SHA-256: `0de8fc9d9ca4280929e9b74081917f86c5bd69e15219203ce09274cbc14c6bf6`.

İngilizce rehber: `docs/CONTROLLED_ROBUSTNESS_TRAINING.md`.
Notebook: `notebooks/resnet18_controlled_robustness_training_colab.ipynb`.
Sonraki somut adım: ilk üç kod hücresi, Colab/T4 preflight çıktısının incelenmesi.
