# Kontrollü dayanıklılık eğitimi — LungHist700 dış kaynak sonucu

Tarih: 2026-12-14. Durum: **Deney ve bağımsız sayısal doğrulama tamamlandı.**

## Ana bulgu

Train-only bozulma artırması iç benchmark'ta dayanıklılığı artırdı, fakat bu koşuda LungHist700
genellemesini iyileştirmedi. Robust, aynı bütçeli control'den dört giriş varyantının tamamında
native accuracy/macro-F1 ve restricted lung-3 accuracy/macro-F1 bakımından daha düşük nokta
tahmini verdi. Bu tamamlanmış bir deneyin negatif dış kaynak bulgusudur; işlem hatası veya
eksik değerlendirme olarak sınıflandırılmaz.

## Paket ve veri kontrolü

- ZIP SHA-256: `07f9a60dbccabccf13a1ef59222f22df10c2ca6c086e2d7c7cdb9b1ffafce12b`.
- 45/45 source artifact ve 46/46 review kaydı hash/boyut kontrolünden geçti; ZIP'te 47 dosya var.
- İki model × dört varyant ×691 = **5.528 yeni tahmin** doğrulandı. Her varyantta aynı 691
  yol, 45 hasta, ACA/NOR/SCC destekleri 280/151/260, 20×/40× dağılımı 359/332 var.
- Görüntü/hasta/etiket/büyütme metadata'sı eski v2 sonuçlarıyla eşleşti.
- Native 26-sınıf ve restricted 3-sınıf olasılıkları, argmax, confidence, JSON/CSV eşitliği ve
  doğru/yanlış bayrakları kontrol edildi. Restricted olasılıklar, native lung olasılıklarının
  yeniden normalize edilmesiyle de eşleşti.
- Native ve restricted metrikler, per-class sonuçlar ve bütün subgroup metrikleri yeniden hesaplandı.
- Hasta bazında confusion sayılarını yeniden örnekleyen bağımsız NumPy uygulamasıyla
  1.000-tekrarlı bootstrap'ın **48 aralık satırı** yeniden üretildi. 12 model/varyant tablo satırı eşleşti.
- Model hash'leri önceki doğrulanmış eğitim paketindeki iki seçili checkpoint'le aynı. Eğitim,
  epoch seçimi veya test sonrası ağırlık değişikliği yapılmadı.
- Ağırlık dosyaları ve ham dış kaynak görüntüleri bu pakette yoktur. Bu yerel audit, onların
  byte'larını yeniden hash'lemez; paket/provenance metadata'sını ve tahmin sonuçlarını doğrular.

## Ana görev — 26 çıkış arasından doğrudan tahmin accuracy (%)

| Giriş yöntemi | Tarihsel model | Eşit bütçeli control | Robust |
|---|---:|---:|---:|
| Direct resize | 10,27496 | 13,74819 | 6,07815 |
| Center square | 16,06368 | 20,83936 | 13,16932 |
| Five 768px crops | 27,78582 | 30,96961 | 18,37916 |
| Full + five crops | 25,61505 | 29,52243 | 16,93198 |

Beş-crop örneğinde control 214/691 doğru, robust 127/691 doğrudur: robust için **87 daha az
doğru**, -12,5904 yüzde puan. Native macro-F1 tarihsel/control/robust sırasıyla
%35,7320 / %40,0283 / %26,2029'dur. Native macro-F1, bu dış kümedeki üç gerçek sınıfın
ortalamasıdır; diğer 23 sınıfa giden tahminler ilgili gerçek sınıfın hatası olarak sayılır.

Beş-crop native accuracy için hasta-bootstrap %95 aralıkları:
control **[%22,98; %39,30]**, robust **[%12,88; %24,79]**. Bunlar ayrı model aralıklarıdır;
paired fark aralığı veya önceden belirlenmiş anlamlılık testi yerine kullanılmaz.

## İkincil diagnostic — akciğer olduğu biliniyorsa üç lung çıkışı arasında accuracy (%)

| Giriş yöntemi | Tarihsel model | Control | Robust |
|---|---:|---:|---:|
| Direct resize | 48,91462 | 51,95369 | 49,49349 |
| Center square | 48,62518 | 53,25615 | 51,66425 |
| Five 768px crops | 57,01881 | 56,00579 | 54,12446 |
| Full + five crops | 57,45297 | 55,86107 | 54,26918 |

Bu tablo 26 çıkışlı sistemin yerine geçmez; organın önceden bilindiği kısıtlı diagnostic'tir.
Beş-crop restricted macro-F1 tarihsel/control/robust için %50,8126 / %52,5244 / %48,7467'dir.
Normal sınıf recall'ı sırasıyla %17,22 / %29,14 / %21,19 iken ACA recall'ı
%66,07 / %44,29 / %43,57'dir; bütün sınıfların aynı yönde değiştiği söylenmez.

## Hataların dağılımı ve görsel denetim

Robust five-crop native tahminlerinin 501/691'i üç lung sınıfının dışındadır:
303 `colon_aca`, 198 `breast_malignant`. Control için lung-dışı sayı 375'tir. İkincil lung-3
kısıtlaması bu yanlış organ çıkışlarını devre dışı bıraktığı için daha yüksek sonuç verir.

Orijinal karşılaştırma grafiği ve robust five-crop native/restricted confusion görselleri incelendi.
Verilerle uyumludur. Kaynak görüntüler bu pakette bulunmadığından yeni bir görüntü bazlı patoloji
incelemesi yapılmış gibi sunulmaz. Orijinal grafikteki x=0/1/2/3 sırası direct/center/five/full+five'dır.
Eklenen `external_comparison_labeled.png`, aynı sonuçları açık yöntem adları ve hasta-bootstrap
aralıklarıyla gösteren türetilmiş grafiktir; orijinal dosyalar değiştirilmedi.

## Sonuç ve devam checkpoint'i

Modelin aynı kaynakta sentetik kalite değişikliklerine dayanıklılığı ile bağımsız kaynağa
genellemesi ayrı özelliklerdir. Bu eğitim politikası ilkini belirgin artırdı; ikincisini bu
veride iyileştirmedi. Nedeni belirli bir augmentation eksenine veya tek bir tıbbi görsel özelliğe
bağlamak için ayrı ablation gerekir; bu deney böyle bir neden iddiasını desteklemez.

Bütün modeller ve dört giriş varyantı raporda kalır. Dış testte daha iyi görünen epoch/model
yeniden seçilmez. Yeni bir arama veya eğitim turu bu protokol kapsamında başlatılmaz.
Onaylı eğitim–internal–external deney zincirinin hesaplamaları tamamlandı.

**Sonraki iş:** Bu bulguları iç dayanıklılık kazanımlarıyla birlikte İngilizce DOCX ve nihai anlatıma
eklemek; rapor güncellemesinde mevcut kullanıcı kapak/deliverable değişiklikleri korunmalıdır.
Bu audit sırasında DOCX, eski model veya canlı demo checkpoint'i değiştirilmedi.

Kanıt: `research/model_results/resnet18_controlled_robustness_external_v1/`.
Verifier: `scripts/verify_controlled_robustness_external_package.py`.
