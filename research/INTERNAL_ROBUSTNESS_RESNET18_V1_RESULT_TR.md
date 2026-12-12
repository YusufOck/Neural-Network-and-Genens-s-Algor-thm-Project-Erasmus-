# Sabit ResNet18 dayanıklılık denetimi — doğrulanmış sonuç

Tarih: 2026-12-12. Durum: **Tam kapsamlı sayısal doğrulama tamamlandı.**
İki ana grafik ve iki örnek panel görsel incelendi; 130 panelin tamamı tek tek incelenmiş değildir.

## Kapsam ve bütünlük

- Aynı 19.500 test görüntüsü, her biri 750 görüntülü 26 alt sınıf.
- Clean + beş bozulmanın üçer seviyesi: 16 koşul, **312.000 tahmin**.
- 208 probability shard'ı; her tahminde 26 sınıf olasılığı.
- ZIP SHA-256: `ad1fa7d914ac78150b9799f321baa1c09f6499b3350c8c2664180fe68121e106`.
- 396/396 dosyanın SHA-256 ve boyutu doğrulandı; eksik veya fazladan ZIP kaydı yok.
- Bütün tahmin CSV'leri aynı sıralı 19.500 test yoluyla eşleşti.
- Probability/argmax/confidence, leaf ve parent metrikleri, sınıf bazlı precision/recall/F1,
  confusion sayıları ve clean'e göre eşleştirilmiş doğru/yanlış sayıları bağımsız yeniden hesaplandı.
- Orijinal eğitim paketinin test tahminleriyle **0 leaf uyuşmazlığı**;
  en büyük confidence farkı `4,76837158203125e-07`, izin verilen `0,0001` sınırının altında.
- Kod/config/split/checkpoint hash'leri sözleşmeyle eşleşiyor.
- Gerçek test görüntülerinin Colab'da kaydedilmiş birleşik içerik özeti:
  `bbd594e68202a10dd05f7bbd74887ac159ac8cbb44098a6833e962eafaac5f19`.
  Bu yerel paket kontrolünde 19.500 kaynak görüntü yeniden hash'lenmedi; bu değer run contract
  ve preflight içinde kayıtlıdır.

## Bütün sonuçlar

Yüzde değerleri 26 alt sınıf içindir; parent sonucu bunlardan ayrıca türetilir.

| Koşul | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| Orijinal | 99,6462 | 99,6462 |
| Blur 0,5 | 98,8205 | 98,8117 |
| Blur 1 | 95,2000 | 95,1686 |
| Blur 2 | 72,3897 | 71,3967 |
| Resolution 160 | 96,2872 | 96,2416 |
| Resolution 112 | 90,9744 | 90,8064 |
| Resolution 64 | 67,5538 | 65,7986 |
| JPEG 70 | 94,9026 | 93,5587 |
| JPEG 40 | 93,1128 | 91,7688 |
| JPEG 15 | 77,1538 | 77,6739 |
| Brightness 0,85 | 99,4615 | 99,4619 |
| Brightness 0,65 | 97,5692 | 97,5604 |
| Brightness 0,45 | 88,9333 | 88,8482 |
| Saturation 0,7 | 98,8872 | 98,8889 |
| Saturation 0,4 | 88,6256 | 88,1847 |
| Saturation 0 — gri | 55,0051 | 49,0976 |

## En önemli sınıf bazlı bulgular

1. **JPEG 70'te MCL kırılganlığı:** `lymph_mcl` recall'ı 6/750 = **%0,80**.
   573 görüntü CLL, 145 görüntü FL olarak tahmin edilmiştir. Genel accuracy'nin %94,90 olması
   bu sınıf çöküşünü gizler. Seçimi tahminlerden önce sabitlenmiş MCL örneğinde de clean doğru,
   JPEG 70 CLL ve JPEG 40/15 FL tahminleri görülür. Bu, sıkıştırma duyarlılığı kanıtıdır;
   modelin yalnızca sıkıştırma izlerini öğrendiğini tek başına kanıtlamaz.
2. **Çözünürlük kaybı:** 64px'e küçültüp 224'e geri çıkarma genel accuracy'yi %67,55'e indirir;
   MCL recall'ı 5/750 = %0,67 olur. Küçük doku/hücre ayrıntılarının kaybına güçlü duyarlılık vardır.
3. **Renk kaybı:** Tam grayscale'de lung ACA ve lung BNT recall'ı sıfırdır. Seçilen lung ACA
   örneği renkli durumda doğru, doygunluk 0,4'te cervix PAB ve gri durumda kidney normal olur.
   Renkli kaynakların görünümü modele güçlü etki ediyor; bu tek başına hücre yapısının hiç
   öğrenilmediğini veya nedenin kesin renk kısayolu olduğunu göstermez.
4. **İç tutarlılık kontrolü:** Brain MRI ve Kidney CT'nin bütün leaf recall değerleri clean ile
   grayscale arasında aynıdır. Zaten gri tonlu kaynaklarda beklenen bu davranış, renk dönüşümünün
   bütün sınıflarda yapay bir genel çöküş oluşturmadığını gösterir.
5. **Hafif bozulmalara görece dayanıklılık:** Blur 0,5, brightness 0,85 ve saturation 0,7
   genel accuracy'yi yaklaşık %98,8–99,5 aralığında tutar. Ancak hafif koşullarda bile her leaf
   aynı derecede dayanıklı değildir; örneğin blur 0,5 MCL recall'ı yaklaşık %82,93'tür.

## Yorum ve sunumda kullanılabilecek sonuç

Model, orijinal iç test dağılımında yüksek doğruluk sağlıyor; görüntü kalitesi ve renk bilgisindeki
değişimler altında performansı koşula ve sınıfa göre önemli ölçüde değişiyor. Özellikle MCL'nin
JPEG duyarlılığı, düşük çözünürlük ve grayscale'deki büyük kayıplar, yalnız genel accuracy ile
görülmeyen sınırları ortaya çıkardı. Model sabit tutuldu; eğitim veya kazanan dönüşüm seçimi yapılmadı.

Bu, daha önce görülmüş iç test üzerinde post-hoc sentetik dayanıklılık analizidir. Dönüşümler
klinik çekim/boyama koşullarının doğrulanmış simülasyonu değildir; ağır seviyelerde ayırt edici
bilgi kaybolabilir. LungHist700 dış kaynak deneyi ayrı genelleme kanıtı olarak korunur.

## Dosyalar ve devam checkpoint'i

- Kanıt klasörü: `research/model_results/resnet18_internal_robustness_v1/`.
- Özet ve sayısal kontrol: `summary.json`, `verification_summary.json`.
- Ana grafikler: `robustness_curves.png`, `per_class_recall_heatmap.png`.
- 130 karşılaştırma paneli: `review_panels/`; yol eşlemesi `review_index.csv`.
- Her koşulun metrik ve confusion görseli: `variants/<koşul>/`.
- Tam ham olasılık ve tahmin CSV'leri orijinal review ZIP'inde; Git'e kompakt kanıtlar konuldu.
- Tekrarlanabilir yerel verifier: `scripts/verify_internal_robustness_package.py`.
- Kesinti checkpoint'i: `artifacts/internal_robustness_v1_review_checkpoint.json`.

Sıradaki iş: Bu bulguları LungHist700 v1/v2 ile birlikte İngilizce final raporuna ve sonuç
belgelerine eklemek. Yeni eğitim veya Colab çalıştırması gerekmiyor. DOCX bu denetimde değiştirilmedi.
