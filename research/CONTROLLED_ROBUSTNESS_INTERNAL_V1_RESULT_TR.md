# Kontrollü dayanıklılık eğitimi — doğrulanmış internal test karşılaştırması

Tarih: 2026-12-13. Durum: **Tam kapsamlı sayısal doğrulama tamamlandı.**
Ana grafik ve üç karşılaştırma paneli görsel incelendi; 130 panelin tamamı tek tek incelenmedi.

## Bütünlük ve karşılaştırılabilirlik

- Paket SHA-256: `e5b7b55090107c036187ab599d7e6d429698be666e9eb4b6dab1a4fff40d0c53`.
- İç manifestte 649/649 artifact, dış review manifestinde 650/650 kayıt hash/boyut kontrolünden geçti.
  ZIP'te manifestler dahil 651 dosya var; eksik veya fazladan dosya yok.
- 624.000 yeni olasılık vektörü ve tahmin CSV satırı bağımsız doğrulandı.
  Eski audit ZIP'inden 312.000 olasılık vektörü de yeniden doğrulandı.
- Üç modelin 16'şar koşulu aynı sıralı 19.500 test yolunu, leaf başına 750 görüntüyü kullanıyor.
- Leaf/parent accuracy, macro-F1, balanced accuracy, per-class precision/recall/F1 ve confusion
  sayıları olasılıklardan yeniden hesaplandı. 32 modeller-arası paired tablo ve clean'e göre
  bütün doğru/yanlış geçişleri kontrol edildi. 130 örnek panelin seçim yolları yeniden üretildi.
- Seçilen model hash'leri önceki doğrulanmış eğitim paketindekilerle aynı. Ağırlık byte'ları bu ZIP'te
  yok; karşılaştırıcının kaydettiği model hash'leri ve kod sözleşmesi kontrol edildi.
- Kaydedilen test-görüntü içerik özeti eski audit ile aynı. Bu yerel kontrolde kaynak görüntülerin
  kendileri yeniden hash'lenmedi; tahmin yolları ve saklanan sözleşme karşılaştırıldı.
- Ortalama confidence için NumPy float32 toplama sırası farkına 1e-6 tolerans uygulandı;
  en büyük fark 1,1168e-7. Görüntü bazlı confidence değerleri CSV ile eşleşti; sınıflandırma
  metrikleri 1e-12 toleransta yeniden üretildi. Bağlantı kesintisine bağlı eksik/bozuk çıktı saptanmadı.

## Tüm koşullar — 26-leaf accuracy (%)

| Koşul | Tarihsel model | Eşit bütçeli control | Robust |
|---|---:|---:|---:|
| Clean | 99,6462 | 99,2615 | 99,5282 |
| Blur 0,5 | 98,8205 | 98,6923 | 99,4103 |
| Blur 1 | 95,2000 | 96,1949 | 99,1077 |
| Blur 2 | 72,3897 | 77,8821 | 95,2974 |
| Resolution 160 | 96,2872 | 97,2103 | 99,3333 |
| Resolution 112 | 90,9744 | 93,4667 | 98,7949 |
| Resolution 64 | 67,5538 | 74,7949 | 94,6974 |
| JPEG 70 | 94,9026 | 95,1282 | 99,1436 |
| JPEG 40 | 93,1128 | 93,8410 | 99,0462 |
| JPEG 15 | 77,1538 | 82,2462 | 93,3692 |
| Brightness 0,85 | 99,4615 | 98,8359 | 99,4359 |
| Brightness 0,65 | 97,5692 | 95,1128 | 99,2308 |
| Brightness 0,45 | 88,9333 | 86,4000 | 98,1436 |
| Saturation 0,7 | 98,8872 | 98,7077 | 99,4103 |
| Saturation 0,4 | 88,6256 | 91,1949 | 98,8462 |
| Saturation 0 — gri | 55,0051 | 65,5282 | 84,5487 |

Robust, aynı bütçeli control'den **16/16 koşulda** daha yüksek accuracy ve macro-F1 sağladı.
Tarihsel modele göre accuracy **14/16 koşulda** yükseldi. Temiz accuracy 99,6462'den 99,5282'ye
düştü: 23 ek leaf hatası, 0,1179 yüzde puan kayıp. Hafif brightness0,85'te de beş ek hata var.
Bu küçük kayıplar saklanmaz; dayanıklılık–temiz başarı dengesi olarak raporlanır.

## Macro-F1 ile ağır koşulların kontrolü (%)

| Koşul | Tarihsel | Control | Robust |
|---|---:|---:|---:|
| Clean | 99,6462 | 99,2609 | 99,5287 |
| Blur 2 | 71,3967 | 76,4551 | 95,2951 |
| Resolution 64 | 65,7986 | 72,5996 | 94,6362 |
| JPEG 15 | 77,6739 | 81,7122 | 93,3051 |
| Brightness 0,45 | 88,8482 | 86,1028 | 98,1406 |
| Grayscale | 49,0976 | 61,1818 | 83,9678 |

## Önceden belirlenen soruna ne oldu?

JPEG70 altında MCL recall:

- Tarihsel: 6/750 = **%0,80**.
- Control: 14/750 = **%1,87**.
- Robust: 701/750 = **%93,47**.

Bu, yalnız aynı miktarda yeniden eğitimden daha güçlü, augmentation ile uyumlu bir kazanımdır.
JPEG15 için seçilmiş MCL örneğinde eski ve control modeller FL tahmin ederken robust doğru MCL
tahmini veriyor. İyileşme tek örneğe değil tam sınıf ölçümüne dayanır.

## Kalan zayıflıklar

Grayscale hâlâ en zor koşuldur. Robust lung ACA recall'ı **%26**, cervix DYK %48, lung BNT
%58,53'tür. Seçilmiş gri lung ACA örneği robust tarafından hâlâ yüksek confidence ile lung SCC
olarak yanlış tahmin ediliyor; yalnız doğru parent'a dönmüş olması leaf hatasını düzeltmez.
Kidney-normal 64px örneğinde ise eski model brain meningioma, control kidney tumor tahmin ederken
robust doğru kidney normal tahminini verir. Ana grafik ve bu üç panel sayısal sonuçlarla uyumludur.

Grayscale paired control/robust karşılaştırmasında yalnız robust'un doğru bildiği 4.167,
yalnız control'ün doğru bildiği 458 görüntü var; net 3.709 ek doğru. Bu, bütün görüntülerin
tek tek iyileştiği anlamına gelmez.

## Yorum ve devam noktası

Sabit mimari, başlangıç, bütçe ve validation seçimi altında train-only bozulma artırması,
bu paylaşılan benchmark'ta güçlü bir dayanıklılık kazanımı sağladı. Çalışma tek seed'li ve eski
test başarısızlıkları görüldükten sonra tasarlandı; yeni dokunulmamış test veya genel üstünlük
iddiası kurulmaz. Modeller test sonrası yeniden seçilmedi. Tarihsel model, yeni iki kolun
seçim kriteri farklı olduğu için bağlamsal referans olarak korunur.

**LungHist700 sonucu henüz yok.** Sonraki işlem mevcut notebook'ta **8. kod hücresinde**
`RUN_EXTERNAL_COMPARISON = True`; dört giriş varyantı iki dondurulmuş modelle değerlendirilir.
9. hücre external review ZIP'ini üretir. Yeni eğitim veya 4./6. hücrelerin tekrarı gerekmiyor.

Kanıt klasörü: `research/model_results/resnet18_controlled_robustness_internal_v1/`.
Ham probability shard'ları ve 624.000 CSV satırı orijinal ZIP'te korunur; Git'te kompakt kanıtlar var.
Yeniden doğrulayıcı: `scripts/verify_controlled_robustness_internal_package.py`.
