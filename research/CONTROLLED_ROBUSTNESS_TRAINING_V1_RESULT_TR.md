# Kontrollü dayanıklılık eğitimi — validation sonuçları

Tarih: 2026-12-13. Durum: **İki eğitim kolu tamamlandı; review paketi doğrulandı.**
Internal test ve LungHist700 karşılaştırmaları henüz çalışmadı.

## Doğrulama

- Paket SHA-256: `59dce134e9ec69bea6e59495ef9114f7c1b5b0dba8fdb64d0f66b525efdbd1fd`.
- 15/15 artifact boyutu ve SHA-256 değeri eşleşti; eksik/fazla ZIP kaydı yok.
- Eğitim sözleşmesi hash'i `24ee1785a6954f05293d3bbe952d1f4e12168557f24771fafccbf5d56cab2b23`.
- Config snapshot, başlangıç/split hash'leri ve kod bağımlılıkları dondurulmuş planla eşleşti.
- Her kolun history'si tam 1–12 epoch içeriyor. Seçim skoru ve clean >=0,985 uygunluk
  koşulu bütün epoch'larda yeniden kontrol edildi; eşitlikte erken epoch kuralı korundu.
- 3.900 validation-proxy satırı yalnız frozen validation bölümünden geliyor; her leaf'te 150.
  Path-hash örnek seçimi bağımsız yeniden üretildi; train/test satırı yok.
- Seçilen epoch'ların clean ve beş bozulmalı per-class metriklerinden macro-F1, balanced
  accuracy ve recall üzerinden doğru sayısı/accuracy aritmetiği doğrulandı.
- İki öğrenme grafiği görsel incelendi; sayılarla uyumlu.
- Ağırlık dosyaları ve raw validation tahminleri review ZIP'inde yok. Dolayısıyla burada
  checkpoint byte'ları veya görüntü bazlı validation tahminleri yeniden doğrulanmadı.
  Sonraki karşılaştırma aşaması Drive'daki ağırlıkları SHA-256 ile kontrol edecek.

## Sonuçlar

Aşağıdaki değerlerin tamamı **validation macro-F1** yüzdesidir.

| Ölçüm | Control, seçilen epoch 7 | Robust, seçilen epoch 12 |
|---|---:|---:|
| Temiz, full validation | 99,3273 | 99,4625 |
| Beş bozulmalı proxy ortalaması | 93,6607 | 99,0466 |
| Blur 1 | 96,1280 | 99,0532 |
| Resolution 112 | 93,7363 | 98,8737 |
| JPEG 40 | 92,3297 | 99,0767 |
| Brightness 0,65 | 95,1687 | 99,3336 |
| Saturation 0,4 | 90,9408 | 98,8957 |

Temiz macro-F1 farkı **+0,1352 yüzde puan**, bozulmalı ortalama farkı **+5,3859 yüzde puan**.
İki kol da 12 epoch eğitildi; control için epoch 7'nin seçilmesi onun yalnız 7 epoch
eğitildiği anlamına gelmez. Bütçe ve seçim kuralı eşit kaldı.

Seçilen checkpoint hash'leri:

- Control: `1fbd8d2a9178bc0d942ceb1f34c36dd0c97ac525cd964ec70d9b7828f6a562fc`.
- Robust: `0beef4125d88e04c25ee02e9266d1fe34a67b56f0145f930c94ecdf07e9f6361`.

## Yorum ve sonraki adım

Robust eğitim kolu, temiz validation başarısını koruyarak sınanan beş bozulmanın hepsinde
daha yüksek validation macro-F1 sağladı. Bu, tasarlanan augmentation karşılaştırmasının validation
bulgusudur. Test dayanıklılığının, ağır bozulmaların veya dış kaynak genellemesinin iyileştiği
henüz söylenmez. Tek seed ve önceden gözlenmiş başarısızlıklara göre tasarlanmış geliştirme
çalışması sınırlılıkları korunur.

Sıradaki işlem aynı notebook'un **6. kod hücresinde** `RUN_INTERNAL_COMPARISON = True`:
iki seçili model, aynı 19.500 test görüntüsünün 16 koşulunda toplam 624.000 yeni tahmin üretir.
Tarihsel baseline'ın 312.000 tahmini hash ile doğrulanıp tekrar hesaplanmadan kullanılır.
7. hücre internal review ZIP'ini üretir. Bu paketten sonra ayrı 8. hücre LungHist700 karşılaştırmasıdır.

Kanıtlar: `research/model_results/resnet18_controlled_robustness_training_v1/`.
Yeniden doğrulayıcı: `scripts/verify_controlled_robustness_training_package.py`.
