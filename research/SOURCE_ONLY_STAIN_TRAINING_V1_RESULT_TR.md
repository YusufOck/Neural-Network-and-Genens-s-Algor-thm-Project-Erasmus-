# Kaynak verisiyle H&E boya çeşitlendirmesi — eğitim sonucu

15 Aralık 2026. Eğitim paketi doğrulandı; iki kol da 6 epoch tamamladı.
Bu sonuçlar validation sonuçlarıdır; yeni modellerin test/dış veri başarısı henüz ölçülmedi.

| Ölçüm | Kontrol | Boya çeşitlendirmesi |
|---|---:|---:|
| Seçilen epoch | 2 | 5 |
| Temiz validation accuracy | %99,7641 | %99,7385 |
| Temiz validation macro-F1 | %99,7641 | %99,7384 |
| 19.500 validation görüntüsünde hata | 46 | 51 |
| Dört boya varyantının ortalama proxy macro-F1 değeri | %98,8336 | %99,1457 |
| Önceden belirlenen birleşik seçim skoru | %99,2988 | %99,4421 |

Boya değiştirilmiş validation örneklerinde ortalama macro-F1 **0,3121 yüzde puan arttı**.
Temiz validation accuracy **0,0256 yüzde puan azaldı**: 5 ek hata. Dört varyantın toplam
skoru da arttı; bütün alt sınıflar aynı yönde değişmedi. MCL/CLL iyileşirken iki meme alt
sınıfının ortalama varyant F1 değerlerinde küçük düşüş var.

Kontrol için 2., boya kolu için 5. epoch seçimi altı satırlık eğitim geçmişinden yeniden
doğrulandı. Seçim, temiz validation ve sabit boya-proxy skorlarının eşit ağırlıklı ortalaması;
temiz macro-F1 en az %98,5. Son epoch'u veya yalnız temiz skoru en yüksek epoch'u seçmek,
belirlediğimiz seçim kuralını değiştirmek olurdu.

Paketin 24 dosyası, boyutları ve SHA-256 değerleri doğrulandı. Proxy, aynı 1.200 validation
görüntüsünün dört versiyonudur; ek hasta veya bağımsız dış veri değildir. Tahminlerde 26 sınıf
açık kalmıştır. Eğitimde yalnız özgün train/validation kullanılmıştır.

Model ağırlıkları ZIP içinde yok; Drive'da tutulmaları doğru. Paket, seçilen ağırlık hash'lerini
bildiriyor; sonraki Colab gerçek `best_model.pth` dosyalarını bu hash'lerle doğrulamalı.
Paket denetiminde ağırlıklar veya tek tek validation tahminleri yeniden çalıştırılmadı.

Kanıtlar, grafik ve sabitlenen checkpoint kayıtları:
[İngilizce sonuç kaydı](model_results/resnet18_source_only_stain_training_v1/README.md).

Sıradaki aşama yeniden eğitim değil: iki sabit modeli aynı test görüntüleri, 16 iç koşul,
LungHist700'ün dört girdi varyantı ve CRC'nin 1.974 uygun görüntüsü üzerinde karşılaştırmak.
Bu testler yapılmadan dış doğruluğun arttığı veya %70'i geçtiği söylenmez.
