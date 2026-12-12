# LungHist700 bağımsız dış-genelleme denetimi v1 — doğrulanmış sonuç

Tarih: 2026-12-10  
Durum: **Tamamlandı; review paketi, tahminler, metrikler ve görseller bağımsız doğrulandı.**

## Deney sorusu

Multi Cancer/LC25000 üzerinde eğitilmiş dondurulmuş ResNet18 last-block modeli, ağırlıkları veya
checkpoint seçimi değiştirilmeden bağımsız LungHist700 görüntülerinde nasıl davranır?

Bu çalışma yeni eğitim veya model seçimi değildir. V1, 1200×1600 LungHist700 görüntüsünün tamamını
doğrudan 224×224 modele yeniden boyutlandıran ilk dış-domain baseline'dır.

## Veri ve etiket uyumu

- Resmi LungHist700 arşivi: 691 görüntü, 45 hasta.
- 20×: 359; 40×: 332.
- `aca→lung_aca` (280), `nor→lung_bnt` (151), `scc→lung_scc` (260).
- `nor` ile LC25000 kökenli `lung_bnt` tıbbi terim olarak tam eş anlamlı değildir; burada yalnız
  non-malignant correspondence olarak kullanılmıştır.
- LungHist700 1200×1600 görüntüleri gerçek hasta, hastane, mikroskop, kamera, büyütme ve boyama
  dağılımını değiştirir. LC25000 akciğer sınıfları ise sınıf başına 250 özgün görüntünün
  augmentation ile 5.000'e çıkarılmış 768×768 sürümleridir.

Kaynaklar:

- LungHist700: https://doi.org/10.1038/s41597-024-03944-3
- LC25000: https://arxiv.org/abs/1912.12142

## Dondurulmuş model

- ResNet18; `layer4 + fc` fine-tune edilmiş final checkpoint.
- Checkpoint SHA-256:
  `538f2891075f0870e450cd6aa7eda0a5e06ecb73eefd14a4f6a0cd869759d54d`
- 26 leaf çıktısı değişmeden korunmuştur.
- Harici veri eğitim, fine-tuning, checkpoint veya hiperparametre seçimi için kullanılmamıştır.

## Sonuçlar

| Değerlendirme | Doğru / 691 | Accuracy | Macro-F1 | Balanced accuracy |
|---|---:|---:|---:|---:|
| Native 26-yollu argmax | 71 | 0,102750 | 0,147899 | 0,090496 |
| Yalnız üç lung logiti arasında tanı | 338 | 0,489146 | 0,416867 | 0,431281 |

İkincil üç-yollu tanı yeni bir model değildir. Yalnız `lung_aca`, `lung_bnt`, `lung_scc`
logitlerini karşılaştırarak “görüntünün akciğer olduğu önceden bilinseydi” modelde ne kadar alt-tür
sinyali kaldığını gösterir.

### Native karar uzayındaki ana hata

- 567/691 görüntü üç eşlenmiş akciğer sınıfının dışına gönderilmiştir.
- 499 görüntü `breast_malignant` olarak tahmin edilmiştir.
- Native yanlış tahminlerin ortalama confidence değeri `0,915861`'dir.
- Native doğru olan 71 görüntünün tamamı üç-yollu tanıda da doğrudur.
- Native yanlış olduğu hâlde üç-yollu tanıda doğru olan 267 görüntü vardır.

Bu yapı, dış görüntülerde bazı ACA/SCC sinyalinin kaldığını; fakat 26-yollu kararın kaynak/boyama/
ölçek ipuçları nedeniyle başka histoloji sınıfları tarafından bastırıldığını gösterir.

### Büyütme alt grubu

| Büyütme | Native accuracy | Lung-3 accuracy |
|---|---:|---:|
| 20× | 0,005571 | 0,434540 |
| 40× | 0,207831 | 0,548193 |

40× ile 20× arasındaki büyük fark, görüş alanı ve ölçek uyuşmazlığının ayrıca denetlenmesini
gerektirir. V1 kodu dikdörtgen 1200×1600 görüntünün tamamını doğrudan 224×224 kareye getirir.

## Bütünlük doğrulaması

- Review ZIP SHA-256:
  `b19a9a7c11ed43285d5cbb74384c7cf082e84a72a464f5494799e44300a00cdd`
- Manifestteki 8/8 artifact boyut ve SHA-256 olarak doğrulandı.
- 691 tahmin satırı ve 691 benzersiz göreli yol doğrulandı.
- 45 benzersiz hasta ve üç sınıf desteği yeniden sayıldı.
- Accuracy, macro-F1, balanced accuracy ve sınıf bazlı confusion değerleri CSV'den bağımsız
  yeniden hesaplandı; `summary.json` ile birebir eşleşti.
- Dört görsel artifact gözle kontrol edildi.

Kanıt klasörü:
`research/model_results/resnet18_external_lunghist700_v1/`

## Doğru yorum

Bu sonuç kod hatası veya “model hiçbir şey öğrenmedi” kanıtı değildir. Aynı dataset içindeki çok
yüksek benchmark sonucunun bağımsız hastane/büyütme/çekim dağılımına doğrudan taşınmadığını ve
modelin kaynak-özgü ipuçlarına güçlü bağımlılık geliştirdiğini gösteren dış-domain stres testidir.

V1 sonucu saklanmayacak veya daha iyi bir preprocessing sonucu ile değiştirilmeyecektir. Sonraki
`LUNGHIST700_SCALE_SENSITIVITY_V2`, aynı ağırlıklarda önceden dondurulmuş dört görüntüleme yöntemini
birlikte raporlayarak ölçek/preprocessing etkisini ayıracaktır.

