# Sabit ResNet18 görüntü bozulma denetimi v1

Tarih: 2026-12-12. Durum: Gerçek Colab koşusu ve tam sayısal doğrulama tamamlandı.
396 artifact ve 312.000 tahmin doğrulandı. Sonuç:
`research/INTERNAL_ROBUSTNESS_RESNET18_V1_RESULT_TR.md`.

## Amaç ve kapsam

Mehmet'in onayıyla, mevcut last-block ResNet18'in görüntü kalitesi değişikliklerine duyarlılığı
ölçülecek. Ağırlıklar ve aynı 19.500 test yolu sabittir. Bu, daha önce görülmüş test üzerinde
post-hoc dayanıklılık analizidir. LungHist700 dış kaynak testinin yerine geçmez.

26 alt sınıfın her birinde 750 görüntü kullanılır. Orijinal + 15 dönüşüm = 312.000 tahmin.
Yeni model, yeniden eğitim, hiperparametre veya kazanan dönüşüm seçimi yapılmaz.

## Sonuçlar görülmeden belirlenen dönüşümler

Orijinal değerlendirmedeki 224×224 bilinear resize önce uygulanır. Sonra aşağıdaki dönüşümlerden
yalnız biri uygulanır; tensor ve ImageNet normalization en son gelir. Böylece bulanıklık yarıçapı
ve çözünürlük seviyeleri bütün görüntülerde aynı model-girdi ölçeğini ifade eder.

| Eksen | Hafif | Orta | Ağır | Anlam |
|---|---:|---:|---:|---|
| Gaussian blur | 0,5 | 1 | 2 | PIL GaussianBlur yarıçapı, 224px giriş üzerinde |
| Çözünürlük | 160 | 112 | 64 | Kareyi küçültüp 224'e geri çıkarma; bilinear |
| JPEG kalite | 70 | 40 | 15 | RGB JPEG, subsampling=2; bellek içinde yeniden decode |
| Parlaklık | 0,85 | 0,65 | 0,45 | PIL brightness çarpanı; bu protokol yalnız karartmayı sınar |
| Renk doygunluğu | 0,7 | 0,4 | 0 | PIL Color çarpanı; 0 gri tonlama |

Bunlar sentetik bozulmalardır; klinik cihaz veya histoloji boyama değişiminin doğrulanmış
simülasyonu olarak yorumlanmaz. Ağır seviyelerde ayrım için gereken bilgi kaybolabilir.
Gri MRI/CT görüntülerinde saturation değişiminin az etki yaratması beklenebilir; sonuçla kontrol edilir.

## Doğrulama ve kesinti yönetimi

- Checkpoint, split, orijinal test tahminleri, evaluator ve bağımlılık hash'leri doğrulanır.
  Ayrıca 19.500 test dosyasının gerçek byte hash'lerinden tek sıralı içerik özeti çıkarılır;
  resume sırasında aynı yolların altındaki görüntüler değişmişse koşu reddedilir.
- Preflight yalnız envanter ve sözleşmeyi kontrol eder; görüntü çıkarımı çalıştırmaz.
- İlk koşul clean'dir: bütün 19.500 leaf tahmini aynı olmalı, confidence farkı <=0,0001 olmalıdır.
  Geçmezse diğer dönüşümler başlamaz; uyuşmazlık raporu saklanır.
- Her 1.500 görüntüde olasılıklar Drive'a atomik kaydedilir; hash manifesti güncellenir.
  Kesinti sonrası doğrulanan parçalar atlanır; en fazla aktif parça yeniden hesaplanır.
- Resume aynı veri konumu dışında aynı kod, sözleşme, batch/workers ve yazılım/cihaz ortamını gerektirir.
  Farklı ortamda eski parçalarla sessizce karıştırılmaz.
- Bütün dönüşümler aynı sıralı test yollarını kullanır. Train/validation görüntüleri değerlendirilmez.

## Beklenen kanıtlar

Accuracy, macro-F1, balanced accuracy ve derived-parent sonuçları; her leaf precision/recall/F1;
confusion matrix sayıları; clean'e göre doğru→yanlış ve yanlış→doğru sayıları; bütün görüntülerin
tahmin CSV'leri ve 26 sınıflı olasılık NPZ'leri; beş eksenin öğrenme değil dayanıklılık eğrileri;
26×16 recall ısı haritası; her leaf'ten sonuçlardan bağımsız seçilen örneğin clean ve üç bozulma
seviyesini gösteren 130 karşılaştırma paneli. Başarılı ve başarısız bütün varyantlar raporlanır.

Kalıcı Colab çıktı: `MyDrive/NNGA_OUTPUTS/resnet18_internal_robustness_v1/`.
Kod: `src/evaluate_internal_robustness.py`.
Config: `config/internal_robustness_resnet18_v1.json`.
Notebook: `notebooks/resnet18_internal_robustness_colab.ipynb`.

## Çalışma checkpoint'i

1. Plan/config kaydı.
2. Evaluator, resume ve clean reproduction kontrolü.
3. Colab notebook, anlamlı yerel testler ve sentetik uçtan uca smoke.
4. GitHub güncellemesi; Mehmet'in Colab çalıştırması.
5. Gerçek review ZIP'inin yerel doğrulanması ve rapora eklenmesi.

Bu belge eğitim veya gerçek sonuç üretildiği anlamına gelmez.

## Yerel doğrulama sonucu

- Python 3.10.11 üzerinde altı odaklı test geçti; tam proje paketi **287/287** geçti.
- Dört sentetik görüntü ve iki sınıflı oyuncak ağla 16 koşul/64 tahminlik uçtan uca smoke tamamlandı.
  Bu sayılar yalnız altyapı doğrulamasıdır; gerçek ResNet18 performansı olarak kullanılmaz.
- Clean dönüşümün orijinal evaluation transformuyla tensor düzeyinde aynı olduğu kontrol edildi.
- Temiz tahmin/confidence sapmasında diğer koşulların başlamadığı kontrol edildi.
- İkinci parçada yapay kesinti verildi; ilk parça korundu ve resume sırasında atlandı.
- Bozuk probability shard'ı, değişmiş batch ayarı ve değişmiş görüntü byte'ları reddedildi.
- 16 koşulun metrikleri, olasılık kayıtları, tahmin CSV'leri, confusion görselleri, eğriler,
  recall heatmap ve örnek panellerinin üretimi/manifest doğrulaması smoke içinde geçti.
- Beş notebook kod hücresinin tamamı Python olarak derlendi ve dondurulmuş kaynak hash'leri eşleşti.

Evaluator SHA-256: `6f029583754cfed13ff4445f740cff5709cdf4630b0811aac384ea80b6074ef5`.
Config SHA-256: `aafb0b6e7a416eb6a2daeecc09fcd4f24c43e00d4f34f44907aa4360549e92b7`.

Yukarıdaki hazırlıktan sonra Colab/T4 preflight, gerçek audit ve review ZIP aşamaları tamamlandı.
396 artifact ve 312.000 tahmin bağımsız doğrulandı; sonuç belgesi bir sonraki rapor güncellemesinin kaynağıdır.
