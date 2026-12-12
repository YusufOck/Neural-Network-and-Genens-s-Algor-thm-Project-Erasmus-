# LungHist700 ölçek ve giriş duyarlılığı denetimi v2 — doğrulanmış sonuç

Tarih: 2026-12-12  
Durum: **Tamamlandı; 16 artifact, 2.764 tahmin satırı, metrikler, bootstrap ve görseller bağımsız doğrulandı.**

## Deney sorusu

LungHist700 v1'de 1200×1600 görüntünün tamamını doğrudan 224×224'e sıkıştırmak, dondurulmuş
ResNet18'in dış-domain sonucunu ne kadar etkiledi?

Bu çalışma v1 sonucu bilindikten sonra tasarlanmış post-hoc duyarlılık analizidir. Yeni üç yöntemin
sonucu görülmeden config ve plan dondurulmuştur. Model ağırlıkları, sınıf sırası ve checkpoint
değişmemiştir; eğitim, fine-tuning veya checkpoint seçimi yapılmamıştır.

## Dondurulan dört yöntem

1. `direct_resize_224`: v1 baseline'ın tam yeniden üretimi.
2. `center_square_1200`: en-boy oranını koruyan merkez kare.
3. `five_crop_768_mean_logits`: dört köşe + merkez olmak üzere beş 768×768 crop'un logits
   ortalaması.
4. `full_plus_five_crop_768_mean_logits`: tüm görüntü ve aynı beş crop'un logits ortalaması.

Bütün yöntemler birlikte raporlanır; en iyi görünen yöntem yeni confirmatory model olarak seçilmez.

## Bütünlük sonucu

- Review ZIP SHA-256:
  `26b8f828f44072c610f4f1aa10c8b09c75ea0b96562cb87ff94926e09305d9d7`
- Config SHA-256:
  `1854e54c82e1ce16be2b43787035f80bdc488e302bd29fba7063bb533dfb728c`
- Checkpoint SHA-256:
  `538f2891075f0870e450cd6aa7eda0a5e06ecb73eefd14a4f6a0cd869759d54d`
- Manifestteki 16/16 artifact boyut ve SHA-256 olarak doğrulandı.
- 4×691 = 2.764 benzersiz `(variant, relative_path)` tahmini vardır.
- Dört varyant aynı 691 yolu aynı gerçek etiketlerle kullanır.
- Direct-resize dört v1 metriğini `0,0` mutlak farkla yeniden üretti.
- 24 alt-grup ve 24 hasta-cluster-bootstrap satırı summary ile eşleşti.

## Ana sonuç tablosu

| Giriş yöntemi | Native accuracy | Native macro-F1 | Lung-3 accuracy | Lung-3 macro-F1 |
|---|---:|---:|---:|---:|
| Direct resize | 0,102750 | 0,147899 | 0,489146 | 0,416867 |
| Center square | 0,160637 | 0,212314 | 0,486252 | 0,408396 |
| Five 768 crops | **0,277858** | **0,357320** | 0,570188 | 0,508126 |
| Full + five 768 crops | 0,256151 | 0,339832 | **0,574530** | **0,509562** |

Native 26-yollu sistem için en yüksek betimsel sonuç beş-crop yöntemindedir: 192/691 doğru.
Doğrudan baseline'a göre accuracy `+0,175109` (+17,51 yüzde puan), macro-F1 `+0,209421`
(+20,94 yüzde puan) artmıştır. Hasta-cluster-bootstrap %95 aralığı native accuracy için
`[0,213208, 0,347098]`'dir; direct-resize aralığı `[0,069422, 0,142863]`'tür.

Akciğer olduğu önceden bilinen ikincil üç-yollu tanıda en yüksek betimsel accuracy full+five-crop
yöntemindedir: 397/691 = `0,574530`; macro-F1 `0,509562`. Direct-resize'a göre artış sırasıyla
`+0,085384` ve `+0,092695`'tir. Ancak five-crop ile full+five-crop farkı yalnız üç görüntüdür ve
bootstrap aralıkları geniş biçimde örtüşür; birinin diğerinden üstün olduğu iddia edilmez.

## Ölçek bulgusu

| Yöntem | 20× native | 40× native | 20× Lung-3 | 40× Lung-3 |
|---|---:|---:|---:|---:|
| Direct resize | 0,005571 | 0,207831 | 0,434540 | 0,548193 |
| Five 768 crops | 0,072423 | **0,500000** | 0,526462 | 0,617470 |
| Full + five crops | 0,052925 | 0,475904 | 0,534819 | 0,617470 |

Kare crop yaklaşımı özellikle 40× görüntülerde büyük iyileşme sağlamıştır. Bu, bütün dikdörtgen
görüntüyü 224×224'e sıkıştırmanın hücresel/doku ayrıntılarını kaybettirdiği hipotezini destekler.
Fakat 20× native başarı beş-crop ile bile yalnız `0,072423`'tür. Fiziksel büyütme/domain farkı
yalnız geometrik preprocessing ile giderilememiştir.

## Kalan sistematik problemler

- Native lung-dışı tahminler 567'den 389'a düşmüş, fakat hâlâ görüntülerin %56,3'ünü oluşturur.
- `breast_malignant` tahminleri 499'dan 217'ye düşmüştür; buna karşılık `colon_aca` 52'den 160'a
  yükselmiştir. Kaynak/modality karışması azalmış ama bitmemiştir.
- Beş-crop normal/non-malignant recall'ı yalnız `0,132450`; full+five-crop `0,165563`'tür.
- `normal` LungHist700 ile `benign` LC25000 eşlemesi semantik olarak tam özdeş değildir.
- Native dış-domain sonuç, iç testteki `0,996462` leaf accuracy ile karşılaştırıldığında hâlâ çok
  düşüktür; bağımsız-domain genellemesi kanıtlanmamıştır.

## Görsel denetim

Karşılaştırma grafiği, aynı 12 score-independent örneğin dört varyanttaki tahmin sayfası ve sekiz
confusion matrix görseli incelendi. Bazı 40× ACA/SCC örnekleri crop sonrası doğru lung yaprağına
dönerken normal görüntülerin çoğu hâlâ adenocarcinoma veya başka H&E organ sınıflarına gider.
Görseller, sayısal confusion yapısıyla uyumludur.

## Doğru akademik sonuç

Bu deney iki şeyi aynı anda gösterir:

1. İlk doğrudan-resize dış testi görüntü ölçeği bakımından gereğinden zorlayıcıydı; 768×768 sabit
   crop'lar ölçülebilir ve büyük bir iyileşme sağladı.
2. Preprocessing düzeltmesi modelin bağımsız hastane/mikroskop/büyütme dağılımında güvenilir
   genelleme yaptığını göstermeye yetmedi.

Dolayısıyla v1 sonucu saklanmaz; v2 ile açıklanır. Hocaya “model farklı veriyi de yüksek doğrulukla
tanıdı” denmez. Bunun yerine model sabit tutulduğunda ölçek-duyarlı inference'ın sonucu iyileştirdiği,
ancak önemli domain gap ve özellikle normal sınıf zayıflığının devam ettiği gösterilir.

Kanıt klasörü:
`research/model_results/resnet18_external_lunghist700_scale_sensitivity_v2/`

