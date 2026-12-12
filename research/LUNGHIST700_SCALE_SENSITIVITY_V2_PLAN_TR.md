# LungHist700 ölçek ve giriş duyarlılığı denetimi v2 — dondurulmuş plan

Tarih: 2026-12-12  
Durum: **Plan sonuçlardan önce donduruldu; koşu tamamlandı ve bağımsız doğrulandı.**
Sonuç kaydı: `research/LUNGHIST700_SCALE_SENSITIVITY_V2_RESULT_TR.md`

## Neden bu deneyi yapıyoruz?

Dondurulmuş ResNet18 last-block modeli, LC25000 kökenli Multi Cancer görüntülerindeki üç akciğer
yaprağını (`lung_aca`, `lung_bnt`, `lung_scc`) iç testte çok yüksek başarıyla ayırmıştır. Bağımsız
LungHist700 v1 denetimi aynı ağırlıkları 691 görüntü/45 hastada değiştirmeden kullanmış; doğrudan
1200×1600 → 224×224 yeniden boyutlandırmada native 26-yollu accuracy `0.102750`, yalnız üç akciğer
logitine kısıtlı tanıda accuracy `0.489146` ölçmüştür. 40× sonuçlarının 20× sonuçlarından belirgin
yüksek olması, görüntü ölçeği ve görüş alanının ayrıca sınanması gerektiğini göstermiştir.

Bu çalışma v1 sonucunu silmek, değiştirmek veya daha iyi bir sayı seçmek için yapılmaz. Soru şudur:

> Aynı dondurulmuş modelde, en-boy oranını ve LC25000'e daha yakın kare görüş alanlarını koruyan
> önceden belirlenmiş giriş yöntemleri dış veri davranışını ne kadar değiştirir?

## Deney türü

- Post-hoc external preprocessing sensitivity audit.
- Eğitim, fine-tuning, optimizer, loss/backpropagation veya checkpoint seçimi yoktur.
- Model ağırlıkları ve 26 sınıf sırası değişmez.
- V1 doğrudan-resize sonucu biliniyordu; yeni üç ölçek varyantının sonucu bilinmeden bu plan ve
  `config/external_lunghist700_scale_sensitivity_v2.json` dondurulmuştur.
- Bütün varyantlar raporlanacaktır. En iyi görünen varyant confirmatory sonuç olarak yeniden
  etiketlenmeyecektir.

## Sabit girdiler

- Model: ResNet18, yalnız `layer4 + fc` fine-tune edilmiş final checkpoint.
- Checkpoint SHA-256:
  `538f2891075f0870e450cd6aa7eda0a5e06ecb73eefd14a4f6a0cd869759d54d`
- Dataset: resmi LungHist700 Figshare arşivi.
- Arşiv: 670.356.405 bayt; MD5 `82cb8790152631eba41da228522ad0ef`.
- Envanter: 691 görüntü, 45 hasta; 359 adet 20× ve 332 adet 40×.
- Eşleme: `aca→lung_aca`, `nor→lung_bnt`, `scc→lung_scc`.
- ImageNet normalizasyonu ve 224×224 model girişi değişmez.

## Sonuçtan önce dondurulan dört giriş yöntemi

1. `direct_resize_224`: V1'i tam yeniden üretmek için tüm dikdörtgen görüntüyü 224×224'e getirir.
2. `center_square_1200`: kısa kenar büyüklüğünde merkez kare crop alır, sonra 224×224'e getirir.
3. `five_crop_768_mean_logits`: 768×768 boyutlu dört köşe ve merkez crop'unun logits değerlerini
   aritmetik ortalar.
4. `full_plus_five_crop_768_mean_logits`: doğrudan tüm görüntü ve aynı beş 768×768 crop'un altı
   logits vektörünü aritmetik ortalar.

Ortalama softmax olasılıklarına değil, softmax öncesi logits değerlerine uygulanır. Crop konumları
görüntü içeriğine veya tahmine göre seçilmez.

## Ölçümler

Her varyant için ayrı ayrı:

- Native 26-yollu accuracy, macro-F1, balanced accuracy ve sınıf bazlı precision/recall/F1.
- Yalnız `lung_aca/lung_bnt/lung_scc` logitleri arasındaki ikincil üç-yollu tanı.
- 20×/40× ve `bd/md/pd/normal` alt grup sonuçları.
- Native ve üç-yollu confusion matrix.
- Aynı seed ile seçilmiş, tahmin sonucundan bağımsız 12 görselin karşılaştırma sayfası.
- Hasta kimliği örnekleme birimi olacak şekilde 1.000 tekrarlı %95 cluster-bootstrap güven aralığı.

## Bütünlük ve kabul kapıları

- Arşiv boyut/MD5, checkpoint SHA-256, config SHA-256 ve metadata SHA-256 kaydedilir.
- `direct_resize_224`, önceden doğrulanmış v1 accuracy ve macro-F1 değerlerini `1e-10` mutlak
  toleransla yeniden üretmelidir. Bu kapı geçmezse yeni varyantlar raporlanmaz.
- 691 yolun her varyantta tam bir tahmini olmalıdır.
- Dört varyantın tamamı çıktı paketinde bulunmalıdır.
- Dataset görüntüsü eğitim veya model/checkpoint seçimi için kullanılamaz.

## Yorum sınırı

Bu denetim “hangi preprocessing modelimizi kesin iyileştirir?” sorusuna confirmatory cevap vermez.
V1 bilindikten sonra tasarlanmış, domain/ölçek uyuşmazlığının büyüklüğünü açıklayan duyarlılık
analizidir. Sonuçlar iyi veya kötü olduğuna bakılmadan birlikte gösterilecektir.

